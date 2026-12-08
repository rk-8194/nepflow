"""Tracked execution and reconciliation for materialised scientific jobs."""

from __future__ import annotations

import math
import os
import re
import shlex
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from nepflow.errors import (
    ArtifactError,
    ConfigurationError,
    MlipError,
    SchedulerError,
    StateError,
)
from nepflow.hpc.jobs import (
    QueueQueryResult,
    ReconciledJobResult,
    SchedulerJobState,
    SlurmJobRecord,
    SubmissionResult,
)
from nepflow.hpc.resources import (
    JobResources,
    normalize_site_environment_prologue,
    render_shell_script,
)
from nepflow.hpc.scheduler import Scheduler
from nepflow.io.atomic import atomic_write_bytes, atomic_write_text
from nepflow.io.hashing import sha256_bytes, sha256_file
from nepflow.io.json import to_jsonable
from nepflow.job_library import MaterializedJob, verify_materialized_job
from nepflow.job_library.models import safe_job_path
from nepflow.state.store import StateStore
from nepflow.workflow.resubmission import SelfResubmitExit

ScientificJobStatusValue = Literal[
    "prepared",
    "submitting",
    "submitted",
    "running",
    "completed",
    "retryable_failed",
    "failed",
    "cancelled",
    "submission_uncertain",
]
_ACTIVE_STATUSES = frozenset({"submitting", "submitted", "running"})
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "submission_uncertain"})
_RETRYABLE_SCHEDULER_STATES = frozenset({SchedulerJobState.OOM, SchedulerJobState.TIMEOUT})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SHELL_FRAGMENT = re.compile(r"(?:\$\(|\$\{|`|\$[A-Za-z_][A-Za-z0-9_]*|%[^%]+%|[;&|<>])")


@dataclass(frozen=True, slots=True)
class ScientificExecutionSpec:
    """Immutable execution policy for one materialised scientific job."""

    job: MaterializedJob
    command: tuple[str, ...]
    resources: JobResources
    site_prologue: tuple[str, ...] = ()
    max_attempts: int = 1
    checkpoint_filename: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.job, MaterializedJob):
            raise ConfigurationError("job must be a MaterializedJob")
        command = tuple(self.command)
        if not command:
            raise ConfigurationError("scientific execution command must not be empty")
        for token in command:
            if (
                not isinstance(token, str)
                or not token.strip()
                or any(character in token for character in "\x00\r\n")
                or _SHELL_FRAGMENT.search(token)
            ):
                raise ConfigurationError(
                    "scientific execution command contains an unsafe shell fragment"
                )
        if any(
            token.lower() in {"-c", "--command", "/c", "/command", "-command"}
            for token in command[1:]
        ):
            raise ConfigurationError(
                "scientific execution command must be concrete argv, not shell code"
            )
        if not isinstance(self.resources, JobResources):
            raise ConfigurationError("resources must be JobResources")
        if (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts < 1
        ):
            raise ConfigurationError("max_attempts must be an integer at least 1")
        if self.checkpoint_filename is not None:
            name = self.checkpoint_filename
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+\.json", name):
                raise ConfigurationError("checkpoint_filename must be a local JSON basename")
            if name in _manifest_files(self.job) or any(
                output.relative_path == name for output in self.job.expected_outputs
            ):
                raise ConfigurationError("checkpoint conflicts with a declared job artifact")
        try:
            prologue = normalize_site_environment_prologue(
                "\n".join(self.site_prologue),
                source="scientific execution site prologue",
            )
        except (ConfigurationError, TypeError) as exc:
            raise ConfigurationError("site_prologue is not a valid shell prologue") from exc
        verify_materialized_job(self.job)
        object.__setattr__(self, "command", command)
        object.__setattr__(self, "site_prologue", prologue)


@dataclass(frozen=True, slots=True)
class ScientificJobEvidence:
    """Engine-owned evidence proving the required outputs were verified."""

    output_sha256: Mapping[str, str]
    metadata: Mapping[str, str | int | float | bool | None]

    def __post_init__(self) -> None:
        output_sha256 = dict(self.output_sha256)
        metadata = dict(self.metadata)
        if any(
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(value, str)
            or _SHA256.fullmatch(value) is None
            for name, value in output_sha256.items()
        ):
            raise ConfigurationError("output_sha256 must map names to lowercase SHA-256 values")
        for name, value in metadata.items():
            if not isinstance(name, str) or not name.strip():
                raise ConfigurationError("evidence metadata keys must be nonblank strings")
            if not isinstance(value, (str, int, float, bool)) and value is not None:
                raise ConfigurationError("evidence metadata values must be JSON scalars")
            if isinstance(value, float) and not math.isfinite(value):
                raise ConfigurationError("evidence metadata numbers must be finite")
        object.__setattr__(self, "output_sha256", MappingProxyType(output_sha256))
        object.__setattr__(self, "metadata", MappingProxyType(metadata))


@dataclass(frozen=True, slots=True)
class ScientificJobStatus:
    """Latest durable projection of one scientific worker lifecycle."""

    job_run_id: str
    status: ScientificJobStatusValue
    attempt_id: str
    attempt_number: int
    job_id: str | None
    job_name: str
    attempt_directory: Path
    failure_reason: str | None
    evidence: ScientificJobEvidence | None

    def __post_init__(self) -> None:
        valid = {
            "prepared",
            "submitting",
            "submitted",
            "running",
            "completed",
            "retryable_failed",
            "failed",
            "cancelled",
            "submission_uncertain",
        }
        if not isinstance(self.job_run_id, str) or not self.job_run_id.strip():
            raise ConfigurationError("job_run_id must be nonblank")
        if self.status not in valid:
            raise ConfigurationError(f"Unknown scientific job status: {self.status!r}")
        if not isinstance(self.attempt_id, str) or not self.attempt_id.strip():
            raise ConfigurationError("scientific job attempt identity is invalid")
        if (
            isinstance(self.attempt_number, bool)
            or not isinstance(self.attempt_number, int)
            or self.attempt_number < 0
        ):
            raise ConfigurationError("attempt_number must be a nonnegative integer")
        if self.job_id is not None and (
            not isinstance(self.job_id, str) or not self.job_id.strip()
        ):
            raise ConfigurationError("job_id must be None or nonblank")
        if not isinstance(self.job_name, str) or not self.job_name.strip():
            raise ConfigurationError("job_name must be nonblank")
        object.__setattr__(self, "attempt_directory", Path(self.attempt_directory))


def _resource_payload(resources: JobResources) -> dict[str, Any]:
    walltime: str | int | None = (
        int(resources.walltime.total_seconds())
        if isinstance(resources.walltime, timedelta)
        else resources.walltime
    )
    return {
        "nodes": resources.nodes,
        "gpus_per_node": resources.gpus_per_node,
        "total_gpus": resources.total_gpus,
        "mpi_ranks": resources.mpi_ranks,
        "cpus_per_task": resources.cpus_per_task,
        "memory_per_node": resources.memory_per_node,
        "memory_total": resources.memory_total,
        "walltime": walltime,
        "partition": resources.partition,
        "account": resources.account,
        "constraint": resources.constraint,
        "extra_directives": list(resources.extra_directives),
    }


def _site_prologue_hash(site_prologue: tuple[str, ...]) -> str:
    return sha256_bytes("\n".join(site_prologue).encode("utf-8"))


def _job_name(job_run_id: str, attempt_number: int) -> str:
    return f"nf_sci_{job_run_id.rsplit('_', 1)[-1][:20]}_a{attempt_number:04d}"


def _attempt_id(job_run_id: str, attempt_number: int) -> str:
    return f"{job_run_id}:attempt:{attempt_number:04d}"


def _job_registration(spec: ScientificExecutionSpec) -> dict[str, Any]:
    return {
        "job_run_id": spec.job.job_run_id,
        "key": spec.job.key.canonical,
        "definition_sha256": spec.job.definition_sha256,
        "manifest_sha256": spec.job.manifest_sha256,
        "manifest_path": str(spec.job.manifest_path.resolve()),
        "working_directory": str(spec.job.working_directory.resolve()),
        "backend_identity": spec.job.backend_identity,
        "model_run_id": spec.job.model_run_id,
        "command": list(spec.command),
        "max_attempts": spec.max_attempts,
        "checkpoint_filename": spec.checkpoint_filename,
        "status": "prepared",
        "attempt_id": _attempt_id(spec.job.job_run_id, 0),
        "attempt_number": 0,
        "job_id": None,
        "job_name": _job_name(spec.job.job_run_id, 0),
        "attempt_directory": str(
            (spec.job.working_directory / "attempts" / "attempt_0000").resolve()
        ),
        "failure_reason": None,
        "evidence": None,
    }


class TrackedScientificJobExecutor:
    """Own the shared durable lifecycle of materialised Slurm workers."""

    def __init__(self, *, scheduler: Scheduler, state_store: StateStore) -> None:
        self.scheduler = scheduler
        self.state_store = state_store

    def _events(self, entity_type: str, entity_id: str) -> list[dict[str, Any]]:
        return list(self.state_store.list_events(entity_type=entity_type, entity_id=entity_id))

    def _append_in_transaction(
        self,
        entity_type: str,
        entity_id: str,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> None:
        event_number = len(self._events(entity_type, entity_id))
        self.state_store.append_event(
            f"scientific:{entity_type}:{entity_id}:{event_number:012d}",
            entity_type,
            entity_id,
            event_type,
            to_jsonable(dict(payload)),
        )

    @staticmethod
    def _status_from_payload(payload: Mapping[str, Any]) -> ScientificJobStatus:
        required = {
            "job_run_id",
            "status",
            "attempt_id",
            "attempt_number",
            "job_id",
            "job_name",
            "attempt_directory",
            "failure_reason",
            "evidence",
        }
        if not required.issubset(payload):
            raise StateError("Persisted scientific job projection is missing required fields")
        if (
            not isinstance(payload["job_run_id"], str)
            or not isinstance(payload["status"], str)
            or not isinstance(payload["attempt_id"], str)
            or isinstance(payload["attempt_number"], bool)
            or not isinstance(payload["attempt_number"], int)
        ):
            raise StateError("Persisted scientific job identity/status is malformed")
        if payload["job_id"] is not None and not isinstance(payload["job_id"], str):
            raise StateError("Persisted scientific job ID is malformed")
        if not isinstance(payload["job_name"], str) or not isinstance(
            payload["attempt_directory"], str
        ):
            raise StateError("Persisted scientific job paths are malformed")
        if payload["failure_reason"] is not None and not isinstance(payload["failure_reason"], str):
            raise StateError("Persisted scientific failure reason is malformed")
        evidence_payload = payload["evidence"]
        evidence: ScientificJobEvidence | None = None
        if evidence_payload is not None:
            if not isinstance(evidence_payload, Mapping) or set(evidence_payload) != {
                "output_sha256",
                "metadata",
            }:
                raise StateError("Persisted scientific job evidence is malformed")
            evidence = ScientificJobEvidence(
                evidence_payload["output_sha256"], evidence_payload["metadata"]
            )
        status = payload["status"]
        if status == "completed" and (evidence is None or not isinstance(payload["job_id"], str)):
            raise StateError("Completed scientific job lacks scheduler ID or output evidence")
        if status in {"submitted", "running"} and not isinstance(payload["job_id"], str):
            raise StateError("Active scientific job lacks scheduler ID")
        if status == "prepared" and payload["job_id"] is not None:
            raise StateError("Prepared scientific job unexpectedly has a scheduler ID")
        return ScientificJobStatus(
            job_run_id=payload["job_run_id"],
            status=status,
            attempt_id=payload["attempt_id"],
            attempt_number=payload["attempt_number"],
            job_id=payload["job_id"],
            job_name=payload["job_name"],
            attempt_directory=Path(payload["attempt_directory"]),
            failure_reason=payload["failure_reason"],
            evidence=evidence,
        )

    def _current_status(self, job_run_id: str) -> ScientificJobStatus:
        events = self._events("scientific_job", job_run_id)
        if not events or not isinstance(events[-1].get("payload"), Mapping):
            raise StateError(f"Scientific job is not registered or is malformed: {job_run_id}")
        return self._status_from_payload(events[-1]["payload"])

    def _current_attempt(self, job_run_id: str) -> dict[str, Any] | None:
        status = self._current_status(job_run_id)
        events = self._events("scientific_job_attempt", status.attempt_id)
        if not events:
            raise StateError(f"Scientific job attempt ledger is missing: {status.attempt_id}")
        payload = events[-1].get("payload")
        if (
            not isinstance(payload, Mapping)
            or payload.get("job_run_id") != job_run_id
            or payload.get("attempt_id") != status.attempt_id
            or payload.get("status") != status.status
        ):
            raise StateError(f"Scientific job attempt ledger is inconsistent: {status.attempt_id}")
        return dict(payload)

    def _validate_registration(
        self, spec: ScientificExecutionSpec, registration: Mapping[str, Any]
    ) -> None:
        expected = _job_registration(spec)
        for field in (
            "job_run_id",
            "key",
            "definition_sha256",
            "manifest_sha256",
            "manifest_path",
            "working_directory",
            "backend_identity",
            "model_run_id",
            "command",
            "max_attempts",
            "checkpoint_filename",
        ):
            if registration.get(field) != expected[field]:
                raise StateError(f"Scientific job registration identity changed: {field}")

    @staticmethod
    def _validate_attempt_spec(spec: ScientificExecutionSpec, attempt: Mapping[str, Any]) -> None:
        if attempt.get("command") != list(spec.command) or attempt.get(
            "resources"
        ) != _resource_payload(spec.resources):
            raise StateError("Active scientific attempt command or resources changed")
        if attempt.get("site_prologue_sha256") != _site_prologue_hash(spec.site_prologue):
            raise StateError("Active scientific attempt site prologue changed")
        script_path = Path(str(attempt.get("script_path", "")))
        if (
            not script_path.is_file()
            or script_path.is_symlink()
            or sha256_file(script_path) != attempt.get("script_sha256")
        ):
            raise StateError("Active scientific attempt script is missing or changed")

    def _prepare_placeholder(self, spec: ScientificExecutionSpec) -> dict[str, Any]:
        return {
            "job_run_id": spec.job.job_run_id,
            "attempt_id": _attempt_id(spec.job.job_run_id, 0),
            "attempt_number": 0,
            "status": "prepared",
            "job_id": None,
            "job_name": _job_name(spec.job.job_run_id, 0),
            "attempt_directory": str(
                (spec.job.working_directory / "attempts" / "attempt_0000").resolve()
            ),
            "script_path": "",
            "script_sha256": "",
            "stdout_path": "",
            "stderr_path": "",
            "resources": _resource_payload(spec.resources),
            "site_prologue_sha256": _site_prologue_hash(spec.site_prologue),
            "site_prologue": list(spec.site_prologue),
            "command": list(spec.command),
            "manifest_sha256": spec.job.manifest_sha256,
            "scheduler_state": None,
            "scheduler_source": None,
            "scheduler_raw_state": None,
            "scheduler_reason": None,
            "scheduler_exit_code": None,
            "scheduler_stdout_path": None,
            "scheduler_stderr_path": None,
            "scheduler_job_id": None,
            "scheduler_job_name": None,
            "failure_reason": None,
            "evidence": None,
        }

    def _register(self, spec: ScientificExecutionSpec) -> ScientificJobStatus:
        registration = _job_registration(spec)
        attempt = self._prepare_placeholder(spec)
        with self.state_store.transaction():
            if self._events("scientific_job", spec.job.job_run_id):
                return self._current_status(spec.job.job_run_id)
            self._append_in_transaction(
                "scientific_job_attempt", attempt["attempt_id"], "prepared", attempt
            )
            self._append_in_transaction(
                "scientific_job", spec.job.job_run_id, "registered", registration
            )
        return self._status_from_payload(registration)

    def ensure(self, spec: ScientificExecutionSpec) -> ScientificJobStatus:
        """Register one exact job or return its unchanged latest projection."""
        verify_materialized_job(spec.job)
        events = self._events("scientific_job", spec.job.job_run_id)
        if not events:
            return self._register(spec)
        payload = events[-1].get("payload")
        if not isinstance(payload, Mapping):
            raise StateError("Scientific job registration payload is malformed")
        self._validate_registration(spec, payload)
        status = self._status_from_payload(payload)
        attempt = self._current_attempt(spec.job.job_run_id)
        if attempt is None:
            raise StateError("Scientific job has no current attempt")
        if status.status in _ACTIVE_STATUSES:
            self._validate_attempt_spec(spec, attempt)
        if status.status == "completed":
            if status.evidence is None:
                raise StateError("Completed scientific job lacks output evidence")
            _verify_evidence(spec.job, status.attempt_directory, status.evidence)
        return status

    def _project_payload(
        self,
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
        status: ScientificJobStatusValue,
        failure_reason: str | None,
        evidence: ScientificJobEvidence | None,
    ) -> dict[str, Any]:
        return {
            "job_run_id": spec.job.job_run_id,
            "key": spec.job.key.canonical,
            "definition_sha256": spec.job.definition_sha256,
            "manifest_sha256": spec.job.manifest_sha256,
            "manifest_path": str(spec.job.manifest_path.resolve()),
            "working_directory": str(spec.job.working_directory.resolve()),
            "backend_identity": spec.job.backend_identity,
            "model_run_id": spec.job.model_run_id,
            "command": list(spec.command),
            "max_attempts": spec.max_attempts,
            "checkpoint_filename": spec.checkpoint_filename,
            "status": status,
            "attempt_id": attempt["attempt_id"],
            "attempt_number": attempt["attempt_number"],
            "job_id": attempt.get("job_id"),
            "job_name": attempt["job_name"],
            "attempt_directory": attempt["attempt_directory"],
            "failure_reason": failure_reason,
            "evidence": None
            if evidence is None
            else {
                "output_sha256": dict(evidence.output_sha256),
                "metadata": dict(evidence.metadata),
            },
        }

    def _commit_transition(
        self,
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
        status: ScientificJobStatusValue,
        *,
        failure_reason: str | None = None,
        evidence: ScientificJobEvidence | None = None,
        scheduler_state: SchedulerJobState | None = None,
        scheduler_result: ReconciledJobResult | None = None,
        scheduler_record: SlurmJobRecord | None = None,
        scheduler_source: str | None = None,
        job_id: str | None = None,
    ) -> ScientificJobStatus:
        with self.state_store.transaction():
            current = self._current_status(spec.job.job_run_id)
            current_attempt = self._current_attempt(spec.job.job_run_id)
            if (
                current.attempt_id != attempt.get("attempt_id")
                or current_attempt is None
                or current_attempt.get("status") != current.status
            ):
                raise StateError("Scientific job transition lost its claim")
            next_attempt = dict(current_attempt)
            next_attempt["status"] = status
            if job_id is not None:
                next_attempt["job_id"] = job_id
            if scheduler_state is not None:
                next_attempt["scheduler_state"] = scheduler_state.value
            if scheduler_result is not None:
                next_attempt["scheduler_source"] = scheduler_result.source
                next_attempt["scheduler_job_id"] = scheduler_result.job_id
                next_attempt["scheduler_job_name"] = scheduler_result.job.name
            elif scheduler_source is not None:
                next_attempt["scheduler_source"] = scheduler_source
                next_attempt["scheduler_job_id"] = next_attempt.get("job_id")
                next_attempt["scheduler_job_name"] = next_attempt.get("job_name")
            record = scheduler_record or (
                scheduler_result.job if scheduler_result is not None else None
            )
            if record is not None:
                next_attempt.update(
                    {
                        "scheduler_raw_state": record.raw_state,
                        "scheduler_reason": record.reason,
                        "scheduler_exit_code": record.exit_code,
                        "scheduler_stdout_path": None
                        if record.stdout_path is None
                        else str(record.stdout_path),
                        "scheduler_stderr_path": None
                        if record.stderr_path is None
                        else str(record.stderr_path),
                    }
                )
            next_attempt["failure_reason"] = failure_reason
            if evidence is not None:
                next_attempt["evidence"] = {
                    "output_sha256": dict(evidence.output_sha256),
                    "metadata": dict(evidence.metadata),
                }
            projection = self._project_payload(spec, next_attempt, status, failure_reason, evidence)
            self._append_in_transaction(
                "scientific_job_attempt", str(next_attempt["attempt_id"]), status, next_attempt
            )
            self._append_in_transaction("scientific_job", spec.job.job_run_id, status, projection)
        return self._status_from_payload(projection)

    def _prepare_attempt(
        self, spec: ScientificExecutionSpec, attempt_number: int
    ) -> dict[str, Any]:
        root = spec.job.working_directory
        attempt_directory = safe_job_path(
            root, f"attempts/attempt_{attempt_number:04d}", error_type=StateError
        )
        if attempt_directory.exists() and (
            attempt_directory.is_symlink() or not attempt_directory.is_dir()
        ):
            raise StateError(
                f"Scientific attempt directory is not a directory: {attempt_directory}"
            )
        attempt_directory.mkdir(parents=True, exist_ok=True)
        manifest = _manifest_files(spec.job)
        expected = set(manifest) | {"run_scientific_job.sh"}
        checkpoint_transfer: dict[str, str] | None = None
        if spec.checkpoint_filename is not None:
            expected.add(spec.checkpoint_filename)
            if attempt_number > 1:
                previous = self._current_status(spec.job.job_run_id)
                if (
                    previous.status != "retryable_failed"
                    or previous.attempt_number != attempt_number - 1
                ):
                    raise StateError("checkpoint transfer requires the previous failed attempt")
                source = safe_job_path(
                    previous.attempt_directory, spec.checkpoint_filename, error_type=StateError
                )
                if source.exists() or source.is_symlink():
                    if source.is_symlink() or not source.is_file():
                        raise StateError("retry checkpoint is not a regular file")
                    data = source.read_bytes()
                    digest = sha256_bytes(data)
                    if not data or sha256_file(source) != digest:
                        raise StateError("retry checkpoint changed during transfer")
                    target = safe_job_path(
                        attempt_directory, spec.checkpoint_filename, error_type=StateError
                    )
                    if target.exists() or target.is_symlink():
                        if (
                            target.is_symlink()
                            or not target.is_file()
                            or target.read_bytes() != data
                        ):
                            raise StateError("retry checkpoint conflicts with its previous attempt")
                    else:
                        atomic_write_bytes(target, data)
                    if sha256_file(target) != digest:
                        raise StateError("retry checkpoint copy failed verification")
                    checkpoint_transfer = {
                        "source_attempt_id": previous.attempt_id,
                        "source_path": str(source.resolve()),
                        "sha256": digest,
                    }
            checkpoint = safe_job_path(
                attempt_directory, spec.checkpoint_filename, error_type=StateError
            )
            if checkpoint_transfer is None and (checkpoint.exists() or checkpoint.is_symlink()):
                raise StateError("checkpoint destination lacks an authoritative source")
        unexpected = _regular_files(attempt_directory) - expected
        if unexpected:
            raise StateError(
                f"Scientific attempt directory contains unexpected files: {sorted(unexpected)!r}"
            )
        for relative_path, expected_hash in manifest.items():
            source = safe_job_path(root, relative_path, error_type=StateError)
            target = safe_job_path(attempt_directory, relative_path, error_type=StateError)
            if not source.is_file() or source.is_symlink() or sha256_file(source) != expected_hash:
                raise StateError(f"Scientific job input changed before submission: {source}")
            data = source.read_bytes()
            if target.exists() and (
                target.is_symlink() or not target.is_file() or target.read_bytes() != data
            ):
                raise StateError(f"Attempt input conflicts with immutable job input: {target}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(target, data)
            if sha256_file(target) != expected_hash:
                raise StateError(f"Attempt input failed hash verification: {target}")
        script_path = safe_job_path(
            attempt_directory, "run_scientific_job.sh", error_type=StateError
        )
        stdout_path = safe_job_path(attempt_directory, "stdout.log", error_type=StateError)
        stderr_path = safe_job_path(attempt_directory, "stderr.log", error_type=StateError)
        body = "set -euo pipefail\nexec " + " ".join(shlex.quote(token) for token in spec.command)
        script_content = render_shell_script(body, site_prologue=spec.site_prologue)
        if script_path.exists() and (
            script_path.is_symlink()
            or not script_path.is_file()
            or script_path.read_text(encoding="utf-8") != script_content
        ):
            raise StateError(f"Scientific attempt script changed: {script_path}")
        if not script_path.exists():
            atomic_write_text(script_path, script_content, encoding="utf-8")
        try:
            script_path.chmod(0o755)
        except OSError as exc:
            raise StateError(
                f"Could not make scientific worker script executable: {script_path}"
            ) from exc
        script_hash = sha256_file(script_path)
        if script_hash is None:
            raise StateError(f"Scientific attempt script cannot be hashed: {script_path}")
        return {
            "job_run_id": spec.job.job_run_id,
            "attempt_id": _attempt_id(spec.job.job_run_id, attempt_number),
            "attempt_number": attempt_number,
            "status": "submitting",
            "job_id": None,
            "job_name": _job_name(spec.job.job_run_id, attempt_number),
            "attempt_directory": str(attempt_directory.resolve()),
            "script_path": str(script_path.resolve()),
            "script_sha256": script_hash,
            "stdout_path": str(stdout_path.resolve()),
            "stderr_path": str(stderr_path.resolve()),
            "resources": _resource_payload(spec.resources),
            "site_prologue_sha256": _site_prologue_hash(spec.site_prologue),
            "site_prologue": list(spec.site_prologue),
            "command": list(spec.command),
            "manifest_sha256": spec.job.manifest_sha256,
            "checkpoint_transfer": checkpoint_transfer,
            "scheduler_state": None,
            "scheduler_source": None,
            "scheduler_raw_state": None,
            "scheduler_reason": None,
            "scheduler_exit_code": None,
            "scheduler_stdout_path": None,
            "scheduler_stderr_path": None,
            "scheduler_job_id": None,
            "scheduler_job_name": None,
            "failure_reason": None,
            "evidence": None,
        }

    def _claim_attempt(
        self, spec: ScientificExecutionSpec, attempt_number: int
    ) -> dict[str, Any] | None:
        with self.state_store.transaction():
            current = self._current_status(spec.job.job_run_id)
            if current.status in _ACTIVE_STATUSES:
                return None
            if (
                current.status not in {"prepared", "retryable_failed"}
                or current.attempt_number + 1 != attempt_number
            ):
                raise StateError(f"Scientific job cannot claim attempt from {current.status}")
            attempt = self._prepare_attempt(spec, attempt_number)
            self._append_in_transaction(
                "scientific_job_attempt", attempt["attempt_id"], "submitting", attempt
            )
            projection = self._project_payload(spec, attempt, "submitting", None, None)
            self._append_in_transaction(
                "scientific_job", spec.job.job_run_id, "submitting", projection
            )
            return attempt

    def _submit(
        self, spec: ScientificExecutionSpec, attempt: Mapping[str, Any]
    ) -> ScientificJobStatus:
        self._validate_attempt_spec(spec, attempt)
        transfer = attempt.get("checkpoint_transfer")
        if transfer is not None:
            if spec.checkpoint_filename is None:
                raise StateError("unexpected checkpoint transfer")
            checkpoint = safe_job_path(
                Path(attempt["attempt_directory"]), spec.checkpoint_filename, error_type=StateError
            )
            if (
                checkpoint.is_symlink()
                or not checkpoint.is_file()
                or sha256_file(checkpoint) != transfer["sha256"]
            ):
                raise StateError("transferred checkpoint changed before submission")
        try:
            result = self.scheduler.submit_script(
                attempt["script_path"],
                resources=spec.resources,
                job_name=attempt["job_name"],
                stdout_path=Path(attempt["stdout_path"]),
                stderr_path=Path(attempt["stderr_path"]),
                cwd=Path(attempt["attempt_directory"]),
            )
        except SchedulerError as exc:
            self._commit_transition(
                spec, attempt, "submitting", failure_reason=f"scheduler_submission_failed: {exc}"
            )
            raise
        if (
            not isinstance(result, SubmissionResult)
            or not isinstance(result.job_id, str)
            or not result.job_id.strip()
        ):
            reason = "scheduler_submission_returned_invalid_job_id"
            self._commit_transition(spec, attempt, "submitting", failure_reason=reason)
            raise StateError(reason)
        return self._commit_transition(
            spec,
            attempt,
            "submitted",
            job_id=result.job_id,
            scheduler_state=SchedulerJobState.PENDING,
        )

    def _uncertain(
        self, spec: ScientificExecutionSpec, attempt: Mapping[str, Any], reason: str
    ) -> None:
        self._commit_transition(spec, attempt, "submission_uncertain", failure_reason=reason)

    def _find_active_submission(self, job_name: str) -> SlurmJobRecord | None:
        result = self.scheduler.list_active_jobs(name_prefix=job_name)
        if not isinstance(result, QueueQueryResult) or not all(
            isinstance(job, SlurmJobRecord) for job in result.jobs
        ):
            raise StateError("Scheduler returned malformed active-job query evidence")
        matches = [job for job in result.jobs if job.active and job.name == job_name]
        if len(matches) > 1:
            raise StateError("Duplicate active scheduler jobs match scientific attempt name")
        return matches[0] if matches else None

    def _reconcile_recorded(
        self,
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
        verify_outputs: Callable[[MaterializedJob, Path], ScientificJobEvidence],
    ) -> ScientificJobStatus:
        job_id = attempt.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            try:
                recovered = self._find_active_submission(str(attempt["job_name"]))
            except (SchedulerError, StateError) as exc:
                reason = f"submission_recovery_failed: {exc}"
                self._uncertain(spec, attempt, reason)
                raise StateError(reason) from exc
            if recovered is None:
                reason = "submission_result_unavailable_after_scheduler_submission_window"
                self._uncertain(spec, attempt, reason)
                raise StateError(reason)
            return self._commit_transition(
                spec,
                attempt,
                "submitted",
                job_id=recovered.job_id,
                scheduler_state=recovered.state,
                scheduler_record=recovered,
                scheduler_source="queue_recovery",
            )
        try:
            result = self.scheduler.reconcile(job_id)
        except SchedulerError as exc:
            reason = f"scheduler_query_failed: {exc}"
            self._uncertain(spec, attempt, reason)
            raise StateError(reason) from exc
        record = _validate_reconciled(result, job_id, str(attempt["job_name"]))
        state = record.state
        if state in {SchedulerJobState.UNKNOWN, SchedulerJobState.NOT_FOUND}:
            reason = f"scheduler_{state.value}_without_authoritative_evidence"
            self._uncertain(spec, attempt, reason)
            raise StateError(reason)
        if state is SchedulerJobState.PENDING:
            return self._commit_transition(
                spec,
                attempt,
                "submitted",
                scheduler_state=state,
                scheduler_result=result,
                scheduler_record=record,
            )
        if state is SchedulerJobState.RUNNING:
            return self._commit_transition(
                spec,
                attempt,
                "running",
                scheduler_state=state,
                scheduler_result=result,
                scheduler_record=record,
            )
        if state is SchedulerJobState.COMPLETED and record.exit_code == 0:
            try:
                evidence = verify_outputs(spec.job, Path(attempt["attempt_directory"]))
                if not isinstance(evidence, ScientificJobEvidence):
                    raise ConfigurationError("Output verifier must return ScientificJobEvidence")
                _verify_evidence(spec.job, Path(attempt["attempt_directory"]), evidence)
            except (
                ArtifactError,
                ConfigurationError,
                MlipError,
                StateError,
                ValueError,
                TypeError,
                KeyError,
                UnicodeError,
                OSError,
            ) as exc:
                return self._record_failure(
                    spec, attempt, state, f"invalid_output: {exc}", result, record
                )
            return self._commit_transition(
                spec,
                attempt,
                "completed",
                scheduler_state=state,
                scheduler_result=result,
                scheduler_record=record,
                evidence=evidence,
            )
        return self._record_failure(
            spec, attempt, state, _failure_reason(state, record), result, record
        )

    def _record_failure(
        self,
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
        state: SchedulerJobState,
        reason: str,
        result: ReconciledJobResult | None,
        record: SlurmJobRecord | None,
    ) -> ScientificJobStatus:
        retry = (
            state in _RETRYABLE_SCHEDULER_STATES
            and int(attempt["attempt_number"]) < spec.max_attempts
        )
        status: ScientificJobStatusValue = (
            "cancelled"
            if state is SchedulerJobState.CANCELLED
            else ("retryable_failed" if retry else "failed")
        )
        return self._commit_transition(
            spec,
            attempt,
            status,
            failure_reason=reason,
            scheduler_state=state,
            scheduler_result=result,
            scheduler_record=record,
        )

    def reconcile_once(
        self,
        spec: ScientificExecutionSpec,
        *,
        verify_outputs: Callable[[MaterializedJob, Path], ScientificJobEvidence],
    ) -> ScientificJobStatus:
        status = self.ensure(spec)
        if status.status == "submission_uncertain":
            raise StateError("Scientific job submission remains uncertain")
        if status.status in _TERMINAL_STATUSES:
            return status
        attempt = self._current_attempt(spec.job.job_run_id)
        if status.status in _ACTIVE_STATUSES:
            if attempt is None:
                raise StateError("Scientific job has no current attempt")
            return self._reconcile_recorded(spec, attempt, verify_outputs)
        if status.status not in {"prepared", "retryable_failed"}:
            raise StateError(f"Unsupported scientific job transition from {status.status}")
        claimed = self._claim_attempt(spec, status.attempt_number + 1)
        if claimed is None:
            current = self._current_attempt(spec.job.job_run_id)
            if current is None:
                raise StateError("Scientific job lost its active claim")
            return self._reconcile_recorded(spec, current, verify_outputs)
        return self._submit(spec, claimed)

    def reconcile_many_once(
        self,
        specs: Sequence[ScientificExecutionSpec],
        *,
        verifiers: Mapping[str, Callable[[MaterializedJob, Path], ScientificJobEvidence]],
        max_concurrent: int,
    ) -> tuple[ScientificJobStatus, ...]:
        """Advance a bounded batch using the shared scheduler authority once."""

        if (
            isinstance(max_concurrent, bool)
            or not isinstance(max_concurrent, int)
            or max_concurrent < 1
        ):
            raise ConfigurationError("max_concurrent must be a positive integer")
        ordered = tuple(specs)
        if len({spec.job.job_run_id for spec in ordered}) != len(ordered):
            raise ConfigurationError("reconciliation specs must have unique job_run_id values")
        for spec in ordered:
            if not callable(verifiers.get(spec.job.job_run_id)):
                raise ConfigurationError(f"Missing output verifier for {spec.job.job_run_id}")
        statuses = {spec.job.job_run_id: self.ensure(spec) for spec in ordered}
        if any(status.status == "submission_uncertain" for status in statuses.values()):
            raise StateError("Scientific job submission remains uncertain")
        for spec in ordered:
            status = statuses[spec.job.job_run_id]
            if status.status in _ACTIVE_STATUSES:
                statuses[spec.job.job_run_id] = self.reconcile_once(
                    spec, verify_outputs=verifiers[spec.job.job_run_id]
                )
        queue = self.scheduler.list_active_jobs(name_prefix="nf_sci_")
        if not isinstance(queue, QueueQueryResult) or not all(
            isinstance(job, SlurmJobRecord) for job in queue.jobs
        ):
            raise StateError("Scheduler returned malformed active scientific-job query evidence")
        active_count = len(
            {job.name for job in queue.jobs if job.active and isinstance(job.name, str)}
        )
        active_count = max(
            active_count,
            sum(status.status in _ACTIVE_STATUSES for status in statuses.values()),
        )
        for spec in ordered:
            if active_count >= max_concurrent:
                break
            status = statuses[spec.job.job_run_id]
            if status.status not in {"prepared", "retryable_failed"}:
                continue
            statuses[spec.job.job_run_id] = self.reconcile_once(
                spec, verify_outputs=verifiers[spec.job.job_run_id]
            )
            if statuses[spec.job.job_run_id].status in _ACTIVE_STATUSES:
                active_count += 1
        return tuple(statuses[spec.job.job_run_id] for spec in ordered)

    def reconcile_until_terminal(
        self,
        specs: Sequence[ScientificExecutionSpec],
        *,
        verifiers: Mapping[str, Callable[[MaterializedJob, Path], ScientificJobEvidence]],
        max_concurrent: int,
        poll_interval_seconds: int,
        slurm_deadline: float | None,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> tuple[ScientificJobStatus, ...]:
        if (
            isinstance(max_concurrent, bool)
            or not isinstance(max_concurrent, int)
            or max_concurrent < 1
        ):
            raise ConfigurationError("max_concurrent must be a positive integer")
        if (
            isinstance(poll_interval_seconds, bool)
            or not isinstance(poll_interval_seconds, int)
            or poll_interval_seconds < 0
        ):
            raise ConfigurationError("poll_interval_seconds must be a nonnegative integer")
        if slurm_deadline is not None and (
            isinstance(slurm_deadline, bool)
            or not isinstance(slurm_deadline, (int, float))
            or not math.isfinite(slurm_deadline)
        ):
            raise ConfigurationError("slurm_deadline must be finite or None")
        ordered = tuple(specs)
        if len({spec.job.job_run_id for spec in ordered}) != len(ordered):
            raise ConfigurationError("reconciliation specs must have unique job_run_id values")
        for spec in ordered:
            if not callable(verifiers.get(spec.job.job_run_id)):
                raise ConfigurationError(f"Missing output verifier for {spec.job.job_run_id}")
        previous: tuple[tuple[str, str, str | None], ...] | None = None
        while True:
            if slurm_deadline is not None and clock() >= slurm_deadline:
                raise SelfResubmitExit(
                    "SLURM walltime deadline reached before scientific reconciliation"
                )
            statuses = {
                status.job_run_id: status
                for status in self.reconcile_many_once(
                    ordered, verifiers=verifiers, max_concurrent=max_concurrent
                )
            }
            final = tuple(statuses[spec.job.job_run_id] for spec in ordered)
            if any(status.status == "submission_uncertain" for status in final):
                raise StateError("Scientific job submission remains uncertain")
            if all(status.status in _TERMINAL_STATUSES for status in final):
                return final
            if slurm_deadline is not None and clock() >= slurm_deadline:
                raise SelfResubmitExit(
                    "SLURM walltime deadline reached during scientific job reconciliation"
                )
            snapshot = tuple((status.job_run_id, status.status, status.job_id) for status in final)
            if poll_interval_seconds == 0 and snapshot == previous:
                raise StateError(
                    "Scientific job scheduler made no progress with zero polling interval"
                )
            if poll_interval_seconds > 0:
                remaining = (
                    math.inf if slurm_deadline is None else max(0.0, slurm_deadline - clock())
                )
                if remaining <= 0:
                    raise SelfResubmitExit(
                        "SLURM walltime deadline reached during scientific job reconciliation"
                    )
                sleeper(min(float(poll_interval_seconds), remaining))
            previous = snapshot


def _manifest_files(job: MaterializedJob) -> dict[str, str]:
    try:
        import json

        payload = json.loads(Path(job.manifest_path).read_text(encoding="utf-8"))
        files = payload["files"]
        if not isinstance(files, dict) or not all(
            isinstance(path, str) and isinstance(value, str) for path, value in files.items()
        ):
            raise KeyError
        return dict(files)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        raise StateError("Scientific job manifest files are malformed") from exc


def _regular_files(root: Path) -> set[str]:
    if not root.exists():
        return set()
    if root.is_symlink():
        raise StateError(f"Scientific attempt directory is a symlink: {root}")
    files: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise StateError(f"Scientific attempt contains a symlink: {path}")
        if path.is_file():
            files.add(path.relative_to(root).as_posix())
    return files


def _validate_reconciled(
    result: object, expected_job_id: str, expected_name: str
) -> SlurmJobRecord:
    if not isinstance(result, ReconciledJobResult) or not isinstance(result.job, SlurmJobRecord):
        raise StateError("Scheduler returned an untyped reconciliation result")
    if result.job_id != expected_job_id or result.job.job_id != expected_job_id:
        raise StateError("Scheduler reconciliation job ID does not match persisted attempt")
    if (
        not isinstance(result.source, str)
        or not result.source.strip()
        or result.job.name != expected_name
    ):
        raise StateError("Scheduler reconciliation identity does not match persisted attempt")
    if not isinstance(result.job.state, SchedulerJobState):
        raise StateError("Scheduler returned an invalid job state")
    return result.job


def _failure_reason(state: SchedulerJobState, record: SlurmJobRecord) -> str:
    detail = f"scheduler_{state.value}"
    if record.reason:
        detail += f": {record.reason}"
    if record.exit_code is not None:
        detail += f" (exit_code={record.exit_code})"
    return detail


def _verify_evidence(
    job: MaterializedJob, attempt_directory: Path, evidence: ScientificJobEvidence
) -> None:
    declared = {item.name: item for item in job.expected_outputs}
    unknown = set(evidence.output_sha256) - set(declared)
    if unknown:
        raise ArtifactError(f"Output verifier reported unknown outputs: {sorted(unknown)!r}")
    missing = {name for name, item in declared.items() if item.required} - set(
        evidence.output_sha256
    )
    if missing:
        raise ArtifactError(f"Output verifier omitted required outputs: {sorted(missing)!r}")
    for name, expected_hash in evidence.output_sha256.items():
        item = declared[name]
        output = safe_job_path(attempt_directory, item.relative_path, error_type=ArtifactError)
        if not output.is_file() or output.is_symlink() or not os.access(output, os.R_OK):
            raise ArtifactError(f"Reported scientific output is missing or unreadable: {output}")
        if sha256_file(output) != expected_hash:
            raise ArtifactError(f"Reported output hash does not match file: {output}")
        if item.required and output.stat().st_size == 0:
            raise ArtifactError(f"Required scientific output is empty: {output}")


__all__ = [
    "ScientificExecutionSpec",
    "ScientificJobEvidence",
    "ScientificJobStatus",
    "TrackedScientificJobExecutor",
]
