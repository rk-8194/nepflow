"""Tracked execution and reconciliation for materialised scientific jobs."""

from __future__ import annotations

import math
import shlex
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from nepflow.errors import (
    ArtifactError,
    ConfigurationError,
    SchedulerError,
    StateError,
)
from nepflow.hpc.jobs import SchedulerJobState, SlurmJobRecord
from nepflow.hpc.resources import (
    JobResources,
    normalize_site_environment_prologue,
    render_shell_script,
)
from nepflow.hpc.scheduler import Scheduler
from nepflow.io.atomic import atomic_write_bytes, atomic_write_text
from nepflow.io.hashing import sha256_bytes, sha256_file
from nepflow.io.json import read_json_object, to_jsonable
from nepflow.job_library import MaterializedJob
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
_TERMINAL_STATUSES = frozenset(
    {"completed", "failed", "cancelled", "submission_uncertain"}
)
_RETRYABLE_SCHEDULER_STATES = frozenset(
    {SchedulerJobState.FAILED, SchedulerJobState.OOM, SchedulerJobState.TIMEOUT}
)


@dataclass(frozen=True, slots=True)
class ScientificExecutionSpec:
    """Immutable execution policy for one materialised scientific job."""

    job: MaterializedJob
    command: tuple[str, ...]
    resources: JobResources
    site_prologue: tuple[str, ...] = ()
    max_attempts: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.job, MaterializedJob):
            raise ConfigurationError("job must be a MaterializedJob")
        command = tuple(self.command)
        if not command:
            raise ConfigurationError("scientific execution command must not be empty")
        for token in command:
            if not isinstance(token, str) or not token.strip():
                raise ConfigurationError("scientific execution command tokens must be nonblank")
            if any(character in token for character in "\x00\r\n"):
                raise ConfigurationError(
                    "scientific execution command tokens must not contain NUL or newlines"
                )
        if not isinstance(self.resources, JobResources):
            raise ConfigurationError("resources must be JobResources")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise ConfigurationError("max_attempts must be an integer")
        if self.max_attempts < 1:
            raise ConfigurationError("max_attempts must be at least 1")
        try:
            prologue = normalize_site_environment_prologue(
                "\n".join(self.site_prologue), source="scientific execution site prologue"
            )
        except (ConfigurationError, TypeError) as exc:
            raise ConfigurationError("site_prologue is not a valid shell prologue") from exc
        _verify_materialized_job(self.job)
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
            not isinstance(name, str) or not name.strip() or not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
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
        if not isinstance(self.job_run_id, str) or not self.job_run_id.strip():
            raise ConfigurationError("job_run_id must be nonblank")
        if not isinstance(self.status, str) or self.status not in {
            "prepared",
            "submitting",
            "submitted",
            "running",
            "completed",
            "retryable_failed",
            "failed",
            "cancelled",
            "submission_uncertain",
        }:
            raise ConfigurationError(f"Unknown scientific job status: {self.status!r}")
        if not isinstance(self.attempt_id, str) or not self.attempt_id.strip():
            raise ConfigurationError("scientific job attempt identity is invalid")
        if isinstance(self.attempt_number, bool) or not isinstance(self.attempt_number, int):
            raise ConfigurationError("attempt_number must be nonnegative")
        if self.attempt_number < 0:
            raise ConfigurationError("attempt_number must be nonnegative")
        if self.job_id is not None and (
            not isinstance(self.job_id, str) or not self.job_id.strip()
        ):
            raise ConfigurationError("job_id must be None or nonblank")
        if not isinstance(self.job_name, str) or not self.job_name.strip():
            raise ConfigurationError("job_name must be nonblank")
        object.__setattr__(self, "attempt_directory", Path(self.attempt_directory))


def _resource_payload(resources: JobResources) -> dict[str, Any]:
    walltime: str | int | None
    if isinstance(resources.walltime, timedelta):
        walltime = int(resources.walltime.total_seconds())
    else:
        walltime = resources.walltime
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


def _manifest_payload(job: MaterializedJob, manifest: Mapping[str, Any]) -> dict[str, Any]:
    context = manifest.get("context")
    if not isinstance(context, Mapping):
        raise StateError("Scientific job manifest context is malformed")
    key = context.get("key")
    if not isinstance(key, Mapping):
        raise StateError("Scientific job manifest key context is malformed")
    if manifest.get("schema_version") != "nepflow.scientific_job_manifest.v1":
        raise StateError("Unsupported scientific job manifest schema")
    if manifest.get("job_run_id") != job.job_run_id:
        raise StateError("Scientific job manifest identity does not match job_run_id")
    if manifest.get("definition_sha256") != job.definition_sha256:
        raise StateError("Scientific job manifest definition hash changed")
    if key.get("canonical") != job.key.canonical:
        raise StateError("Scientific job manifest key changed")
    if context.get("backend_identity") != job.backend_identity:
        raise StateError("Scientific job manifest backend identity changed")
    if context.get("model_run_id") != job.model_run_id:
        raise StateError("Scientific job manifest model identity changed")
    expected_outputs = manifest.get("expected_outputs")
    expected_job_outputs = [
        {"name": item.name, "relative_path": item.relative_path, "required": item.required}
        for item in job.expected_outputs
    ]
    if expected_outputs != expected_job_outputs:
        raise StateError("Scientific job manifest expected outputs changed")
    files = manifest.get("files")
    if not isinstance(files, Mapping) or not all(
        isinstance(path, str) and isinstance(value, str) for path, value in files.items()
    ):
        raise StateError("Scientific job manifest file hashes are malformed")
    return {"files": dict(files), "context": dict(context), "key": dict(key)}


def _safe_relative_path(relative_path: str) -> tuple[str, ...]:
    if (
        not relative_path
        or relative_path.startswith("/")
        or "\\" in relative_path
        or any(part in {"", ".", ".."} for part in relative_path.split("/"))
    ):
        raise StateError(f"Unsafe scientific job relative path: {relative_path!r}")
    return tuple(relative_path.split("/"))


def _verify_materialized_job(job: MaterializedJob) -> dict[str, Any]:
    """Verify the immutable materialisation before it can be submitted."""

    manifest_path = Path(job.manifest_path)
    expected_manifest_path = Path(job.working_directory) / "scientific_job_manifest.json"
    if manifest_path.resolve(strict=False) != expected_manifest_path.resolve(strict=False):
        raise StateError("Scientific job manifest path does not belong to its working directory")
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise StateError(
            "Scientific job manifest is missing or not a regular file: "
            f"{manifest_path}"
        )
    if not Path(job.working_directory).is_dir():
        raise StateError(f"Scientific job working directory is missing: {job.working_directory}")
    try:
        manifest = read_json_object(manifest_path, error_type=StateError)
    except (OSError, UnicodeError, ValueError) as exc:
        raise StateError(f"Could not read scientific job manifest: {manifest_path}") from exc
    payload = _manifest_payload(job, manifest)
    root = Path(job.working_directory).resolve()
    for relative_path, expected_hash in payload["files"].items():
        parts = _safe_relative_path(relative_path)
        target = Path(job.working_directory).joinpath(*parts)
        if not target.resolve(strict=False).is_relative_to(root):
            raise StateError(
                "Scientific job manifest path escapes working directory: "
                f"{relative_path}"
            )
        if not target.is_file() or target.is_symlink() or sha256_file(target) != expected_hash:
            raise StateError(f"Scientific job materialised file changed: {target}")
    actual_manifest_hash = sha256_file(manifest_path)
    if actual_manifest_hash is None:  # pragma: no cover - required=True
        raise StateError(f"Scientific job manifest cannot be hashed: {manifest_path}")
    return {**payload, "manifest_sha256": actual_manifest_hash, "manifest": manifest}


def _job_registration(spec: ScientificExecutionSpec, manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "job_run_id": spec.job.job_run_id,
        "key": spec.job.key.canonical,
        "definition_sha256": spec.job.definition_sha256,
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_path": str(spec.job.manifest_path.resolve()),
        "working_directory": str(spec.job.working_directory.resolve()),
        "backend_identity": spec.job.backend_identity,
        "model_run_id": spec.job.model_run_id,
        "command": list(spec.command),
        "max_attempts": spec.max_attempts,
        "status": "prepared",
        "attempt_id": f"{spec.job.job_run_id}:attempt:0000",
        "attempt_number": 0,
        "job_id": None,
        "job_name": _job_name(spec.job.job_run_id, 0),
        "attempt_directory": str(spec.job.working_directory / "attempts" / "attempt_0000"),
        "failure_reason": None,
        "evidence": None,
    }


def _job_name(job_run_id: str, attempt_number: int) -> str:
    digest = job_run_id.rsplit("_", 1)[-1]
    return f"nf_sci_{digest[:20]}_a{attempt_number:04d}"


def _attempt_id(job_run_id: str, attempt_number: int) -> str:
    return f"{job_run_id}:attempt:{attempt_number:04d}"


def _event_context(store: StateStore):
    transaction = getattr(store, "transaction", None)
    return transaction() if callable(transaction) else nullcontext()


class TrackedScientificJobExecutor:
    """Own the shared durable lifecycle of materialised Slurm workers."""

    def __init__(self, *, scheduler: Scheduler, state_store: StateStore) -> None:
        self.scheduler = scheduler
        self.state_store = state_store

    def _events(self, entity_type: str, entity_id: str) -> list[dict[str, Any]]:
        return list(self.state_store.list_events(entity_type=entity_type, entity_id=entity_id))

    def _append(
        self,
        entity_type: str,
        entity_id: str,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> None:
        event_number = len(self._events(entity_type, entity_id))
        event_id = f"scientific:{entity_type}:{entity_id}:{event_number:012d}"
        self.state_store.append_event(
            event_id,
            entity_type,
            entity_id,
            event_type,
            to_jsonable(dict(payload)),
        )

    @staticmethod
    def _status_from_payload(payload: Mapping[str, Any]) -> ScientificJobStatus:
        evidence_payload = payload.get("evidence")
        evidence = None
        if evidence_payload is not None:
            if not isinstance(evidence_payload, Mapping):
                raise StateError("Persisted scientific job evidence is malformed")
            evidence = ScientificJobEvidence(
                output_sha256=evidence_payload.get("output_sha256", {}),
                metadata=evidence_payload.get("metadata", {}),
            )
        return ScientificJobStatus(
            job_run_id=str(payload["job_run_id"]),
            status=payload["status"],
            attempt_id=str(payload["attempt_id"]),
            attempt_number=int(payload["attempt_number"]),
            job_id=payload.get("job_id"),
            job_name=str(payload["job_name"]),
            attempt_directory=Path(str(payload["attempt_directory"])),
            failure_reason=payload.get("failure_reason"),
            evidence=evidence,
        )

    def _current_status(self, job_run_id: str) -> ScientificJobStatus:
        events = self._events("scientific_job", job_run_id)
        if not events:
            raise StateError(f"Scientific job is not registered: {job_run_id}")
        payload = events[-1].get("payload")
        if not isinstance(payload, Mapping):
            raise StateError(f"Scientific job event payload is malformed: {job_run_id}")
        return self._status_from_payload(payload)

    def _current_attempt(self, job_run_id: str) -> dict[str, Any] | None:
        events = self.state_store.list_events(entity_type="scientific_job_attempt")
        events = [
            event
            for event in events
            if isinstance(event.get("payload"), Mapping)
            and event["payload"].get("job_run_id") == job_run_id
        ]
        if not events:
            return None
        payload = events[-1].get("payload")
        if not isinstance(payload, Mapping):
            raise StateError(f"Scientific job attempt event payload is malformed: {job_run_id}")
        return dict(payload)

    def _validate_registration(
        self,
        spec: ScientificExecutionSpec,
        registration: Mapping[str, Any],
        manifest: Mapping[str, Any],
    ) -> None:
        expected = _job_registration(spec, manifest)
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
        ):
            if registration.get(field) != expected[field]:
                raise StateError(f"Scientific job registration identity changed: {field}")

    def ensure(self, spec: ScientificExecutionSpec) -> ScientificJobStatus:
        """Register one exact job or return its unchanged latest projection."""

        manifest = _verify_materialized_job(spec.job)
        with _event_context(self.state_store):
            events = self._events("scientific_job", spec.job.job_run_id)
            if not events:
                registration = _job_registration(spec, manifest)
                self._append(
                    "scientific_job",
                    spec.job.job_run_id,
                    "registered",
                    registration,
                )
                return self._status_from_payload(registration)
            payload = events[-1].get("payload")
            if not isinstance(payload, Mapping):
                raise StateError("Scientific job registration payload is malformed")
            self._validate_registration(spec, payload, manifest)
            attempt = self._current_attempt(spec.job.job_run_id)
            if attempt is not None and attempt.get("status") in _ACTIVE_STATUSES:
                self._validate_attempt_spec(spec, attempt)
            return self._status_from_payload(payload)

    @staticmethod
    def _validate_attempt_spec(
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
    ) -> None:
        if attempt.get("command") != list(spec.command):
            raise StateError("Active scientific attempt command changed")
        if attempt.get("resources") != _resource_payload(spec.resources):
            raise StateError("Active scientific attempt resources changed")
        if attempt.get("site_prologue_sha256") != _site_prologue_hash(spec.site_prologue):
            raise StateError("Active scientific attempt site prologue changed")
        script_path = Path(str(attempt.get("script_path", "")))
        if not script_path.is_file() or script_path.is_symlink():
            raise StateError("Active scientific attempt script is missing")
        if sha256_file(script_path) != attempt.get("script_sha256"):
            raise StateError("Active scientific attempt script changed")

    def _project(
        self,
        spec: ScientificExecutionSpec,
        *,
        status: ScientificJobStatusValue,
        attempt: Mapping[str, Any],
        failure_reason: str | None = None,
        evidence: ScientificJobEvidence | None = None,
    ) -> ScientificJobStatus:
        payload = {
            "job_run_id": spec.job.job_run_id,
            "key": spec.job.key.canonical,
            "definition_sha256": spec.job.definition_sha256,
            "manifest_sha256": attempt["manifest_sha256"],
            "manifest_path": str(spec.job.manifest_path.resolve()),
            "working_directory": str(spec.job.working_directory.resolve()),
            "backend_identity": spec.job.backend_identity,
            "model_run_id": spec.job.model_run_id,
            "command": list(spec.command),
            "max_attempts": spec.max_attempts,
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
        self._append("scientific_job", spec.job.job_run_id, status, payload)
        return self._status_from_payload(payload)

    def _persist_attempt(
        self,
        attempt: Mapping[str, Any],
        status: str,
        *,
        job_id: str | None = None,
        failure_reason: str | None = None,
        scheduler_state: str | None = None,
        evidence: ScientificJobEvidence | None = None,
        scheduler_record: Any = None,
    ) -> dict[str, Any]:
        payload = dict(attempt)
        payload["status"] = status
        if job_id is not None:
            payload["job_id"] = job_id
        payload["failure_reason"] = failure_reason
        if scheduler_state is not None:
            payload["scheduler_state"] = scheduler_state
        if scheduler_record is not None:
            payload["scheduler_reason"] = _record_value(scheduler_record, "reason")
            payload["scheduler_exit_code"] = _record_value(scheduler_record, "exit_code")
            payload["scheduler_stdout_path"] = _record_value(
                scheduler_record, "stdout_path"
            )
            payload["scheduler_stderr_path"] = _record_value(
                scheduler_record, "stderr_path"
            )
        if evidence is not None:
            payload["evidence"] = {
                "output_sha256": dict(evidence.output_sha256),
                "metadata": dict(evidence.metadata),
            }
        self._append(
            "scientific_job_attempt",
            str(payload["attempt_id"]),
            status,
            payload,
        )
        return payload

    def _prepare_attempt(
        self,
        spec: ScientificExecutionSpec,
        manifest: Mapping[str, Any],
        attempt_number: int,
    ) -> dict[str, Any]:
        attempt_directory = (
            spec.job.working_directory / "attempts" / f"attempt_{attempt_number:04d}"
        )
        attempt_directory.mkdir(parents=True, exist_ok=True)
        files = manifest["files"]
        if not isinstance(files, Mapping):
            raise StateError("Scientific job manifest files are malformed")
        for relative_path, expected_hash in files.items():
            parts = _safe_relative_path(str(relative_path))
            source = spec.job.working_directory.joinpath(*parts)
            target = attempt_directory.joinpath(*parts)
            if not source.is_file() or source.is_symlink():
                raise StateError(f"Scientific job input is missing: {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            data = source.read_bytes()
            if sha256_bytes(data) != expected_hash:
                raise StateError(f"Scientific job input changed before submission: {source}")
            if target.exists():
                if target.is_symlink() or not target.is_file() or target.read_bytes() != data:
                    raise StateError(f"Attempt input conflicts with immutable job input: {target}")
            else:
                atomic_write_bytes(target, data)
            if sha256_file(target) != expected_hash:
                raise StateError(f"Attempt input failed hash verification: {target}")

        script_path = attempt_directory / "run_scientific_job.sh"
        script_content = render_shell_script(
            "set -euo pipefail\nexec " + " ".join(shlex.quote(token) for token in spec.command),
            site_prologue=spec.site_prologue,
        )
        if script_path.exists():
            if (
                script_path.is_symlink()
                or script_path.read_text(encoding="utf-8") != script_content
            ):
                raise StateError(f"Scientific attempt script changed: {script_path}")
        else:
            atomic_write_text(script_path, script_content, encoding="utf-8")
        try:
            script_path.chmod(0o755)
        except OSError as exc:
            raise StateError(
                f"Could not make scientific worker script executable: {script_path}"
            ) from exc
        script_hash = sha256_file(script_path)
        if script_hash is None:  # pragma: no cover - required=True
            raise StateError(f"Scientific attempt script cannot be hashed: {script_path}")
        attempt_id = _attempt_id(spec.job.job_run_id, attempt_number)
        return {
            "job_run_id": spec.job.job_run_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "status": "submitting",
            "job_id": None,
            "job_name": _job_name(spec.job.job_run_id, attempt_number),
            "attempt_directory": str(attempt_directory.resolve()),
            "script_path": str(script_path.resolve()),
            "script_sha256": script_hash,
            "stdout_path": str((attempt_directory / "stdout.log").resolve()),
            "stderr_path": str((attempt_directory / "stderr.log").resolve()),
            "resources": _resource_payload(spec.resources),
            "site_prologue_sha256": _site_prologue_hash(spec.site_prologue),
            "site_prologue": list(spec.site_prologue),
            "command": list(spec.command),
            "manifest_sha256": manifest["manifest_sha256"],
            "scheduler_state": None,
            "failure_reason": None,
            "evidence": None,
        }

    def _submit(
        self,
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
    ) -> ScientificJobStatus:
        self._validate_attempt_spec(spec, attempt)
        self._append(
            "scientific_job_attempt",
            str(attempt["attempt_id"]),
            "submitting",
            attempt,
        )
        try:
            result = self.scheduler.submit_script(
                attempt["script_path"],
                resources=spec.resources,
                job_name=attempt["job_name"],
                stdout_path=Path(attempt["stdout_path"]),
                stderr_path=Path(attempt["stderr_path"]),
                cwd=Path(attempt["attempt_directory"]),
            )
        except SchedulerError:
            raise
        job_id = getattr(result, "job_id", None)
        if not isinstance(job_id, str) or not job_id.strip():
            raise StateError("Scheduler submission returned no job ID")
        persisted = self._persist_attempt(attempt, "submitted", job_id=job_id)
        return self._project(spec, status="submitted", attempt=persisted)

    def _uncertain(
        self,
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
        reason: str,
    ) -> None:
        persisted = self._persist_attempt(
            attempt,
            "submission_uncertain",
            failure_reason=reason,
        )
        self._project(
            spec,
            status="submission_uncertain",
            attempt=persisted,
            failure_reason=reason,
        )

    def _find_active_submission(self, job_name: str) -> SlurmJobRecord | None:
        finder = getattr(self.scheduler, "find_job_by_name", None)
        if not callable(finder):
            raise StateError("Scheduler has no find_job_by_name recovery API")
        try:
            found = finder(job_name)
        except SchedulerError:
            raise
        if found is None:
            return None
        if isinstance(found, (list, tuple)):
            if len(found) != 1:
                raise StateError("Duplicate active scheduler jobs match scientific attempt name")
            found = found[0]
        if isinstance(found, Mapping):
            found_name = found.get("name", found.get("job_name"))
            found_id = found.get("job_id")
            active = found.get("active")
            if not isinstance(found_id, str) or found_name != job_name or active is not True:
                raise StateError("Recovered scheduler job does not match persisted attempt")
            return SlurmJobRecord(
                job_id=found_id,
                name=found_name,
                state=SchedulerJobState.RUNNING,
            )
        if not isinstance(found, SlurmJobRecord):
            if not hasattr(found, "job_id") or not hasattr(found, "name"):
                raise StateError("Scheduler returned malformed active-job recovery evidence")
        if getattr(found, "name", None) != job_name:
            raise StateError("Recovered scheduler job name does not match persisted attempt")
        if not getattr(found, "active", False):
            raise StateError("Recovered scheduler job is not active")
        return found

    def _reconcile_recorded(
        self,
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
        *,
        verify_outputs: Callable[[MaterializedJob, Path], ScientificJobEvidence],
    ) -> ScientificJobStatus:
        job_id = attempt.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            try:
                recovered = self._find_active_submission(str(attempt["job_name"]))
            except SchedulerError as exc:
                reason = f"scheduler_recovery_query_failed: {exc}"
                self._uncertain(spec, attempt, reason)
                raise StateError(reason) from exc
            if recovered is None:
                reason = "submission_result_unavailable_after_scheduler_submission_window"
                self._uncertain(spec, attempt, reason)
                raise StateError(reason)
            attempt = self._persist_attempt(attempt, "submitted", job_id=recovered.job_id)
            return self._reconcile_recorded(
                spec,
                attempt,
                verify_outputs=verify_outputs,
            )
        try:
            result = self.scheduler.reconcile(job_id)
        except SchedulerError as exc:
            reason = f"scheduler_query_failed: {exc}"
            self._uncertain(spec, attempt, reason)
            raise StateError(reason) from exc
        state, record = _reconciled_state(result)
        if state in {SchedulerJobState.UNKNOWN, SchedulerJobState.NOT_FOUND}:
            reason = f"scheduler_{state.value}_without_authoritative_evidence"
            self._uncertain(spec, attempt, reason)
            raise StateError(reason)
        if state is SchedulerJobState.PENDING:
            persisted = self._persist_attempt(
                attempt, "submitted", scheduler_state=state.value, failure_reason=None
            )
            return self._project(spec, status="submitted", attempt=persisted)
        if state is SchedulerJobState.RUNNING:
            persisted = self._persist_attempt(
                attempt, "running", scheduler_state=state.value, failure_reason=None
            )
            return self._project(spec, status="running", attempt=persisted)
        if state is SchedulerJobState.COMPLETED:
            exit_code = _record_value(record, "exit_code")
            if exit_code != 0:
                return self._record_failure(
                    spec,
                    attempt,
                    state,
                    "completed_without_zero_exit",
                    record=record,
                )
            try:
                evidence = verify_outputs(spec.job, Path(attempt["attempt_directory"]))
                _verify_evidence(spec.job, Path(attempt["attempt_directory"]), evidence)
            except Exception as exc:
                # The verifier is an injected engine boundary.  Any ordinary
                # parser or semantic failure is persisted as invalid output;
                # process interruption and other BaseException values escape.
                return self._record_failure(
                    spec,
                    attempt,
                    state,
                    f"invalid_output: {exc}",
                    record=record,
                )
            persisted = self._persist_attempt(
                attempt,
                "completed",
                scheduler_state=state.value,
                failure_reason=None,
                evidence=evidence,
            )
            return self._project(spec, status="completed", attempt=persisted, evidence=evidence)
        return self._record_failure(
            spec,
            attempt,
            state,
            _failure_reason(state, record),
            record=record,
        )

    def _record_failure(
        self,
        spec: ScientificExecutionSpec,
        attempt: Mapping[str, Any],
        state: SchedulerJobState,
        reason: str,
        *,
        record: Any = None,
    ) -> ScientificJobStatus:
        retry = (
            state in _RETRYABLE_SCHEDULER_STATES
            and int(attempt["attempt_number"]) < spec.max_attempts
        )
        status: ScientificJobStatusValue
        if state is SchedulerJobState.CANCELLED:
            status = "cancelled"
        else:
            status = "retryable_failed" if retry else "failed"
        persisted = self._persist_attempt(
            attempt,
            status,
            scheduler_state=state.value,
            failure_reason=reason,
            scheduler_record=record,
        )
        return self._project(spec, status=status, attempt=persisted, failure_reason=reason)

    def reconcile_once(
        self,
        spec: ScientificExecutionSpec,
        *,
        verify_outputs: Callable[[MaterializedJob, Path], ScientificJobEvidence],
    ) -> ScientificJobStatus:
        """Perform exactly one persisted reconciliation or submission action."""

        status = self.ensure(spec)
        if status.status == "submission_uncertain":
            raise StateError("Scientific job submission remains uncertain")
        if status.status in _TERMINAL_STATUSES:
            return status
        persisted_attempt = self._current_attempt(spec.job.job_run_id)
        if persisted_attempt is not None and persisted_attempt.get("status") in _ACTIVE_STATUSES:
            return self._reconcile_recorded(
                spec,
                persisted_attempt,
                verify_outputs=verify_outputs,
            )
        if status.status in {"submitted", "running", "submitting"}:
            attempt = persisted_attempt
            if attempt is None:
                raise StateError("Active scientific job has no persisted attempt")
            return self._reconcile_recorded(spec, attempt, verify_outputs=verify_outputs)
        if status.status not in {"prepared", "retryable_failed"}:
            raise StateError(f"Unsupported scientific job transition from {status.status}")
        manifest = _verify_materialized_job(spec.job)
        attempt_number = status.attempt_number + 1
        attempt = self._prepare_attempt(spec, manifest, attempt_number)
        return self._submit(spec, attempt)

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
        """Reconcile all jobs, preserving active workers across launcher turnover."""

        if isinstance(max_concurrent, bool) or max_concurrent < 1:
            raise ConfigurationError("max_concurrent must be at least 1")
        if isinstance(poll_interval_seconds, bool) or poll_interval_seconds < 0:
            raise ConfigurationError("poll_interval_seconds must not be negative")
        ordered_specs = tuple(specs)
        if len({spec.job.job_run_id for spec in ordered_specs}) != len(ordered_specs):
            raise ConfigurationError("reconciliation specs must have unique job_run_id values")
        for spec in ordered_specs:
            verifier = verifiers.get(spec.job.job_run_id)
            if not callable(verifier):
                raise ConfigurationError(f"Missing output verifier for {spec.job.job_run_id}")

        previous_snapshot: tuple[tuple[str, str, str | None], ...] | None = None
        while True:
            if slurm_deadline is not None and clock() >= slurm_deadline:
                raise SelfResubmitExit(
                    "SLURM walltime deadline reached during scientific job reconciliation"
                )

            statuses = {spec.job.job_run_id: self.ensure(spec) for spec in ordered_specs}
            active_count = 0
            for spec in ordered_specs:
                current = statuses[spec.job.job_run_id]
                if current.status in _ACTIVE_STATUSES:
                    result = self.reconcile_once(
                        spec, verify_outputs=verifiers[spec.job.job_run_id]
                    )
                    statuses[spec.job.job_run_id] = result
                    if result.status in _ACTIVE_STATUSES:
                        active_count += 1
            for spec in ordered_specs:
                current = statuses[spec.job.job_run_id]
                if current.status not in {"prepared", "retryable_failed"}:
                    continue
                if active_count >= max_concurrent:
                    break
                result = self.reconcile_once(
                    spec, verify_outputs=verifiers[spec.job.job_run_id]
                )
                statuses[spec.job.job_run_id] = result
                if result.status in _ACTIVE_STATUSES:
                    active_count += 1

            final = tuple(statuses[spec.job.job_run_id] for spec in ordered_specs)
            if any(status.status == "submission_uncertain" for status in final):
                raise StateError("Scientific job submission remains uncertain")
            if all(status.status in _TERMINAL_STATUSES for status in final):
                return final
            if slurm_deadline is not None and clock() >= slurm_deadline:
                raise SelfResubmitExit(
                    "SLURM walltime deadline reached during scientific job reconciliation"
                )
            snapshot = tuple((item.job_run_id, item.status, item.job_id) for item in final)
            if poll_interval_seconds == 0 and snapshot == previous_snapshot:
                raise StateError(
                    "Scientific job scheduler made no progress with zero polling interval"
                )
            previous_snapshot = snapshot
            if poll_interval_seconds > 0:
                sleeper(poll_interval_seconds)


def _reconciled_state(value: Any) -> tuple[SchedulerJobState, Any]:
    record = getattr(value, "job", None)
    if record is None and isinstance(value, Mapping):
        record = value.get("job")
    if record is None:
        record = value
    state = getattr(record, "state", None)
    if state is None and isinstance(record, Mapping):
        state = record.get("state")
    try:
        return (
            state if isinstance(state, SchedulerJobState) else SchedulerJobState(str(state)),
            record,
        )
    except ValueError as exc:
        raise StateError(f"Unknown scheduler state: {state!r}") from exc


def _failure_reason(state: SchedulerJobState, record: Any) -> str:
    reason = _record_value(record, "reason")
    exit_code = _record_value(record, "exit_code")
    detail = f"scheduler_{state.value}"
    if reason:
        detail += f": {reason}"
    if exit_code is not None:
        detail += f" (exit_code={exit_code})"
    return detail


def _record_value(record: Any, field: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(field)
    return getattr(record, field, None)


def _verify_evidence(
    job: MaterializedJob,
    attempt_directory: Path,
    evidence: ScientificJobEvidence,
) -> None:
    required = {item.name: item for item in job.expected_outputs if item.required}
    missing = set(required) - set(evidence.output_sha256)
    if missing:
        raise ArtifactError(f"Output verifier omitted required outputs: {sorted(missing)!r}")
    for name, spec in required.items():
        parts = _safe_relative_path(spec.relative_path)
        output = attempt_directory.joinpath(*parts)
        if not output.is_file() or output.is_symlink():
            raise ArtifactError(f"Required scientific output is missing: {output}")
        actual = sha256_file(output)
        if actual != evidence.output_sha256[name]:
            raise ArtifactError(f"Verified output hash does not match file: {output}")


__all__ = [
    "ScientificExecutionSpec",
    "ScientificJobEvidence",
    "ScientificJobStatus",
    "TrackedScientificJobExecutor",
]
