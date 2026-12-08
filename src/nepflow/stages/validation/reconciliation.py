"""Validation projections over the shared scientific-job executor."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, cast

from nepflow.domain.identities import ValidationRunIdentity
from nepflow.domain.models import ModelRunRecord, ValidationRunRecord
from nepflow.errors import StateError
from nepflow.hpc.resources import JobResources
from nepflow.hpc.scientific_jobs import (
    ScientificExecutionSpec,
    ScientificJobEvidence,
    ScientificJobStatus,
    TrackedScientificJobExecutor,
)
from nepflow.io.hashing import sha256_file
from nepflow.io.json import read_json_object, to_jsonable
from nepflow.job_library import JobFileSpec, JobKey, MaterializedJob, verify_materialized_job
from nepflow.job_library.models import safe_job_path
from nepflow.mlip.gpumd import GpumdBackend
from nepflow.mlip.simulation import StaticPrediction

from .protocols import ValidationCaseSpec

_ACTIVE = frozenset({"submitting", "submitted", "running"})


@dataclass(frozen=True, slots=True)
class ValidationExecutionRecord:
    """Latest validation projection for one immutable scientific case."""

    validation_run_id: str
    case: ValidationCaseSpec
    attempt_id: str
    attempt_number: int
    status: str = "prepared"
    job_id: str | None = None
    job_name: str | None = None
    scheduler_state: str | None = None
    failure_reason: str | None = None
    prediction: StaticPrediction | None = None

    @property
    def case_id(self) -> str:
        return self.case.case_id

    @property
    def output_path(self) -> Path:
        return self.case.output_path

    @property
    def terminal(self) -> bool:
        return self.status in {"completed", "failed", "cancelled"}


ValidationCaseExecution = ValidationExecutionRecord
ValidationAttempt = ValidationExecutionRecord


@dataclass(frozen=True, slots=True)
class ValidationReconciliationResult:
    """Validation-case projections after one shared-executor pass."""

    validation_run_id: str
    status: str
    cases: tuple[ValidationExecutionRecord, ...]

    @property
    def records(self) -> tuple[ValidationExecutionRecord, ...]:
        return self.cases

    @property
    def all_terminal(self) -> bool:
        return bool(self.cases) and all(case.terminal for case in self.cases)

    @property
    def all_successful(self) -> bool:
        return bool(self.cases) and all(case.status == "completed" for case in self.cases)

    @property
    def any_failed(self) -> bool:
        return any(case.status in {"failed", "cancelled"} for case in self.cases)

    @property
    def counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for case in self.cases:
            result[case.status] = result.get(case.status, 0) + 1
        return result


def _manifest_job(case: ValidationCaseSpec) -> MaterializedJob:
    """Reconstruct and verify a materialized job from its immutable manifest."""

    job_id = case.scientific_job_run_id
    if job_id is None:
        raise StateError(f"Validation case is not bound to a scientific job: {case.case_id}")
    manifest_path = case.working_directory / "scientific_job_manifest.json"
    try:
        manifest = read_json_object(manifest_path, error_type=StateError)
        context = manifest["context"]
        key_data = context["key"]
        expected_outputs = tuple(
            JobFileSpec(
                name=item["name"],
                relative_path=item["relative_path"],
                required=item["required"],
            )
            for item in manifest["expected_outputs"]
        )
        manifest_sha256 = sha256_file(manifest_path, error_type=StateError)
        if manifest_sha256 is None:
            raise StateError(f"Could not hash scientific job manifest: {manifest_path}")
        job = MaterializedJob(
            job_run_id=str(manifest["job_run_id"]),
            key=JobKey(key_data["engine"], key_data["protocol"], key_data["version"]),
            working_directory=case.working_directory,
            definition_sha256=str(manifest["definition_sha256"]),
            input_sha256=dict(manifest["input_sha256"]),
            rendered_sha256=dict(manifest["rendered_sha256"]),
            backend_identity=str(context["backend_identity"]),
            model_run_id=context.get("model_run_id"),
            expected_outputs=expected_outputs,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
        )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise StateError(f"Scientific job manifest is malformed for {case.case_id}") from exc
    if (
        job.job_run_id != job_id
        or job.key.canonical != case.protocol_key
        or job.definition_sha256 != case.protocol_sha256
        or job.model_run_id != case.model_run_id
    ):
        raise StateError(
            f"Scientific job manifest identity does not match validation case {case.case_id}"
        )
    verify_materialized_job(job)
    return job


def latest_verified_attempt_directory(state_store: Any, case: ValidationCaseSpec) -> Path:
    """Resolve the latest shared-executor attempt after verified completion."""

    if case.scientific_job_run_id is None:
        raise StateError(f"Validation case is not bound: {case.case_id}")
    events = state_store.list_events(
        entity_type="scientific_job", entity_id=case.scientific_job_run_id
    )
    if not events or not isinstance(events[-1].get("payload"), Mapping):
        raise StateError(f"No shared scientific-job state for {case.scientific_job_run_id}")
    payload = events[-1]["payload"]
    evidence = payload.get("evidence")
    if payload.get("status") != "completed" or not isinstance(evidence, Mapping):
        raise StateError(f"Scientific job has no verified completed attempt: {case.case_id}")
    output_hashes = evidence.get("output_sha256")
    if not isinstance(output_hashes, Mapping):
        raise StateError(f"Scientific job evidence is malformed: {case.case_id}")
    attempt_directory = Path(str(payload["attempt_directory"]))
    output = safe_job_path(attempt_directory, "out.xyz", error_type=StateError)
    if output_hashes.get("out_xyz") != sha256_file(output, error_type=StateError):
        raise StateError(f"Verified scientific output changed: {output}")
    return attempt_directory


class ValidationReconciliationOrchestrator:
    """Project validation state from ``TrackedScientificJobExecutor``."""

    def __init__(
        self,
        *,
        validation_run: ValidationRunIdentity,
        model: ModelRunRecord,
        cases: Sequence[ValidationCaseSpec],
        state_store: Any,
        scheduler: Any,
        backend: Any | None = None,
        max_concurrent: int = 1,
        max_attempts: int = 1,
        resources: JobResources | None = None,
        job_name_prefix: str | None = None,
        site_prologue: tuple[str, ...] = (),
    ) -> None:
        if max_concurrent < 1 or max_attempts < 1:
            raise ValueError("validation concurrency and attempts must be positive")
        if not cases:
            raise ValueError("validation reconciliation requires at least one case")
        if validation_run.model_run_id != model.model_run_id:
            raise StateError("validation run model identity does not match the model record")
        if validation_run.dataset_id != model.identity.dataset_id:
            raise StateError("validation run dataset identity does not match the model record")
        if any(case.scientific_job_run_id is None for case in cases):
            raise StateError("validation reconciliation requires materialized scientific jobs")
        if not callable(getattr(state_store, "append_event", None)):
            raise TypeError(
                "ValidationReconciliationOrchestrator requires an event-capable StateStore"
            )

        self.validation_run = validation_run
        self.model = model
        self._cases = tuple(sorted(cases, key=lambda item: (item.ordinal, item.case_id)))
        self.state_store = state_store
        self.scheduler = scheduler
        self.backend = backend or GpumdBackend()
        self.max_concurrent = max_concurrent
        self.max_attempts = max_attempts
        self.resources = resources or JobResources()
        self.job_name_prefix = job_name_prefix
        self.site_prologue = tuple(site_prologue)
        self.executor = TrackedScientificJobExecutor(scheduler=scheduler, state_store=state_store)
        self._prediction_holders: dict[str, dict[str, StaticPrediction]] = {}
        self._ensure_run()
        self._ensure_cases()

    @property
    def validation_run_id(self) -> str:
        return self.validation_run.validation_run_id

    def _events(self, entity_type: str, entity_id: str | None = None) -> list[dict[str, Any]]:
        rows = self.state_store.list_events(entity_type=entity_type, entity_id=entity_id)
        if not isinstance(rows, (list, tuple)) or not all(
            isinstance(item, Mapping) for item in rows
        ):
            raise StateError("StateStore returned malformed validation events")
        return [dict(item) for item in rows]

    def _append(self, entity_type: str, event_type: str, payload: Mapping[str, Any]) -> None:
        events = self._events(entity_type, self.validation_run_id)
        occurred_at = datetime.now(timezone.utc)
        existing = [
            datetime.fromisoformat(str(event["occurred_at"]))
            for event in events
            if isinstance(event.get("occurred_at"), str)
        ]
        if existing and occurred_at <= max(existing):
            occurred_at = max(existing) + timedelta(microseconds=1)
        self.state_store.append_event(
            f"validation:{entity_type}:{self.validation_run_id}:{len(events):012d}",
            entity_type,
            self.validation_run_id,
            event_type,
            to_jsonable(dict(payload)),
            occurred_at=occurred_at.isoformat(),
        )

    def _ensure_run(self) -> None:
        existing = self.state_store.get_validation_run(self.validation_run_id)
        if existing is not None:
            persisted = existing.get("identity", existing.get("identity_json", {}))
            if isinstance(persisted, Mapping) and dict(persisted) != self.validation_run.to_dict():
                raise StateError(f"Validation-run identity conflict: {self.validation_run_id}")
            return
        self.state_store.upsert_validation_run(
            ValidationRunRecord(
                identity=self.validation_run,
                metadata={"case_ids": [case.case_id for case in self._cases]},
            ),
            status="pending",
        )

    def _latest_case_payloads(self) -> dict[str, dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for event in self._events("validation_case", self.validation_run_id):
            payload = event.get("payload", {})
            if isinstance(payload, Mapping) and payload.get("case_id"):
                latest[str(payload["case_id"])] = dict(payload)
        return latest

    def _attempt_payloads(self) -> dict[str, dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for event in self._events("validation_attempt", self.validation_run_id):
            payload = event.get("payload", {})
            if isinstance(payload, Mapping) and payload.get("attempt_id"):
                latest[str(payload["attempt_id"])] = dict(payload)
        return latest

    @staticmethod
    def _attempt_id(case_id: str, attempt_number: int) -> str:
        return f"{case_id}:attempt:{attempt_number:04d}"

    def _ensure_cases(self) -> None:
        existing = self._latest_case_payloads()
        for case in self._cases:
            payload = existing.get(case.case_id)
            if payload is not None:
                if payload.get("case") != case.to_dict():
                    raise StateError(f"Validation case identity conflict: {case.case_id}")
                continue
            self._append_record(
                ValidationExecutionRecord(
                    validation_run_id=self.validation_run_id,
                    case=case,
                    attempt_id=self._attempt_id(case.case_id, 1),
                    attempt_number=1,
                ),
                event_type="prepared",
            )

    def _record_from_payload(self, payload: Mapping[str, Any]) -> ValidationExecutionRecord:
        return ValidationExecutionRecord(
            validation_run_id=self.validation_run_id,
            case=ValidationCaseSpec.from_mapping(payload["case"]),
            attempt_id=str(payload["attempt_id"]),
            attempt_number=int(payload["attempt_number"]),
            status=str(payload["status"]),
            job_id=payload.get("job_id"),
            job_name=payload.get("job_name"),
            scheduler_state=payload.get("scheduler_state"),
            failure_reason=payload.get("failure_reason"),
        )

    def cases(self) -> tuple[ValidationExecutionRecord, ...]:
        payloads = self._latest_case_payloads()
        return tuple(self._record_from_payload(payloads[case.case_id]) for case in self._cases)

    def attempts(self, case_id: str | None = None) -> tuple[ValidationExecutionRecord, ...]:
        records = [
            self._record_from_payload(payload)
            for payload in self._attempt_payloads().values()
            if case_id is None or payload.get("case_id") == case_id
        ]
        return tuple(sorted(records, key=lambda item: (item.case.ordinal, item.attempt_number)))

    def _payload(self, record: ValidationExecutionRecord) -> dict[str, Any]:
        return {
            "validation_run_id": self.validation_run_id,
            "case_id": record.case.case_id,
            "case": record.case.to_dict(),
            "scientific_job_run_id": record.case.scientific_job_run_id,
            "attempt_id": record.attempt_id,
            "attempt_number": record.attempt_number,
            "status": record.status,
            "job_id": record.job_id,
            "job_name": record.job_name,
            "scheduler_state": record.scheduler_state,
            "failure_reason": record.failure_reason,
            "output_path": str(record.case.output_path),
        }

    def _append_record(self, record: ValidationExecutionRecord, *, event_type: str) -> None:
        payload = self._payload(record)
        self._append("validation_case", event_type, payload)
        self._append("validation_attempt", event_type, payload)

    def _save_run_status(self, status: str) -> None:
        self.state_store.upsert_validation_run(
            ValidationRunRecord(
                identity=self.validation_run,
                metadata={"case_ids": [case.case_id for case in self._cases]},
            ),
            status=status,
            started_at=datetime.now(timezone.utc).isoformat(),
            completed_at=(
                datetime.now(timezone.utc).isoformat()
                if status in {"completed", "failed"}
                else None
            ),
        )

    def _spec(self, case: ValidationCaseSpec) -> ScientificExecutionSpec:
        command = getattr(self.backend, "command", None)
        if isinstance(command, str) or not isinstance(command, Sequence) or not command:
            raise StateError("Validation backend does not expose a configured command")
        return ScientificExecutionSpec(
            job=_manifest_job(case),
            command=tuple(str(token) for token in command),
            resources=self.resources,
            site_prologue=self.site_prologue,
            max_attempts=self.max_attempts,
        )

    def _verifier(
        self, case: ValidationCaseSpec
    ) -> tuple[
        Callable[[MaterializedJob, Path], ScientificJobEvidence], dict[str, StaticPrediction]
    ]:
        predictions: dict[str, StaticPrediction] = {}

        def verify(job: MaterializedJob, attempt_directory: Path) -> ScientificJobEvidence:
            if job.job_run_id != case.scientific_job_run_id:
                raise StateError("Scientific job does not match the validation case binding")
            output_path = safe_job_path(attempt_directory, "out.xyz", error_type=StateError)
            parser = getattr(self.backend, "parse_prediction", None)
            if not callable(parser):
                raise StateError("Validation backend must expose parse_prediction")
            try:
                prediction = cast(
                    StaticPrediction,
                    parser(case.static_prediction_request(self.model), output_path),
                )
            except Exception as exc:
                raise StateError(f"GPUMD output validation failed: {exc}") from exc
            if not isinstance(prediction, StaticPrediction):
                raise StateError("Validation backend returned an invalid prediction")
            predictions[case.case_id] = prediction
            output_sha256 = sha256_file(output_path, error_type=StateError)
            if output_sha256 is None:
                raise StateError(f"Could not hash GPUMD output: {output_path}")
            return ScientificJobEvidence(
                output_sha256={"out_xyz": output_sha256},
                metadata={
                    "case_id": case.case_id,
                    "structure_id": case.structure_id,
                    "model_run_id": case.model_run_id,
                    "protocol_key": case.protocol_key,
                    "protocol_sha256": case.protocol_sha256,
                },
            )

        return verify, predictions

    def prepared_scientific_jobs(
        self,
    ) -> tuple[
        tuple[ScientificExecutionSpec, ...],
        dict[str, Callable[[MaterializedJob, Path], ScientificJobEvidence]],
    ]:
        """Expose the already-defined static jobs to the validation suite."""

        specs: list[ScientificExecutionSpec] = []
        verifiers: dict[str, Callable[[MaterializedJob, Path], ScientificJobEvidence]] = {}
        for case in self._cases:
            verifier, holder = self._verifier(case)
            if case.scientific_job_run_id is None:
                raise StateError(f"Validation case is not bound: {case.case_id}")
            specs.append(self._spec(case))
            verifiers[case.scientific_job_run_id] = verifier
            self._prediction_holders[case.case_id] = holder
        return tuple(specs), verifiers

    def project_scientific_statuses(
        self, statuses: Mapping[str, ScientificJobStatus]
    ) -> ValidationReconciliationResult:
        """Project shared-executor statuses into the existing static case ledger."""

        projected: list[ValidationExecutionRecord] = []
        for case in self._cases:
            if case.scientific_job_run_id is None:
                raise StateError(f"Validation case is not bound: {case.case_id}")
            status = statuses[case.scientific_job_run_id]
            holder = self._prediction_holders.setdefault(case.case_id, {})
            prediction = holder.get(case.case_id)
            if status.status == "completed" and prediction is None:
                output_path = safe_job_path(
                    status.attempt_directory, "out.xyz", error_type=StateError
                )
                parser = getattr(self.backend, "parse_prediction", None)
                if not callable(parser):
                    raise StateError("Validation backend must implement parse_prediction")
                prediction = cast(
                    StaticPrediction,
                    parser(case.static_prediction_request(self.model), output_path),
                )
            projected.append(self._project(case, status, prediction))
        result = ValidationReconciliationResult(
            self.validation_run_id,
            self._derived_status(projected),
            tuple(projected),
        )
        self._save_run_status(result.status)
        return result

    def _project(
        self,
        case: ValidationCaseSpec,
        status: ScientificJobStatus,
        prediction: StaticPrediction | None,
    ) -> ValidationExecutionRecord:
        current = next(record for record in self.cases() if record.case_id == case.case_id)
        validation_status = "failed" if status.status == "submission_uncertain" else status.status
        reason = status.failure_reason or (
            "scientific execution failed" if validation_status == "failed" else None
        )
        updated = ValidationExecutionRecord(
            validation_run_id=self.validation_run_id,
            case=case,
            attempt_id=status.attempt_id,
            attempt_number=max(1, status.attempt_number),
            status=validation_status,
            job_id=status.job_id,
            job_name=status.job_name,
            scheduler_state=status.status,
            failure_reason=reason,
            prediction=prediction,
        )
        if (
            current.status != updated.status
            or current.attempt_id != updated.attempt_id
            or current.attempt_number != updated.attempt_number
            or current.job_id != updated.job_id
            or current.job_name != updated.job_name
            or current.scheduler_state != updated.scheduler_state
            or current.failure_reason != updated.failure_reason
        ):
            self._append_record(updated, event_type="status")
        return updated

    def _reconcile_case(self, case: ValidationCaseSpec) -> ValidationExecutionRecord:
        verifier, predictions = self._verifier(case)
        status = self.executor.reconcile_once(self._spec(case), verify_outputs=verifier)
        prediction = predictions.get(case.case_id)
        if status.status == "completed" and prediction is None:
            output_path = safe_job_path(status.attempt_directory, "out.xyz", error_type=StateError)
            prediction = self.backend.parse_prediction(
                case.static_prediction_request(self.model), output_path
            )
        return self._project(case, status, prediction)

    # Compatibility entry points retained for callers that inspected the old
    # private transition names.  Both now delegate exclusively to #214.
    def _submit(self, record: ValidationExecutionRecord) -> ValidationExecutionRecord:
        return self._reconcile_case(record.case)

    def _reconcile_submitted(self, record: ValidationExecutionRecord) -> ValidationExecutionRecord:
        return self._reconcile_case(record.case)

    def _derived_status(self, records: Sequence[ValidationExecutionRecord]) -> str:
        if all(record.status == "completed" for record in records):
            return "completed"
        if any(
            record.status in _ACTIVE or record.status in {"prepared", "retryable_failed"}
            for record in records
        ):
            return "running"
        return "failed"

    def reconcile_once(self) -> ValidationReconciliationResult:
        """Advance workers once, using shared executor state for concurrency."""

        statuses = {case.case_id: self.executor.ensure(self._spec(case)) for case in self._cases}
        active_count = sum(status.status in _ACTIVE for status in statuses.values())
        reconciled: list[ValidationExecutionRecord] = []
        for case in self._cases:
            status = statuses[case.case_id]
            if status.status in _ACTIVE:
                projected = self._reconcile_case(case)
                if projected.status not in _ACTIVE:
                    active_count -= 1
            elif status.status in {"prepared", "retryable_failed"}:
                if active_count < self.max_concurrent:
                    projected = self._reconcile_case(case)
                    if projected.status in _ACTIVE:
                        active_count += 1
                else:
                    projected = self._project(case, status, None)
            elif status.status in {
                "completed",
                "failed",
                "cancelled",
                "submission_uncertain",
            }:
                projected = self._project(case, status, None)
            else:
                raise StateError(f"Unknown scientific execution status: {status.status}")
            reconciled.append(projected)
        result = ValidationReconciliationResult(
            self.validation_run_id, self._derived_status(reconciled), tuple(reconciled)
        )
        self._save_run_status(result.status)
        return result

    def reconcile_until_terminal(
        self, *, poll_interval_seconds: int, slurm_deadline: float | None
    ) -> ValidationReconciliationResult:
        """Delegate persistent polling, deadline and retries to #214."""

        specs = tuple(self._spec(case) for case in self._cases)
        verifiers: dict[str, Callable[[MaterializedJob, Path], ScientificJobEvidence]] = {}
        holders: dict[str, dict[str, StaticPrediction]] = {}
        for case in self._cases:
            verifier, holder = self._verifier(case)
            if case.scientific_job_run_id is None:
                raise StateError(f"Validation case is not bound: {case.case_id}")
            verifiers[case.scientific_job_run_id] = verifier
            holders[case.case_id] = holder
        statuses = self.executor.reconcile_until_terminal(
            specs,
            verifiers=verifiers,
            max_concurrent=self.max_concurrent,
            poll_interval_seconds=poll_interval_seconds,
            slurm_deadline=slurm_deadline,
        )
        projected = tuple(
            self._project(case, status, holders[case.case_id].get(case.case_id))
            for case, status in zip(self._cases, statuses)
        )
        result = ValidationReconciliationResult(
            self.validation_run_id, self._derived_status(projected), projected
        )
        self._save_run_status(result.status)
        return result

    def latest_verified_attempt_directory(self, case: ValidationCaseSpec) -> Path:
        """Return the shared executor's verified completed attempt directory."""
        return latest_verified_attempt_directory(self.state_store, case)

    reconcile = reconcile_once


ValidationCampaign = ValidationReconciliationOrchestrator
ValidationReconciler = ValidationReconciliationOrchestrator

__all__ = [
    "ValidationAttempt",
    "ValidationCampaign",
    "ValidationCaseExecution",
    "ValidationExecutionRecord",
    "ValidationReconciler",
    "ValidationReconciliationOrchestrator",
    "ValidationReconciliationResult",
    "latest_verified_attempt_directory",
]
