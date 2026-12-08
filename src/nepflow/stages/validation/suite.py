"""Per-model validation-suite state and shared scientific-job orchestration."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

from nepflow.domain.models import ModelRunRecord, ValidationRunRecord
from nepflow.domain.properties import PropertyObservation
from nepflow.errors import StateError, ValidationError
from nepflow.hpc.scientific_jobs import (
    ScientificExecutionSpec,
    ScientificJobEvidence,
    ScientificJobStatus,
    TrackedScientificJobExecutor,
)
from nepflow.io.hashing import sha256_canonical_json
from nepflow.io.json import to_jsonable
from nepflow.workflow.resubmission import SelfResubmitExit

from .evaluators import (
    PreparedPropertyJob,
    PropertyEvaluator,
    PropertyEvaluatorRegistry,
    PropertyPreparation,
)
from .metrics import (
    PropertyResidual,
    ValidationMetrics,
    calculate_metrics,
    compare_property,
    pair_prediction,
)
from .protocols import ValidationPreparation
from .reconciliation import (
    ValidationReconciliationOrchestrator,
    ValidationReconciliationResult,
)
from .targets import ResolvedPropertyTarget, ResolvedPropertyTargetSet


@dataclass(frozen=True, slots=True)
class PropertyEvaluationRecord:
    property_id: str
    scientific_job_run_id: str | None
    prerequisite_job_run_ids: tuple[str, ...]
    status: Literal["waiting", "submitted", "running", "measured", "undetermined", "failed"]
    observation: PropertyObservation | None
    residual: PropertyResidual | None
    failure_reason: str | None
    attempt_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        residual = None
        if self.residual is not None:
            residual = {
                "property_id": self.residual.property_id,
                "quantity": self.residual.quantity,
                "observed": self.residual.observed,
                "reference": self.residual.reference,
                "unit": self.residual.unit,
                "tolerance": self.residual.tolerance,
                "signed_residual": self.residual.signed_residual,
                "normalized_residual": self.residual.normalized_residual,
                "within_tolerance": self.residual.within_tolerance,
                "hard_gate": self.residual.hard_gate,
                "gate_max_abs": self.residual.gate_max_abs,
                "gate_passed": self.residual.gate_passed,
                "weight": self.residual.weight,
                "family_id": self.residual.family_id,
            }
        return {
            "property_id": self.property_id,
            "scientific_job_run_id": self.scientific_job_run_id,
            "prerequisite_job_run_ids": list(self.prerequisite_job_run_ids),
            "attempt_id": self.attempt_id,
            "status": self.status,
            "observation": None if self.observation is None else self.observation.to_dict(),
            "residual": residual,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True, slots=True)
class ValidationSuiteResult:
    validation_run_id: str
    model_run_id: str
    dataset_id: str
    target_set_id: str | None
    static_metrics: ValidationMetrics | None
    property_records: tuple[PropertyEvaluationRecord, ...]
    execution_status: Literal["running", "completed", "failed"]
    scientific_passed: bool | None
    property_metadata: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "validation_run_id": self.validation_run_id,
            "model_run_id": self.model_run_id,
            "dataset_id": self.dataset_id,
            "target_set_id": self.target_set_id,
            "static_metrics": None
            if self.static_metrics is None
            else self.static_metrics.to_dict(),
            "property_records": [record.to_dict() for record in self.property_records],
            "execution_status": self.execution_status,
            "scientific_passed": self.scientific_passed,
        }
        if self.property_metadata:
            payload["property_metadata"] = {
                property_id: dict(metadata)
                for property_id, metadata in sorted(self.property_metadata.items())
            }
        return payload


class ValidationSuiteCoordinator:
    """Coordinate static and property jobs through one shared executor pass."""

    def __init__(
        self,
        *,
        model: ModelRunRecord,
        static_preparation: ValidationPreparation,
        target_set: ResolvedPropertyTargetSet | None,
        static_orchestrator: ValidationReconciliationOrchestrator,
        executor: TrackedScientificJobExecutor,
        evaluators: PropertyEvaluatorRegistry,
        state_store: Any,
        max_concurrent: int,
    ) -> None:
        if model.model_run_id != static_preparation.model_run_id:
            raise StateError("validation suite model identity does not match preparation")
        if model.identity.dataset_id != static_preparation.dataset_id:
            raise StateError("validation suite dataset identity does not match preparation")
        if (
            static_orchestrator.validation_run_id
            != static_orchestrator.validation_run.validation_run_id
        ):
            raise StateError("static validation orchestrator has no stable validation identity")
        if max_concurrent < 1:
            raise ValidationError("validation suite max_concurrent must be positive")
        self.model = model
        self.static_preparation = static_preparation
        self.target_set = target_set
        self.static_orchestrator = static_orchestrator
        self.executor = executor
        self.evaluators = evaluators
        self.state_store = state_store
        self.max_concurrent = max_concurrent
        self.validation_run_id = static_orchestrator.validation_run_id
        self.last_static_execution: ValidationReconciliationResult | None = None
        self._ensure_suite_spec()
        self._ensure_property_plans()

    @property
    def model_run_id(self) -> str:
        return self.model.model_run_id

    @property
    def dataset_id(self) -> str:
        return self.static_preparation.dataset_id

    def _events(self, entity_type: str) -> list[dict[str, Any]]:
        events = self.state_store.list_events(
            entity_type=entity_type, entity_id=self.validation_run_id
        )
        return [dict(event) for event in events if isinstance(event, Mapping)]

    def _append(self, entity_type: str, event_type: str, payload: Mapping[str, Any]) -> None:
        event_id = (
            f"validation:{entity_type}:{self.validation_run_id}:{sha256_canonical_json(payload)}"
        )
        self.state_store.append_event(
            event_id, entity_type, self.validation_run_id, event_type, to_jsonable(dict(payload))
        )

    def _ensure_suite_spec(self) -> None:
        payload = {
            "validation_run_id": self.validation_run_id,
            "suite_schema": "nepflow.validation_suite.v1",
            "model_run_id": self.model_run_id,
            "dataset_id": self.dataset_id,
            "target_set_id": None if self.target_set is None else self.target_set.target_set_id,
            "static_case_ids": [case.case_id for case in self.static_preparation.cases],
        }
        if self.target_set is not None:
            payload.update(
                {
                    "property_policy_version": self.target_set.policy_version,
                    "property_preparation_version": self.target_set.preparation_version,
                }
            )
        existing = self._events("validation_suite")
        if existing:
            stored = existing[0].get("payload")
            if not isinstance(stored, Mapping):
                raise StateError("validation suite specification is malformed")
            planned = dict(stored)
            # Existing #229 plans recorded provenance inside property_source.
            # Preserve that original ledger event and compare its scientific
            # fields only; do not mutate the historical record.
            if "property_source" in planned:
                source = planned.pop("property_source")
                if not isinstance(source, Mapping):
                    raise StateError("validation suite source provenance is malformed")
                planned["property_preparation_version"] = source.get("preparation_version")
                if planned.get("property_policy_version") != source.get("policy_version"):
                    raise StateError("validation suite source policy differs from its plan")
            if planned != payload:
                raise StateError("validation suite specification identity changed")
        else:
            self._append("validation_suite", "planned", payload)
            self.state_store.upsert_validation_run(
                ValidationRunRecord(
                    identity=self.static_orchestrator.validation_run,
                    metadata=payload,
                ),
                status="pending",
            )

        # Provenance is audit evidence, not another scientific identity.
        # The deterministic _append event ID makes an unchanged source
        # idempotent and preserves distinct sources without overwriting them.
        source = self._target_set_metadata()
        if source is not None:
            self._append(
                "validation_target_source",
                "resolved",
                {
                    "target_set_id": payload["target_set_id"],
                    **source,
                },
            )

    def _ensure_property_plans(self) -> None:
        if self.target_set is None:
            return
        planned = {
            event.get("payload", {}).get("property_id")
            for event in self._events("validation_property")
            if isinstance(event.get("payload"), Mapping)
        }
        for target in self.target_set.targets:
            if target.target.property_id in planned:
                continue
            self._append(
                "validation_property",
                "planned",
                {
                    "property_id": target.target.property_id,
                    "quantity": target.target.quantity,
                    "protocol_key": target.protocol_key.canonical,
                    "protocol_sha256": target.protocol_sha256,
                    "target": target.target.to_dict(),
                    "seed_structure_id": target.seed_structure_id,
                    "seed_artifact_sha256": target.seed_artifact_sha256,
                    "seed_frame_index": target.seed_frame_index,
                    "csv_provenance": target.target.provenance,
                    "csv_sha256": (
                        None if self.target_set is None else self.target_set.source_sha256
                    ),
                    "policy_version": (
                        None if self.target_set is None else self.target_set.policy_version
                    ),
                },
            )

    def _target_set_metadata(self) -> dict[str, Any] | None:
        if self.target_set is None:
            return None
        return {
            "source_path": (
                None if self.target_set.source_path is None else str(self.target_set.source_path)
            ),
            "source_sha256": self.target_set.source_sha256,
            "policy_version": self.target_set.policy_version,
            "preparation_version": self.target_set.preparation_version,
        }

    def _property_metadata(self) -> dict[str, Mapping[str, Any]]:
        if self.target_set is None:
            return {}
        return {
            target.target.property_id: {
                "element": target.target.composition[0][0],
                "phase": target.target.phase,
                "reference_value": target.target.reference_value,
                "unit": target.target.reference_unit,
                "effective_policy_version": self.target_set.policy_version,
                "seed_structure_id": target.seed_structure_id,
                "seed_artifact_sha256": target.seed_artifact_sha256,
                "seed_frame_index": target.seed_frame_index,
                "csv_provenance": target.target.provenance,
                "csv_sha256": self.target_set.source_sha256,
            }
            for target in self.target_set.targets
        }

    def _targets(self) -> tuple[ResolvedPropertyTarget, ...]:
        return () if self.target_set is None else self.target_set.targets

    def _evaluator(self, target: ResolvedPropertyTarget) -> PropertyEvaluator:
        return self.evaluators.resolve(target.protocol_key.canonical, target.target.quantity)

    def _prepare_properties(
        self,
    ) -> tuple[
        dict[str, tuple[ResolvedPropertyTarget, PropertyEvaluator, PropertyPreparation]],
        dict[str, tuple[PreparedPropertyJob, PropertyEvaluator]],
        dict[str, ScientificJobStatus],
    ]:
        plans: dict[str, tuple[ResolvedPropertyTarget, PropertyEvaluator, PropertyPreparation]] = {}
        all_jobs: dict[str, tuple[PreparedPropertyJob, PropertyEvaluator]] = {}
        completed: dict[str, ScientificJobStatus] = {}
        for target in self._targets():
            evaluator = self._evaluator(target)
            preparation = evaluator.prepare(self.model, target, completed_jobs={})
            plans[target.target.property_id] = (target, evaluator, preparation)
            for prepared in preparation.prerequisite_jobs:
                all_jobs.setdefault(prepared.job.job_run_id, (prepared, evaluator))
        for prepared, _evaluator in all_jobs.values():
            completed[prepared.job.job_run_id] = self.executor.ensure(prepared.execution)
        for target in self._targets():
            evaluator = self._evaluator(target)
            preparation = evaluator.prepare(self.model, target, completed_jobs=completed)
            plans[target.target.property_id] = (target, evaluator, preparation)
            for prepared in preparation.prerequisite_jobs:
                all_jobs.setdefault(prepared.job.job_run_id, (prepared, evaluator))
            if preparation.measurement_job is not None:
                all_jobs.setdefault(
                    preparation.measurement_job.job.job_run_id,
                    (preparation.measurement_job, evaluator),
                )
        return plans, all_jobs, completed

    def _verifier(
        self,
        evaluator: PropertyEvaluator,
        prepared: PreparedPropertyJob,
        targets: tuple[ResolvedPropertyTarget, ...],
    ) -> Callable[[Any, Path], ScientificJobEvidence]:
        verify = getattr(evaluator, "verify", None)
        if not callable(verify):
            raise ValidationError("property evaluator does not provide a typed verifier")
        typed_verify = cast(Callable[..., ScientificJobEvidence], verify)
        return lambda job, attempt: typed_verify(job, attempt, model=self.model, targets=targets)

    def _record(self, record: PropertyEvaluationRecord) -> None:
        self._append("validation_property", "status", record.to_dict())

    def _property_record(
        self,
        target: ResolvedPropertyTarget,
        evaluator: PropertyEvaluator,
        preparation: Any,
        statuses: Mapping[str, ScientificJobStatus],
        grouped_targets: Mapping[str, tuple[ResolvedPropertyTarget, ...]],
    ) -> PropertyEvaluationRecord:
        prerequisite_ids = tuple(
            prepared.job.job_run_id for prepared in preparation.prerequisite_jobs
        )
        measurement = preparation.measurement_job
        if measurement is None:
            prereq_statuses = [statuses.get(job_id) for job_id in prerequisite_ids]
            if any(
                status is not None
                and status.status in {"failed", "cancelled", "submission_uncertain"}
                for status in prereq_statuses
            ):
                return PropertyEvaluationRecord(
                    target.target.property_id,
                    None,
                    prerequisite_ids,
                    "failed",
                    None,
                    None,
                    "prerequisite scientific job failed",
                )
            return PropertyEvaluationRecord(
                target.target.property_id,
                None,
                prerequisite_ids,
                "waiting",
                None,
                None,
                preparation.blocked_reason,
            )
        status = statuses[measurement.job.job_run_id]
        if status.status in {"prepared", "retryable_failed"}:
            return PropertyEvaluationRecord(
                target.target.property_id,
                measurement.job.job_run_id,
                prerequisite_ids,
                "waiting",
                None,
                None,
                None,
            )
        if status.status in {"submitting", "submitted"}:
            return PropertyEvaluationRecord(
                target.target.property_id,
                measurement.job.job_run_id,
                prerequisite_ids,
                "submitted",
                None,
                None,
                None,
            )
        if status.status == "running":
            return PropertyEvaluationRecord(
                target.target.property_id,
                measurement.job.job_run_id,
                prerequisite_ids,
                "running",
                None,
                None,
                None,
            )
        if status.status in {"failed", "cancelled", "submission_uncertain"}:
            return PropertyEvaluationRecord(
                target.target.property_id,
                measurement.job.job_run_id,
                prerequisite_ids,
                "failed",
                None,
                None,
                status.failure_reason or "property scientific job failed",
            )
        try:
            observations = evaluator.parse(
                measurement.job,
                status.attempt_directory,
                model=self.model,
                targets=grouped_targets[measurement.job.job_run_id],
            )
        except Exception as exc:
            return PropertyEvaluationRecord(
                target.target.property_id,
                measurement.job.job_run_id,
                prerequisite_ids,
                "failed",
                None,
                None,
                f"invalid property observation: {exc}",
            )
        if observations is None:
            return PropertyEvaluationRecord(
                target.target.property_id,
                measurement.job.job_run_id,
                prerequisite_ids,
                "undetermined",
                None,
                None,
                "scientific property result was undetermined",
            )
        observation = next(
            (item for item in observations if item.property_id == target.target.property_id),
            None,
        )
        if observation is None:
            return PropertyEvaluationRecord(
                target.target.property_id,
                measurement.job_run_id,
                prerequisite_ids,
                "failed",
                None,
                None,
                "property evaluator returned no target observation",
            )
        try:
            residual = compare_property(target.target, observation)
        except Exception as exc:
            return PropertyEvaluationRecord(
                target.target.property_id,
                measurement.job_run_id,
                prerequisite_ids,
                "failed",
                observation,
                None,
                f"invalid property comparison: {exc}",
            )
        return PropertyEvaluationRecord(
            target.target.property_id,
            measurement.job_run_id,
            prerequisite_ids,
            "measured",
            observation,
            residual,
            None,
        )

    def _persist_result(
        self, record: PropertyEvaluationRecord, target: ResolvedPropertyTarget
    ) -> None:
        recorder = getattr(self.state_store, "record_validation_result", None)
        if not callable(recorder):
            return
        residual = record.residual
        provenance = self._property_metadata().get(record.property_id, {})
        recorder(
            self.validation_run_id,
            f"property:{record.property_id}",
            metric_name=record.property_id,
            observed_value=None if record.observation is None else record.observation.value,
            threshold=target.target.gate_max_abs
            if residual is None and target.target.hard_gate
            else (None if residual is None else residual.gate_max_abs),
            passed=None if residual is None else residual.gate_passed,
            failure_reason=record.failure_reason,
            metadata=(
                {
                    "status": record.status,
                    "prerequisite_job_run_ids": list(record.prerequisite_job_run_ids),
                    "scientific_job_run_id": record.scientific_job_run_id,
                    "attempt_id": record.attempt_id,
                    "tolerance": target.target.tolerance,
                    "hard_gate": target.target.hard_gate,
                    "family_id": target.target.family_id,
                    "weight": target.target.weight,
                    **dict(provenance),
                }
                if residual is None
                else {
                    "unit": residual.unit,
                    "reference": residual.reference,
                    "tolerance": residual.tolerance,
                    "signed_residual": residual.signed_residual,
                    "normalized_residual": residual.normalized_residual,
                    "within_tolerance": residual.within_tolerance,
                    "hard_gate": residual.hard_gate,
                    "gate_max_abs": residual.gate_max_abs,
                    "family_id": residual.family_id,
                    "weight": residual.weight,
                    "scientific_job_run_id": record.scientific_job_run_id,
                    "attempt_id": record.attempt_id,
                    **dict(provenance),
                }
            ),
        )

    def reconcile_once(self) -> ValidationSuiteResult:
        static_specs, static_verifiers = self.static_orchestrator.prepared_scientific_jobs()
        plans, property_jobs, _completed = self._prepare_properties()
        target_groups: dict[str, tuple[ResolvedPropertyTarget, ...]] = {}
        for prepared, _evaluator in property_jobs.values():
            target_groups.setdefault(prepared.job.job_run_id, ())
        for property_id, (_target, _evaluator, preparation) in plans.items():
            if preparation.measurement_job is not None:
                job_id = preparation.measurement_job.job.job_run_id
                target = next(
                    target for target in self._targets() if target.target.property_id == property_id
                )
                target_groups[job_id] = target_groups.get(job_id, ()) + (target,)
        specs: dict[str, ScientificExecutionSpec] = {
            spec.job.job_run_id: spec for spec in static_specs
        }
        verifiers: dict[str, Callable[[Any, Path], ScientificJobEvidence]] = dict(static_verifiers)
        for job_id, (prepared, evaluator) in property_jobs.items():
            specs[job_id] = prepared.execution
            if job_id not in verifiers:
                verifiers[job_id] = self._verifier(
                    evaluator, prepared, target_groups.get(job_id, ())
                )
        statuses = self.executor.reconcile_many_once(
            tuple(specs.values()), verifiers=verifiers, max_concurrent=self.max_concurrent
        )
        status_map = {status.job_run_id: status for status in statuses}
        execution = self.static_orchestrator.project_scientific_statuses(status_map)
        self.last_static_execution = execution
        records: list[PropertyEvaluationRecord] = []
        for property_id, (target, evaluator, preparation) in plans.items():
            record = self._property_record(
                target, evaluator, preparation, status_map, target_groups
            )
            tracked_job_ids = (
                () if record.scientific_job_run_id is None else (record.scientific_job_run_id,)
            ) + record.prerequisite_job_run_ids
            attempt_id = next(
                (
                    status_map[job_id].attempt_id
                    for job_id in tracked_job_ids
                    if job_id in status_map
                ),
                None,
            )
            record = replace(record, attempt_id=attempt_id)
            records.append(record)
            self._record(record)
            if record.status in {"measured", "undetermined", "failed"}:
                self._persist_result(record, target)
        static_metrics: ValidationMetrics | None = None
        if execution.all_successful:
            predictions = tuple(
                item.prediction for item in execution.cases if item.prediction is not None
            )
            if len(predictions) == len(execution.cases):
                static_metrics = calculate_metrics(
                    tuple(
                        pair_prediction(case, prediction)
                        for case, prediction in zip(self.static_preparation.cases, predictions)
                    )
                )
        required_records = tuple(records)
        if execution.any_failed or any(
            record.status in {"failed", "undetermined"} for record in required_records
        ):
            execution_status: Literal["running", "completed", "failed"] = "failed"
        elif (
            execution.all_successful
            and static_metrics is not None
            and all(record.status == "measured" for record in required_records)
        ):
            execution_status = "completed"
        else:
            execution_status = "running"
        scientific_passed: bool | None = None
        if execution_status == "completed":
            scientific_passed = not any(
                record.residual is not None
                and record.residual.hard_gate
                and record.residual.gate_passed is False
                for record in required_records
            )
        result = ValidationSuiteResult(
            self.validation_run_id,
            self.model_run_id,
            self.dataset_id,
            None if self.target_set is None else self.target_set.target_set_id,
            static_metrics,
            tuple(sorted(records, key=lambda item: item.property_id)),
            execution_status,
            scientific_passed,
            self._property_metadata(),
        )
        self.state_store.upsert_validation_run(
            ValidationRunRecord(
                identity=self.static_orchestrator.validation_run,
                metadata={"suite": result},
            ),
            status=execution_status,
        )
        return result

    def reconcile_until_terminal(
        self, *, poll_interval_seconds: int, slurm_deadline: float | None
    ) -> ValidationSuiteResult:
        previous: tuple[str, str, bool | None] | None = None
        while True:
            if slurm_deadline is not None and time.time() >= slurm_deadline:
                raise SelfResubmitExit("SLURM walltime deadline reached during validation suite")
            result = self.reconcile_once()
            snapshot = (
                result.execution_status,
                str(result.property_records),
                result.scientific_passed,
            )
            if result.execution_status in {"completed", "failed"}:
                return result
            if poll_interval_seconds == 0 and snapshot == previous:
                raise StateError("validation suite made no progress with zero polling interval")
            if slurm_deadline is not None:
                remaining = slurm_deadline - time.time()
                if remaining <= 0:
                    raise SelfResubmitExit(
                        "SLURM walltime deadline reached during validation suite"
                    )
                time.sleep(min(float(poll_interval_seconds), remaining))
            elif poll_interval_seconds > 0:
                time.sleep(float(poll_interval_seconds))
            previous = snapshot


__all__ = [
    "PropertyEvaluationRecord",
    "ValidationSuiteCoordinator",
    "ValidationSuiteResult",
]
