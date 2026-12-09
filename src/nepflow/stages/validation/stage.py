"""Canonical validation-stage orchestration over StateStore case events."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from nepflow.domain.identities import ArtifactIdentity, ValidationRunIdentity
from nepflow.domain.models import ValidationArtifactMetadata, ValidationRunRecord
from nepflow.errors import StateError
from nepflow.hpc.resources import JobResources, load_site_environment_prologue
from nepflow.hpc.scheduler import Scheduler
from nepflow.hpc.scientific_jobs import TrackedScientificJobExecutor
from nepflow.job_library import JobRegistry
from nepflow.mlip.gpumd import GpumdBackend, relaxation_key_for_phase
from nepflow.mlip.simulation import StaticPrediction, StaticPredictionBackend
from nepflow.workflow import StageContext, StageRunResult, StageRunState, WorkflowStage

from .evaluators import PropertyEvaluatorRegistry
from .metrics import ValidationMetrics
from .preparation import prepare_validation_cases
from .protocols import ValidationPreparation
from .reconciliation import (
    ValidationReconciliationOrchestrator,
    ValidationReconciliationResult,
    latest_verified_attempt_directory,
)
from .reports import write_suite_report
from .resolution import resolve_model_dataset
from .suite import ValidationSuiteCoordinator, ValidationSuiteResult
from .targets import resolve_property_target_set


@dataclass(frozen=True, slots=True)
class ValidationStageResult:
    """Typed result of preparation, reconciliation, and optional metrics."""

    preparation: ValidationPreparation
    execution: ValidationReconciliationResult
    metrics: ValidationMetrics | None = None
    stage: WorkflowStage = WorkflowStage.VALIDATE
    suite: ValidationSuiteResult | None = None

    def as_workflow_result(self) -> StageRunResult:
        if self.suite is not None:
            failed = self.suite.execution_status == "failed"
            complete = self.suite.execution_status == "completed"
        else:
            failed = self.execution.any_failed
            complete = self.execution.all_successful and self.metrics is not None
        return StageRunResult(
            stage=self.stage,
            status=(
                StageRunState.FAILED
                if failed
                else StageRunState.COMPLETED
                if complete
                else StageRunState.RUNNING
            ),
            advanced_to=WorkflowStage.COMPLETED if complete else None,
            completed=complete,
            message=(
                "Validation suite failed"
                if failed
                else "Validation suite complete"
                if complete
                else "Validation suite pending"
            ),
        )


class ValidationStage:
    """Resolve explicit identities, prepare cases, and reconcile GPUMD jobs."""

    def __init__(
        self,
        context: StageContext | None = None,
        *,
        project_dir: Path | None = None,
        model_run_id: str | None = None,
        dataset_id: str | None = None,
        state_store: Any | None = None,
        backend: StaticPredictionBackend | Any | None = None,
        scheduler: Scheduler | None = None,
        orchestrator: ValidationReconciliationOrchestrator | None = None,
        executor: TrackedScientificJobExecutor | None = None,
        evaluators: PropertyEvaluatorRegistry | None = None,
        max_concurrent: int | None = None,
        max_attempts: int = 1,
    ) -> None:
        self.context = context
        self.project_dir = None if project_dir is None else Path(project_dir)
        self.model_run_id = model_run_id
        self.dataset_id = dataset_id
        self.state_store = state_store
        self.backend = backend
        self.scheduler = scheduler
        self.orchestrator = orchestrator
        self.executor = executor
        self.evaluators = evaluators
        self.max_concurrent = max_concurrent
        self.max_attempts = max_attempts

    def _active_context(self, context: StageContext | None) -> StageContext | None:
        return context or self.context

    def _identities(self, context: StageContext | None) -> tuple[Path, str, str | None, Any]:
        active = self._active_context(context)
        project_dir = self.project_dir or (None if active is None else active.project_dir)
        if project_dir is None:
            raise StateError("ValidationStage requires a project directory")
        state_store = self.state_store or (None if active is None else active.state_store)
        if state_store is None:
            raise StateError("ValidationStage requires the authoritative StateStore")
        config = None if active is None else active.config
        configured_model = (
            None
            if config is None
            else getattr(getattr(config, "validation", None), "model_run_id", None)
        )
        options = {} if active is None else dict(active.options)
        model_run_id = self.model_run_id or options.get("model_run_id") or configured_model
        if not isinstance(model_run_id, str) or not model_run_id.strip():
            raise StateError("Validation requires an explicit model_run_id")
        dataset_id = self.dataset_id or options.get("dataset_id")
        if dataset_id is not None and (not isinstance(dataset_id, str) or not dataset_id.strip()):
            raise StateError("Validation dataset_id must be a non-empty string when supplied")
        return Path(project_dir), model_run_id, dataset_id, state_store

    def _backend(self, context: StageContext | None) -> Any:
        if self.backend is not None:
            return self.backend
        active = self._active_context(context)
        config = None if active is None else active.config
        command = "gpumd" if config is None else getattr(config.hpc, "gpumd_command", "gpumd")
        return GpumdBackend(shlex.split(command))

    def prepare(self, context: StageContext | None = None) -> ValidationPreparation:
        project_dir, model_run_id, dataset_id, state_store = self._identities(context)
        backend = self._backend(context)
        if not callable(getattr(backend, "prepare_inputs", None)):
            raise StateError("Validation backend must implement prepare_inputs")
        return prepare_validation_cases(
            project_dir,
            model_run_id,
            dataset_id=dataset_id,
            state_store=state_store,
            backend=backend,
        )

    def parse_completed(
        self,
        preparation: ValidationPreparation,
        context: StageContext | None = None,
    ) -> tuple[StaticPrediction, ...]:
        project_dir, model_run_id, dataset_id, state_store = self._identities(context)
        resolved = resolve_model_dataset(
            project_dir,
            model_run_id,
            dataset_id=dataset_id or preparation.dataset_id,
            state_store=state_store,
        )
        backend = self._backend(context)
        predictions: list[StaticPrediction] = []
        for case in preparation.cases:
            request = case.static_prediction_request(resolved.model_run)
            attempt_directory = latest_verified_attempt_directory(state_store, case)
            output_path = attempt_directory / "out.xyz"
            parser = getattr(backend, "parse_prediction", None)
            if callable(parser):
                parse = cast(Callable[..., StaticPrediction], parser)
                predictions.append(parse(request, output_path))
                continue
            raise StateError("Validation backend must implement parse_prediction")
        return tuple(predictions)

    def _resources(self, context: StageContext | None) -> JobResources | None:
        active = self._active_context(context)
        config = None if active is None else active.config
        if config is None:
            return None
        return JobResources(
            nodes=int(config.slurm.gpumd_nodes),
            gpus_per_node=int(config.slurm.gpumd_gpus),
            mpi_ranks=max(1, int(config.slurm.gpumd_gpus)),
            walltime=config.slurm.gpumd_walltime,
            account=config.slurm.account,
            partition=config.slurm.validation_partition,
        )

    def run(self, context: StageContext | None = None) -> ValidationStageResult:
        active = self._active_context(context)
        project_dir, model_run_id, dataset_id, state_store = self._identities(active)
        backend = self._backend(active)
        resolved = resolve_model_dataset(
            project_dir,
            model_run_id,
            dataset_id=dataset_id,
            state_store=state_store,
        )
        config = None if active is None else active.config
        registry = JobRegistry()
        target_set = None
        if config is not None and getattr(config, "validation", None) is not None:
            validation_config = config.validation
            if validation_config.target_set_path is not None:
                if active is None:
                    raise StateError(
                        "physical validation targets require an active project context"
                    )
                target_set = resolve_property_target_set(
                    project_dir,
                    validation_config,
                    registry,
                    project_name=active.project_name,
                    structures_path=config.paths.structures_path,
                    state_store=state_store,
                    model=resolved,
                )
        preparation = prepare_validation_cases(
            project_dir,
            model_run_id,
            dataset_id=resolved.dataset_id,
            state_store=state_store,
            backend=backend,
        )
        raw_command = getattr(backend, "command", ("gpumd",))
        command = (
            tuple(shlex.split(raw_command)) if isinstance(raw_command, str) else tuple(raw_command)
        )
        protocol_hashes = {
            preparation.protocol_key: preparation.protocol_sha256,
        }
        if target_set is not None:
            for target in target_set.targets:
                protocol_hashes[target.protocol_key.canonical] = target.protocol_sha256
                if target.target.quantity.startswith("elastic_") or target.target.quantity == (
                    "melting_temperature"
                ):
                    relaxation_key = relaxation_key_for_phase(target.target.phase)
                    protocol_hashes[relaxation_key.canonical] = registry.definition_hash(
                        relaxation_key
                    )
        validation_run = ValidationRunIdentity(
            resolved.model_run_id,
            resolved.dataset_id,
            {
                "suite_schema": "nepflow.validation_suite.v1",
                "target_set_id": None if target_set is None else target_set.target_set_id,
                "static_case_ids": [case.case_id for case in preparation.cases],
                "backend_command": list(command),
                "protocol_hashes": dict(sorted(protocol_hashes.items())),
                "property_inputs": []
                if target_set is None
                else [
                    {
                        "property_id": item.target.property_id,
                        "seed_structure_id": item.seed_structure_id,
                        "generated_sha256": item.structure_sha256,
                    }
                    for item in target_set.targets
                ],
            },
        )
        if self.orchestrator is not None:
            orchestrator = self.orchestrator
            if orchestrator.validation_run_id != validation_run.validation_run_id:
                raise StateError(
                    "static orchestrator identity differs from validation suite identity"
                )
        else:
            scheduler = self.scheduler
            if scheduler is None:
                raise StateError("ValidationStage requires an injected scheduler for execution")
            orchestrator = ValidationReconciliationOrchestrator(
                validation_run=validation_run,
                model=resolved.model_run,
                cases=preparation.cases,
                state_store=state_store,
                scheduler=scheduler,
                backend=backend,
                max_concurrent=self.max_concurrent or self._max_concurrent(active),
                max_attempts=self.max_attempts,
                resources=self._resources(active) or JobResources(),
                job_name_prefix=f"nf_validation_{active.project_name}_" if active else None,
                site_prologue=(
                    load_site_environment_prologue(project_dir) if active is not None else ()
                ),
            )
        self.orchestrator = orchestrator
        executor = self.executor or orchestrator.executor
        if self.evaluators is None:
            from nepflow.mlip.gpumd.property_evaluators import (
                default_gpumd_property_evaluators,
            )

            evaluators = PropertyEvaluatorRegistry(
                default_gpumd_property_evaluators(
                    backend=backend,
                    registry=registry,
                    resources=self._resources(active) or JobResources(),
                    site_prologue=(
                        load_site_environment_prologue(project_dir) if active is not None else ()
                    ),
                    max_attempts=self.max_attempts,
                )
            )
        else:
            evaluators = self.evaluators
        suite_coordinator = ValidationSuiteCoordinator(
            model=resolved.model_run,
            static_preparation=preparation,
            target_set=target_set,
            static_orchestrator=orchestrator,
            executor=executor,
            evaluators=evaluators,
            state_store=state_store,
            max_concurrent=self.max_concurrent or self._max_concurrent(active),
        )
        persistent = bool(
            active is not None
            and not active.local_mode
            and config is not None
            and getattr(config.slurm, "enabled", False)
        )
        poll_interval = 0 if config is None else int(config.slurm.poll_interval)
        slurm_deadline = None if active is None else active.slurm_deadline
        if persistent:
            suite = suite_coordinator.reconcile_until_terminal(
                poll_interval_seconds=poll_interval,
                slurm_deadline=slurm_deadline,
            )
        else:
            suite = suite_coordinator.reconcile_once()
        execution = suite_coordinator.last_static_execution
        if execution is None:
            raise StateError("validation suite did not project static execution")
        metrics = suite.static_metrics
        if metrics is not None:
            self._persist_metrics(state_store, execution.validation_run_id, metrics)
        report_directory = (
            project_dir / "validation" / resolved.model_run_id / suite.validation_run_id
        )
        report_path, csv_path = write_suite_report(suite, report_directory)
        thresholds = {
            record.property_id: (
                None
                if target_set is None
                else next(
                    target.target.gate_max_abs
                    for target in target_set.targets
                    if target.target.property_id == record.property_id
                )
            )
            for record in suite.property_records
        }
        artifact = ValidationArtifactMetadata(
            report=ArtifactIdentity.from_file("validation_suite_report", report_path),
            metrics=None if metrics is None else metrics.to_dict(),
            thresholds=thresholds,
            passed=suite.scientific_passed,
        )
        state_store.upsert_validation_run(
            ValidationRunRecord(
                identity=validation_run,
                artifact=artifact,
                metadata={
                    "suite": suite.to_dict(),
                    "report_path": str(report_path),
                    "csv_path": str(csv_path),
                },
            ),
            status=suite.execution_status,
        )
        return ValidationStageResult(
            preparation=preparation,
            execution=execution,
            metrics=metrics,
            suite=suite,
        )

    @staticmethod
    def _max_concurrent(context: StageContext | None) -> int:
        config = None if context is None else context.config
        return 1 if config is None else int(config.slurm.max_concurrent)

    @staticmethod
    def _persist_metrics(
        state_store: Any, validation_run_id: str, metrics: ValidationMetrics
    ) -> None:
        recorder = getattr(state_store, "record_validation_result", None)
        if not callable(recorder):
            return
        for name, value in metrics.to_dict().items():
            if value is None:
                continue
            recorder(
                validation_run_id,
                f"static:{name}",
                metric_name=name,
                observed_value=float(value),
                passed=None,
            )


__all__ = ["ValidationStage", "ValidationStageResult"]
