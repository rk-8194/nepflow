"""Validation-suite adapters for the existing GPUMD property jobs."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from nepflow.domain.models import ModelRunRecord
from nepflow.errors import MlipError, StateError
from nepflow.hpc.resources import JobResources
from nepflow.hpc.scientific_jobs import (
    ScientificExecutionSpec,
    ScientificJobEvidence,
    ScientificJobStatus,
)
from nepflow.io.hashing import sha256_file
from nepflow.job_library import JobRegistry, MaterializedJob
from nepflow.mlip.gpumd.elastic import parse_elastic_result, prepare_elastic_job
from nepflow.mlip.gpumd.lattice import (
    LatticeMeasurement,
    is_relaxation_key,
    parse_lattice_result,
    parse_relaxation_result,
    prepare_lattice_job,
    prepare_relaxation_job,
)
from nepflow.mlip.gpumd.melting import (
    build_melting_driver_command,
    parse_melting_result,
    prepare_melting_job,
)
from nepflow.mlip.gpumd.melting_auto import (
    build_automatic_melting_driver_command,
    parse_automatic_melting_result,
    prepare_automatic_melting_job,
)
from nepflow.stages.validation.evaluators import (
    PreparedPropertyJob,
    PropertyEvaluator,
    PropertyPreparation,
)
from nepflow.stages.validation.targets import ResolvedPropertyTarget


def _hash_outputs(job: MaterializedJob, attempt_directory: Path) -> ScientificJobEvidence:
    output_hashes: dict[str, str] = {}
    for output in job.expected_outputs:
        path = attempt_directory / output.relative_path
        if not path.is_file() or path.is_symlink():
            if output.required:
                raise MlipError(f"required property output is missing: {path}")
            continue
        digest = sha256_file(path, error_type=MlipError)
        if digest is None:
            raise MlipError(f"could not hash property output: {path}")
        output_hashes[output.name] = digest
    return ScientificJobEvidence(
        output_sha256=output_hashes,
        metadata={
            "job_run_id": job.job_run_id,
            "protocol_key": job.key.canonical,
            "protocol_sha256": job.definition_sha256,
        },
    )


class _BaseGpumdEvaluator(PropertyEvaluator):
    def __init__(
        self,
        *,
        backend: Any,
        registry: JobRegistry,
        resources: JobResources,
        site_prologue: tuple[str, ...],
        max_attempts: int,
    ) -> None:
        self.backend = backend
        self.registry = registry
        self.resources = resources
        self.site_prologue = tuple(site_prologue)
        self.max_attempts = max_attempts

    def _execution(
        self, job: MaterializedJob, *, checkpoint_filename: str | None = None
    ) -> ScientificExecutionSpec:
        command = getattr(self.backend, "command", None)
        if isinstance(command, str) or not command:
            raise StateError("GPUMD property backend does not expose argv")
        return ScientificExecutionSpec(
            job=job,
            command=tuple(str(token) for token in command),
            resources=self.resources,
            site_prologue=self.site_prologue,
            max_attempts=self.max_attempts,
            checkpoint_filename=checkpoint_filename,
        )

    def verify(
        self,
        job: MaterializedJob,
        attempt_directory: Path,
        *,
        model: ModelRunRecord,
        targets: tuple[ResolvedPropertyTarget, ...],
    ) -> ScientificJobEvidence:
        raise NotImplementedError

    def prepare(
        self,
        model: ModelRunRecord,
        target: ResolvedPropertyTarget,
        *,
        completed_jobs: Mapping[str, ScientificJobStatus],
    ) -> PropertyPreparation:
        raise NotImplementedError

    def parse(
        self,
        job: MaterializedJob,
        attempt_directory: Path,
        *,
        model: ModelRunRecord,
        targets: tuple[ResolvedPropertyTarget, ...],
    ) -> tuple[Any, ...] | None:
        raise NotImplementedError


class GpumdLatticeEvaluator(_BaseGpumdEvaluator):
    protocol_key = "gpumd:equilibrium_lattice:v1"
    supported_quantities = frozenset({"lattice_a", "lattice_b", "lattice_c"})

    def prepare(self, model, target, *, completed_jobs):
        job = prepare_lattice_job(model, target, backend=self.backend, registry=self.registry)
        return PropertyPreparation(
            prerequisite_jobs=(),
            measurement_job=PreparedPropertyJob(
                (target.target.property_id,), job, self._execution(job), ()
            ),
        )

    def parse(self, job, attempt_directory, *, model, targets):
        return tuple(
            parse_lattice_result(job, attempt_directory, model=model, target=target)[1]
            for target in targets
        )

    def verify(self, job, attempt_directory, *, model, targets):
        for target in targets:
            parse_lattice_result(job, attempt_directory, model=model, target=target)
        return _hash_outputs(job, attempt_directory)


class GpumdElasticEvaluator(_BaseGpumdEvaluator):
    protocol_key = "gpumd:elastic_constants:v1"
    supported_quantities = frozenset({"elastic_c11", "elastic_c12", "elastic_c44"})

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._equilibrium: dict[str, tuple[MaterializedJob, LatticeMeasurement]] = {}

    def prepare(self, model, target, *, completed_jobs):
        relaxation = prepare_relaxation_job(
            model,
            target.structure_path,
            target.structure_sha256,
            backend=self.backend,
            registry=self.registry,
        )
        prerequisite = PreparedPropertyJob(
            (target.target.property_id,), relaxation, self._execution(relaxation), ()
        )
        status = completed_jobs.get(relaxation.job_run_id)
        if status is None or status.status != "completed":
            return PropertyPreparation(
                prerequisite_jobs=(prerequisite,),
                measurement_job=None,
                blocked_reason="equilibrium relaxation is not verified complete",
            )
        equilibrium = parse_relaxation_result(relaxation, status.attempt_directory, model=model)
        self._equilibrium[relaxation.job_run_id] = (relaxation, equilibrium)
        elastic = prepare_elastic_job(
            model,
            target,
            equilibrium,
            status.attempt_directory / "relaxed.xyz",
            backend=self.backend,
            registry=self.registry,
        )
        self._equilibrium[elastic.job_run_id] = (relaxation, equilibrium)
        return PropertyPreparation(
            prerequisite_jobs=(prerequisite,),
            measurement_job=PreparedPropertyJob(
                (target.target.property_id,),
                elastic,
                self._execution(elastic),
                (relaxation.job_run_id,),
            ),
        )

    def parse(self, job, attempt_directory, *, model, targets):
        equilibrium_pair = self._equilibrium.get(job.job_run_id)
        if equilibrium_pair is None:
            raise StateError("elastic parser lacks the verified equilibrium prerequisite")
        equilibrium = equilibrium_pair[1]
        return tuple(
            parse_elastic_result(
                job,
                attempt_directory,
                model=model,
                target=target,
                equilibrium=equilibrium,
            )[1]
            for target in targets
        )

    def verify(self, job, attempt_directory, *, model, targets):
        if is_relaxation_key(job.key):
            parse_relaxation_result(job, attempt_directory, model=model)
            return _hash_outputs(job, attempt_directory)
        self.parse(job, attempt_directory, model=model, targets=targets)
        return _hash_outputs(job, attempt_directory)


class GpumdHcpLatticeEvaluator(GpumdLatticeEvaluator):
    protocol_key = "gpumd:equilibrium_lattice_hcp:v1"


class GpumdHcpElasticEvaluator(GpumdElasticEvaluator):
    protocol_key = "gpumd:elastic_constants_hcp:v1"
    supported_quantities = frozenset(
        {
            "elastic_c11",
            "elastic_c12",
            "elastic_c13",
            "elastic_c33",
            "elastic_c44",
        }
    )


class GpumdMeltingEvaluator(_BaseGpumdEvaluator):
    protocol_key = "gpumd:two_phase_melting:v1"
    supported_quantities = frozenset({"melting_temperature"})

    def prepare(self, model, target, *, completed_jobs):
        job = prepare_melting_job(model, target, backend=self.backend, registry=self.registry)
        command = build_melting_driver_command(
            job,
            gpumd_command=tuple(self.backend.command),
            python_executable=sys.executable,
        )
        execution = ScientificExecutionSpec(
            job=job,
            command=command,
            resources=self.resources,
            site_prologue=self.site_prologue,
            max_attempts=self.max_attempts,
            checkpoint_filename="melting_checkpoint.json",
        )
        return PropertyPreparation(
            prerequisite_jobs=(),
            measurement_job=PreparedPropertyJob((target.target.property_id,), job, execution, ()),
        )

    def parse(self, job, attempt_directory, *, model, targets):
        _result, observation = parse_melting_result(
            job, attempt_directory, model_run_id=model.model_run_id
        )
        if observation is None:
            return None
        return tuple(
            replace(observation, property_id=target.target.property_id) for target in targets
        )

    def verify(self, job, attempt_directory, *, model, targets):
        self.parse(job, attempt_directory, model=model, targets=targets)
        return _hash_outputs(job, attempt_directory)


class GpumdAutomaticMeltingEvaluator(_BaseGpumdEvaluator):
    protocol_key = "gpumd:two_phase_melting:v2"
    supported_quantities = frozenset({"melting_temperature"})

    def prepare(self, model, target, *, completed_jobs):
        relaxation = prepare_relaxation_job(
            model,
            target.structure_path,
            target.structure_sha256,
            backend=self.backend,
            registry=self.registry,
        )
        prerequisite = PreparedPropertyJob(
            (target.target.property_id,), relaxation, self._execution(relaxation), ()
        )
        status = completed_jobs.get(relaxation.job_run_id)
        if status is None or status.status != "completed":
            return PropertyPreparation(
                prerequisite_jobs=(prerequisite,),
                measurement_job=None,
                blocked_reason="equilibrium relaxation is not verified complete",
            )
        equilibrium = parse_relaxation_result(relaxation, status.attempt_directory, model=model)
        job = prepare_automatic_melting_job(
            model,
            target,
            equilibrium,
            status.attempt_directory / "relaxed.xyz",
            backend=self.backend,
            registry=self.registry,
        )
        execution = ScientificExecutionSpec(
            job=job,
            command=build_automatic_melting_driver_command(
                job,
                gpumd_command=tuple(self.backend.command),
                python_executable=sys.executable,
            ),
            resources=self.resources,
            site_prologue=self.site_prologue,
            max_attempts=self.max_attempts,
            checkpoint_filename="melting_checkpoint.json",
        )
        return PropertyPreparation(
            prerequisite_jobs=(prerequisite,),
            measurement_job=PreparedPropertyJob(
                (target.target.property_id,), job, execution, (relaxation.job_run_id,)
            ),
        )

    def parse(self, job, attempt_directory, *, model, targets):
        _result, observation = parse_automatic_melting_result(
            job, attempt_directory, model_run_id=model.model_run_id
        )
        if observation is None:
            return None
        return tuple(
            replace(observation, property_id=target.target.property_id) for target in targets
        )

    def verify(self, job, attempt_directory, *, model, targets):
        if is_relaxation_key(job.key):
            parse_relaxation_result(job, attempt_directory, model=model)
            return _hash_outputs(job, attempt_directory)
        self.parse(job, attempt_directory, model=model, targets=targets)
        return _hash_outputs(job, attempt_directory)


def default_gpumd_property_evaluators(
    *,
    backend: Any,
    registry: JobRegistry,
    resources: JobResources,
    site_prologue: tuple[str, ...],
    max_attempts: int,
) -> tuple[PropertyEvaluator, ...]:
    common = {
        "backend": backend,
        "registry": registry,
        "resources": resources,
        "site_prologue": site_prologue,
        "max_attempts": max_attempts,
    }
    return (
        GpumdLatticeEvaluator(**common),
        GpumdElasticEvaluator(**common),
        GpumdHcpLatticeEvaluator(**common),
        GpumdHcpElasticEvaluator(**common),
        GpumdAutomaticMeltingEvaluator(**common),
        GpumdMeltingEvaluator(**common),
    )


__all__ = [
    "GpumdElasticEvaluator",
    "GpumdHcpElasticEvaluator",
    "GpumdHcpLatticeEvaluator",
    "GpumdLatticeEvaluator",
    "GpumdAutomaticMeltingEvaluator",
    "GpumdMeltingEvaluator",
    "default_gpumd_property_evaluators",
]
