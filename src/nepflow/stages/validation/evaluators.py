"""Typed dispatch contracts for validation property evaluators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from nepflow.domain.models import ModelRunRecord
from nepflow.domain.properties import PropertyObservation
from nepflow.errors import ValidationError
from nepflow.hpc.scientific_jobs import (
    ScientificExecutionSpec,
    ScientificJobEvidence,
    ScientificJobStatus,
)
from nepflow.job_library import MaterializedJob

if TYPE_CHECKING:
    from .targets import ResolvedPropertyTarget


@dataclass(frozen=True, slots=True)
class PreparedPropertyJob:
    target_ids: tuple[str, ...]
    job: MaterializedJob
    execution: ScientificExecutionSpec
    prerequisite_job_run_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PropertyPreparation:
    prerequisite_jobs: tuple[PreparedPropertyJob, ...]
    measurement_job: PreparedPropertyJob | None
    blocked_reason: str | None = None

    def __post_init__(self) -> None:
        prerequisites = tuple(self.prerequisite_jobs)
        if not all(isinstance(item, PreparedPropertyJob) for item in prerequisites):
            raise ValidationError("property prerequisites must be prepared property jobs")
        object.__setattr__(self, "prerequisite_jobs", prerequisites)
        if self.measurement_job is None and not self.blocked_reason:
            raise ValidationError("a blocked property preparation requires a reason")
        if self.measurement_job is not None and self.blocked_reason is not None:
            raise ValidationError("a measurable property preparation cannot be blocked")


class PropertyEvaluator(Protocol):
    protocol_key: str
    supported_quantities: frozenset[str]

    def prepare(
        self,
        model: ModelRunRecord,
        target: ResolvedPropertyTarget,
        *,
        completed_jobs: Mapping[str, ScientificJobStatus],
    ) -> PropertyPreparation: ...

    def parse(
        self,
        job: MaterializedJob,
        attempt_directory: Path,
        *,
        model: ModelRunRecord,
        targets: tuple[ResolvedPropertyTarget, ...],
    ) -> tuple[PropertyObservation, ...] | None: ...

    def verify(
        self,
        job: MaterializedJob,
        attempt_directory: Path,
        *,
        model: ModelRunRecord,
        targets: tuple[ResolvedPropertyTarget, ...],
    ) -> ScientificJobEvidence: ...


class PropertyEvaluatorRegistry:
    """Resolve one registered typed evaluator for each protocol/quantity pair."""

    def __init__(self, evaluators: tuple[PropertyEvaluator, ...] = ()) -> None:
        self._evaluators: dict[str, PropertyEvaluator] = {}
        for evaluator in evaluators:
            self.register(evaluator)

    def register(self, evaluator: PropertyEvaluator) -> None:
        key = getattr(evaluator, "protocol_key", None)
        quantities = getattr(evaluator, "supported_quantities", None)
        if not isinstance(key, str) or not key.strip() or not isinstance(quantities, frozenset):
            raise ValidationError("property evaluator has an invalid dispatch contract")
        if key in self._evaluators:
            raise ValidationError(f"duplicate property evaluator registration: {key}")
        self._evaluators[key] = evaluator

    def resolve(self, protocol_key: str, quantity: str) -> PropertyEvaluator:
        evaluator = self._evaluators.get(protocol_key)
        if evaluator is None:
            raise ValidationError(f"no property evaluator is registered for {protocol_key}")
        if quantity not in evaluator.supported_quantities:
            raise ValidationError(f"property evaluator {protocol_key} does not support {quantity}")
        return evaluator


__all__ = [
    "PreparedPropertyJob",
    "PropertyEvaluator",
    "PropertyEvaluatorRegistry",
    "PropertyPreparation",
]
