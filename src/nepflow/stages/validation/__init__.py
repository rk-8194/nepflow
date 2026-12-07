"""Canonical validation identity, case, and backend preparation boundary."""

from .metrics import (
    PairedValidationCase,
    ValidationMetrics,
    calculate_metrics,
    calculate_validation_metrics,
    pair_prediction,
    pair_prediction_to_reference,
)
from .preparation import (
    calculate_cell_replicates_for_cutoff,
    cell_perpendicular_heights_angstrom,
    prepare_validation_cases,
)
from .protocols import (
    VALIDATION_CASE_SCHEMA,
    VALIDATION_PREPARATION_SCHEMA,
    ValidationCase,
    ValidationCaseSpec,
    ValidationPreparation,
    ValidationReference,
)
from .reconciliation import (
    ValidationAttempt,
    ValidationCampaign,
    ValidationCaseExecution,
    ValidationExecutionRecord,
    ValidationReconciler,
    ValidationReconciliationOrchestrator,
    ValidationReconciliationResult,
)
from .resolution import ResolvedModelDataset, resolve_model_dataset
from .targets import (
    ResolvedPropertyTarget,
    ResolvedPropertyTargetSet,
    load_property_target_set,
    resolve_property_target_set,
)
from .stage import ValidationStage, ValidationStageResult

__all__ = [
    "VALIDATION_CASE_SCHEMA",
    "VALIDATION_PREPARATION_SCHEMA",
    "ResolvedModelDataset",
    "ValidationCaseSpec",
    "ValidationCase",
    "ValidationPreparation",
    "ValidationReference",
    "ValidationStage",
    "ValidationStageResult",
    "PairedValidationCase",
    "ValidationMetrics",
    "calculate_metrics",
    "calculate_validation_metrics",
    "pair_prediction",
    "pair_prediction_to_reference",
    "ValidationAttempt",
    "ValidationCampaign",
    "ValidationCaseExecution",
    "ValidationExecutionRecord",
    "ValidationReconciler",
    "ValidationReconciliationOrchestrator",
    "ValidationReconciliationResult",
    "calculate_cell_replicates_for_cutoff",
    "cell_perpendicular_heights_angstrom",
    "prepare_validation_cases",
    "resolve_model_dataset",
    "ResolvedPropertyTarget",
    "ResolvedPropertyTargetSet",
    "load_property_target_set",
    "resolve_property_target_set",
]
