"""Canonical validation identity, case, and backend preparation boundary."""

from .evaluators import (
    PreparedPropertyJob,
    PropertyEvaluator,
    PropertyEvaluatorRegistry,
    PropertyPreparation,
)
from .metrics import (
    PairedValidationCase,
    PropertyResidual,
    ValidationMetrics,
    calculate_metrics,
    calculate_validation_metrics,
    compare_property,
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
from .seeds import SelectedSeed, select_validation_seeds
from .stage import ValidationStage, ValidationStageResult
from .suite import PropertyEvaluationRecord, ValidationSuiteCoordinator, ValidationSuiteResult
from .target_csv import TargetRow, load_target_rows
from .targets import (
    ResolvedPropertyTarget,
    ResolvedPropertyTargetSet,
    load_property_target_set,
    resolve_property_target_set,
)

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
    "PropertyResidual",
    "compare_property",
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
    "TargetRow",
    "load_target_rows",
    "SelectedSeed",
    "select_validation_seeds",
    "resolve_model_dataset",
    "ResolvedPropertyTarget",
    "ResolvedPropertyTargetSet",
    "load_property_target_set",
    "resolve_property_target_set",
    "PreparedPropertyJob",
    "PropertyEvaluator",
    "PropertyEvaluatorRegistry",
    "PropertyPreparation",
    "PropertyEvaluationRecord",
    "ValidationSuiteCoordinator",
    "ValidationSuiteResult",
]
