"""Deterministic derived reports for one validation suite."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from nepflow.io.atomic import atomic_write_text

from .suite import ValidationSuiteResult


def suite_report_payload(result: ValidationSuiteResult) -> dict[str, Any]:
    payload = {
        "schema_version": "nepflow.validation_suite_report.v1",
        "validation_run_id": result.validation_run_id,
        "model_run_id": result.model_run_id,
        "dataset_id": result.dataset_id,
        "target_set_id": result.target_set_id,
        "execution_status": result.execution_status,
        "scientific_passed": result.scientific_passed,
        "static_metrics": None
        if result.static_metrics is None
        else result.static_metrics.to_dict(),
        "properties": [record.to_dict() for record in result.property_records],
    }
    if result.property_metadata:
        payload["property_metadata"] = {
            property_id: dict(metadata)
            for property_id, metadata in sorted(result.property_metadata.items())
        }
    return payload


def write_suite_report(result: ValidationSuiteResult, directory: Path) -> tuple[Path, Path]:
    """Write the JSON and CSV projections in deterministic property order."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = suite_report_payload(result)
    json_path = directory / "validation_suite.json"
    atomic_write_text(
        json_path,
        json.dumps(payload, sort_keys=True, indent=2, separators=(",", ": ")) + "\n",
        encoding="utf-8",
    )
    stream = io.StringIO()
    metadata_columns = (
        "element",
        "phase",
        "reference_value",
        "effective_policy_version",
        "seed_structure_id",
        "seed_artifact_sha256",
        "seed_frame_index",
        "csv_provenance",
        "csv_sha256",
    )
    columns = (
        ("property_id", *metadata_columns) if result.property_metadata else ("property_id",)
    ) + (
        "status",
        "observed",
        "reference",
        "unit",
        "tolerance",
        "signed_residual",
        "normalized_residual",
        "within_tolerance",
        "hard_gate",
        "gate_max_abs",
        "gate_passed",
        "weight",
        "family_id",
        "scientific_job_run_id",
        "attempt_id",
        "failure_reason",
    )
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for record in result.property_records:
        residual = record.residual
        metadata = result.property_metadata.get(record.property_id, {})
        row = {
            "property_id": record.property_id,
            "status": record.status,
            "observed": None if record.observation is None else record.observation.value,
            "reference": None if residual is None else residual.reference,
            "unit": None if residual is None else residual.unit,
            "tolerance": None if residual is None else residual.tolerance,
            "signed_residual": None if residual is None else residual.signed_residual,
            "normalized_residual": None if residual is None else residual.normalized_residual,
            "within_tolerance": None if residual is None else residual.within_tolerance,
            "hard_gate": None if residual is None else residual.hard_gate,
            "gate_max_abs": None if residual is None else residual.gate_max_abs,
            "gate_passed": None if residual is None else residual.gate_passed,
            "weight": None if residual is None else residual.weight,
            "family_id": None if residual is None else residual.family_id,
            "scientific_job_run_id": record.scientific_job_run_id,
            "attempt_id": record.attempt_id,
            "failure_reason": record.failure_reason,
        }
        if result.property_metadata:
            row.update({column: metadata.get(column) for column in metadata_columns})
        writer.writerow(row)
    csv_path = directory / "validation_suite.csv"
    atomic_write_text(csv_path, stream.getvalue(), encoding="utf-8")
    return json_path, csv_path


__all__ = ["suite_report_payload", "write_suite_report"]
