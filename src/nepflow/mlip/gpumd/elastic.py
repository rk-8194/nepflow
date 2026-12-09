"""GPUMD native zero-temperature elastic-constant adapter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from nepflow.domain.identities import canonical_structure_text
from nepflow.domain.models import ModelRunRecord
from nepflow.domain.properties import PropertyObservation
from nepflow.domain.units import VOIGT_COMPONENT_ORDER
from nepflow.errors import ConfigurationError, MlipError
from nepflow.io.hashing import sha256_file, sha256_text
from nepflow.io.json import read_json_object
from nepflow.job_library import (
    JobInputBinding,
    JobKey,
    JobRegistry,
    JobRequest,
    MaterializedJob,
    materialize_job,
    verify_materialized_job,
)
from nepflow.mlip.gpumd.backend import GpumdBackend
from nepflow.mlip.gpumd.lattice import (
    LatticeMeasurement,
    _backend_identity,
    _last_frame,
    _model_potential,
    _read_structure,
    _reference_metadata,
    _require_attempt_directory,
    _validate_composition,
    _validate_structure,
    _working_directory,
    prepare_relaxation_job,
)

if TYPE_CHECKING:
    from nepflow.stages.validation.targets import ResolvedPropertyTarget


_KEY = JobKey("gpumd", "elastic_constants", "v1")
_HCP_KEY = JobKey("gpumd", "elastic_constants_hcp", "v1")
_CUBIC_QUANTITIES = frozenset({"elastic_c11", "elastic_c12", "elastic_c44"})
_HCP_QUANTITIES = _CUBIC_QUANTITIES | {"elastic_c13", "elastic_c33"}
_CUBIC_PHASES = frozenset({"bcc", "fcc", "cubic"})
_HEADER = "# Elastic Constants Matrix (GPa):"
_SHA256_LENGTH = 64


@dataclass(frozen=True, slots=True)
class ElasticMeasurement:
    """Unmodified native GPUMD elastic tensor and its provenance."""

    model_run_id: str
    scientific_job_run_id: str
    equilibrium_job_run_id: str
    equilibrium_output_sha256: str
    strain: float
    tensor_gpa: np.ndarray
    voigt_order: tuple[str, ...]
    symmetry_deviation_gpa: float
    output_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "model_run_id",
            "scientific_job_run_id",
            "equilibrium_job_run_id",
            "equilibrium_output_sha256",
            "output_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise MlipError(f"elastic measurement {name} must be nonblank")
        for name in ("equilibrium_output_sha256", "output_sha256"):
            value = getattr(self, name)
            if len(value) != _SHA256_LENGTH or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise MlipError(f"elastic measurement {name} must be a lowercase SHA-256 digest")
        strain = float(self.strain)
        if not math.isfinite(strain) or not 0.0 < strain <= 0.1:
            raise MlipError("elastic measurement strain must be finite, positive, and at most 0.1")
        object.__setattr__(self, "strain", strain)
        tensor = np.asarray(self.tensor_gpa, dtype=float)
        if tensor.shape != (6, 6) or not np.isfinite(tensor).all():
            raise MlipError("elastic measurement tensor must be a finite 6x6 matrix")
        tensor = np.array(tensor, dtype=float, copy=True)
        tensor.setflags(write=False)
        object.__setattr__(self, "tensor_gpa", tensor)
        order = tuple(self.voigt_order)
        if order != VOIGT_COMPONENT_ORDER:
            raise MlipError("elastic measurement uses an unsupported Voigt component order")
        object.__setattr__(self, "voigt_order", order)
        deviation = float(self.symmetry_deviation_gpa)
        if not math.isfinite(deviation) or deviation < 0.0:
            raise MlipError("elastic measurement symmetry deviation must be finite and nonnegative")
        object.__setattr__(self, "symmetry_deviation_gpa", deviation)


def elastic_key_for_phase(phase: str) -> JobKey:
    """Return the exact native elastic-tensor protocol for a crystal phase."""

    if phase in {"bcc", "fcc"}:
        return _KEY
    if phase == "hcp":
        return _HCP_KEY
    raise ConfigurationError(f"unsupported elastic phase: {phase}")


def _quantities_for_phase(phase: str) -> frozenset[str]:
    if phase in {"bcc", "fcc"}:
        return _CUBIC_QUANTITIES
    if phase == "hcp":
        return _HCP_QUANTITIES
    raise ConfigurationError(f"unsupported elastic phase: {phase}")


def _validate_target(target: ResolvedPropertyTarget, registry: JobRegistry) -> None:
    key = elastic_key_for_phase(target.target.phase)
    if target.protocol_key != key or target.protocol_sha256 != registry.definition_hash(key):
        raise ConfigurationError(f"elastic target does not use {key.canonical}")
    if target.target.quantity not in _quantities_for_phase(target.target.phase):
        raise ConfigurationError(
            f"elastic target quantity {target.target.quantity!r} is unsupported for "
            f"{target.target.phase}"
        )
    if target.target.temperature_K != 0.0 or target.target.pressure_GPa != 0.0:
        raise ConfigurationError("elastic targets must be at 0 K and 0 GPa")


def _validate_equilibrium_source(
    model: ModelRunRecord,
    target: ResolvedPropertyTarget,
    equilibrium: LatticeMeasurement,
    equilibrium_path: Path,
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> None:
    if equilibrium.model_run_id != model.model_run_id:
        raise MlipError("elasticity requires an equilibrium measurement for the requested model")

    initial = _read_structure(target.structure_path, "elastic target structure")
    _validate_structure(initial, label="elastic target structure")
    _validate_composition(initial, target)
    phase, repeats = _reference_metadata(initial)
    if phase != target.target.phase:
        raise ConfigurationError("elastic target phase differs from reference structure")

    relaxation = prepare_relaxation_job(
        model,
        target.structure_path,
        target.structure_sha256,
        backend=backend,
        registry=registry,
    )
    if relaxation.job_run_id != equilibrium.scientific_job_run_id:
        raise MlipError(
            "elastic prerequisite is not the verified completed relaxation for the "
            "same structure, model, and equilibrium-lattice definition"
        )

    equilibrium_path = Path(equilibrium_path)
    if equilibrium_path.is_symlink() or not equilibrium_path.is_file():
        raise MlipError(f"equilibrium relaxed output is not a regular file: {equilibrium_path}")
    actual_output_sha256 = sha256_file(equilibrium_path, error_type=MlipError)
    if actual_output_sha256 != equilibrium.output_sha256:
        raise MlipError("equilibrium relaxed output SHA-256 does not match its measurement")

    relaxed = _last_frame(equilibrium_path)
    relaxed_cell, _volume = _validate_structure(relaxed, label="equilibrium relaxed structure")
    if relaxed.get_chemical_symbols() != initial.get_chemical_symbols() or tuple(
        bool(value) for value in relaxed.pbc
    ) != tuple(bool(value) for value in initial.pbc):
        raise MlipError("equilibrium relaxed output species or periodicity is incompatible")
    _validate_composition(relaxed, target)
    relaxed_structure_sha256 = sha256_text(canonical_structure_text(relaxed))
    if relaxed_structure_sha256 != equilibrium.final_structure_sha256:
        raise MlipError("equilibrium relaxed output structure hash differs from its measurement")
    if not np.allclose(
        relaxed_cell,
        equilibrium.final_cell_angstrom,
        rtol=0.0,
        atol=1.0e-7,
    ):
        raise MlipError("equilibrium relaxed output cell differs from its measurement")
    if phase in _CUBIC_PHASES and any(repeat < 1 for repeat in repeats):
        raise MlipError("equilibrium reference prototype metadata is invalid")


def prepare_elastic_job(
    model: ModelRunRecord,
    target: ResolvedPropertyTarget,
    equilibrium: LatticeMeasurement,
    equilibrium_path: Path,
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> MaterializedJob:
    """Materialize one native elastic job from a verified relaxed structure."""

    _validate_target(target, registry)
    _validate_equilibrium_source(
        model,
        target,
        equilibrium,
        equilibrium_path,
        backend=backend,
        registry=registry,
    )
    relaxed_path = Path(equilibrium_path)
    potential_path, potential_sha256 = _model_potential(model)
    key = elastic_key_for_phase(target.target.phase)
    definition_sha256 = registry.definition_hash(key)
    working_directory = _working_directory(
        relaxed_path,
        model,
        f"{key.protocol}_{key.version}",
        equilibrium.output_sha256,
        definition_sha256,
    )
    return materialize_job(
        JobRequest(
            key=key,
            working_directory=working_directory,
            parameters={},
            inputs=(
                JobInputBinding("model_xyz", relaxed_path, equilibrium.output_sha256),
                JobInputBinding("nep_txt", potential_path, potential_sha256),
            ),
            backend_identity=_backend_identity(backend),
            model_run_id=model.model_run_id,
        ),
        registry=registry,
    )


def _read_strain(job: MaterializedJob) -> float:
    try:
        lines = (job.working_directory / "run.in").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise MlipError("could not read the verified elastic run.in") from exc
    if lines != ["potential nep.txt", "compute_elastic 0.001"]:
        raise MlipError("elastic run.in does not match the native v1 protocol")
    fields = lines[1].split()
    try:
        strain = float(fields[1])
    except ValueError as exc:
        raise MlipError("elastic run.in strain is not numeric") from exc
    if not math.isfinite(strain) or not 0.0 < strain <= 0.1:
        raise MlipError("elastic run.in strain is outside GPUMD's supported range")
    return strain


def _read_tolerance(job: MaterializedJob) -> float:
    settings = read_json_object(job.working_directory / "analysis.json", error_type=MlipError)
    value = settings.get("symmetry_tolerance_GPa")
    if isinstance(value, bool):
        raise MlipError("elastic symmetry tolerance is not numeric")
    try:
        tolerance = float(value)
    except (TypeError, ValueError) as exc:
        raise MlipError("elastic symmetry tolerance is not numeric") from exc
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise MlipError("elastic symmetry tolerance must be finite and nonnegative")
    return tolerance


def _parse_tensor(path: Path) -> tuple[np.ndarray, str]:
    # GPUMD's native elastic tensor uses (xx, yy, zz, yz, xz, xy), so the
    # shear components remain in the domain order without engineering-shear conversion.
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise MlipError(f"could not read GPUMD elastic output: {path}") from exc
    if not lines or lines[0] != _HEADER:
        raise MlipError("GPUMD elastic output is missing the declared v1 header")
    if len(lines) != 7:
        raise MlipError("GPUMD elastic output must contain exactly six tensor rows")
    rows: list[list[float]] = []
    for row_number, line in enumerate(lines[1:], start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            raise MlipError(f"GPUMD elastic tensor row {row_number} is incomplete")
        fields = line.split()
        if len(fields) != 6:
            raise MlipError(f"GPUMD elastic tensor row {row_number} must have six columns")
        try:
            row = [float(field) for field in fields]
        except ValueError as exc:
            raise MlipError(f"GPUMD elastic tensor row {row_number} is not numeric") from exc
        if not np.isfinite(row).all():
            raise MlipError(f"GPUMD elastic tensor row {row_number} is non-finite")
        rows.append(row)
    output_sha256 = sha256_file(path, error_type=MlipError)
    if output_sha256 is None:  # pragma: no cover - required file
        raise MlipError("could not hash GPUMD elastic output")
    return np.asarray(rows, dtype=float), output_sha256


def _check_cubic_tensor(tensor: np.ndarray, tolerance: float) -> tuple[float, float, float]:
    groups = (
        ((0, 0), (1, 1), (2, 2)),
        ((0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)),
        ((3, 3), (4, 4), (5, 5)),
    )
    means = tuple(
        float(np.mean([tensor[row, column] for row, column in group])) for group in groups
    )
    for group, mean in zip(groups, means):
        if any(abs(tensor[row, column] - mean) > tolerance for row, column in group):
            raise MlipError("cubic elastic tensor symmetry-equivalent components disagree")
    allowed = {entry for group in groups for entry in group}
    if any(
        (row, column) not in allowed and abs(tensor[row, column]) > tolerance
        for row in range(6)
        for column in range(6)
    ):
        raise MlipError("cubic elastic tensor contains a forbidden coupling")
    return means


def _check_hcp_tensor(tensor: np.ndarray, tolerance: float) -> dict[str, float]:
    symmetric = (tensor + tensor.T) / 2.0
    c11 = float((symmetric[0, 0] + symmetric[1, 1]) / 2.0)
    c12 = float(symmetric[0, 1])
    c13 = float((symmetric[0, 2] + symmetric[1, 2]) / 2.0)
    c33 = float(symmetric[2, 2])
    c44 = float((symmetric[3, 3] + symmetric[4, 4]) / 2.0)
    c66 = (c11 - c12) / 2.0
    expected = np.array(
        [
            [c11, c12, c13, 0, 0, 0],
            [c12, c11, c13, 0, 0, 0],
            [c13, c13, c33, 0, 0, 0],
            [0, 0, 0, c44, 0, 0],
            [0, 0, 0, 0, c44, 0],
            [0, 0, 0, 0, 0, c66],
        ],
        dtype=float,
    )
    if float(np.max(np.abs(tensor - expected))) > tolerance:
        raise MlipError("hcp elastic tensor violates hexagonal symmetry")
    return {
        "elastic_c11": c11,
        "elastic_c12": c12,
        "elastic_c13": c13,
        "elastic_c33": c33,
        "elastic_c44": c44,
    }


def parse_elastic_result(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model: ModelRunRecord,
    target: ResolvedPropertyTarget,
    equilibrium: LatticeMeasurement,
) -> tuple[ElasticMeasurement, PropertyObservation]:
    """Parse one verified native GPUMD 6x6 elastic tensor."""

    key = elastic_key_for_phase(target.target.phase)
    if job.key != key or job.model_run_id != model.model_run_id:
        raise MlipError("elastic job identity does not match the requested model/protocol")
    if target.protocol_key != key or target.protocol_sha256 != job.definition_sha256:
        raise MlipError("elastic target and materialized job protocol identities differ")
    if target.target.quantity not in _quantities_for_phase(target.target.phase):
        raise MlipError(
            f"elastic target quantity {target.target.quantity!r} is unsupported for "
            f"{target.target.phase}"
        )
    if target.target.temperature_K != 0.0 or target.target.pressure_GPa != 0.0:
        raise MlipError("elastic observations require 0 K and 0 GPa")
    if equilibrium.model_run_id != model.model_run_id:
        raise MlipError("elastic observation equilibrium model differs from requested model")
    initial = _read_structure(target.structure_path, "elastic target structure")
    _validate_structure(initial, label="elastic target structure")
    _validate_composition(initial, target)
    phase, _repeats = _reference_metadata(initial)
    if phase != target.target.phase:
        raise MlipError("elastic target phase differs from reference structure")
    if job.input_sha256.get("model_xyz") != equilibrium.output_sha256:
        raise MlipError("elastic job input is not the measured relaxed equilibrium output")
    verify_materialized_job(job)
    strain = _read_strain(job)
    tolerance = _read_tolerance(job)
    attempt_directory = _require_attempt_directory(Path(attempt_directory))
    output_path = attempt_directory / "elastic.out"
    if output_path.is_symlink() or not output_path.is_file():
        raise MlipError(f"GPUMD elastic output is not a regular file: {output_path}")
    tensor, output_sha256 = _parse_tensor(output_path)
    materialized_relaxed = _read_structure(
        job.working_directory / "model.xyz", "materialized elastic structure"
    )
    _validate_structure(materialized_relaxed, label="materialized elastic structure")
    if (
        materialized_relaxed.get_chemical_symbols() != initial.get_chemical_symbols()
        or tuple(bool(value) for value in materialized_relaxed.pbc)
        != tuple(bool(value) for value in initial.pbc)
        or sha256_text(canonical_structure_text(materialized_relaxed))
        != equilibrium.final_structure_sha256
    ):
        raise MlipError("materialized elastic structure is not the verified equilibrium structure")
    symmetry_deviation = float(np.max(np.abs(tensor - tensor.T)))
    if symmetry_deviation > tolerance:
        raise MlipError("GPUMD elastic tensor violates major symmetry")

    if target.target.phase in _CUBIC_PHASES:
        means = _check_cubic_tensor(tensor, tolerance)
        quantity_value = {
            "elastic_c11": means[0],
            "elastic_c12": means[1],
            "elastic_c44": means[2],
        }[target.target.quantity]
    elif target.target.phase == "hcp":
        quantity_value = _check_hcp_tensor(tensor, tolerance)[target.target.quantity]
    else:
        raise MlipError(f"unsupported elastic phase: {target.target.phase}")

    measurement = ElasticMeasurement(
        model_run_id=model.model_run_id,
        scientific_job_run_id=job.job_run_id,
        equilibrium_job_run_id=equilibrium.scientific_job_run_id,
        equilibrium_output_sha256=equilibrium.output_sha256,
        strain=strain,
        tensor_gpa=tensor,
        voigt_order=VOIGT_COMPONENT_ORDER,
        symmetry_deviation_gpa=symmetry_deviation,
        output_sha256=output_sha256,
    )
    observation = PropertyObservation(
        property_id=target.target.property_id,
        quantity=target.target.quantity,
        model_run_id=model.model_run_id,
        scientific_job_run_id=job.job_run_id,
        value=quantity_value,
        unit="GPa",
        protocol_key=job.key.canonical,
        protocol_sha256=job.definition_sha256,
        conditions={
            "temperature_K": 0.0,
            "pressure_GPa": 0.0,
            "strain": strain,
            "phase": target.target.phase,
            "voigt_order": ",".join(VOIGT_COMPONENT_ORDER),
            "symmetry_deviation_GPa": symmetry_deviation,
            "equilibrium_job_run_id": equilibrium.scientific_job_run_id,
        },
        source_sha256={
            "elastic.out": output_sha256,
            "relaxed.xyz": equilibrium.output_sha256,
            "model.xyz": job.input_sha256["model_xyz"],
            "nep.txt": job.input_sha256["nep_txt"],
        },
    )
    return measurement, observation


__all__ = [
    "ElasticMeasurement",
    "elastic_key_for_phase",
    "parse_elastic_result",
    "prepare_elastic_job",
]
