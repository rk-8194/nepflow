"""GPUMD zero-temperature, zero-pressure lattice-relaxation adapter."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read as ase_read

from nepflow.domain.identities import canonical_structure_text
from nepflow.domain.models import ModelRunRecord
from nepflow.domain.properties import PropertyObservation
from nepflow.domain.units import stress_ev_per_angstrom3_to_gpa, stress_from_virial
from nepflow.errors import ConfigurationError, MlipError
from nepflow.io.hashing import sha256_file, sha256_text
from nepflow.io.json import canonical_json_bytes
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
from nepflow.mlip.nep.artifacts import parse_nep_cutoff_angstrom
from nepflow.stages.validation.preparation import cell_perpendicular_heights_angstrom
from nepflow.stages.validation.targets import ResolvedPropertyTarget


_KEY = JobKey("gpumd", "equilibrium_lattice", "v1")
_PARAMETER_NAMES = (
    "force_tolerance",
    "max_steps",
    "hydrostatic_strain",
    "repeat_x",
    "repeat_y",
    "repeat_z",
    "stress_tolerance_GPa",
    "max_volume_change_fraction",
    "max_atom_displacement_A",
    "symmetry_tolerance",
)
_LATTICE_QUANTITIES = {"lattice_a": 0, "lattice_b": 1, "lattice_c": 2}
_SHA256_LENGTH = 64


@dataclass(frozen=True, slots=True)
class LatticeMeasurement:
    """Measured evidence from one completed GPUMD relaxation."""

    model_run_id: str
    scientific_job_run_id: str
    final_cell_angstrom: np.ndarray
    conventional_lengths_angstrom: tuple[float, float, float]
    final_energy_ev: float
    max_force_ev_per_angstrom: float
    max_abs_stress_GPa: float
    final_structure_sha256: str
    output_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "model_run_id",
            "scientific_job_run_id",
            "final_structure_sha256",
            "output_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise MlipError(f"lattice measurement {name} must be nonblank")
        for name in ("final_structure_sha256", "output_sha256"):
            value = getattr(self, name)
            if len(value) != _SHA256_LENGTH or any(
                char not in "0123456789abcdef" for char in value
            ):
                raise MlipError(f"lattice measurement {name} must be a lowercase SHA-256 digest")
        cell = np.asarray(self.final_cell_angstrom, dtype=float)
        if cell.shape != (3, 3) or not np.isfinite(cell).all():
            raise MlipError("lattice measurement cell must be a finite 3x3 matrix")
        if abs(float(np.linalg.det(cell))) <= 0.0:
            raise MlipError("lattice measurement cell must be nonsingular")
        cell = np.array(cell, dtype=float, copy=True)
        cell.setflags(write=False)
        object.__setattr__(self, "final_cell_angstrom", cell)
        lengths = tuple(float(value) for value in self.conventional_lengths_angstrom)
        if len(lengths) != 3 or any(not math.isfinite(value) or value <= 0.0 for value in lengths):
            raise MlipError("conventional lattice lengths must be finite and positive")
        object.__setattr__(self, "conventional_lengths_angstrom", lengths)
        for name in ("final_energy_ev", "max_force_ev_per_angstrom", "max_abs_stress_GPa"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or (name != "final_energy_ev" and value < 0.0):
                raise MlipError(f"lattice measurement {name} must be finite and valid")
            object.__setattr__(self, name, value)


def _backend_identity(backend: GpumdBackend) -> str:
    return "gpumd-executable:" + canonical_json_bytes(
        list(backend.executable_identity)
    ).decode("utf-8")


def _require_regular_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file() or not os.path.isfile(path):
        raise MlipError(f"{label} is not a regular file: {path}")
    return path


def _model_potential(model: ModelRunRecord) -> tuple[Path, str]:
    if model.artifact is None or not model.artifact.model.path:
        raise MlipError("GPUMD lattice preparation requires a model artifact")
    artifact = model.artifact.model
    path = _require_regular_file(Path(artifact.path), "model artifact")
    actual = sha256_file(path, error_type=MlipError)
    if actual != artifact.sha256:
        raise MlipError("model artifact SHA-256 does not match the authoritative identity")
    return path, artifact.sha256


def _read_structure(path: Path, label: str) -> Atoms:
    _require_regular_file(path, label)
    try:
        atoms = ase_read(str(path), index=0, format="extxyz")
    except Exception as exc:
        raise MlipError(f"Could not parse {label}: {path}") from exc
    if not isinstance(atoms, Atoms):
        raise MlipError(f"{label} is not one ASE structure: {path}")
    return atoms


def _validate_structure(atoms: Atoms, *, label: str) -> tuple[np.ndarray, float]:
    if len(atoms) == 0:
        raise ConfigurationError(f"{label} must not be empty")
    cell = np.asarray(atoms.cell.array, dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ConfigurationError(f"{label} cell must be a finite 3x3 matrix")
    volume = abs(float(np.linalg.det(cell)))
    if not math.isfinite(volume) or volume <= 0.0:
        raise ConfigurationError(f"{label} cell must be positive and nonsingular")
    positions = np.asarray(atoms.positions, dtype=float)
    if positions.shape != (len(atoms), 3) or not np.isfinite(positions).all():
        raise ConfigurationError(f"{label} positions are invalid")
    if not all(bool(value) for value in atoms.pbc):
        raise ConfigurationError(f"{label} must be periodic along all three axes")
    return cell, volume


def _validate_composition(atoms: Atoms, target: ResolvedPropertyTarget) -> None:
    expected = dict(target.target.composition)
    actual_counts: dict[str, int] = {}
    for symbol in atoms.get_chemical_symbols():
        actual_counts[symbol] = actual_counts.get(symbol, 0) + 1
    total = float(len(atoms))
    actual = {symbol: count / total for symbol, count in actual_counts.items()}
    if set(actual) != set(expected) or any(
        abs(actual.get(symbol, 0.0) - fraction) > 1.0e-8
        for symbol, fraction in expected.items()
    ):
        raise ConfigurationError(
            f"structure composition does not match {target.target.property_id}"
        )


def _validated_parameters(
    values: Mapping[str, str | int | float | bool],
) -> dict[str, str | int | float | bool]:
    if not isinstance(values, Mapping):
        raise ConfigurationError("lattice scientific parameters must be a mapping")
    metadata_phase = values.get("phase")
    if metadata_phase is not None and (
        not isinstance(metadata_phase, str) or not metadata_phase.strip()
    ):
        raise ConfigurationError("phase metadata must be a nonblank string")
    protocol_values = dict(values)
    protocol_values.pop("phase", None)
    unknown = set(protocol_values) - set(_PARAMETER_NAMES)
    missing = set(_PARAMETER_NAMES) - set(protocol_values)
    if unknown:
        raise ConfigurationError(f"unknown lattice scientific parameters: {sorted(unknown)!r}")
    if missing:
        raise ConfigurationError(f"missing lattice scientific parameters: {sorted(missing)!r}")
    result: dict[str, str | int | float | bool] = {}
    for name in _PARAMETER_NAMES:
        value = protocol_values[name]
        if name in {"max_steps", "repeat_x", "repeat_y", "repeat_z", "hydrostatic_strain"}:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigurationError(f"{name} must be an integer")
            result[name] = int(value)
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigurationError(f"{name} must be numeric")
            result[name] = float(value)
    if float(result["force_tolerance"]) <= 0.0:
        raise ConfigurationError("force_tolerance must be positive")
    if int(result["max_steps"]) <= 0:
        raise ConfigurationError("max_steps must be positive")
    if int(result["hydrostatic_strain"]) not in (0, 1):
        raise ConfigurationError("hydrostatic_strain must be 0 or 1")
    if any(int(result[name]) <= 0 for name in ("repeat_x", "repeat_y", "repeat_z")):
        raise ConfigurationError("lattice repeats must be positive")
    for name in ("stress_tolerance_GPa", "max_atom_displacement_A", "symmetry_tolerance"):
        if not math.isfinite(float(result[name])) or float(result[name]) <= 0.0:
            raise ConfigurationError(f"{name} must be finite and positive")
    fraction = float(result["max_volume_change_fraction"])
    if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ConfigurationError("max_volume_change_fraction must be finite and in (0, 1)")
    return result


def _validate_cutoff(cell: np.ndarray, potential_path: Path) -> None:
    try:
        cutoff = parse_nep_cutoff_angstrom(potential_path)
        heights = cell_perpendicular_heights_angstrom(cell)
    except Exception as exc:
        raise ConfigurationError(
            "could not validate the NEP cutoff against the lattice cell"
        ) from exc
    if np.any(heights <= 2.0 * cutoff):
        raise ConfigurationError(
            "lattice cell periodic thickness is insufficient for the NEP cutoff"
        )


def _working_directory(structure_path: Path, model: ModelRunRecord, protocol: str) -> Path:
    return structure_path.parent / ".nepflow" / model.model_run_id / protocol


def prepare_relaxation_job(
    model: ModelRunRecord,
    structure_path: Path,
    structure_sha256: str,
    scientific_parameters: Mapping[str, str | int | float | bool],
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> MaterializedJob:
    """Validate and materialize the canonical equilibrium-lattice job."""

    parameters = _validated_parameters(scientific_parameters)
    structure_path = _require_regular_file(Path(structure_path), "lattice structure")
    actual_structure_sha256 = sha256_file(structure_path, error_type=MlipError)
    if actual_structure_sha256 != structure_sha256:
        raise MlipError("lattice structure SHA-256 does not match the supplied identity")
    atoms = _read_structure(structure_path, "lattice structure")
    cell, _volume = _validate_structure(atoms, label="lattice structure")
    potential_path, potential_sha256 = _model_potential(model)
    _validate_cutoff(cell, potential_path)
    key = _KEY
    if registry.resolve(key).key != key:
        raise ConfigurationError(
            "equilibrium lattice protocol registry returned the wrong definition"
        )
    working_directory = _working_directory(structure_path, model, "equilibrium_lattice_v1")
    return materialize_job(
        JobRequest(
            key=key,
            working_directory=working_directory,
            parameters=parameters,
            inputs=(
                JobInputBinding("model_xyz", structure_path, structure_sha256),
                JobInputBinding("nep_txt", potential_path, potential_sha256),
            ),
            backend_identity=_backend_identity(backend),
            model_run_id=model.model_run_id,
        ),
        registry=registry,
    )


def _last_frame(path: Path) -> Atoms:
    _require_regular_file(path, "GPUMD relaxed output")
    try:
        frames = ase_read(str(path), index=":", format="extxyz")
    except Exception as exc:
        raise MlipError(f"could not parse GPUMD relaxed output: {path}") from exc
    if isinstance(frames, Atoms):
        return frames
    if not frames:
        raise MlipError("GPUMD relaxed output contains no frames")
    return frames[-1]


def _require_attempt_directory(path: Path) -> Path:
    if path.is_symlink() or not path.is_dir() or not os.path.isdir(path):
        raise MlipError(f"scientific attempt directory is not a regular directory: {path}")
    return path


def _finite_energy(atoms: Atoms) -> float:
    try:
        value = float(atoms.get_potential_energy())
    except Exception as exc:
        raise MlipError("GPUMD relaxed output is missing a readable total energy") from exc
    if not math.isfinite(value):
        raise MlipError("GPUMD relaxed output energy is not finite")
    return value


def _forces(atoms: Atoms) -> np.ndarray:
    value = atoms.arrays.get("force", atoms.arrays.get("forces"))
    if value is None:
        raise MlipError("GPUMD relaxed output is missing per-atom forces")
    try:
        forces = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MlipError("GPUMD relaxed output forces are not numeric") from exc
    if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
        raise MlipError("GPUMD relaxed output forces must be finite with shape (N, 3)")
    return forces


def _tensor(value: object, label: str) -> np.ndarray:
    try:
        tensor = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MlipError(f"GPUMD relaxed output {label} is not numeric") from exc
    if tensor.shape == (9,):
        tensor = tensor.reshape(3, 3)
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        raise MlipError(f"GPUMD relaxed output {label} must be a finite 3x3 tensor")
    return tensor


def _virial_or_stress(atoms: Atoms, volume: float) -> np.ndarray:
    if "virial" in atoms.arrays:
        try:
            value = np.asarray(atoms.arrays["virial"], dtype=float)
        except (TypeError, ValueError) as exc:
            raise MlipError("GPUMD relaxed output virial is not numeric") from exc
        if value.shape == (len(atoms), 9):
            virial = value.reshape(len(atoms), 3, 3).sum(axis=0)
        elif value.shape == (len(atoms), 3, 3):
            virial = value.sum(axis=0)
        else:
            raise MlipError("GPUMD relaxed output virial must contain one 3x3 tensor per atom")
        if not np.isfinite(virial).all():
            raise MlipError("GPUMD relaxed output virial is not finite")
        return stress_ev_per_angstrom3_to_gpa(stress_from_virial(virial, volume))
    if "virial" in atoms.info:
        virial = _tensor(atoms.info["virial"], "virial")
        return stress_ev_per_angstrom3_to_gpa(stress_from_virial(virial, volume))
    if "stress" in atoms.info:
        try:
            stress = np.asarray(atoms.info["stress"], dtype=float)
        except (TypeError, ValueError) as exc:
            raise MlipError("GPUMD relaxed output stress is not numeric") from exc
        if stress.shape == (6,):
            xx, yy, zz, yz, xz, xy = stress
            stress = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=float)
        return stress_ev_per_angstrom3_to_gpa(_tensor(stress, "stress"))
    raise MlipError("GPUMD relaxed output is missing virial/stress evidence")


def _minimum_image_displacement(initial: Atoms, final: Atoms) -> float:
    initial_cell = np.asarray(initial.cell.array, dtype=float)
    final_cell = np.asarray(final.cell.array, dtype=float)
    initial_fractional = np.asarray(initial.positions, dtype=float) @ np.linalg.inv(initial_cell)
    final_fractional = np.asarray(final.positions, dtype=float) @ np.linalg.inv(final_cell)
    unused = set(range(len(initial)))
    maximum = 0.0
    initial_symbols = initial.get_chemical_symbols()
    final_symbols = final.get_chemical_symbols()
    for index, symbol in enumerate(final_symbols):
        candidates = [item for item in unused if initial_symbols[item] == symbol]
        if not candidates:
            raise MlipError("GPUMD relaxed output species cannot be matched to the input")
        distances = []
        for candidate in candidates:
            delta = final_fractional[index] - initial_fractional[candidate]
            delta -= np.rint(delta)
            distances.append((float(np.linalg.norm(delta @ initial_cell)), candidate))
        distance, candidate = min(distances)
        maximum = max(maximum, distance)
        unused.remove(candidate)
    if unused:
        raise MlipError("GPUMD relaxed output contains an unmatched input atom")
    return maximum


def _validate_cubic_cell(cell: np.ndarray, tolerance: float, phase: str) -> None:
    if phase not in {"bcc", "fcc"}:
        return
    lengths = np.linalg.norm(cell, axis=1)
    if np.max(lengths) <= 0.0 or (np.max(lengths) - np.min(lengths)) / np.mean(lengths) > tolerance:
        raise MlipError(f"relaxed {phase} cell is not cubic within symmetry_tolerance")
    for first, second in ((0, 1), (0, 2), (1, 2)):
        cosine = float(np.dot(cell[first], cell[second]) / (lengths[first] * lengths[second]))
        if abs(cosine) > tolerance:
            raise MlipError(f"relaxed {phase} cell angles exceed symmetry_tolerance")


def _parse_relaxation(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model: ModelRunRecord,
    scientific_parameters: Mapping[str, str | int | float | bool],
) -> tuple[LatticeMeasurement, Atoms, dict[str, str | int | float | bool]]:
    if job.key != _KEY or job.model_run_id != model.model_run_id:
        raise MlipError("lattice job identity does not match the requested model/protocol")
    verify_materialized_job(job)
    parameters = _validated_parameters(scientific_parameters)
    initial = _read_structure(job.working_directory / "model.xyz", "materialized lattice input")
    initial_cell, initial_volume = _validate_structure(initial, label="materialized lattice input")
    attempt_directory = _require_attempt_directory(Path(attempt_directory))
    relaxed_path = attempt_directory / "relaxed.xyz"
    relaxed = _last_frame(relaxed_path)
    relaxed_cell, relaxed_volume = _validate_structure(relaxed, label="relaxed structure")
    if (
        len(relaxed) != len(initial)
        or relaxed.get_chemical_symbols() != initial.get_chemical_symbols()
    ):
        raise MlipError("GPUMD relaxed output atom count/species do not match the input")
    if tuple(bool(value) for value in relaxed.pbc) != tuple(bool(value) for value in initial.pbc):
        raise MlipError("GPUMD relaxed output periodic-boundary flags do not match the input")
    energy = _finite_energy(relaxed)
    forces = _forces(relaxed)
    max_force = float(np.max(np.abs(forces)))
    stress_gpa = _virial_or_stress(relaxed, relaxed_volume)
    max_stress = float(np.max(np.abs(stress_gpa)))
    if max_force > float(parameters["force_tolerance"]):
        raise MlipError("GPUMD lattice relaxation did not meet force_tolerance")
    if max_stress > float(parameters["stress_tolerance_GPa"]):
        raise MlipError("GPUMD lattice relaxation did not meet stress_tolerance_GPa")
    relative_volume_change = abs(relaxed_volume - initial_volume) / initial_volume
    if relative_volume_change > float(parameters["max_volume_change_fraction"]):
        raise MlipError("GPUMD lattice relaxation exceeded max_volume_change_fraction")
    max_displacement = _minimum_image_displacement(initial, relaxed)
    if max_displacement > float(parameters["max_atom_displacement_A"]):
        raise MlipError("GPUMD lattice relaxation exceeded max_atom_displacement_A")
    phase = scientific_parameters.get("phase")
    if phase is not None:
        _validate_cubic_cell(relaxed_cell, float(parameters["symmetry_tolerance"]), str(phase))
    repeats = tuple(int(parameters[name]) for name in ("repeat_x", "repeat_y", "repeat_z"))
    conventional_lengths = tuple(
        float(np.linalg.norm(relaxed_cell[index])) / repeats[index] for index in range(3)
    )
    output_sha256 = sha256_file(relaxed_path, error_type=MlipError)
    if output_sha256 is None:
        raise MlipError("could not hash GPUMD relaxed output")
    final_structure_sha256 = sha256_text(canonical_structure_text(relaxed))
    measurement = LatticeMeasurement(
        model_run_id=model.model_run_id,
        scientific_job_run_id=job.job_run_id,
        final_cell_angstrom=relaxed_cell,
        conventional_lengths_angstrom=conventional_lengths,
        final_energy_ev=energy,
        max_force_ev_per_angstrom=max_force,
        max_abs_stress_GPa=max_stress,
        final_structure_sha256=final_structure_sha256,
        output_sha256=output_sha256,
    )
    return measurement, relaxed, parameters


def parse_relaxation_result(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model: ModelRunRecord,
    scientific_parameters: Mapping[str, str | int | float | bool],
) -> LatticeMeasurement:
    """Parse only the specified completed attempt's relaxed structure."""

    measurement, _relaxed, _parameters = _parse_relaxation(
        job, attempt_directory, model=model, scientific_parameters=scientific_parameters
    )
    return measurement


def prepare_lattice_job(
    model: ModelRunRecord,
    target: ResolvedPropertyTarget,
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> MaterializedJob:
    """Prepare one lattice target using the shared relaxation identity."""

    if target.protocol_key != _KEY or target.protocol_sha256 != registry.definition_hash(_KEY):
        raise ConfigurationError("lattice target does not use gpumd:equilibrium_lattice:v1")
    if target.target.temperature_K != 0.0 or target.target.pressure_GPa != 0.0:
        raise ConfigurationError("equilibrium lattice targets must be at 0 K and 0 GPa")
    if target.target.quantity not in _LATTICE_QUANTITIES:
        raise ConfigurationError("equilibrium lattice target quantity is not a lattice axis")
    atoms = _read_structure(target.structure_path, "lattice target structure")
    cell, _volume = _validate_structure(atoms, label="lattice target structure")
    _validate_composition(atoms, target)
    parameters = dict(target.target.protocol.parameters)
    try:
        normalized = _validated_parameters(parameters)
        _validate_cubic_cell(
            cell,
            float(normalized["symmetry_tolerance"]),
            target.target.phase,
        )
        if target.target.phase in {"bcc", "fcc"} and int(normalized["hydrostatic_strain"]) != 1:
            raise ConfigurationError(
                "bcc/fcc lattice relaxation requires hydrostatic_strain=1"
            )
    except (ConfigurationError, MlipError) as exc:
        raise ConfigurationError("lattice target authored phase/cell is invalid") from exc
    return prepare_relaxation_job(
        model,
        target.structure_path,
        target.structure_sha256,
        parameters,
        backend=backend,
        registry=registry,
    )


def parse_lattice_result(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model: ModelRunRecord,
    target: ResolvedPropertyTarget,
) -> tuple[LatticeMeasurement, PropertyObservation]:
    """Parse a lattice relaxation and attach the exact property observation."""

    if target.protocol_key != _KEY or target.protocol_sha256 != job.definition_sha256:
        raise MlipError("lattice target and materialized job protocol identities differ")
    if target.target.temperature_K != 0.0 or target.target.pressure_GPa != 0.0:
        raise MlipError("equilibrium lattice observations require 0 K and 0 GPa")
    if target.target.quantity not in _LATTICE_QUANTITIES:
        raise MlipError("equilibrium lattice target quantity is not a lattice axis")
    if job.input_sha256.get("model_xyz") != target.structure_sha256:
        raise MlipError("lattice target structure hash differs from the materialized job")
    parameters = dict(target.target.protocol.parameters)
    parameters["phase"] = target.target.phase
    measurement, _relaxed, normalized = _parse_relaxation(
        job, attempt_directory, model=model, scientific_parameters=parameters
    )
    axis = _LATTICE_QUANTITIES[target.target.quantity]
    observation = PropertyObservation(
        property_id=target.target.property_id,
        quantity=target.target.quantity,
        model_run_id=model.model_run_id,
        scientific_job_run_id=job.job_run_id,
        value=measurement.conventional_lengths_angstrom[axis],
        unit="Angstrom",
        protocol_key=job.key.canonical,
        protocol_sha256=job.definition_sha256,
        conditions={
            "temperature_K": 0.0,
            "pressure_GPa": 0.0,
            "repeat_x": int(normalized["repeat_x"]),
            "repeat_y": int(normalized["repeat_y"]),
            "repeat_z": int(normalized["repeat_z"]),
            "force_tolerance": float(normalized["force_tolerance"]),
            "stress_tolerance_GPa": float(normalized["stress_tolerance_GPa"]),
            "max_force_ev_per_angstrom": measurement.max_force_ev_per_angstrom,
            "max_abs_stress_GPa": measurement.max_abs_stress_GPa,
        },
        source_sha256={
            "model.xyz": job.input_sha256["model_xyz"],
            "nep.txt": job.input_sha256["nep_txt"],
            "relaxed.xyz": measurement.output_sha256,
        },
    )
    return measurement, observation


__all__ = [
    "LatticeMeasurement",
    "parse_lattice_result",
    "parse_relaxation_result",
    "prepare_lattice_job",
    "prepare_relaxation_job",
]
