"""GPUMD zero-temperature, zero-pressure lattice-relaxation adapter.

HCP uses an orthorhombic parent and measured symmetry postconditions because
hydrostatic-only relaxation cannot determine independent basal and axial
lattice parameters.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.io import read as ase_read
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from nepflow.domain.identities import canonical_structure_text
from nepflow.domain.models import ModelRunRecord
from nepflow.domain.properties import PropertyObservation
from nepflow.domain.units import stress_ev_per_angstrom3_to_gpa, stress_from_virial
from nepflow.errors import ConfigurationError, MlipError
from nepflow.io.hashing import sha256_canonical_json, sha256_file, sha256_text
from nepflow.io.json import canonical_json_bytes, loads, read_json_object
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

if TYPE_CHECKING:
    from nepflow.stages.validation.targets import ResolvedPropertyTarget


_KEY = JobKey("gpumd", "equilibrium_lattice", "v1")
_HCP_KEY = JobKey("gpumd", "equilibrium_lattice_hcp", "v1")
_LATTICE_QUANTITIES = {"lattice_a": 0, "lattice_b": 1, "lattice_c": 2}
_SHA256_LENGTH = 64


def relaxation_key_for_phase(phase: str) -> JobKey:
    """Return the versioned equilibrium-relaxation protocol for a phase."""

    if phase in {"bcc", "fcc"}:
        return _KEY
    if phase == "hcp":
        return _HCP_KEY
    raise ConfigurationError(f"unsupported equilibrium phase: {phase}")


def is_relaxation_key(key: JobKey) -> bool:
    """Return whether ``key`` identifies a supported equilibrium relaxation."""

    return key in {_KEY, _HCP_KEY}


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
    return "gpumd-executable:" + canonical_json_bytes(list(backend.executable_identity)).decode(
        "utf-8"
    )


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
        abs(actual.get(symbol, 0.0) - fraction) > 1.0e-8 for symbol, fraction in expected.items()
    ):
        raise ConfigurationError(
            f"structure composition does not match {target.target.property_id}"
        )


def _reference_metadata(atoms: Atoms) -> tuple[str, tuple[int, int, int]]:
    """Read authored conventional-cell metadata, not numerical job controls."""

    phase = atoms.info.get("phase")
    if not isinstance(phase, str) or not phase.strip():
        raise ConfigurationError("lattice structure requires phase metadata")
    repeats: list[int] = []
    for name in ("repeat_x", "repeat_y", "repeat_z"):
        value = atoms.info.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
            raise ConfigurationError(f"lattice structure requires positive integer {name}")
        repeats.append(int(value))
    return phase.strip(), (repeats[0], repeats[1], repeats[2])


def _validate_cutoff(cell: np.ndarray, potential_path: Path) -> None:
    from nepflow.stages.validation.preparation import cell_perpendicular_heights_angstrom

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


def _working_directory(
    structure_path: Path,
    model: ModelRunRecord,
    protocol: str,
    structure_sha256: str,
    definition_sha256: str,
) -> Path:
    identity = sha256_canonical_json(
        {"structure_sha256": structure_sha256, "definition_sha256": definition_sha256}
    )
    return structure_path.parent / ".nepflow" / model.model_run_id / protocol / identity


def prepare_relaxation_job(
    model: ModelRunRecord,
    structure_path: Path,
    structure_sha256: str,
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> MaterializedJob:
    """Validate and materialize the canonical equilibrium-lattice job."""

    structure_path = _require_regular_file(Path(structure_path), "lattice structure")
    actual_structure_sha256 = sha256_file(structure_path, error_type=MlipError)
    if actual_structure_sha256 != structure_sha256:
        raise MlipError("lattice structure SHA-256 does not match the supplied identity")
    atoms = _read_structure(structure_path, "lattice structure")
    cell, _volume = _validate_structure(atoms, label="lattice structure")
    phase, repeats = _reference_metadata(atoms)
    key = relaxation_key_for_phase(phase)
    settings = loads(registry.resource_bytes(key, "analysis.json").decode("utf-8"))
    tolerance = float(settings["symmetry_tolerance"])
    _conventional_lengths(cell, repeats, phase, tolerance)
    potential_path, potential_sha256 = _model_potential(model)
    _validate_cutoff(cell, potential_path)
    if registry.resolve(key).key != key:
        raise ConfigurationError(
            "equilibrium lattice protocol registry returned the wrong definition"
        )
    working_directory = _working_directory(
        structure_path,
        model,
        f"{key.protocol}_{key.version}",
        structure_sha256,
        registry.definition_hash(key),
    )
    return materialize_job(
        JobRequest(
            key=key,
            working_directory=working_directory,
            parameters={},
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


def _validate_cubic_cell(
    cell: np.ndarray, tolerance: float, phase: str, repeats: tuple[int, int, int]
) -> None:
    if phase not in {"bcc", "fcc"}:
        return
    cell = cell / np.asarray(repeats, dtype=float)[:, None]
    lengths = np.linalg.norm(cell, axis=1)
    if np.max(lengths) <= 0.0 or (np.max(lengths) - np.min(lengths)) / np.mean(lengths) > tolerance:
        raise MlipError(f"relaxed {phase} cell is not cubic within symmetry_tolerance")
    for first, second in ((0, 1), (0, 2), (1, 2)):
        cosine = float(np.dot(cell[first], cell[second]) / (lengths[first] * lengths[second]))
        if abs(cosine) > tolerance:
            raise MlipError(f"relaxed {phase} cell angles exceed symmetry_tolerance")


def _conventional_lengths(
    cell: np.ndarray,
    repeats: tuple[int, int, int],
    phase: str,
    tolerance: float,
) -> tuple[float, float, float]:
    """Extract conventional lengths from a validated phase-specific cell.

    HCP relaxation uses an orthorhombic four-site parent so GPUMD may vary the
    basal and axial dimensions independently.  The Cartesian-axis and basal
    symmetry checks are intentional measured postconditions: a result that
    changes phase or orientation is not fitted to a reference lattice value.
    """

    if phase in {"bcc", "fcc"}:
        _validate_cubic_cell(cell, tolerance, phase, repeats)
        a, b, c = np.linalg.norm(cell, axis=1) / np.asarray(repeats)
        return float(a), float(b), float(c)
    if phase != "hcp":
        raise MlipError(f"unsupported lattice phase: {phase}")
    parent = cell / np.asarray(repeats, dtype=float)[:, None]
    lengths = np.linalg.norm(parent, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise MlipError("invalid hcp orthorhombic cell lengths")
    # Native elastic tensor axes must remain x,y,z aligned.
    if not np.allclose(
        parent,
        np.diag(lengths),
        rtol=0.0,
        atol=tolerance * float(np.min(lengths)),
    ):
        raise MlipError("hcp relaxation lost orthorhombic Cartesian axes")
    a_x, a_y, c = lengths[0], lengths[1] / np.sqrt(3.0), lengths[2]
    if abs(a_x - a_y) / ((a_x + a_y) / 2.0) > tolerance:
        raise MlipError("hcp relaxation lost basal symmetry")
    return float((a_x + a_y) / 2), float((a_x + a_y) / 2), float(c)


def _validate_hcp_symmetry(atoms: Atoms, tolerance: float) -> None:
    """Require the relaxed atomic arrangement to retain space group 194."""

    try:
        structure = AseAtomsAdaptor.get_structure(atoms.copy())
        number = SpacegroupAnalyzer(structure, symprec=tolerance).get_space_group_number()
    except Exception as exc:
        raise MlipError("could not determine relaxed hcp space-group symmetry") from exc
    if number != 194:
        raise MlipError("GPUMD relaxation lost hcp space-group symmetry")


def _parse_relaxation(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model: ModelRunRecord,
    expected_phase: str | None = None,
) -> tuple[LatticeMeasurement, tuple[int, int, int]]:
    if not is_relaxation_key(job.key) or job.model_run_id != model.model_run_id:
        raise MlipError("lattice job identity does not match the requested model/protocol")
    verify_materialized_job(job)
    settings = read_json_object(job.working_directory / "analysis.json", error_type=MlipError)
    minimize = (job.working_directory / "run.in").read_text(encoding="utf-8").splitlines()[1]
    force_tolerance = float(minimize.split()[2])
    initial = _read_structure(job.working_directory / "model.xyz", "materialized lattice input")
    initial_cell, initial_volume = _validate_structure(
        initial, label="materialized lattice input"
    )
    phase, repeats = _reference_metadata(initial)
    expected_key = relaxation_key_for_phase(phase)
    if job.key != expected_key:
        raise MlipError("lattice job protocol does not match its materialized phase")
    if expected_phase is not None and phase != expected_phase:
        raise MlipError("lattice target phase differs from materialized structure")
    symmetry_tolerance = float(settings["symmetry_tolerance"])
    initial_lengths = _conventional_lengths(initial_cell, repeats, phase, symmetry_tolerance)
    attempt_directory = _require_attempt_directory(Path(attempt_directory))
    relaxed_path = attempt_directory / "relaxed.xyz"
    relaxed = _last_frame(relaxed_path)
    relaxed_cell, relaxed_volume = _validate_structure(relaxed, label="relaxed structure")
    _validate_cutoff(relaxed_cell, job.working_directory / "nep.txt")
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
    if max_force > force_tolerance:
        raise MlipError("GPUMD lattice relaxation did not meet force_tolerance")
    if max_stress > float(settings["stress_tolerance_GPa"]):
        raise MlipError("GPUMD lattice relaxation did not meet stress_tolerance_GPa")
    relative_volume_change = abs(relaxed_volume - initial_volume) / initial_volume
    if relative_volume_change > float(settings["max_volume_change_fraction"]):
        raise MlipError("GPUMD lattice relaxation exceeded max_volume_change_fraction")
    max_displacement = _minimum_image_displacement(initial, relaxed)
    if max_displacement > float(settings["max_atom_displacement_A"]):
        raise MlipError("GPUMD lattice relaxation exceeded max_atom_displacement_A")
    conventional_lengths = _conventional_lengths(
        relaxed_cell, repeats, phase, symmetry_tolerance
    )
    if phase == "hcp":
        try:
            max_linear_contraction_fraction = float(settings["max_linear_contraction_fraction"])
        except (KeyError, TypeError, ValueError) as exc:
            raise MlipError(
                "HCP relaxation analysis is missing max_linear_contraction_fraction"
            ) from exc
        if (
            not math.isfinite(max_linear_contraction_fraction)
            or not 0.0 <= max_linear_contraction_fraction < 1.0
        ):
            raise MlipError("HCP max_linear_contraction_fraction is invalid")
        if any(
            (initial_length - final_length) / initial_length
            > max_linear_contraction_fraction
            for initial_length, final_length in zip(initial_lengths, conventional_lengths)
        ):
            raise MlipError("GPUMD HCP relaxation exceeded max_linear_contraction_fraction")
        _validate_hcp_symmetry(relaxed, symmetry_tolerance)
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
    return measurement, repeats


def parse_relaxation_result(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model: ModelRunRecord,
) -> LatticeMeasurement:
    """Parse only the specified completed attempt's relaxed structure."""

    measurement, _repeats = _parse_relaxation(job, attempt_directory, model=model)
    return measurement


def prepare_lattice_job(
    model: ModelRunRecord,
    target: ResolvedPropertyTarget,
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> MaterializedJob:
    """Prepare one lattice target using the shared relaxation identity."""

    expected_key = relaxation_key_for_phase(target.target.phase)
    if (
        target.protocol_key != expected_key
        or target.protocol_sha256 != registry.definition_hash(expected_key)
    ):
        raise ConfigurationError(
            f"lattice target does not use {expected_key.canonical}"
        )
    if target.target.temperature_K != 0.0 or target.target.pressure_GPa != 0.0:
        raise ConfigurationError("equilibrium lattice targets must be at 0 K and 0 GPa")
    if target.target.quantity not in _LATTICE_QUANTITIES:
        raise ConfigurationError("equilibrium lattice target quantity is not a lattice axis")
    atoms = _read_structure(target.structure_path, "lattice target structure")
    _validate_structure(atoms, label="lattice target structure")
    _validate_composition(atoms, target)
    phase, _repeats = _reference_metadata(atoms)
    if phase != target.target.phase:
        raise ConfigurationError("lattice target phase differs from reference structure")
    return prepare_relaxation_job(
        model,
        target.structure_path,
        target.structure_sha256,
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

    expected_key = relaxation_key_for_phase(target.target.phase)
    if (
        target.protocol_key != expected_key
        or job.key != expected_key
        or target.protocol_sha256 != job.definition_sha256
    ):
        raise MlipError("lattice target and materialized job protocol identities differ")
    if target.target.temperature_K != 0.0 or target.target.pressure_GPa != 0.0:
        raise MlipError("equilibrium lattice observations require 0 K and 0 GPa")
    if target.target.quantity not in _LATTICE_QUANTITIES:
        raise MlipError("equilibrium lattice target quantity is not a lattice axis")
    if job.input_sha256.get("model_xyz") != target.structure_sha256:
        raise MlipError("lattice target structure hash differs from the materialized job")
    measurement, repeats = _parse_relaxation(
        job, attempt_directory, model=model, expected_phase=target.target.phase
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
            "repeat_x": repeats[0],
            "repeat_y": repeats[1],
            "repeat_z": repeats[2],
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
    "is_relaxation_key",
    "relaxation_key_for_phase",
]
