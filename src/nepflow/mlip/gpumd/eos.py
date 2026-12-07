"""GPUMD cohesive-energy curve adapter with strict grid validation."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from nepflow.domain.models import ModelRunRecord
from nepflow.errors import MlipError
from nepflow.io.hashing import sha256_file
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

from .lattice import (
    _backend_identity,
    _model_potential,
    _read_structure,
    _validate_structure,
    _working_directory,
)


_KEY = JobKey("gpumd", "equation_of_state", "v1")


@dataclass(frozen=True, slots=True)
class EquationOfStateCurve:
    """The measured cohesive curve, without an EOS fit or inferred minimum."""

    scientific_job_run_id: str
    scale_factors: tuple[float, ...]
    volume_per_atom_angstrom3: tuple[float, ...]
    energy_per_atom_ev: tuple[float, ...]
    source_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.scientific_job_run_id, str)
            or not self.scientific_job_run_id.strip()
        ):
            raise MlipError("EOS scientific_job_run_id must be nonblank")
        scales = tuple(float(value) for value in self.scale_factors)
        volumes = tuple(float(value) for value in self.volume_per_atom_angstrom3)
        energies = tuple(float(value) for value in self.energy_per_atom_ev)
        if not scales or len(scales) != len(volumes) or len(scales) != len(energies):
            raise MlipError("EOS curve arrays must be nonempty and have equal lengths")
        if any(not math.isfinite(value) for value in (*scales, *volumes, *energies)):
            raise MlipError("EOS curve values must be finite")
        if any(right <= left for left, right in zip(scales, scales[1:])):
            raise MlipError("EOS scale factors must be strictly increasing")
        if any(value <= 0.0 for value in volumes):
            raise MlipError("EOS volumes must be positive")
        if not isinstance(self.source_sha256, Mapping) or not self.source_sha256:
            raise MlipError("EOS source_sha256 must be nonempty")
        hashes = dict(self.source_sha256)
        if any(
            not isinstance(name, str)
            or not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
            for name, value in hashes.items()
        ):
            raise MlipError("EOS source_sha256 must contain lowercase SHA-256 digests")
        object.__setattr__(self, "scale_factors", scales)
        object.__setattr__(self, "volume_per_atom_angstrom3", volumes)
        object.__setattr__(self, "energy_per_atom_ev", energies)
        object.__setattr__(self, "source_sha256", MappingProxyType(dict(sorted(hashes.items()))))


def prepare_eos_job(
    model: ModelRunRecord,
    structure_path: Path,
    structure_sha256: str,
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> MaterializedJob:
    """Validate and materialize a fixed-direction GPUMD cohesive scan."""

    structure_path = Path(structure_path)
    if (
        structure_path.is_symlink()
        or not structure_path.is_file()
        or not os.path.isfile(structure_path)
    ):
        raise MlipError(f"EOS structure is not a regular file: {structure_path}")
    actual_structure_sha256 = sha256_file(structure_path, error_type=MlipError)
    if actual_structure_sha256 != structure_sha256:
        raise MlipError("EOS structure SHA-256 does not match the supplied identity")
    atoms = _read_structure(structure_path, "EOS structure")
    _validate_structure(atoms, label="EOS structure")
    potential_path, potential_sha256 = _model_potential(model)
    working_directory = _working_directory(
        structure_path,
        model,
        "equation_of_state_v1",
        structure_sha256,
        registry.definition_hash(_KEY),
    )
    return materialize_job(
        JobRequest(
            key=_KEY,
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


def parse_eos_result(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model: ModelRunRecord,
) -> EquationOfStateCurve:
    """Parse the exact attempt-local cohesive.out into per-atom measurements."""

    if job.key != _KEY or job.model_run_id != model.model_run_id:
        raise MlipError("EOS job identity does not match the requested model/protocol")
    verify_materialized_job(job)
    command = (
        (job.working_directory / "run.in")
        .read_text(encoding="utf-8")
        .splitlines()[1]
        .split()
    )
    if command[0] != "compute_cohesive" or command[3] != "6":
        raise MlipError("unsupported EOS command")
    minimum, maximum = float(command[1]), float(command[2])
    structure = _read_structure(job.working_directory / "model.xyz", "materialized EOS input")
    _cell, volume = _validate_structure(structure, label="materialized EOS input")
    atom_count = len(structure)
    attempt_directory = Path(attempt_directory)
    if (
        attempt_directory.is_symlink()
        or not attempt_directory.is_dir()
        or not os.path.isdir(attempt_directory)
    ):
        raise MlipError(
            f"scientific attempt directory is not a regular directory: {attempt_directory}"
        )
    output_path = attempt_directory / "cohesive.out"
    if output_path.is_symlink() or not output_path.is_file() or not os.path.isfile(output_path):
        raise MlipError(f"GPUMD cohesive output is not a regular file: {output_path}")
    rows: list[tuple[float, float]] = []
    try:
        lines = output_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise MlipError(f"could not read GPUMD cohesive output: {output_path}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2:
            raise MlipError(f"cohesive.out line {line_number} must contain exactly two columns")
        try:
            scale, total_energy = (float(value) for value in fields)
        except ValueError as exc:
            raise MlipError(f"cohesive.out line {line_number} is not numeric") from exc
        if not math.isfinite(scale) or not math.isfinite(total_energy):
            raise MlipError(f"cohesive.out line {line_number} contains a non-finite value")
        rows.append((scale, total_energy))
    expected_count = int(round((maximum - minimum) * 1000.0)) + 1
    if len(rows) != expected_count:
        raise MlipError(f"cohesive.out row count must be exactly {expected_count}")
    scales = tuple(row[0] for row in rows)
    if not math.isclose(scales[0], minimum, rel_tol=0.0, abs_tol=1.0e-9) or not math.isclose(
        scales[-1], maximum, rel_tol=0.0, abs_tol=1.0e-9
    ):
        raise MlipError("cohesive.out endpoints do not match the requested EOS range")
    for left, right in zip(scales, scales[1:]):
        if not math.isclose(right - left, 0.001, rel_tol=0.0, abs_tol=1.0e-9):
            raise MlipError("cohesive.out scale factors are not spaced by 0.001")
    output_sha256 = sha256_file(output_path, error_type=MlipError)
    if output_sha256 is None:
        raise MlipError("could not hash GPUMD cohesive output")
    return EquationOfStateCurve(
        scientific_job_run_id=job.job_run_id,
        scale_factors=scales,
        volume_per_atom_angstrom3=tuple(volume * scale**3 / atom_count for scale in scales),
        energy_per_atom_ev=tuple(row[1] / atom_count for row in rows),
        source_sha256={
            "model.xyz": job.input_sha256["model_xyz"],
            "nep.txt": job.input_sha256["nep_txt"],
            "cohesive.out": output_sha256,
        },
    )


__all__ = ["EquationOfStateCurve", "parse_eos_result", "prepare_eos_job"]
