"""Automatic cubic validation geometry derived from a persisted seed."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
from pathlib import Path

from ase import Atoms
from ase.io import write
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from nepflow.errors import ConfigurationError, StateError
from nepflow.io.atomic import atomic_write_text
from nepflow.io.hashing import sha256_canonical_json, sha256_file
from nepflow.mlip.nep.artifacts import parse_nep_cutoff_angstrom

from .preparation import calculate_cell_replicates_for_cutoff
from .resolution import ResolvedModelDataset
from .seeds import SelectedSeed

SEED_PREPARATION_VERSION = "nepflow.validation_seed_geometry.v1"


@dataclass(frozen=True, slots=True)
class PreparedSeed:
    path: Path
    sha256: str
    seed: SelectedSeed
    repeats: tuple[int, int, int]


def conventional_cubic_seed(seed: SelectedSeed, symmetry_tolerance: float) -> Atoms:
    expected = {"bcc": (229, 2), "fcc": (225, 4)}.get(seed.phase)
    if expected is None:
        raise ConfigurationError(f"unsupported equilibrium phase: {seed.phase}")
    if not math.isfinite(symmetry_tolerance) or symmetry_tolerance <= 0.0:
        raise ConfigurationError("symmetry_tolerance must be positive")
    source = AseAtomsAdaptor.get_structure(seed.atoms.copy())
    analyzer = SpacegroupAnalyzer(source, symprec=symmetry_tolerance)
    if analyzer.get_space_group_number() != expected[0]:
        raise ConfigurationError(
            f"seed {seed.structure_id} does not have declared {seed.phase} symmetry"
        )
    conventional = analyzer.get_conventional_standard_structure()
    atoms = AseAtomsAdaptor.get_atoms(conventional, msonable=False)
    if len(atoms) != expected[1] or set(atoms.get_chemical_symbols()) != {seed.element}:
        raise ConfigurationError("invalid standardized pure-element conventional cell")
    atoms.pbc = True
    atoms.wrap()
    atoms.info.clear()
    atoms.calc = None
    return atoms


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def prepare_cubic_seed(
    project_root: Path,
    resolved: ResolvedModelDataset,
    seed: SelectedSeed,
    *,
    relaxation_protocol_sha256: str,
    symmetry_tolerance: float,
    max_volume_change_fraction: float,
) -> PreparedSeed:
    conventional = conventional_cubic_seed(seed, symmetry_tolerance=symmetry_tolerance)
    cutoff = parse_nep_cutoff_angstrom(resolved.model_path)
    if not math.isfinite(max_volume_change_fraction) or not 0.0 <= max_volume_change_fraction < 1.0:
        raise ConfigurationError("invalid relaxation volume-change limit")
    minimum_linear_scale = (1.0 - max_volume_change_fraction) ** (1.0 / 3.0)
    minimum = calculate_cell_replicates_for_cutoff(
        conventional.cell.array, cutoff / minimum_linear_scale
    )
    n = max(minimum)
    repeats = (n, n, n)
    atoms = conventional.repeat(repeats)
    atoms.info.update(
        {
            "phase": seed.phase,
            "crystal_structure": seed.phase,
            "repeat_x": n,
            "repeat_y": n,
            "repeat_z": n,
            "source_seed_structure_id": seed.structure_id,
            "source_seed_artifact_sha256": seed.artifact_sha256,
            "source_seed_frame_index": seed.frame_index,
            "seed_preparation_version": SEED_PREPARATION_VERSION,
            "symmetry_tolerance": float(symmetry_tolerance),
        }
    )
    library_versions: dict[str, str] = {}
    for package, metadata_key in (("ase", "ase_version"), ("pymatgen", "pymatgen_version")):
        package_version = _package_version(package)
        if package_version is not None:
            library_versions[metadata_key] = package_version
            atoms.info[metadata_key] = package_version
    # The actual prepared cell must already satisfy the cutoff thickness.
    if calculate_cell_replicates_for_cutoff(atoms.cell.array, cutoff) != (1, 1, 1):
        raise StateError("Generated validation cell violates cutoff requirements")
    key = sha256_canonical_json(
        {
            "version": SEED_PREPARATION_VERSION,
            "seed_id": seed.structure_id,
            "seed_artifact_sha256": seed.artifact_sha256,
            "element": seed.element,
            "phase": seed.phase,
            "model_sha256": resolved.model_artifact.sha256,
            "relaxation_protocol_sha256": relaxation_protocol_sha256,
            "symmetry_tolerance": float(symmetry_tolerance),
            "max_volume_change_fraction": float(max_volume_change_fraction),
            "library_versions": library_versions,
            "repeats": list(repeats),
        }
    )
    path = (
        Path(project_root)
        / "validation"
        / resolved.model_run_id
        / "property_inputs"
        / key
        / "model.xyz"
    )
    rendered = StringIO()
    write(rendered, atoms, format="extxyz", write_results=False)
    data = rendered.getvalue()
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.read_text(encoding="utf-8") != data:
            raise StateError(f"generated validation structure conflicts with identity: {path}")
    else:
        atomic_write_text(path, data, encoding="utf-8")
    digest = sha256_file(path, error_type=StateError)
    if digest is None:
        raise StateError("generated validation structure cannot be hashed")
    return PreparedSeed(path, digest, seed, repeats)


__all__ = [
    "PreparedSeed",
    "SEED_PREPARATION_VERSION",
    "conventional_cubic_seed",
    "prepare_cubic_seed",
]
