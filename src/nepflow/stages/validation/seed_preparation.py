"""Automatic validation geometry derived from a persisted project seed."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import make_supercell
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
HCP_SEED_PREPARATION_VERSION = "nepflow.validation_seed_geometry.hcp.v1"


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


def conventional_hcp_seed(seed: SelectedSeed, symmetry_tolerance: float) -> Atoms:
    """Return the declared hcp seed as a four-site orthorhombic cell.

    The orthorhombic parent is derived from the actual standardized seed.  Its
    first two axes are the perpendicular vectors ``a1 + a2`` and ``a2 - a1``;
    the resulting cell is then aligned with Cartesian x/y/z for GPUMD's native
    elastic axes.  No ideal c/a ratio or guessed elemental lattice parameter is
    introduced.
    """

    if seed.phase != "hcp":
        raise ConfigurationError("expected an hcp seed")
    if not math.isfinite(symmetry_tolerance) or symmetry_tolerance <= 0.0:
        raise ConfigurationError("symmetry_tolerance must be positive")
    source = AseAtomsAdaptor.get_structure(seed.atoms.copy())
    analyzer = SpacegroupAnalyzer(source, symprec=symmetry_tolerance)
    if analyzer.get_space_group_number() != 194:
        raise ConfigurationError(f"seed {seed.structure_id} is not hcp")
    hexagonal = AseAtomsAdaptor.get_atoms(
        analyzer.get_conventional_standard_structure(), msonable=False
    )
    if len(hexagonal) != 2 or set(hexagonal.get_chemical_symbols()) != {seed.element}:
        raise ConfigurationError("invalid conventional hcp seed")
    cell = np.asarray(hexagonal.cell.array)
    lengths = np.linalg.norm(cell, axis=1)
    cos_gamma = np.dot(cell[0], cell[1]) / (lengths[0] * lengths[1])
    if (
        not np.isclose(lengths[0], lengths[1], rtol=symmetry_tolerance, atol=0.0)
        or abs(float(cos_gamma) + 0.5) > symmetry_tolerance
        or any(
            abs(float(np.dot(cell[i], cell[2]) / (lengths[i] * lengths[2])))
            > symmetry_tolerance
            for i in (0, 1)
        )
    ):
        raise ConfigurationError("standardized hcp cell is not in hexagonal axes")
    ortho = make_supercell(
        hexagonal, np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int)
    )
    ortho_cell = np.asarray(ortho.cell.array)
    sides = np.linalg.norm(ortho_cell, axis=1)
    gram = ortho_cell @ ortho_cell.T / np.outer(sides, sides)
    if (
        len(ortho) != 4
        or np.linalg.det(ortho_cell) <= 0
        or not np.allclose(gram, np.eye(3), rtol=0, atol=symmetry_tolerance)
        or not np.isclose(
            sides[1], np.sqrt(3.0) * sides[0], rtol=symmetry_tolerance, atol=0.0
        )
    ):
        raise ConfigurationError("hcp orthorhombic transformation is invalid")
    ortho.set_cell(np.diag(sides), scale_atoms=True)
    ortho.pbc = True
    ortho.wrap()
    ortho.info.clear()
    ortho.calc = None
    return ortho


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _prepare_seed(
    project_root: Path,
    resolved: ResolvedModelDataset,
    seed: SelectedSeed,
    conventional: Atoms,
    repeats: tuple[int, int, int],
    *,
    relaxation_protocol_sha256: str,
    preparation_version: str,
    symmetry_tolerance: float,
    contraction_parameter: str,
    contraction_fraction: float,
    conventional_axis_factors: tuple[float, float, float] | None = None,
) -> PreparedSeed:
    """Materialize immutable, identity-bound validation geometry."""

    atoms = conventional.repeat(repeats)
    atoms.info.update(
        {
            "phase": seed.phase,
            "crystal_structure": seed.phase,
            "repeat_x": repeats[0],
            "repeat_y": repeats[1],
            "repeat_z": repeats[2],
            "source_seed_structure_id": seed.structure_id,
            "source_seed_artifact_sha256": seed.artifact_sha256,
            "source_seed_frame_index": seed.frame_index,
            "seed_preparation_version": preparation_version,
            "symmetry_tolerance": float(symmetry_tolerance),
        }
    )
    library_versions: dict[str, str] = {}
    identity_parameters: dict[str, object] = {
        "version": preparation_version,
        "seed_id": seed.structure_id,
        "seed_artifact_sha256": seed.artifact_sha256,
        "element": seed.element,
        "phase": seed.phase,
        "model_sha256": resolved.model_artifact.sha256,
        "relaxation_protocol_sha256": relaxation_protocol_sha256,
        "symmetry_tolerance": float(symmetry_tolerance),
        contraction_parameter: float(contraction_fraction),
        "library_versions": library_versions,
        "repeats": list(repeats),
    }
    if conventional_axis_factors is not None:
        axis_factors = tuple(float(value) for value in conventional_axis_factors)
        atoms.info["conventional_axis_factors"] = list(axis_factors)
        identity_parameters["conventional_axis_factors"] = list(axis_factors)
    for package, metadata_key in (("ase", "ase_version"), ("pymatgen", "pymatgen_version")):
        package_version = _package_version(package)
        if package_version is not None:
            library_versions[metadata_key] = package_version
            atoms.info[metadata_key] = package_version
    # The actual prepared cell must already satisfy the cutoff requirements.
    cutoff = parse_nep_cutoff_angstrom(resolved.model_path)
    if calculate_cell_replicates_for_cutoff(atoms.cell.array, cutoff) != (1, 1, 1):
        raise StateError("Generated validation cell violates cutoff requirements")
    key = sha256_canonical_json(identity_parameters)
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
    return _prepare_seed(
        project_root,
        resolved,
        seed,
        conventional,
        repeats,
        relaxation_protocol_sha256=relaxation_protocol_sha256,
        preparation_version=SEED_PREPARATION_VERSION,
        symmetry_tolerance=symmetry_tolerance,
        contraction_parameter="max_volume_change_fraction",
        contraction_fraction=max_volume_change_fraction,
    )


def prepare_hcp_seed(
    project_root: Path,
    resolved: ResolvedModelDataset,
    seed: SelectedSeed,
    *,
    relaxation_protocol_sha256: str,
    symmetry_tolerance: float,
    max_linear_contraction_fraction: float,
) -> PreparedSeed:
    """Prepare an orthorhombic HCP supercell with independent a/c relaxation."""

    conventional = conventional_hcp_seed(seed, symmetry_tolerance=symmetry_tolerance)
    if (
        not math.isfinite(max_linear_contraction_fraction)
        or not 0.0 <= max_linear_contraction_fraction < 1.0
    ):
        raise ConfigurationError("invalid relaxation linear-contraction limit")
    cutoff = parse_nep_cutoff_angstrom(resolved.model_path)
    repeats = calculate_cell_replicates_for_cutoff(
        conventional.cell.array,
        cutoff / (1.0 - max_linear_contraction_fraction),
    )
    return _prepare_seed(
        project_root,
        resolved,
        seed,
        conventional,
        repeats,
        relaxation_protocol_sha256=relaxation_protocol_sha256,
        preparation_version=HCP_SEED_PREPARATION_VERSION,
        symmetry_tolerance=symmetry_tolerance,
        contraction_parameter="max_linear_contraction_fraction",
        contraction_fraction=max_linear_contraction_fraction,
        conventional_axis_factors=(1.0, math.sqrt(3.0), 1.0),
    )


__all__ = [
    "PreparedSeed",
    "HCP_SEED_PREPARATION_VERSION",
    "SEED_PREPARATION_VERSION",
    "conventional_cubic_seed",
    "conventional_hcp_seed",
    "prepare_cubic_seed",
    "prepare_hcp_seed",
]
