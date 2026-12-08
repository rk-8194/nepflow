"""Resolve requested pure-element seed phases from the existing project artifact."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms

from nepflow.domain.identities import StructureIdentity
from nepflow.errors import ArtifactError, ConfigurationError
from nepflow.io.hashing import sha256_file
from nepflow.stages.generation.models import seed_artifact_relative_path
from nepflow.stages.generation.seeds import load_saved_bases, resolve_seed_path
from nepflow.state.store import StateStore

from .target_csv import TargetRow


@dataclass(frozen=True, slots=True)
class SelectedSeed:
    element: str
    phase: str
    structure_id: str
    artifact_path: Path
    artifact_sha256: str
    frame_index: int
    atoms: Atoms


def select_validation_seeds(
    project_root: Path,
    project_name: str,
    structures_path: Path,
    state_store: StateStore,
    rows: Sequence[TargetRow],
) -> dict[tuple[str, str], SelectedSeed]:
    """Select one unique pure-element seed for each requested element/phase pair."""

    requested = {(row.element, row.phase) for row in rows}
    if not requested:
        return {}
    path = resolve_seed_path(
        project_root,
        project_name,
        seed_artifact_relative_path(structures_path),
        state_store=state_store,
    )
    if path is None:
        raise ArtifactError("physical validation requires the persisted project seed artifact")
    if path.is_symlink() or not path.is_file():
        raise ArtifactError(f"invalid project seed artifact: {path}")
    digest = sha256_file(path, error_type=ArtifactError)
    if digest is None:
        raise ArtifactError(f"could not hash project seed artifact: {path}")
    bases = load_saved_bases(path)
    if sha256_file(path, error_type=ArtifactError) != digest:
        raise ArtifactError("project seed artifact changed during loading")

    matches: dict[tuple[str, str], dict[str, SelectedSeed]] = {key: {} for key in requested}
    for index, atoms in enumerate(bases):
        elements = set(atoms.get_chemical_symbols())
        if len(elements) != 1:
            continue
        element = next(iter(elements))
        raw_phase = atoms.info.get("crystal_structure")
        if not isinstance(raw_phase, str):
            continue
        phase = raw_phase.strip().lower()
        key = (element, phase)
        if key not in requested:
            continue
        if not all(bool(axis) for axis in atoms.pbc):
            raise ConfigurationError(f"requested seed {element}/{phase} is not fully periodic")
        cell = np.asarray(atoms.cell.array, dtype=float)
        if not np.isfinite(cell).all() or abs(float(np.linalg.det(cell))) <= 0.0:
            raise ConfigurationError(f"requested seed {element}/{phase} has invalid cell")
        if not np.isfinite(atoms.positions).all():
            raise ConfigurationError(f"requested seed {element}/{phase} has invalid positions")
        structure_id = StructureIdentity.from_atoms(atoms).structure_id
        matches[key].setdefault(
            structure_id,
            SelectedSeed(element, phase, structure_id, path, digest, index, atoms.copy()),
        )

    selected: dict[tuple[str, str], SelectedSeed] = {}
    for key in sorted(requested):
        candidates = matches[key]
        if len(candidates) != 1:
            raise ConfigurationError(
                f"expected one unique persisted pure-element seed for {key[0]}/{key[1]}, "
                f"found {len(candidates)}"
            )
        selected[key] = next(iter(candidates.values()))
    return selected


__all__ = ["SelectedSeed", "select_validation_seeds"]
