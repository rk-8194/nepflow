"""Strict loading and project-scoped resolution of property targets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np
from ase import Atoms
from ase.io import read as ase_read

from nepflow.config.models import ValidationConfig
from nepflow.domain.properties import PropertyTarget, PropertyTargetSet
from nepflow.errors import ArtifactError, ConfigurationError, ValidationError
from nepflow.io.hashing import sha256_canonical_json, sha256_file
from nepflow.io.json import read_json_object
from nepflow.io.paths import resolve_project_path
from nepflow.job_library import JobKey, JobRegistry


@dataclass(frozen=True, slots=True)
class ResolvedPropertyTarget:
    """One target with verified project structure and protocol resources."""

    target: PropertyTarget
    structure_path: Path
    structure_sha256: str
    protocol_key: JobKey
    protocol_sha256: str
    solid_reference_path: Path | None = None
    liquid_reference_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ResolvedPropertyTargetSet:
    """Immutable target set resolved to verified source artifacts."""

    target_set: PropertyTargetSet
    targets: tuple[ResolvedPropertyTarget, ...]
    target_set_id: str


def load_property_target_set(path: Path) -> PropertyTargetSet:
    """Load the one supported target-set schema with no silent defaults."""

    try:
        payload = read_json_object(path, error_type=ArtifactError)
        return PropertyTargetSet.from_mapping(payload)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid property target set: {path}") from exc


def resolve_property_target_set(
    project_root: Path,
    config: ValidationConfig,
    registry: JobRegistry,
) -> ResolvedPropertyTargetSet | None:
    """Resolve every configured target before any property worker is submitted."""

    if config.target_set_path is None:
        return None
    if not config.enabled:
        raise ConfigurationError("property targets require validation to be enabled")
    root = Path(project_root).resolve(strict=False)
    target_set_path = _resolve_project_file(
        root,
        config.target_set_path,
        field="validate.target_set_path",
    )
    target_set = load_property_target_set(target_set_path)
    resolved: list[ResolvedPropertyTarget] = []
    for target in target_set.targets:
        structure_path = _resolve_project_file(
            root,
            target.structure_path,
            field=f"target {target.property_id} structure_path",
        )
        if not structure_path.is_file() or structure_path.is_symlink():
            raise ArtifactError(f"Target structure is not a regular file: {structure_path}")
        actual_structure_sha256 = sha256_file(structure_path, error_type=ArtifactError)
        if actual_structure_sha256 != target.structure_sha256:
            raise ArtifactError(
                f"Target structure SHA-256 does not match {target.property_id}: {structure_path}"
            )
        atoms = _read_reference_structure(structure_path, target.property_id)
        _validate_reference_structure(atoms, target)
        protocol_key = _job_key(target.protocol.key, target.property_id)
        protocol_sha256 = registry.definition_hash(protocol_key)
        solid_path: Path | None = None
        liquid_path: Path | None = None
        melting = target.melting_inputs
        if melting is not None:
            solid_path = _resolve_melting_reference(
                root, target, melting.solid_reference_path, melting.solid_reference_sha256
            )
            liquid_path = _resolve_melting_reference(
                root, target, melting.liquid_reference_path, melting.liquid_reference_sha256
            )
        resolved.append(
            ResolvedPropertyTarget(
                target=target,
                structure_path=structure_path,
                structure_sha256=actual_structure_sha256,
                protocol_key=protocol_key,
                protocol_sha256=protocol_sha256,
                solid_reference_path=solid_path,
                liquid_reference_path=liquid_path,
            )
        )

    ordered = tuple(sorted(resolved, key=lambda item: item.target.property_id))
    target_set_id = "property_targets_" + sha256_canonical_json(
        {
            "schema_version": target_set.schema_version,
            "family_weights": dict(target_set.family_weights),
            "targets": [
                {
                    "target": item.target.to_dict(),
                    "structure_sha256": item.structure_sha256,
                    "protocol_key": item.protocol_key.canonical,
                    "protocol_sha256": item.protocol_sha256,
                }
                for item in ordered
            ],
        }
    )
    return ResolvedPropertyTargetSet(target_set, ordered, target_set_id)


def _resolve_project_file(root: Path, value: str | Path, *, field: str) -> Path:
    raw = str(value)
    if "\\" in raw or raw.startswith("~") or PureWindowsPath(raw).is_absolute():
        raise ConfigurationError(f"{field} must be a project-relative POSIX path")
    try:
        candidate = resolve_project_path(value, root, field=field, error_type=ConfigurationError)
    except (ConfigurationError, ValueError) as exc:
        raise ConfigurationError(f"{field} must be a project-relative path") from exc
    _reject_symlink_components(root, value, field)
    return candidate


def _reject_symlink_components(root: Path, value: str | Path, field: str) -> None:
    raw = Path(value)
    if raw.is_absolute() or not str(value).strip():
        raise ConfigurationError(f"{field} must be a project-relative path")
    current = root
    for part in raw.parts:
        if part in {"", ".", ".."}:
            raise ConfigurationError(f"{field} must be a normalized project-relative path")
        current /= part
        if current.is_symlink():
            raise ArtifactError(f"{field} contains a symlink: {current}")


def _read_reference_structure(path: Path, property_id: str) -> Atoms:
    try:
        atoms = ase_read(str(path), index=0, format="extxyz")
    except Exception as exc:
        raise ArtifactError(f"Could not parse target structure {property_id}: {path}") from exc
    if not isinstance(atoms, Atoms):
        raise ArtifactError(f"Target structure is not one ASE structure: {path}")
    return atoms


def _validate_reference_structure(
    atoms: Atoms, target: PropertyTarget, *, check_phase: bool = True
) -> None:
    if len(atoms) == 0:
        raise ConfigurationError(f"Target structure is empty: {target.property_id}")
    positions = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    if positions.shape != (len(atoms), 3) or not np.isfinite(positions).all():
        raise ConfigurationError(f"Target structure positions are invalid: {target.property_id}")
    if cell.shape != (3, 3) or not np.isfinite(cell).all() or abs(float(np.linalg.det(cell))) <= 0.0:
        raise ConfigurationError(f"Target structure cell is invalid: {target.property_id}")
    if not all(bool(axis) for axis in atoms.pbc):
        raise ConfigurationError(
            f"Target structure must be periodic along all axes: {target.property_id}"
        )
    counts: dict[str, int] = {}
    for symbol in atoms.get_chemical_symbols():
        counts[symbol] = counts.get(symbol, 0) + 1
    total = float(len(atoms))
    actual = {symbol: count / total for symbol, count in counts.items()}
    expected = dict(target.composition)
    if set(actual) != set(expected) or any(
        abs(actual.get(symbol, 0.0) - fraction) > 1.0e-8
        for symbol, fraction in expected.items()
    ):
        raise ConfigurationError(
            f"Target structure composition does not match {target.property_id}"
        )
    if not check_phase:
        return
    for field in ("phase", "prototype", "crystal_structure"):
        if field in atoms.info and str(atoms.info[field]).strip() != target.phase:
            raise ConfigurationError(
                f"Target structure {field} metadata does not match {target.property_id}"
            )


def _job_key(value: str, property_id: str) -> JobKey:
    parts = value.split(":")
    if len(parts) != 3:
        raise ConfigurationError(f"Target protocol key is invalid for {property_id}: {value!r}")
    try:
        return JobKey(parts[0], parts[1], parts[2])
    except (ConfigurationError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Target protocol key is invalid for {property_id}: {value!r}") from exc


def _resolve_melting_reference(
    root: Path, target: PropertyTarget, relative_path: str, expected_sha256: str
) -> Path:
    path = _resolve_project_file(root, relative_path, field="melting reference")
    if not path.is_file() or path.is_symlink():
        raise ArtifactError(f"Melting reference is not a regular file: {path}")
    if sha256_file(path, error_type=ArtifactError) != expected_sha256:
        raise ArtifactError(f"Melting reference SHA-256 mismatch: {path}")
    atoms = _read_reference_structure(path, target.property_id)
    _validate_reference_structure(atoms, target, check_phase=False)
    return path


__all__ = [
    "ResolvedPropertyTarget",
    "ResolvedPropertyTargetSet",
    "load_property_target_set",
    "resolve_property_target_set",
]
