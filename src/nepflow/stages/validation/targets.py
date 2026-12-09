"""Strict CSV target resolution and project-scoped validation preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from nepflow.config.models import ValidationConfig
from nepflow.domain.properties import PropertyProtocolSpec, PropertyTarget, PropertyTargetSet
from nepflow.errors import ArtifactError, ConfigurationError
from nepflow.io.hashing import sha256_canonical_json, sha256_file
from nepflow.io.json import loads
from nepflow.io.paths import resolve_project_path
from nepflow.job_library import JobKey, JobRegistry
from nepflow.mlip.gpumd.lattice import relaxation_key_for_phase
from nepflow.mlip.nep.artifacts import NepArtifactError, parse_nep_types
from nepflow.state.store import StateStore

from .property_definitions import (
    PHASE_AWARE_PROPERTY_POLICY_VERSION,
    PROPERTY_POLICY_VERSION,
    resolve_family_weights,
    resolve_property_definition,
)
from .resolution import ResolvedModelDataset
from .seed_preparation import (
    HCP_SEED_PREPARATION_VERSION,
    SEED_PREPARATION_VERSION,
    PreparedSeed,
    prepare_cubic_seed,
    prepare_hcp_seed,
)
from .seeds import select_validation_seeds
from .target_csv import load_target_rows

PHASE_AWARE_PREPARATION_VERSION = "nepflow.validation_seed_geometry.phase_aware.v1"


@dataclass(frozen=True, slots=True)
class ResolvedPropertyTarget:
    """One generated target with verified protocol and seed provenance."""

    target: PropertyTarget
    structure_path: Path
    structure_sha256: str
    protocol_key: JobKey
    protocol_sha256: str
    seed_structure_id: str
    seed_artifact_sha256: str
    seed_frame_index: int
    solid_reference_path: Path | None = None
    liquid_reference_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ResolvedPropertyTargetSet:
    """Immutable target set resolved to generated, verified source artifacts."""

    target_set: PropertyTargetSet
    targets: tuple[ResolvedPropertyTarget, ...]
    target_set_id: str
    source_path: Path | None = None
    source_sha256: str | None = None
    policy_version: str = PROPERTY_POLICY_VERSION
    preparation_version: str = SEED_PREPARATION_VERSION


def resolve_property_target_set(
    project_root: Path,
    config: ValidationConfig,
    registry: JobRegistry,
    *,
    project_name: str,
    structures_path: Path,
    state_store: StateStore,
    model: ResolvedModelDataset,
) -> ResolvedPropertyTargetSet | None:
    """Resolve all requested CSV targets before any validation worker is prepared."""

    if config.target_set_path is None:
        return None
    if not config.enabled:
        raise ConfigurationError("property targets require validation to be enabled")
    root = Path(project_root).resolve()
    csv_path = _resolve_project_file(root, config.target_set_path, field="validate.target_set_path")
    if csv_path.suffix.lower() != ".csv":
        raise ConfigurationError("validation target_set_path must point to a four-column CSV")
    if not csv_path.is_file() or csv_path.is_symlink():
        raise ArtifactError(f"validation target CSV is not a regular file: {csv_path}")
    csv_sha256 = sha256_file(csv_path, error_type=ArtifactError)
    if csv_sha256 is None:
        raise ArtifactError(f"could not hash validation target CSV: {csv_path}")
    rows = load_target_rows(csv_path)
    if sha256_file(csv_path, error_type=ArtifactError) != csv_sha256:
        raise ArtifactError("validation target CSV changed while it was being resolved")
    definitions = {row.property_id: resolve_property_definition(row) for row in rows}

    try:
        supported_species = set(parse_nep_types(model.model_path))
    except (OSError, NepArtifactError) as exc:
        raise ConfigurationError(
            f"could not read supported species from verified NEP model: {model.model_path}"
        ) from exc
    unsupported = sorted({row.element for row in rows} - supported_species)
    if unsupported:
        raise ConfigurationError(
            "validation target CSV requests elements not supported by the verified NEP model: "
            + ", ".join(unsupported)
        )

    seeds = select_validation_seeds(root, project_name, structures_path, state_store, rows)
    prepared: dict[tuple[str, str], PreparedSeed] = {}
    phase_relaxation_hashes: dict[str, str] = {}
    phase_preparation_versions: dict[str, str] = {}
    for seed_key, seed in sorted(seeds.items()):
        relaxation_key = relaxation_key_for_phase(seed.phase)
        relaxation_hash = registry.definition_hash(relaxation_key)
        settings = loads(registry.resource_bytes(relaxation_key, "analysis.json").decode("utf-8"))
        try:
            symmetry_tolerance = float(settings["symmetry_tolerance"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"{relaxation_key.canonical} analysis settings are incomplete"
            ) from exc
        if seed.phase == "hcp":
            try:
                max_linear_contraction_fraction = float(
                    settings["max_linear_contraction_fraction"]
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigurationError(
                    f"{relaxation_key.canonical} HCP analysis settings are incomplete"
                ) from exc
            geometry = prepare_hcp_seed(
                root,
                model,
                seed,
                relaxation_protocol_sha256=relaxation_hash,
                symmetry_tolerance=symmetry_tolerance,
                max_linear_contraction_fraction=max_linear_contraction_fraction,
            )
            preparation_version = HCP_SEED_PREPARATION_VERSION
        elif seed.phase in {"bcc", "fcc"}:
            try:
                max_volume_change_fraction = float(settings["max_volume_change_fraction"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigurationError(
                    f"{relaxation_key.canonical} cubic analysis settings are incomplete"
                ) from exc
            geometry = prepare_cubic_seed(
                root,
                model,
                seed,
                relaxation_protocol_sha256=relaxation_hash,
                symmetry_tolerance=symmetry_tolerance,
                max_volume_change_fraction=max_volume_change_fraction,
            )
            preparation_version = SEED_PREPARATION_VERSION
        else:
            raise ConfigurationError(f"unsupported validation seed phase: {seed.phase}")
        prepared[seed_key] = geometry
        phase_relaxation_hashes[seed.phase] = relaxation_hash
        phase_preparation_versions[seed.phase] = preparation_version

    resolved: list[ResolvedPropertyTarget] = []
    canonical_targets: list[dict[str, Any]] = []
    definition_values = tuple(definitions[row.property_id] for row in rows)
    family_weights = resolve_family_weights(definition_values)
    for row in rows:
        definition = definitions[row.property_id]
        geometry = prepared[(row.element, row.phase)]
        protocol_hash = registry.definition_hash(definition.protocol_key)
        target = PropertyTarget(
            property_id=row.property_id,
            quantity=definition.quantity,
            composition=((row.element, 1.0),),
            phase=row.phase,
            structure_path=geometry.path.relative_to(root).as_posix(),
            structure_sha256=geometry.sha256,
            temperature_K=definition.temperature_K,
            pressure_GPa=definition.pressure_GPa,
            reference_value=row.value,
            reference_unit=definition.unit,
            tolerance=definition.tolerance,
            weight=definition.weight,
            family_id=definition.family_id,
            hard_gate=definition.hard_gate,
            gate_max_abs=definition.gate_max_abs,
            provenance=f"user CSV: {csv_path.relative_to(root).as_posix()} ({row.property_id})",
            protocol=PropertyProtocolSpec(definition.protocol_key.canonical),
        )
        resolved_target = ResolvedPropertyTarget(
            target=target,
            structure_path=geometry.path,
            structure_sha256=geometry.sha256,
            protocol_key=definition.protocol_key,
            protocol_sha256=protocol_hash,
            seed_structure_id=geometry.seed.structure_id,
            seed_artifact_sha256=geometry.seed.artifact_sha256,
            seed_frame_index=geometry.seed.frame_index,
        )
        resolved.append(resolved_target)
        canonical_target = target.to_dict()
        del canonical_target["structure_path"]
        del canonical_target["structure_sha256"]
        canonical_target["provenance"] = {"source_kind": "user_csv", "row_id": row.property_id}
        canonical_targets.append(
            {
                "target": canonical_target,
                "seed_structure_id": geometry.seed.structure_id,
                "seed_artifact_sha256": geometry.seed.artifact_sha256,
                "protocol_sha256": protocol_hash,
            }
        )

    target_set = PropertyTargetSet(
        targets=tuple(item.target for item in resolved), family_weights=family_weights
    )
    cubic_only = all(row.phase in {"bcc", "fcc"} for row in rows)
    if cubic_only:
        policy_version = PROPERTY_POLICY_VERSION
        relaxation_hashes = set(phase_relaxation_hashes.values())
        if len(relaxation_hashes) != 1:
            raise ConfigurationError(
                "cubic validation phases resolved different relaxation protocols"
            )
        target_set_payload = {
            "schema_version": "nepflow.pure_element_target_set.v1",
            "policy_version": PROPERTY_POLICY_VERSION,
            "preparation_version": SEED_PREPARATION_VERSION,
            "relaxation_protocol_sha256": next(iter(relaxation_hashes)),
            "family_weights": family_weights,
            "targets": canonical_targets,
        }
        preparation_version = SEED_PREPARATION_VERSION
    else:
        policy_version = PHASE_AWARE_PROPERTY_POLICY_VERSION
        target_set_payload = {
            "schema_version": "nepflow.pure_element_target_set.v2",
            "policy_version": policy_version,
            "phase_relaxation_protocol_sha256": dict(sorted(phase_relaxation_hashes.items())),
            "phase_preparation_versions": dict(sorted(phase_preparation_versions.items())),
            "family_weights": family_weights,
            "targets": canonical_targets,
        }
        preparation_version = PHASE_AWARE_PREPARATION_VERSION
    target_set_id = "property_targets_" + sha256_canonical_json(target_set_payload)
    return ResolvedPropertyTargetSet(
        target_set,
        tuple(sorted(resolved, key=lambda item: item.target.property_id)),
        target_set_id,
        source_path=Path(csv_path.relative_to(root).as_posix()),
        source_sha256=csv_sha256,
        policy_version=policy_version,
        preparation_version=preparation_version,
    )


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


__all__ = ["ResolvedPropertyTarget", "ResolvedPropertyTargetSet", "resolve_property_target_set"]
