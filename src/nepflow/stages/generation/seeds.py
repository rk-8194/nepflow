"""Authoritative project seed-artifact reading and identity validation."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path, PureWindowsPath

from ase import Atoms
from ase.io import read

from nepflow.domain.identities import ArtifactIdentity, calculate_structure_id
from nepflow.errors import ArtifactError, StateError
from nepflow.io.hashing import sha256_file
from nepflow.io.paths import project_relative_path, resolve_project_path
from nepflow.state.store import StateStore

logger = logging.getLogger(__name__)


def read_saved_bases(path: Path) -> list[Atoms]:
    """Read the persisted base-structure artifact and normalize ASE metadata."""

    logger.info("Found existing seeds - loading from %s", path)
    loaded = read(str(path), index=":")
    bases = list(loaded) if isinstance(loaded, list) else [loaded]
    for base in bases:
        # ASE represents an empty JSON extxyz value as an empty string on
        # read-back. Normalize the two merged-provenance collections so a
        # resumed run renders the same canonical candidate bytes.
        for key in ("provenance_paths", "provenance_material_ids"):
            value = base.info.get(key)
            if (isinstance(value, str) and not value) or (
                hasattr(value, "size") and getattr(value, "size", 1) == 0
            ):
                base.info[key] = []
    return bases


def validate_saved_base_identities(path: Path, bases: list[Atoms]) -> None:
    """Reject persisted seed artifacts whose metadata disagrees with geometry."""

    for base in bases:
        canonical_id = calculate_structure_id(base)
        embedded_id = base.info.get("structure_id")
        if embedded_id != canonical_id:
            raise StateError(
                "Persisted generation seed artifact is incompatible with the "
                "current persistence/identity contract: "
                f"canonical structure_id {canonical_id} differs from embedded "
                f"structure_id {embedded_id!r} in {path}"
            )


def load_saved_bases(path: Path) -> list[Atoms]:
    """Read persisted bases and verify their canonical structure identities."""

    bases = read_saved_bases(path)
    validate_saved_base_identities(path, bases)
    return bases


def resolve_seed_path(
    project_dir: Path,
    project_name: str,
    seeds_relative_path: Path,
    *,
    state_store: StateStore | None,
) -> Path | None:
    """Resolve the canonical seed artifact through authoritative generation state."""

    store = state_store
    if store is not None and hasattr(store, "list_events"):
        try:
            events = store.list_events(
                entity_type="generation",
                entity_id=project_name,
            )
        except (AttributeError, TypeError):
            events = ()
        if not isinstance(events, Sequence):
            events = ()
        for event in reversed(events):
            if not isinstance(event, Mapping):
                continue
            if event.get("event_type") != "base_artifact_persisted":
                continue
            payload = event.get("payload") or {}
            artifact = payload.get("artifact") if isinstance(payload, Mapping) else None
            if not isinstance(artifact, Mapping):
                raise ArtifactError(
                    "Authoritative base_artifact_persisted event has no artifact payload"
                )
            if artifact.get("artifact_type") != "generation_seed_structures":
                raise ArtifactError(
                    "Authoritative generation seed event has an unexpected artifact type"
                )
            expected_hash = artifact.get("sha256")
            if not isinstance(expected_hash, str) or not expected_hash:
                raise ArtifactError("Authoritative generation seed event has no SHA-256 digest")
            expected_hash = expected_hash.lower()
            expected_id = artifact.get("artifact_id")
            if expected_id is not None and not isinstance(expected_id, str):
                raise ArtifactError(
                    "Authoritative generation seed event has a malformed artifact ID"
                )
            try:
                expected_identity = ArtifactIdentity.from_digest(
                    "generation_seed_structures", expected_hash
                ).artifact_id
            except ValueError as exc:
                raise ArtifactError(
                    "Authoritative generation seed event has an invalid SHA-256 digest"
                ) from exc
            if isinstance(expected_id, str) and expected_id != expected_identity:
                raise ArtifactError(
                    "Authoritative generation seed event has a conflicting artifact ID"
                )
            try:
                resolved_path = resolve_project_path(
                    seeds_relative_path,
                    project_dir,
                    field="canonical generation seed path",
                    error_type=ArtifactError,
                )
            except (ArtifactError, ValueError) as exc:
                raise ArtifactError(
                    f"Cannot resolve canonical generation seed path: {seeds_relative_path}"
                ) from exc
            if not resolved_path.is_file():
                raise ArtifactError(
                    "Persisted generation artifact is missing at the canonical project "
                    f"location: {resolved_path}"
                )
            actual_hash = sha256_file(resolved_path, required=True)
            if actual_hash != expected_hash:
                raise ArtifactError(
                    "Persisted generation artifact digest mismatch at canonical project "
                    f"location {resolved_path}: expected {expected_hash}, got {actual_hash}"
                )
            actual_identity = ArtifactIdentity.from_file(
                "generation_seed_structures", resolved_path
            )
            if isinstance(expected_id, str) and actual_identity.artifact_id != expected_id:
                raise ArtifactError(
                    "Persisted generation artifact identity mismatch at canonical project "
                    f"location: {resolved_path}"
                )
            persisted_path = artifact.get("path")
            if isinstance(persisted_path, str) and _is_legacy_absolute_path(persisted_path):
                if Path(persisted_path).is_absolute():
                    try:
                        legacy_current_path = resolve_project_path(
                            persisted_path,
                            project_dir,
                            field="legacy generation seed path",
                            allow_legacy_absolute=True,
                            error_type=ArtifactError,
                        )
                    except (ArtifactError, ValueError):
                        # An absolute path outside the current root is the
                        # expected pre-relocation form. It is never read.
                        legacy_current_path = None
                    if legacy_current_path is not None and legacy_current_path != resolved_path:
                        raise ArtifactError(
                            "Authoritative generation seed event points to a conflicting "
                            f"absolute path: {persisted_path!r}"
                        )
            elif isinstance(persisted_path, str):
                expected_relative = project_relative_path(
                    resolved_path,
                    project_dir,
                    field="canonical generation seed path",
                    error_type=ArtifactError,
                )
                if persisted_path.replace("\\", "/") != expected_relative:
                    raise ArtifactError(
                        "Authoritative generation seed event points to a conflicting "
                        f"project-relative path: {persisted_path!r}"
                    )
            return resolved_path
    # With an authoritative store, absence of a persisted artifact event
    # means there is no runtime authority to reuse a filesystem-only seed.
    # A store-less compatibility caller may still use the established path.
    return project_dir / seeds_relative_path if store is None else None


def _is_legacy_absolute_path(value: str) -> bool:
    """Recognize old native/Windows absolute paths without resolving them."""

    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


__all__ = [
    "load_saved_bases",
    "read_saved_bases",
    "resolve_seed_path",
    "validate_saved_base_identities",
]
