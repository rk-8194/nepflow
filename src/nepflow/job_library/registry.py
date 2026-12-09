"""Exact lookup and packaged-resource loading for scientific job definitions."""

from __future__ import annotations

import importlib.resources as resources
import json
from collections.abc import Mapping
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from nepflow.errors import ArtifactError, ConfigurationError
from nepflow.io.hashing import sha256_bytes, sha256_canonical_json
from nepflow.io.json import loads

from .models import JobDefinition, JobFileSpec, JobKey, JobParameterSpec

_SCHEMA_VERSION = "nepflow.job_definition.v1"
_TOP_LEVEL_FIELDS = {
    "schema_version",
    "engine",
    "protocol",
    "version",
    "kind",
    "templates",
    "resources",
    "inputs",
    "outputs",
    "parameters",
}
_FILE_FIELDS = {"name", "relative_path", "required"}
_PARAMETER_FIELDS = {"name", "kind", "required", "choices"}


def _as_list(value: object, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise ConfigurationError(f"protocol field {field!r} must be an array")
    return value


def _require_exact_fields(value: Mapping[str, Any], expected: set[str], field: str) -> None:
    unknown = set(value) - expected
    missing = expected - set(value)
    if unknown:
        raise ConfigurationError(f"Unknown fields in {field}: {sorted(unknown)!r}")
    if missing:
        raise ConfigurationError(f"Missing fields in {field}: {sorted(missing)!r}")


def _parse_file_specs(value: object, field: str) -> tuple[JobFileSpec, ...]:
    result: list[JobFileSpec] = []
    for index, item in enumerate(_as_list(value, field)):
        if not isinstance(item, dict):
            raise ConfigurationError(f"{field}[{index}] must be an object")
        unknown = set(item) - _FILE_FIELDS
        missing = {"name", "relative_path"} - set(item)
        if unknown:
            raise ConfigurationError(f"Unknown fields in {field}[{index}]: {sorted(unknown)!r}")
        if missing:
            raise ConfigurationError(f"Missing fields in {field}[{index}]: {sorted(missing)!r}")
        result.append(
            JobFileSpec(
                name=item["name"],
                relative_path=item["relative_path"],
                required=item.get("required", True),
            )
        )
    return tuple(result)


def _parse_parameters(value: object) -> tuple[JobParameterSpec, ...]:
    result: list[JobParameterSpec] = []
    for index, item in enumerate(_as_list(value, "parameters")):
        if not isinstance(item, dict):
            raise ConfigurationError(f"parameters[{index}] must be an object")
        unknown = set(item) - _PARAMETER_FIELDS
        missing = {"name", "kind"} - set(item)
        if unknown:
            raise ConfigurationError(f"Unknown fields in parameters[{index}]: {sorted(unknown)!r}")
        if missing:
            raise ConfigurationError(f"Missing fields in parameters[{index}]: {sorted(missing)!r}")
        choices = item.get("choices", [])
        if not isinstance(choices, list):
            raise ConfigurationError(f"parameters[{index}].choices must be an array")
        if "choices" in item and not choices:
            raise ConfigurationError(f"parameters[{index}].choices must not be empty")
        result.append(
            JobParameterSpec(
                name=item["name"],
                kind=item["kind"],
                required=item.get("required", True),
                choices=tuple(choices),
            )
        )
    return tuple(result)


def _definition_payload(definition: JobDefinition) -> dict[str, Any]:
    def file_payload(spec: JobFileSpec) -> dict[str, Any]:
        return {"name": spec.name, "relative_path": spec.relative_path, "required": spec.required}

    return {
        "schema_version": _SCHEMA_VERSION,
        "engine": definition.key.engine,
        "protocol": definition.key.protocol,
        "version": definition.key.version,
        "kind": definition.kind,
        "templates": list(definition.templates),
        "resources": list(definition.resources),
        "inputs": [file_payload(spec) for spec in definition.inputs],
        "outputs": [file_payload(spec) for spec in definition.outputs],
        "parameters": [
            {
                "name": spec.name,
                "kind": spec.kind,
                "required": spec.required,
                "choices": list(spec.choices),
            }
            for spec in definition.parameters
        ],
    }


class JobRegistry:
    """Resolve only an exact key from packaged job-library resources."""

    def __init__(self, resource_root: Path | Traversable | None = None) -> None:
        self._resource_root = resource_root

    def _root(self) -> Path | Traversable:
        if self._resource_root is not None:
            return self._resource_root
        return resources.files("nepflow.job_library")

    @staticmethod
    def _child(root: Path | Traversable, *parts: str) -> Path | Traversable:
        return root.joinpath(*parts)

    @staticmethod
    def _validate_filesystem_path(root: Path, parts: tuple[str, ...], label: str) -> None:
        resolved_root = root.resolve(strict=False)
        current = root
        if current.is_symlink():
            raise ArtifactError(f"Packaged resource root is a symlink: {root}")
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise ArtifactError(f"Packaged resource path contains a symlink: {label}")
            try:
                if not current.resolve(strict=False).is_relative_to(resolved_root):
                    raise ArtifactError(f"Packaged resource path escapes root: {label}")
            except OSError as exc:
                raise ArtifactError(f"Could not resolve packaged resource: {label}") from exc

    @classmethod
    def _read_resource(
        cls,
        root: Path | Traversable,
        parts: tuple[str, ...],
        label: str,
        *,
        missing_error: type[Exception] = ArtifactError,
    ) -> bytes:
        if isinstance(root, Path):
            cls._validate_filesystem_path(root, parts, label)
        resource = cls._child(root, *parts)
        try:
            if not resource.is_file():
                raise FileNotFoundError(label)
            return resource.read_bytes()
        except (FileNotFoundError, OSError, ValueError) as exc:
            raise missing_error(f"Missing or unreadable packaged resource {label!r}") from exc

    def _protocol_bytes(self, key: JobKey) -> bytes:
        parts = (key.engine, key.protocol, key.version, "protocol.json")
        return self._read_resource(
            self._root(),
            parts,
            f"{key.canonical}/protocol.json",
            missing_error=ConfigurationError,
        )

    def _parse_definition(self, key: JobKey) -> JobDefinition:
        try:
            raw = loads(self._protocol_bytes(key).decode("utf-8"))
        except UnicodeError as exc:
            raise ArtifactError(f"Protocol definition is not UTF-8: {key.canonical}") from exc
        except (ValueError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Protocol definition is invalid JSON: {key.canonical}") from exc
        if not isinstance(raw, dict):
            raise ConfigurationError("Protocol definition must be a JSON object")
        _require_exact_fields(raw, _TOP_LEVEL_FIELDS, "protocol definition")
        if raw["schema_version"] != _SCHEMA_VERSION:
            raise ConfigurationError(
                f"Unsupported job definition schema: {raw['schema_version']!r}"
            )
        if (raw["engine"], raw["protocol"], raw["version"]) != (
            key.engine,
            key.protocol,
            key.version,
        ):
            raise ArtifactError(f"Protocol identity collision for {key.canonical}")
        return JobDefinition(
            key=key,
            kind=raw["kind"],
            templates=tuple(_as_list(raw["templates"], "templates")),
            resources=tuple(_as_list(raw["resources"], "resources")),
            inputs=_parse_file_specs(raw["inputs"], "inputs"),
            outputs=_parse_file_specs(raw["outputs"], "outputs"),
            parameters=_parse_parameters(raw["parameters"]),
        )

    def _resolve_snapshot(self, key: JobKey) -> tuple[JobDefinition, dict[str, bytes], str]:
        definition = self._parse_definition(key)
        root = self._root()
        resource_bytes = {
            path: self._read_resource(
                root,
                (key.engine, key.protocol, key.version, *path.split("/")),
                f"{key.canonical}/{path}",
            )
            for path in definition.resources
        }
        resource_hashes = [
            {"path": path, "sha256": sha256_bytes(resource_bytes[path])}
            for path in sorted(resource_bytes)
        ]
        definition_hash = sha256_canonical_json(
            {"definition": _definition_payload(definition), "resources": resource_hashes}
        )
        return definition, resource_bytes, definition_hash

    def resolve(self, key: JobKey) -> JobDefinition:
        """Load the protocol definition for exactly ``key``."""

        if not isinstance(key, JobKey):
            raise ConfigurationError("resolve requires a JobKey")
        return self._resolve_snapshot(key)[0]

    def resource_bytes(self, key: JobKey, relative_path: str) -> bytes:
        """Read one file only when it is declared by the resolved definition."""

        definition, resources_snapshot, _definition_hash = self._resolve_snapshot(key)
        if relative_path not in definition.resources:
            raise ConfigurationError(
                f"Resource {relative_path!r} is not declared by {key.canonical}"
            )
        return resources_snapshot[relative_path]

    def definition_hash(self, key: JobKey) -> str:
        """Hash the canonical schema and every declared resource snapshot."""

        return self._resolve_snapshot(key)[2]


__all__ = ["JobRegistry"]
