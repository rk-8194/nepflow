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

from .models import (
    JobDefinition,
    JobFileSpec,
    JobKey,
    JobParameterSpec,
)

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
            raise ConfigurationError(
                f"Unknown fields in {field}[{index}]: {sorted(unknown)!r}"
            )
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
        if unknown:
            raise ConfigurationError(
                f"Unknown fields in parameters[{index}]: {sorted(unknown)!r}"
            )
        missing = {"name", "kind"} - set(item)
        if missing:
            raise ConfigurationError(f"Missing fields in parameters[{index}]: {sorted(missing)!r}")
        choices = item.get("choices", ())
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
        return {
            "name": spec.name,
            "relative_path": spec.relative_path,
            "required": spec.required,
        }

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
    def _child(root: Path | Traversable, *parts: str):
        if isinstance(root, Path):
            return root.joinpath(*parts)
        return root.joinpath(*parts)

    @staticmethod
    def _read_resource(resource: Path | Traversable, label: str) -> bytes:
        try:
            if not resource.is_file():
                raise FileNotFoundError(label)
            if isinstance(resource, Path) and resource.is_symlink():
                raise OSError("resource is a symlink")
            return resource.read_bytes()
        except (FileNotFoundError, OSError, ValueError) as exc:
            raise ArtifactError(f"Missing or unreadable packaged resource {label!r}") from exc

    def _protocol_bytes(self, key: JobKey) -> bytes:
        protocol = self._child(
            self._root(), key.engine, key.protocol, key.version, "protocol.json"
        )
        if not protocol.is_file():
            raise ConfigurationError(f"Unknown or unregistered job key: {key.canonical}")
        return self._read_resource(protocol, f"{key.canonical}/protocol.json")

    def resolve(self, key: JobKey) -> JobDefinition:
        """Load the protocol definition for exactly ``key``."""

        if not isinstance(key, JobKey):
            raise ConfigurationError("resolve requires a JobKey")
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
        identity = (raw["engine"], raw["protocol"], raw["version"])
        if identity != (key.engine, key.protocol, key.version):
            raise ArtifactError(
                f"Protocol identity collision for {key.canonical}: declared {identity!r}"
            )
        templates = tuple(_as_list(raw["templates"], "templates"))
        resources_list = tuple(_as_list(raw["resources"], "resources"))
        definition = JobDefinition(
            key=key,
            kind=raw["kind"],
            templates=templates,
            resources=resources_list,
            inputs=_parse_file_specs(raw["inputs"], "inputs"),
            outputs=_parse_file_specs(raw["outputs"], "outputs"),
            parameters=_parse_parameters(raw["parameters"]),
        )
        for resource_path in definition.resources:
            self._read_resource(
                self._child(self._root(), key.engine, key.protocol, key.version, resource_path),
                f"{key.canonical}/{resource_path}",
            )
        return definition

    def resource_bytes(self, key: JobKey, relative_path: str) -> bytes:
        """Read one file only when it is declared by the resolved definition."""

        definition = self.resolve(key)
        if relative_path not in definition.resources:
            raise ConfigurationError(
                f"Resource {relative_path!r} is not declared by {key.canonical}"
            )
        return self._read_resource(
            self._child(self._root(), key.engine, key.protocol, key.version, relative_path),
            f"{key.canonical}/{relative_path}",
        )

    def definition_hash(self, key: JobKey) -> str:
        """Hash the canonical schema and the bytes of every declared resource."""

        definition = self.resolve(key)
        resources_payload = [
            {
                "path": path,
                "sha256": sha256_bytes(self.resource_bytes(key, path)),
            }
            for path in sorted(definition.resources)
        ]
        return sha256_canonical_json(
            {"definition": _definition_payload(definition), "resources": resources_payload}
        )


__all__ = ["JobRegistry"]
