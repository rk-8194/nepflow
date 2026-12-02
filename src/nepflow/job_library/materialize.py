"""Strict, passive materialisation of packaged scientific jobs."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from string import Template
from typing import Any

from nepflow.errors import ArtifactError, ConfigurationError, StateError
from nepflow.io.atomic import atomic_write_bytes
from nepflow.io.hashing import sha256_bytes, sha256_canonical_json
from nepflow.io.json import read_json_object, write_json

from .models import (
    JobDefinition,
    JobFileSpec,
    JobInputBinding,
    JobKey,
    JobRequest,
    MaterializedJob,
    canonical_parameter_value,
    validate_parameter_value,
)
from .registry import JobRegistry

_MANIFEST_NAME = "scientific_job_manifest.json"
_MANIFEST_SCHEMA = "nepflow.scientific_job_manifest.v1"


def _file_payload(spec: JobFileSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "relative_path": spec.relative_path,
        "required": spec.required,
    }


def _validate_parameters(
    definition: JobDefinition,
    parameters: Mapping[str, str | int | float | bool],
) -> dict[str, str | int | float | bool]:
    if not isinstance(parameters, Mapping):
        raise ConfigurationError("parameters must be a mapping")
    specs = {spec.name: spec for spec in definition.parameters}
    unknown = set(parameters) - set(specs)
    if unknown:
        raise ConfigurationError(f"Unknown job parameters: {sorted(unknown)!r}")
    missing = {name for name, spec in specs.items() if spec.required and name not in parameters}
    if missing:
        raise ConfigurationError(f"Missing required job parameters: {sorted(missing)!r}")
    validated: dict[str, str | int | float | bool] = {}
    for name, value in parameters.items():
        if not isinstance(name, str):
            raise ConfigurationError("Job parameter names must be strings")
        validate_parameter_value(value, specs[name], field=f"parameter {name!r}")
        validated[name] = value
    return validated


def _validate_source(binding: JobInputBinding) -> bytes:
    source = binding.source_path
    try:
        if source.is_symlink() or not source.is_file():
            raise OSError("source is not a regular, non-symlink file")
        if not os.path.isfile(source):
            raise OSError("source is not a regular file")
        data = source.read_bytes()
    except (OSError, ValueError) as exc:
        raise ArtifactError(f"Input source is missing or not a regular file: {source}") from exc
    actual = sha256_bytes(data)
    if actual != binding.expected_sha256:
        raise ArtifactError(
            f"Input binding {binding.name!r} does not match expected SHA-256: {source}"
        )
    return data


def _validate_working_path(path: Path) -> None:
    """Reject symlink traversal in the private destination path."""

    current = path
    while True:
        if current.is_symlink():
            raise StateError(f"Working directory path traverses a symlink: {current}")
        parent = current.parent
        if parent == current:
            return
        current = parent


def _safe_target(working_directory: Path, relative_path: str) -> Path:
    target = working_directory.joinpath(*relative_path.split("/"))
    try:
        resolved_root = working_directory.resolve(strict=False)
        resolved_target = target.resolve(strict=False)
        if not resolved_target.is_relative_to(resolved_root):
            raise StateError(f"Destination path escapes working directory: {relative_path}")
    except OSError as exc:
        raise StateError(f"Could not resolve destination path: {target}") from exc
    current = working_directory
    for part in relative_path.split("/")[:-1]:
        current = current / part
        if current.is_symlink():
            raise StateError(f"Destination path traverses a symlink: {current}")
        if current.exists() and not current.is_dir():
            raise StateError(f"Destination parent is not a directory: {current}")
    if target.is_symlink():
        raise StateError(f"Destination path is a symlink: {target}")
    return target


def _validate_binding_set(
    definition: JobDefinition,
    bindings: tuple[JobInputBinding, ...],
) -> dict[str, JobInputBinding]:
    names = [binding.name for binding in bindings]
    if len(set(names)) != len(names):
        raise ConfigurationError("Duplicate input binding names are not allowed")
    declared = {spec.name: spec for spec in definition.inputs}
    unknown = set(names) - set(declared)
    if unknown:
        raise ConfigurationError(f"Unknown input bindings: {sorted(unknown)!r}")
    missing = {
        name for name, spec in declared.items() if spec.required and name not in names
    }
    if missing:
        raise ConfigurationError(f"Missing required input bindings: {sorted(missing)!r}")
    return dict(zip(names, bindings))


def _manifest_identity(
    *,
    job_run_id: str,
    definition_sha256: str,
    key: JobKey,
    parameters: Mapping[str, str | int | float | bool],
    backend_identity: str,
    model_run_id: str | None,
    source_bindings: list[dict[str, Any]],
    expected_outputs: tuple[JobFileSpec, ...],
    files: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": _MANIFEST_SCHEMA,
        "job_run_id": job_run_id,
        "definition_sha256": definition_sha256,
        "context": {
            "key": {
                "engine": key.engine,
                "protocol": key.protocol,
                "version": key.version,
                "canonical": key.canonical,
            },
            "parameters": dict(parameters),
            "backend_identity": backend_identity,
            "model_run_id": model_run_id,
        },
        "source_bindings": source_bindings,
        "files": dict(files),
        "expected_outputs": [_file_payload(spec) for spec in expected_outputs],
    }


def _verify_existing_manifest(
    path: Path,
    expected: dict[str, Any],
    expected_file_bytes: Mapping[str, bytes],
) -> None:
    try:
        actual = read_json_object(path, error_type=StateError)
    except (OSError, UnicodeError, ValueError) as exc:
        raise StateError(f"Scientific job manifest is corrupt: {path}") from exc
    def without_source_paths(manifest: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(manifest)
        source_bindings = manifest.get("source_bindings")
        if not isinstance(source_bindings, list) or not all(
            isinstance(binding, dict) for binding in source_bindings
        ):
            raise StateError("Scientific job manifest source bindings are malformed")
        normalized["source_bindings"] = [
            {key: value for key, value in binding.items() if key != "source_path"}
            for binding in source_bindings
        ]
        return normalized

    try:
        matches = without_source_paths(actual) == without_source_paths(expected)
    except StateError:
        raise
    if not matches:
        raise StateError(f"Scientific job manifest identity changed: {path}")
    for relative_path, expected_bytes in expected_file_bytes.items():
        target = path.parent / Path(*relative_path.split("/"))
        try:
            if not target.is_file() or target.is_symlink() or target.read_bytes() != expected_bytes:
                raise StateError(f"Scientific job artifact changed: {target}")
        except OSError as exc:
            raise StateError(f"Could not verify scientific job artifact: {target}") from exc


def render_job_template(
    definition: JobDefinition,
    template_name: str,
    parameters: Mapping[str, str | int | float | bool],
    *,
    registry: JobRegistry,
) -> bytes:
    """Render one declared UTF-8 template using strict substitution."""

    if template_name not in definition.templates:
        raise ConfigurationError(f"Undeclared job template: {template_name!r}")
    validated = _validate_parameters(definition, parameters)
    try:
        source = registry.resource_bytes(definition.key, template_name).decode("utf-8")
    except UnicodeError as exc:
        raise ArtifactError(f"Template is not valid UTF-8: {template_name}") from exc
    try:
        rendered = Template(source).substitute(
            {name: canonical_parameter_value(value) for name, value in validated.items()}
        )
    except (KeyError, IndexError, ValueError) as exc:
        raise ConfigurationError(f"Unresolved or malformed placeholder in {template_name}") from exc
    return rendered.encode("utf-8")


def materialize_job(request: JobRequest, *, registry: JobRegistry) -> MaterializedJob:
    """Prepare exact job bytes and publish a manifest without executing anything."""

    definition = registry.resolve(request.key)
    parameters = _validate_parameters(definition, request.parameters)
    bindings = _validate_binding_set(definition, request.inputs)
    working_directory = Path(request.working_directory)
    _validate_working_path(working_directory)
    if working_directory.exists() and not working_directory.is_dir():
        raise StateError(f"Working directory is not a directory: {working_directory}")

    input_bytes: dict[str, bytes] = {}
    input_hashes: dict[str, str] = {}
    for name, binding in bindings.items():
        data = _validate_source(binding)
        input_bytes[name] = data
        input_hashes[name] = sha256_bytes(data)

    rendered_bytes: dict[str, bytes] = {}
    rendered_hashes: dict[str, str] = {}
    for template_name in definition.templates:
        data = render_job_template(definition, template_name, parameters, registry=registry)
        rendered_bytes[template_name] = data
        rendered_hashes[template_name] = sha256_bytes(data)

    expected_file_bytes: dict[str, bytes] = {}
    for spec in definition.inputs:
        if spec.name in input_bytes:
            expected_file_bytes[spec.relative_path] = input_bytes[spec.name]
    template_names = set(definition.templates)
    for relative_path in definition.resources:
        if relative_path not in template_names:
            expected_file_bytes[relative_path] = registry.resource_bytes(request.key, relative_path)
    expected_file_bytes.update(rendered_bytes)
    expected_paths = set(expected_file_bytes)
    if len(expected_paths) != len(expected_file_bytes):
        raise ConfigurationError("Job resources, templates, and inputs have duplicate paths")
    output_paths = {spec.relative_path for spec in definition.outputs}
    if (expected_paths & output_paths) or (_MANIFEST_NAME in (expected_paths | output_paths)):
        raise ConfigurationError("Job declarations collide with published artifact paths")

    destination_paths = {
        relative_path: _safe_target(working_directory, relative_path)
        for relative_path in expected_file_bytes
    }
    manifest_path = _safe_target(working_directory, _MANIFEST_NAME)
    if manifest_path.exists() and not manifest_path.is_file():
        raise StateError(f"Scientific job manifest path is not a file: {manifest_path}")

    for relative_path, target in destination_paths.items():
        if target.exists():
            try:
                if (
                    target.is_symlink()
                    or not target.is_file()
                    or target.read_bytes() != expected_file_bytes[relative_path]
                ):
                    raise StateError(f"Scientific job artifact changed: {target}")
            except OSError as exc:
                raise StateError(f"Could not verify scientific job artifact: {target}") from exc

    definition_sha256 = registry.definition_hash(request.key)
    job_identity = {
        "key": request.key.canonical,
        "definition_sha256": definition_sha256,
        "inputs": [
            {
                "name": spec.name,
                "relative_path": spec.relative_path,
                "required": spec.required,
                "sha256": input_hashes[spec.name],
            }
            for spec in definition.inputs
            if spec.name in input_hashes
        ],
        "outputs": [_file_payload(spec) for spec in definition.outputs],
        "parameters": parameters,
        "backend_identity": request.backend_identity,
        "model_run_id": request.model_run_id,
    }
    job_run_id = "scientific_job_" + sha256_canonical_json(job_identity)
    source_bindings = [
        {
            "name": spec.name,
            "relative_path": spec.relative_path,
            "source_path": str(bindings[spec.name].source_path),
            "expected_sha256": bindings[spec.name].expected_sha256,
            "sha256": input_hashes[spec.name],
        }
        for spec in definition.inputs
        if spec.name in bindings
    ]
    file_hashes = {
        relative_path: sha256_bytes(data) for relative_path, data in expected_file_bytes.items()
    }
    manifest = _manifest_identity(
        job_run_id=job_run_id,
        definition_sha256=definition_sha256,
        key=request.key,
        parameters=parameters,
        backend_identity=request.backend_identity,
        model_run_id=request.model_run_id,
        source_bindings=source_bindings,
        expected_outputs=definition.outputs,
        files=file_hashes,
    )

    if working_directory.exists() and manifest_path.exists():
        _verify_existing_manifest(manifest_path, manifest, expected_file_bytes)
    else:
        working_directory.mkdir(parents=True, exist_ok=True)
        for relative_path, data in expected_file_bytes.items():
            target = destination_paths[relative_path]
            if target.exists():
                continue
            atomic_write_bytes(target, data)
        write_json(manifest_path, manifest)

    return MaterializedJob(
        job_run_id=job_run_id,
        key=request.key,
        working_directory=working_directory,
        definition_sha256=definition_sha256,
        input_sha256=input_hashes,
        rendered_sha256=rendered_hashes,
        backend_identity=request.backend_identity,
        model_run_id=request.model_run_id,
        expected_outputs=definition.outputs,
        manifest_path=manifest_path,
    )


__all__ = ["materialize_job", "render_job_template"]
