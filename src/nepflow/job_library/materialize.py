"""Strict, passive materialisation and verification of scientific jobs."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

from nepflow.errors import ArtifactError, ConfigurationError, StateError
from nepflow.io.atomic import atomic_write_bytes
from nepflow.io.hashing import sha256_bytes, sha256_canonical_json, sha256_file
from nepflow.io.json import read_json_object, write_json

from .models import (
    JobDefinition,
    JobFileSpec,
    JobInputBinding,
    JobKey,
    JobRequest,
    MaterializedJob,
    canonical_parameter_value,
    safe_job_path,
    validate_parameter_value,
)
from .registry import JobRegistry

_MANIFEST_NAME = "scientific_job_manifest.json"
_MANIFEST_SCHEMA = "nepflow.scientific_job_manifest.v1"
_MANIFEST_FIELDS = {
    "schema_version",
    "job_run_id",
    "definition_sha256",
    "context",
    "source_bindings",
    "input_sha256",
    "rendered_sha256",
    "files",
    "expected_outputs",
}
_CONTEXT_FIELDS = {"key", "parameters", "backend_identity", "model_run_id"}
_KEY_FIELDS = {"engine", "protocol", "version", "canonical"}
_BINDING_FIELDS = {"name", "relative_path", "required", "source_path", "expected_sha256", "sha256"}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SAFE_TEMPLATE_VALUE = re.compile(r"[A-Za-z0-9_./:+-]+\Z")


@dataclass(frozen=True, slots=True)
class _MaterializationPlan:
    definition: JobDefinition
    parameters: dict[str, str | int | float | bool]
    bindings: dict[str, JobInputBinding]
    input_hashes: dict[str, str]
    rendered_hashes: dict[str, str]
    files: dict[str, bytes]
    definition_sha256: str
    manifest: dict[str, Any]


def _file_payload(spec: JobFileSpec) -> dict[str, Any]:
    return {"name": spec.name, "relative_path": spec.relative_path, "required": spec.required}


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
        if source.is_symlink() or not source.is_file() or not os.path.isfile(source):
            raise OSError("source is not a regular, non-symlink file")
        data = source.read_bytes()
    except (OSError, ValueError) as exc:
        raise ArtifactError(f"Input source is missing or not a regular file: {source}") from exc
    actual = sha256_bytes(data)
    if actual != binding.expected_sha256:
        raise ArtifactError(
            f"Input binding {binding.name!r} does not match expected SHA-256: {source}"
        )
    return data


def _validate_bindings(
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
    missing = {name for name, spec in declared.items() if spec.required and name not in names}
    if missing:
        raise ConfigurationError(f"Missing required input bindings: {sorted(missing)!r}")
    return dict(zip(names, bindings))


def _render_bytes(
    definition: JobDefinition,
    template_name: str,
    parameters: Mapping[str, str | int | float | bool],
    source: bytes,
) -> bytes:
    if template_name not in definition.templates:
        raise ConfigurationError(f"Undeclared job template: {template_name!r}")
    try:
        text = source.decode("utf-8")
        values = {name: canonical_parameter_value(value) for name, value in parameters.items()}
        if any(_SAFE_TEMPLATE_VALUE.fullmatch(value) is None for value in values.values()):
            raise ConfigurationError("Template substitution values must be safe single tokens")
        return Template(text).substitute(values).encode("utf-8")
    except UnicodeError as exc:
        raise ArtifactError(f"Template is not valid UTF-8: {template_name}") from exc
    except (KeyError, IndexError, ValueError) as exc:
        raise ConfigurationError(f"Unresolved or malformed placeholder in {template_name}") from exc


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
    return _render_bytes(
        definition,
        template_name,
        validated,
        registry.resource_bytes(definition.key, template_name),
    )


def _identity_payload(
    definition: JobDefinition,
    parameters: Mapping[str, str | int | float | bool],
    input_hashes: Mapping[str, str],
    *,
    definition_sha256: str,
    backend_identity: str,
    model_run_id: str | None,
) -> dict[str, Any]:
    return {
        "key": definition.key.canonical,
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
        "parameters": dict(parameters),
        "backend_identity": backend_identity,
        "model_run_id": model_run_id,
    }


def _manifest_identity(
    *,
    job_run_id: str,
    definition_sha256: str,
    key: JobKey,
    parameters: Mapping[str, str | int | float | bool],
    backend_identity: str,
    model_run_id: str | None,
    source_bindings: list[dict[str, Any]],
    input_hashes: Mapping[str, str],
    rendered_hashes: Mapping[str, str],
    files: Mapping[str, str],
    expected_outputs: tuple[JobFileSpec, ...],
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
        "input_sha256": dict(input_hashes),
        "rendered_sha256": dict(rendered_hashes),
        "files": dict(files),
        "expected_outputs": [_file_payload(spec) for spec in expected_outputs],
    }


def _declared_paths(definition: JobDefinition) -> set[str]:
    return {
        _MANIFEST_NAME,
        "attempts",
        "run_scientific_job.sh",
        "stdout.log",
        "stderr.log",
        *definition.resources,
        *definition.templates,
        *(spec.relative_path for spec in definition.inputs),
        *(spec.relative_path for spec in definition.outputs),
    }


def _existing_files(root: Path) -> set[str]:
    if not root.exists():
        return set()
    if root.is_symlink():
        raise StateError(f"Job directory is a symlink: {root}")
    files: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise StateError(f"Job directory contains a symlink: {path}")
        if path.is_file():
            files.add(path.relative_to(root).as_posix())
    return files


def _preflight_paths(
    working_directory: Path,
    definition: JobDefinition,
    expected_files: Mapping[str, bytes],
) -> None:
    if working_directory.exists() and not working_directory.is_dir():
        raise StateError(f"Working directory is not a directory: {working_directory}")
    for relative_path in _declared_paths(definition):
        safe_job_path(working_directory, relative_path, error_type=StateError)
    if working_directory.exists() and not (working_directory / _MANIFEST_NAME).exists():
        existing = _existing_files(working_directory)
        unexpected = existing - set(expected_files)
        if unexpected:
            raise StateError(
                f"Unmanifested job directory contains unexpected files: {sorted(unexpected)!r}"
            )
        for output in definition.outputs:
            if safe_job_path(
                working_directory, output.relative_path, error_type=StateError
            ).exists():
                raise StateError(
                    f"Unmanifested job directory contains stale output: {output.relative_path}"
                )


def _manifest_without_source_locations(manifest: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(manifest)
    bindings = normalized.get("source_bindings")
    if not isinstance(bindings, list):
        raise StateError("Scientific job manifest source_bindings is malformed")
    normalized["source_bindings"] = [
        {key: value for key, value in item.items() if key != "source_path"}
        for item in bindings
        if isinstance(item, dict)
    ]
    if len(normalized["source_bindings"]) != len(bindings):
        raise StateError("Scientific job manifest source_bindings is malformed")
    return normalized


def _verify_expected_files(root: Path, files: Mapping[str, bytes]) -> None:
    for relative_path, expected in files.items():
        target = safe_job_path(root, relative_path, error_type=StateError)
        if not target.is_file() or target.is_symlink() or target.read_bytes() != expected:
            raise StateError(f"Scientific job artifact changed: {target}")


def _strict_manifest(manifest: Mapping[str, Any]) -> None:
    if set(manifest) != _MANIFEST_FIELDS:
        raise StateError("Scientific job manifest fields are not exact")
    context = manifest.get("context")
    if not isinstance(context, Mapping) or set(context) != _CONTEXT_FIELDS:
        raise StateError("Scientific job manifest context is malformed")
    key = context.get("key")
    if not isinstance(key, Mapping) or set(key) != _KEY_FIELDS:
        raise StateError("Scientific job manifest key is malformed")


def verify_materialized_job(job: MaterializedJob) -> MaterializedJob:
    """Verify the immutable manifest, identity and bytes for a materialised job."""

    root = Path(job.working_directory)
    manifest_path = Path(job.manifest_path)
    safe_job_path(root, _MANIFEST_NAME, error_type=StateError)
    expected_manifest = root / _MANIFEST_NAME
    if manifest_path.resolve(strict=False) != expected_manifest.resolve(strict=False):
        raise StateError("Scientific job manifest is outside its working directory")
    if not root.is_dir() or not manifest_path.is_file() or manifest_path.is_symlink():
        raise StateError("Scientific job manifest or working directory is missing")
    try:
        manifest = read_json_object(manifest_path, error_type=StateError)
    except (OSError, UnicodeError, ValueError) as exc:
        raise StateError(f"Could not read scientific job manifest: {manifest_path}") from exc
    _strict_manifest(manifest)
    context = manifest["context"]
    key = context["key"]
    if manifest["schema_version"] != _MANIFEST_SCHEMA:
        raise StateError("Unsupported scientific job manifest schema")
    if manifest["job_run_id"] != job.job_run_id:
        raise StateError("Scientific job manifest job identity changed")
    if manifest["definition_sha256"] != job.definition_sha256:
        raise StateError("Scientific job manifest definition hash changed")
    if key["canonical"] != job.key.canonical or (
        key["engine"],
        key["protocol"],
        key["version"],
    ) != (job.key.engine, job.key.protocol, job.key.version):
        raise StateError("Scientific job manifest key changed")
    if context["backend_identity"] != job.backend_identity:
        raise StateError("Scientific job manifest backend identity changed")
    if context["model_run_id"] != job.model_run_id:
        raise StateError("Scientific job manifest model identity changed")
    if not isinstance(context["parameters"], Mapping):
        raise StateError("Scientific job manifest parameters are malformed")

    expected_outputs = [_file_payload(spec) for spec in job.expected_outputs]
    if manifest["expected_outputs"] != expected_outputs:
        raise StateError("Scientific job manifest expected outputs changed")
    for field, expected in (
        ("input_sha256", dict(job.input_sha256)),
        ("rendered_sha256", dict(job.rendered_sha256)),
    ):
        value = manifest[field]
        if (
            not isinstance(value, Mapping)
            or any(
                not isinstance(name, str)
                or not isinstance(digest, str)
                or _SHA256.fullmatch(digest) is None
                for name, digest in value.items()
            )
            or dict(value) != expected
        ):
            raise StateError(f"Scientific job manifest {field} changed")

    bindings = manifest["source_bindings"]
    if not isinstance(bindings, list):
        raise StateError("Scientific job manifest source bindings are malformed")
    binding_names: set[str] = set()
    for binding in bindings:
        if not isinstance(binding, Mapping) or set(binding) != _BINDING_FIELDS:
            raise StateError("Scientific job manifest source binding is malformed")
        if (
            not isinstance(binding["name"], str)
            or not isinstance(binding["relative_path"], str)
            or not isinstance(binding["required"], bool)
            or not isinstance(binding["source_path"], str)
            or not isinstance(binding["expected_sha256"], str)
            or not isinstance(binding["sha256"], str)
            or _SHA256.fullmatch(binding["expected_sha256"]) is None
            or _SHA256.fullmatch(binding["sha256"]) is None
        ):
            raise StateError("Scientific job manifest source binding types are malformed")
        if binding["name"] in binding_names:
            raise StateError("Scientific job manifest has duplicate source bindings")
        binding_names.add(binding["name"])
        if job.input_sha256.get(binding["name"]) != binding["sha256"]:
            raise StateError("Scientific job manifest input hash changed")
        if binding["expected_sha256"] != binding["sha256"]:
            raise StateError("Scientific job manifest source hash is inconsistent")

    files = manifest["files"]
    if not isinstance(files, Mapping):
        raise StateError("Scientific job manifest files are malformed")
    for relative_path, expected_hash in files.items():
        if not isinstance(relative_path, str) or not isinstance(expected_hash, str):
            raise StateError("Scientific job manifest file hash entry is malformed")
        if _SHA256.fullmatch(expected_hash) is None:
            raise StateError("Scientific job manifest file hash is malformed")
        target = safe_job_path(root, relative_path, error_type=StateError)
        if not target.is_file() or target.is_symlink() or sha256_file(target) != expected_hash:
            raise StateError(f"Scientific job materialised file changed: {target}")
    required_paths = {binding["relative_path"] for binding in bindings} | set(
        manifest["rendered_sha256"]
    )
    if not required_paths.issubset(files):
        raise StateError("Scientific job manifest omits declared materialised files")

    identity = {
        "key": job.key.canonical,
        "definition_sha256": job.definition_sha256,
        "inputs": [
            {
                "name": binding["name"],
                "relative_path": binding["relative_path"],
                "required": binding["required"],
                "sha256": binding["sha256"],
            }
            for binding in bindings
        ],
        "outputs": expected_outputs,
        "parameters": dict(context["parameters"]),
        "backend_identity": job.backend_identity,
        "model_run_id": job.model_run_id,
    }
    expected_run_id = "scientific_job_" + sha256_canonical_json(identity)
    if expected_run_id != job.job_run_id:
        raise StateError("Scientific job manifest canonical job identity changed")
    actual_manifest_hash = sha256_file(manifest_path)
    if actual_manifest_hash != job.manifest_sha256:
        raise StateError("Scientific job manifest hash changed")
    return job


def _build_plan(request: JobRequest, registry: JobRegistry) -> _MaterializationPlan:
    definition, packaged, definition_sha256 = registry._resolve_snapshot(request.key)
    parameters = _validate_parameters(definition, request.parameters)
    bindings = _validate_bindings(definition, request.inputs)
    input_bytes: dict[str, bytes] = {}
    input_hashes: dict[str, str] = {}
    for name, binding in bindings.items():
        data = _validate_source(binding)
        input_bytes[name] = data
        input_hashes[name] = sha256_bytes(data)

    rendered_bytes = {
        template: _render_bytes(definition, template, parameters, packaged[template])
        for template in definition.templates
    }
    rendered_hashes = {name: sha256_bytes(data) for name, data in rendered_bytes.items()}
    files: dict[str, bytes] = {}
    for spec in definition.inputs:
        if spec.name in input_bytes:
            files[spec.relative_path] = input_bytes[spec.name]
    for path, data in packaged.items():
        if path not in definition.templates:
            files[path] = data
    files.update(rendered_bytes)
    source_bindings = [
        {
            "name": spec.name,
            "relative_path": spec.relative_path,
            "required": spec.required,
            "source_path": str(bindings[spec.name].source_path),
            "expected_sha256": bindings[spec.name].expected_sha256,
            "sha256": input_hashes[spec.name],
        }
        for spec in definition.inputs
        if spec.name in bindings
    ]
    identity = _identity_payload(
        definition,
        parameters,
        input_hashes,
        definition_sha256=definition_sha256,
        backend_identity=request.backend_identity,
        model_run_id=request.model_run_id,
    )
    job_run_id = "scientific_job_" + sha256_canonical_json(identity)
    manifest = _manifest_identity(
        job_run_id=job_run_id,
        definition_sha256=definition_sha256,
        key=request.key,
        parameters=parameters,
        backend_identity=request.backend_identity,
        model_run_id=request.model_run_id,
        source_bindings=source_bindings,
        input_hashes=input_hashes,
        rendered_hashes=rendered_hashes,
        files={path: sha256_bytes(data) for path, data in files.items()},
        expected_outputs=definition.outputs,
    )
    return _MaterializationPlan(
        definition=definition,
        parameters=parameters,
        bindings=bindings,
        input_hashes=input_hashes,
        rendered_hashes=rendered_hashes,
        files=files,
        definition_sha256=definition_sha256,
        manifest=manifest,
    )


def _manifest_matches(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return _manifest_without_source_locations(actual) == _manifest_without_source_locations(
        expected
    )


def materialize_job(request: JobRequest, *, registry: JobRegistry) -> MaterializedJob:
    """Prepare exact job bytes and publish a manifest without executing anything."""

    plan = _build_plan(request, registry)
    working_directory = Path(request.working_directory)
    _preflight_paths(working_directory, plan.definition, plan.files)
    manifest_path = safe_job_path(working_directory, _MANIFEST_NAME, error_type=StateError)
    existing_manifest = manifest_path.is_file() and not manifest_path.is_symlink()
    if manifest_path.exists() and not existing_manifest:
        raise StateError(f"Scientific job manifest path is not a regular file: {manifest_path}")

    if existing_manifest:
        actual_manifest = read_json_object(manifest_path, error_type=StateError)
        if not _manifest_matches(actual_manifest, plan.manifest):
            raise StateError(f"Scientific job manifest identity changed: {manifest_path}")
        _verify_expected_files(working_directory, plan.files)
    else:
        working_directory.mkdir(parents=True, exist_ok=True)
        for relative_path, data in plan.files.items():
            target = safe_job_path(working_directory, relative_path, error_type=StateError)
            if target.exists():
                if target.is_symlink() or not target.is_file() or target.read_bytes() != data:
                    raise StateError(f"Scientific job artifact changed: {target}")
                continue
            atomic_write_bytes(target, data)
        write_json(manifest_path, plan.manifest)

    manifest_sha256 = sha256_file(manifest_path)
    if manifest_sha256 is None:  # pragma: no cover - required=True
        raise StateError(f"Could not hash scientific job manifest: {manifest_path}")
    job = MaterializedJob(
        job_run_id=plan.manifest["job_run_id"],
        key=request.key,
        working_directory=working_directory,
        definition_sha256=plan.definition_sha256,
        input_sha256=plan.input_hashes,
        rendered_sha256=plan.rendered_hashes,
        backend_identity=request.backend_identity,
        model_run_id=request.model_run_id,
        expected_outputs=plan.definition.outputs,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
    )
    return verify_materialized_job(job)


__all__ = ["materialize_job", "render_job_template", "verify_materialized_job"]
