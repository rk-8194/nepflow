"""Typed, scheduler-neutral scientific job definitions and requests."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Literal

from nepflow.errors import ConfigurationError

_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*\Z")
_VERSION = re.compile(r"v[1-9][0-9]*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_KINDS = frozenset({"str", "int", "float", "bool"})
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{index}" for index in range(1, 10)),
        *(f"lpt{index}" for index in range(1, 10)),
    }
)

ParameterKind = Literal["str", "int", "float", "bool"]
JobDefinitionKind = Literal["template", "driver"]


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigurationError(f"{field} must be a non-empty string")
    if "\x00" in value:
        raise ConfigurationError(f"{field} must not contain NUL")
    return value


def _require_identifier(value: object, field: str) -> str:
    text = _require_text(value, field)
    if _IDENTIFIER.fullmatch(text) is None:
        raise ConfigurationError(
            f"{field} must match [a-z][a-z0-9_]*; got {text!r}"
        )
    return text


def _validate_relative_path(value: object, field: str) -> str:
    text = _require_text(value, field)
    if "\\" in text or text.startswith("/"):
        raise ConfigurationError(f"{field} must be a relative POSIX path")
    if PureWindowsPath(text).drive or PureWindowsPath(text).root:
        raise ConfigurationError(f"{field} must not contain a drive or root")
    parts = text.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ConfigurationError(f"{field} contains an unsafe path: {text!r}")
    for part in parts:
        if any(character in part for character in '<>:"|?*') or any(
            ord(character) < 32 for character in part
        ):
            raise ConfigurationError(f"{field} contains a forbidden filename: {text!r}")
        if part != part.rstrip(" ."):
            raise ConfigurationError(f"{field} contains a forbidden filename: {text!r}")
        if part.rstrip(" .").lower() in _WINDOWS_RESERVED_NAMES:
            raise ConfigurationError(f"{field} contains a forbidden filename: {text!r}")
    if str(PurePosixPath(text)) != text:
        raise ConfigurationError(f"{field} must be normalized POSIX-style")
    return text


def _validate_value(value: object, kind: ParameterKind, field: str) -> None:
    if kind == "str":
        if not isinstance(value, str):
            raise ConfigurationError(f"{field} must be a string")
        if "\x00" in value:
            raise ConfigurationError(f"{field} must not contain NUL")
    elif kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigurationError(f"{field} must be an integer")
    elif kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(f"{field} must be a float")
        if not isinstance(value, float) or not math.isfinite(value):
            raise ConfigurationError(f"{field} must be a finite float")
    elif kind == "bool":
        if not isinstance(value, bool):
            raise ConfigurationError(f"{field} must be a boolean")
    else:  # pragma: no cover - guarded by JobParameterSpec
        raise ConfigurationError(f"Unknown parameter kind: {kind!r}")


def validate_parameter_value(value: object, spec: JobParameterSpec, *, field: str) -> None:
    """Validate one already-typed value against its declared parameter spec."""

    _validate_value(value, spec.kind, field)
    if spec.choices and value not in spec.choices:
        raise ConfigurationError(f"{field} is not one of the declared choices")


def canonical_parameter_value(value: str | int | float | bool) -> str:
    """Return the text form used by strict template substitution."""

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


@dataclass(frozen=True, slots=True)
class JobKey:
    """Exact versioned scientific protocol identity."""

    engine: str
    protocol: str
    version: str

    def __post_init__(self) -> None:
        _require_identifier(self.engine, "engine")
        _require_identifier(self.protocol, "protocol")
        version = _require_text(self.version, "version")
        if _VERSION.fullmatch(version) is None:
            raise ConfigurationError(
                f"version must match v[1-9][0-9]*; got {version!r}"
            )

    @property
    def canonical(self) -> str:
        return f"{self.engine}:{self.protocol}:{self.version}"


@dataclass(frozen=True, slots=True)
class JobParameterSpec:
    """One explicitly declared, typed scientific parameter."""

    name: str
    kind: ParameterKind
    required: bool = True
    choices: tuple[str | int | float | bool, ...] = ()

    def __post_init__(self) -> None:
        name = _require_identifier(self.name, "parameter name")
        if not isinstance(self.kind, str) or self.kind not in _KINDS:
            raise ConfigurationError(f"Unknown parameter kind: {self.kind!r}")
        if not isinstance(self.required, bool):
            raise ConfigurationError("parameter required must be a boolean")
        choices = tuple(self.choices)
        for index, choice in enumerate(choices):
            _validate_value(choice, self.kind, f"parameter {name!r} choice {index}")
        if len(set(choices)) != len(choices):
            raise ConfigurationError(f"Parameter {name!r} has duplicate choices")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "choices", choices)


@dataclass(frozen=True, slots=True)
class JobFileSpec:
    """Logical input/output binding and its private working-directory path."""

    name: str
    relative_path: str
    required: bool = True

    def __post_init__(self) -> None:
        name = _require_text(self.name, "file specification name")
        relative_path = _validate_relative_path(self.relative_path, "relative_path")
        if not isinstance(self.required, bool):
            raise ConfigurationError("file specification required must be a boolean")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "relative_path", relative_path)


@dataclass(frozen=True, slots=True)
class JobDefinition:
    """Immutable packaged definition for one exact scientific protocol."""

    key: JobKey
    kind: JobDefinitionKind
    templates: tuple[str, ...]
    resources: tuple[str, ...]
    inputs: tuple[JobFileSpec, ...]
    outputs: tuple[JobFileSpec, ...]
    parameters: tuple[JobParameterSpec, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.key, JobKey):
            raise ConfigurationError("definition key must be a JobKey")
        if not isinstance(self.kind, str) or self.kind not in {"template", "driver"}:
            raise ConfigurationError(f"Unknown job definition kind: {self.kind!r}")
        templates = tuple(
            _validate_relative_path(value, "template path") for value in self.templates
        )
        resources = tuple(
            _validate_relative_path(value, "resource path") for value in self.resources
        )
        inputs = tuple(self.inputs)
        outputs = tuple(self.outputs)
        parameters = tuple(self.parameters)
        if not outputs:
            raise ConfigurationError("A job definition must declare at least one output")
        if len(set(templates)) != len(templates):
            raise ConfigurationError("Job definition has duplicate templates")
        if len(set(resources)) != len(resources):
            raise ConfigurationError("Job definition has duplicate resources")
        if not set(templates).issubset(resources):
            raise ConfigurationError("Every template must also be a declared resource")
        if not all(isinstance(item, JobFileSpec) for item in (*inputs, *outputs)):
            raise ConfigurationError("inputs and outputs must contain JobFileSpec values")
        if not all(isinstance(item, JobParameterSpec) for item in parameters):
            raise ConfigurationError("parameters must contain JobParameterSpec values")
        _check_unique((item.name for item in inputs), "input names")
        _check_unique((item.relative_path for item in inputs), "input paths")
        _check_unique((item.name for item in outputs), "output names")
        input_paths = {item.relative_path for item in inputs}
        output_paths = {item.relative_path for item in outputs}
        if input_paths & output_paths:
            raise ConfigurationError("Input and output paths must be distinct")
        if input_paths & set(resources) or output_paths & set(resources):
            raise ConfigurationError("Job file paths must be distinct from resources")
        _check_unique((item.relative_path for item in outputs), "output paths")
        _check_unique((item.name for item in parameters), "parameter names")
        object.__setattr__(self, "templates", templates)
        object.__setattr__(self, "resources", resources)
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "parameters", parameters)


def _check_unique(values: Iterable[str], label: str) -> None:
    items = tuple(values)
    if len(set(items)) != len(items):
        raise ConfigurationError(f"Duplicate {label} are not allowed")


@dataclass(frozen=True, slots=True)
class JobInputBinding:
    """One explicit source file and the hash it is expected to have."""

    name: str
    source_path: Path
    expected_sha256: str

    def __post_init__(self) -> None:
        name = _require_text(self.name, "input binding name")
        if not isinstance(self.source_path, Path):
            raise ConfigurationError("input source_path must be a pathlib.Path")
        expected = _require_text(self.expected_sha256, "expected_sha256")
        if _SHA256.fullmatch(expected) is None:
            raise ConfigurationError("expected_sha256 must be a lowercase SHA-256 digest")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "source_path", Path(self.source_path))


@dataclass(frozen=True, slots=True)
class JobRequest:
    """A request to prepare one passive scientific job."""

    key: JobKey
    working_directory: Path
    parameters: Mapping[str, str | int | float | bool]
    inputs: tuple[JobInputBinding, ...]
    backend_identity: str
    model_run_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, JobKey):
            raise ConfigurationError("request key must be a JobKey")
        if not isinstance(self.working_directory, Path):
            raise ConfigurationError("working_directory must be a pathlib.Path")
        try:
            parameters = dict(self.parameters)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("parameters must be a mapping") from exc
        if any(not isinstance(name, str) for name in parameters):
            raise ConfigurationError("parameter names must be strings")
        inputs = tuple(self.inputs)
        if not all(isinstance(item, JobInputBinding) for item in inputs):
            raise ConfigurationError("inputs must contain JobInputBinding values")
        if not isinstance(self.backend_identity, str) or not self.backend_identity:
            raise ConfigurationError("backend_identity must be a non-empty string")
        if "\x00" in self.backend_identity:
            raise ConfigurationError("backend_identity must not contain NUL")
        if self.model_run_id is not None and (
            not isinstance(self.model_run_id, str)
            or not self.model_run_id
            or "\x00" in self.model_run_id
        ):
            raise ConfigurationError("model_run_id must be None or a non-empty string")
        object.__setattr__(self, "parameters", MappingProxyType(parameters))
        object.__setattr__(self, "inputs", inputs)


@dataclass(frozen=True, slots=True)
class MaterializedJob:
    """Description of a prepared scientific job; no execution is implied."""

    job_run_id: str
    key: JobKey
    working_directory: Path
    definition_sha256: str
    input_sha256: Mapping[str, str]
    rendered_sha256: Mapping[str, str]
    backend_identity: str
    model_run_id: str | None
    expected_outputs: tuple[JobFileSpec, ...]
    manifest_path: Path

    def __post_init__(self) -> None:
        if not isinstance(self.job_run_id, str) or not self.job_run_id:
            raise ConfigurationError("job_run_id must be a non-empty string")
        if not isinstance(self.key, JobKey):
            raise ConfigurationError("materialized key must be a JobKey")
        object.__setattr__(self, "input_sha256", MappingProxyType(dict(self.input_sha256)))
        object.__setattr__(
            self, "rendered_sha256", MappingProxyType(dict(self.rendered_sha256))
        )
        object.__setattr__(self, "expected_outputs", tuple(self.expected_outputs))


__all__ = [
    "JobDefinition",
    "JobDefinitionKind",
    "JobFileSpec",
    "JobInputBinding",
    "JobKey",
    "JobParameterSpec",
    "JobRequest",
    "MaterializedJob",
    "ParameterKind",
    "canonical_parameter_value",
    "validate_parameter_value",
]
