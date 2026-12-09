"""Immutable physical-property target and observation records."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PureWindowsPath
from types import MappingProxyType
from typing import Any

from ase.data import chemical_symbols

from nepflow.errors import ValidationError

SUPPORTED_PROPERTY_QUANTITIES = frozenset(
    {
        "lattice_a",
        "lattice_b",
        "lattice_c",
        "elastic_c11",
        "elastic_c12",
        "elastic_c13",
        "elastic_c33",
        "elastic_c44",
        "melting_temperature",
    }
)

_QUANTITY_UNITS = {
    "lattice_a": "Angstrom",
    "lattice_b": "Angstrom",
    "lattice_c": "Angstrom",
    "elastic_c11": "GPa",
    "elastic_c12": "GPa",
    "elastic_c13": "GPa",
    "elastic_c33": "GPa",
    "elastic_c44": "GPa",
    "melting_temperature": "K",
}
_ELEMENTS = frozenset(symbol for symbol in chemical_symbols if symbol)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_PROTOCOL_KEY = re.compile(r"[a-z][a-z0-9_]*:[a-z][a-z0-9_]*:v[1-9][0-9]*\Z")


def _strict_fields(
    value: Mapping[str, Any], required: set[str], allowed: set[str], label: str
) -> None:
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        raise ValidationError(f"Unknown fields in {label}: {sorted(unknown)!r}")
    if missing:
        raise ValidationError(f"Missing fields in {label}: {sorted(missing)!r}")


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label} must be a nonblank string")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValidationError(f"{label} must not contain control characters")
    return value.strip()


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{label} must be finite")
    return result


def _sha256(value: object, label: str) -> str:
    result = _text(value, label)
    if _SHA256.fullmatch(result) is None:
        raise ValidationError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _relative_structure_path(value: object) -> str:
    result = _text(value, "structure_path")
    if (
        "\\" in result
        or result.startswith("/")
        or result.startswith("~")
        or PureWindowsPath(result).is_absolute()
        or any(part in {"", ".", ".."} for part in result.split("/"))
    ):
        raise ValidationError("structure_path must be a normalized project-relative path")
    return result


def _scalar_mapping(value: object, label: str) -> Mapping[str, str | int | float | bool]:
    if not isinstance(value, Mapping):
        raise ValidationError(f"{label} must be an object")
    result: dict[str, str | int | float | bool] = {}
    for key, item in value.items():
        name = _text(key, f"{label} key")
        if not isinstance(item, (str, int, float, bool)):
            raise ValidationError(f"{label}.{name} must be a JSON scalar")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValidationError(f"{label}.{name} must be finite")
        result[name] = item
    return MappingProxyType(dict(sorted(result.items())))


@dataclass(frozen=True, slots=True)
class PropertyProtocolSpec:
    """Exact versioned scientific protocol key."""

    key: str

    def __post_init__(self) -> None:
        key = _text(self.key, "protocol.key")
        if _PROTOCOL_KEY.fullmatch(key) is None:
            raise ValidationError("protocol.key must use engine:protocol:version syntax")
        object.__setattr__(self, "key", key)

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PropertyProtocolSpec":
        if not isinstance(value, Mapping):
            raise ValidationError("protocol must be an object")
        _strict_fields(value, {"key"}, {"key"}, "protocol")
        return cls(key=value["key"])


@dataclass(frozen=True, slots=True)
class MeltingInputs:
    """Material-specific reference files and physical search interval."""

    solid_reference_path: str
    solid_reference_sha256: str
    liquid_reference_path: str
    liquid_reference_sha256: str
    temperature_low_K: float
    temperature_high_K: float

    def __post_init__(self) -> None:
        for phase in ("solid", "liquid"):
            path_field = f"{phase}_reference_path"
            hash_field = f"{phase}_reference_sha256"
            object.__setattr__(
                self, path_field, _relative_structure_path(getattr(self, path_field))
            )
            object.__setattr__(self, hash_field, _sha256(getattr(self, hash_field), hash_field))
        low = _finite(self.temperature_low_K, "temperature_low_K")
        high = _finite(self.temperature_high_K, "temperature_high_K")
        if not 0.0 < low < high:
            raise ValidationError("melting bracket must satisfy 0 < low < high")
        object.__setattr__(self, "temperature_low_K", low)
        object.__setattr__(self, "temperature_high_K", high)

    def to_dict(self) -> dict[str, Any]:
        return {
            "solid_reference_path": self.solid_reference_path,
            "solid_reference_sha256": self.solid_reference_sha256,
            "liquid_reference_path": self.liquid_reference_path,
            "liquid_reference_sha256": self.liquid_reference_sha256,
            "temperature_low_K": self.temperature_low_K,
            "temperature_high_K": self.temperature_high_K,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MeltingInputs":
        if not isinstance(value, Mapping):
            raise ValidationError("melting_inputs must be an object")
        fields = {
            "solid_reference_path",
            "solid_reference_sha256",
            "liquid_reference_path",
            "liquid_reference_sha256",
            "temperature_low_K",
            "temperature_high_K",
        }
        _strict_fields(value, fields, fields, "melting_inputs")
        return cls(
            solid_reference_path=value["solid_reference_path"],
            solid_reference_sha256=value["solid_reference_sha256"],
            liquid_reference_path=value["liquid_reference_path"],
            liquid_reference_sha256=value["liquid_reference_sha256"],
            temperature_low_K=value["temperature_low_K"],
            temperature_high_K=value["temperature_high_K"],
        )


@dataclass(frozen=True, slots=True)
class PropertyTarget:
    """One immutable known physical-property target."""

    property_id: str
    quantity: str
    composition: tuple[tuple[str, float], ...]
    phase: str
    structure_path: str
    structure_sha256: str
    temperature_K: float
    pressure_GPa: float
    reference_value: float
    reference_unit: str
    tolerance: float
    weight: float
    family_id: str
    hard_gate: bool
    gate_max_abs: float | None
    provenance: str
    protocol: PropertyProtocolSpec
    melting_inputs: MeltingInputs | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "property_id", _text(self.property_id, "property_id"))
        quantity = _text(self.quantity, "quantity")
        if quantity not in SUPPORTED_PROPERTY_QUANTITIES:
            raise ValidationError(f"Unsupported property quantity: {quantity!r}")
        object.__setattr__(self, "quantity", quantity)
        composition = self.composition
        if isinstance(composition, Mapping):
            composition = tuple(composition.items())
        try:
            raw_entries = tuple(composition)
        except TypeError as exc:
            raise ValidationError("composition must contain element/fraction pairs") from exc
        try:
            entries = tuple(
                (
                    symbol,
                    _finite(fraction, "composition fraction"),
                )
                for symbol, fraction in raw_entries
                if isinstance(symbol, str)
            )
        except (TypeError, ValueError) as exc:
            raise ValidationError("composition must contain element/fraction pairs") from exc
        if not entries:
            raise ValidationError("composition must not be empty")
        if len(entries) != len(raw_entries):
            raise ValidationError("composition symbols must be strings")
        if len({symbol for symbol, _fraction in entries}) != len(entries):
            raise ValidationError("composition contains duplicate elements")
        for symbol, fraction in entries:
            if symbol not in _ELEMENTS or fraction <= 0.0:
                raise ValidationError("composition contains an invalid element or fraction")
        if not math.isclose(
            sum(fraction for _symbol, fraction in entries), 1.0, rel_tol=0.0, abs_tol=1.0e-8
        ):
            raise ValidationError("composition fractions must sum to one")
        object.__setattr__(self, "composition", tuple(sorted(entries)))
        object.__setattr__(self, "phase", _text(self.phase, "phase"))
        object.__setattr__(self, "structure_path", _relative_structure_path(self.structure_path))
        object.__setattr__(
            self, "structure_sha256", _sha256(self.structure_sha256, "structure_sha256")
        )
        temperature = _finite(self.temperature_K, "temperature_K")
        if temperature < 0.0:
            raise ValidationError("temperature_K must be nonnegative")
        object.__setattr__(self, "temperature_K", temperature)
        object.__setattr__(self, "pressure_GPa", _finite(self.pressure_GPa, "pressure_GPa"))
        object.__setattr__(
            self, "reference_value", _finite(self.reference_value, "reference_value")
        )
        if quantity == "melting_temperature" and self.reference_value <= 0.0:
            raise ValidationError("melting-temperature references must be positive")
        unit = _text(self.reference_unit, "reference_unit")
        if unit != _QUANTITY_UNITS[quantity]:
            raise ValidationError(
                f"{quantity} requires reference_unit={_QUANTITY_UNITS[quantity]!r}"
            )
        object.__setattr__(self, "reference_unit", unit)
        tolerance = _finite(self.tolerance, "tolerance")
        if tolerance <= 0.0:
            raise ValidationError("tolerance must be positive")
        object.__setattr__(self, "tolerance", tolerance)
        weight = _finite(self.weight, "weight")
        if weight < 0.0:
            raise ValidationError("weight must be nonnegative")
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "family_id", _text(self.family_id, "family_id"))
        if type(self.hard_gate) is not bool:
            raise ValidationError("hard_gate must be a boolean")
        if self.hard_gate:
            gate = _finite(self.gate_max_abs, "gate_max_abs")
            if gate <= 0.0 or gate < tolerance:
                raise ValidationError("hard gate maximum must be positive and at least tolerance")
            object.__setattr__(self, "gate_max_abs", gate)
        elif self.gate_max_abs is not None:
            raise ValidationError("soft-only targets must have gate_max_abs=null")
        object.__setattr__(self, "provenance", _text(self.provenance, "provenance"))
        if not isinstance(self.protocol, PropertyProtocolSpec):
            raise ValidationError("protocol must be a PropertyProtocolSpec")
        if quantity == "melting_temperature":
            if self.protocol.key == "gpumd:two_phase_melting:v1":
                if not isinstance(self.melting_inputs, MeltingInputs):
                    raise ValidationError("legacy v1 melting requires melting_inputs")
            elif self.protocol.key == "gpumd:two_phase_melting:v2":
                if self.melting_inputs is not None:
                    raise ValidationError(
                        "automatic v2 melting does not accept supplied melting_inputs"
                    )
            else:
                raise ValidationError("unsupported melting protocol")
        elif self.melting_inputs is not None:
            raise ValidationError("melting_inputs is only valid for melting_temperature")

    def to_dict(self) -> dict[str, Any]:
        result = {
            "property_id": self.property_id,
            "quantity": self.quantity,
            "composition": {symbol: fraction for symbol, fraction in self.composition},
            "phase": self.phase,
            "structure_path": self.structure_path,
            "structure_sha256": self.structure_sha256,
            "temperature_K": self.temperature_K,
            "pressure_GPa": self.pressure_GPa,
            "reference_value": self.reference_value,
            "reference_unit": self.reference_unit,
            "tolerance": self.tolerance,
            "weight": self.weight,
            "family_id": self.family_id,
            "hard_gate": self.hard_gate,
            "gate_max_abs": self.gate_max_abs,
            "provenance": self.provenance,
            "protocol": self.protocol.to_dict(),
        }
        if self.melting_inputs is not None:
            result["melting_inputs"] = self.melting_inputs.to_dict()
        return result

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PropertyTarget":
        if not isinstance(value, Mapping):
            raise ValidationError("target must be an object")
        fields = {
            "property_id",
            "quantity",
            "composition",
            "phase",
            "structure_path",
            "structure_sha256",
            "temperature_K",
            "pressure_GPa",
            "reference_value",
            "reference_unit",
            "tolerance",
            "weight",
            "family_id",
            "hard_gate",
            "gate_max_abs",
            "provenance",
            "protocol",
        }
        _strict_fields(value, fields, fields | {"melting_inputs"}, "target")
        if "melting_inputs" in value and value["quantity"] != "melting_temperature":
            raise ValidationError("melting_inputs is only valid for melting_temperature")
        composition = value["composition"]
        if not isinstance(composition, Mapping):
            raise ValidationError("target.composition must be an object")
        return cls(
            property_id=value["property_id"],
            quantity=value["quantity"],
            composition=tuple(composition.items()),
            phase=value["phase"],
            structure_path=value["structure_path"],
            structure_sha256=value["structure_sha256"],
            temperature_K=value["temperature_K"],
            pressure_GPa=value["pressure_GPa"],
            reference_value=value["reference_value"],
            reference_unit=value["reference_unit"],
            tolerance=value["tolerance"],
            weight=value["weight"],
            family_id=value["family_id"],
            hard_gate=value["hard_gate"],
            gate_max_abs=value["gate_max_abs"],
            provenance=value["provenance"],
            protocol=PropertyProtocolSpec.from_mapping(value["protocol"]),
            melting_inputs=(
                MeltingInputs.from_mapping(value["melting_inputs"])
                if "melting_inputs" in value
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class PropertyTargetSet:
    """Immutable collection of targets and explicit family importance."""

    targets: tuple[PropertyTarget, ...]
    family_weights: Mapping[str, float]
    schema_version: str = "nepflow.property_targets.v1"

    def __post_init__(self) -> None:
        if self.schema_version != "nepflow.property_targets.v1":
            raise ValidationError(f"Unsupported property target schema: {self.schema_version!r}")
        targets = tuple(self.targets)
        if not targets:
            raise ValidationError("property target set must contain at least one target")
        if not all(isinstance(target, PropertyTarget) for target in targets):
            raise ValidationError("targets must contain PropertyTarget values")
        if len({target.property_id for target in targets}) != len(targets):
            raise ValidationError("property target IDs must be unique")
        object.__setattr__(
            self, "targets", tuple(sorted(targets, key=lambda target: target.property_id))
        )
        if not isinstance(self.family_weights, Mapping):
            raise ValidationError("family_weights must be an object")
        weights: dict[str, float] = {}
        for family, value in self.family_weights.items():
            name = _text(family, "family weight ID")
            weight = _finite(value, f"family_weights.{name}")
            if weight < 0.0:
                raise ValidationError("family weights must be nonnegative")
            weights[name] = weight
        target_families = {target.family_id for target in targets}
        if set(weights) != target_families:
            raise ValidationError("family_weights must exactly cover target family IDs")
        for family, weight in weights.items():
            if weight > 0.0 and not any(
                target.family_id == family and target.weight > 0.0 for target in targets
            ):
                raise ValidationError("positive-weight families require a positive-weight target")
        object.__setattr__(self, "family_weights", MappingProxyType(dict(sorted(weights.items()))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "family_weights": dict(self.family_weights),
            "targets": [target.to_dict() for target in self.targets],
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PropertyTargetSet":
        if not isinstance(value, Mapping):
            raise ValidationError("property target set must be an object")
        fields = {"schema_version", "family_weights", "targets"}
        _strict_fields(value, fields, fields, "property target set")
        targets = value["targets"]
        if not isinstance(targets, (list, tuple)):
            raise ValidationError("property target set targets must be an array")
        return cls(
            targets=tuple(PropertyTarget.from_mapping(item) for item in targets),
            family_weights=value["family_weights"],
            schema_version=value["schema_version"],
        )


@dataclass(frozen=True, slots=True)
class PropertyObservation:
    """One valid numeric property measurement, without gate status."""

    property_id: str
    quantity: str
    model_run_id: str
    scientific_job_run_id: str
    value: float
    unit: str
    protocol_key: str
    protocol_sha256: str
    conditions: Mapping[str, str | float | int | bool]
    source_sha256: Mapping[str, str]
    uncertainty: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "property_id", _text(self.property_id, "property_id"))
        quantity = _text(self.quantity, "quantity")
        if quantity not in SUPPORTED_PROPERTY_QUANTITIES:
            raise ValidationError(f"Unsupported property quantity: {quantity!r}")
        object.__setattr__(self, "quantity", quantity)
        for name in ("model_run_id", "scientific_job_run_id"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        object.__setattr__(self, "value", _finite(self.value, "value"))
        unit = _text(self.unit, "unit")
        if unit != _QUANTITY_UNITS[quantity]:
            raise ValidationError(f"{quantity} requires unit={_QUANTITY_UNITS[quantity]!r}")
        object.__setattr__(self, "unit", unit)
        protocol_key = _text(self.protocol_key, "protocol_key")
        if _PROTOCOL_KEY.fullmatch(protocol_key) is None:
            raise ValidationError("protocol_key must use engine:protocol:version syntax")
        object.__setattr__(self, "protocol_key", protocol_key)
        object.__setattr__(
            self, "protocol_sha256", _sha256(self.protocol_sha256, "protocol_sha256")
        )
        object.__setattr__(self, "conditions", _scalar_mapping(self.conditions, "conditions"))
        if not isinstance(self.source_sha256, Mapping) or not self.source_sha256:
            raise ValidationError("source_sha256 must be a nonempty object")
        hashes = {
            _text(key, "source_sha256 key"): _sha256(value, f"source_sha256.{key}")
            for key, value in self.source_sha256.items()
        }
        object.__setattr__(self, "source_sha256", MappingProxyType(dict(sorted(hashes.items()))))
        if self.uncertainty is not None:
            uncertainty = _finite(self.uncertainty, "uncertainty")
            if uncertainty < 0.0:
                raise ValidationError("uncertainty must be nonnegative")
            object.__setattr__(self, "uncertainty", uncertainty)

    def to_dict(self) -> dict[str, Any]:
        return {
            "property_id": self.property_id,
            "quantity": self.quantity,
            "model_run_id": self.model_run_id,
            "scientific_job_run_id": self.scientific_job_run_id,
            "value": self.value,
            "unit": self.unit,
            "protocol_key": self.protocol_key,
            "protocol_sha256": self.protocol_sha256,
            "conditions": dict(self.conditions),
            "source_sha256": dict(self.source_sha256),
            "uncertainty": self.uncertainty,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PropertyObservation":
        if not isinstance(value, Mapping):
            raise ValidationError("property observation must be an object")
        required = {
            "property_id",
            "quantity",
            "model_run_id",
            "scientific_job_run_id",
            "value",
            "unit",
            "protocol_key",
            "protocol_sha256",
            "conditions",
            "source_sha256",
        }
        _strict_fields(value, required, required | {"uncertainty"}, "property observation")
        return cls(
            property_id=value["property_id"],
            quantity=value["quantity"],
            model_run_id=value["model_run_id"],
            scientific_job_run_id=value["scientific_job_run_id"],
            value=value["value"],
            unit=value["unit"],
            protocol_key=value["protocol_key"],
            protocol_sha256=value["protocol_sha256"],
            conditions=value["conditions"],
            source_sha256=value["source_sha256"],
            uncertainty=value.get("uncertainty"),
        )


__all__ = [
    "SUPPORTED_PROPERTY_QUANTITIES",
    "MeltingInputs",
    "PropertyObservation",
    "PropertyProtocolSpec",
    "PropertyTarget",
    "PropertyTargetSet",
]
