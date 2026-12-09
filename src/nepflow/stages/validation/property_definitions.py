"""Versioned internal property dispatch and scoring policy."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from nepflow.errors import ConfigurationError
from nepflow.job_library import JobKey

from .target_csv import TargetRow

PROPERTY_POLICY_VERSION = "nepflow.pure_element_properties.v1"
PHASE_AWARE_PROPERTY_POLICY_VERSION = "nepflow.pure_element_properties.phase_aware.v1"


@dataclass(frozen=True, slots=True)
class PropertyDefinition:
    quantity: str
    unit: str
    family_id: str
    protocol_key: JobKey
    tolerance: float
    temperature_K: float = 0.0
    pressure_GPa: float = 0.0
    weight: float = 1.0
    hard_gate: bool = False
    gate_max_abs: float | None = None


_LATTICE = JobKey("gpumd", "equilibrium_lattice", "v1")
_ELASTIC = JobKey("gpumd", "elastic_constants", "v1")
_HCP_LATTICE = JobKey("gpumd", "equilibrium_lattice_hcp", "v1")
_HCP_ELASTIC = JobKey("gpumd", "elastic_constants_hcp", "v1")
_MELTING = JobKey("gpumd", "two_phase_melting", "v2")
_DEFINITIONS = MappingProxyType(
    {
        "a": PropertyDefinition("lattice_a", "Angstrom", "lattice", _LATTICE, 0.015),
        "b": PropertyDefinition("lattice_b", "Angstrom", "lattice", _LATTICE, 0.015),
        "c": PropertyDefinition("lattice_c", "Angstrom", "lattice", _LATTICE, 0.015),
        "C11": PropertyDefinition("elastic_c11", "GPa", "elasticity", _ELASTIC, 25.0),
        "C12": PropertyDefinition("elastic_c12", "GPa", "elasticity", _ELASTIC, 25.0),
        "C44": PropertyDefinition("elastic_c44", "GPa", "elasticity", _ELASTIC, 25.0),
        "Tm": PropertyDefinition("melting_temperature", "K", "melting", _MELTING, 100.0),
    }
)
_HCP_DEFINITIONS = MappingProxyType(
    {
        "a": PropertyDefinition("lattice_a", "Angstrom", "lattice", _HCP_LATTICE, 0.015),
        "b": PropertyDefinition("lattice_b", "Angstrom", "lattice", _HCP_LATTICE, 0.015),
        "c": PropertyDefinition("lattice_c", "Angstrom", "lattice", _HCP_LATTICE, 0.015),
        "C11": PropertyDefinition("elastic_c11", "GPa", "elasticity", _HCP_ELASTIC, 25.0),
        "C12": PropertyDefinition("elastic_c12", "GPa", "elasticity", _HCP_ELASTIC, 25.0),
        "C13": PropertyDefinition("elastic_c13", "GPa", "elasticity", _HCP_ELASTIC, 25.0),
        "C33": PropertyDefinition("elastic_c33", "GPa", "elasticity", _HCP_ELASTIC, 25.0),
        "C44": PropertyDefinition("elastic_c44", "GPa", "elasticity", _HCP_ELASTIC, 25.0),
        "Tm": PropertyDefinition("melting_temperature", "K", "melting", _MELTING, 100.0),
    }
)
_CUBIC = frozenset({"bcc", "fcc"})
_HCP = frozenset({"hcp"})


def resolve_property_definition(row: TargetRow) -> PropertyDefinition:
    """Resolve one syntactically valid target row to a supported policy."""

    if row.phase in _CUBIC:
        definitions = _DEFINITIONS
    elif row.phase in _HCP:
        definitions = _HCP_DEFINITIONS
    else:
        raise ConfigurationError(
            f"phase {row.phase!r} is not supported by the current validation protocols"
        )
    definition = definitions.get(row.property_name)
    if definition is None:
        raise ConfigurationError(f"property {row.property_name!r} is not supported for {row.phase}")
    if row.property_name == "Tm" and row.value <= 0.0:
        raise ConfigurationError("melting-temperature references must be positive")
    return definition


def resolve_family_weights(
    definitions: tuple[PropertyDefinition, ...],
) -> dict[str, float]:
    """Assign equal family importance to the selected property definitions."""

    return {definition.family_id: 1.0 for definition in definitions}


__all__ = [
    "PROPERTY_POLICY_VERSION",
    "PHASE_AWARE_PROPERTY_POLICY_VERSION",
    "PropertyDefinition",
    "resolve_family_weights",
    "resolve_property_definition",
]
