"""Typed validation case and reference-label records.

Validation used to pass nested dictionaries between preparation, execution,
and analysis.  That made it possible for a case to lose the model/dataset
association or for geometry metadata to disappear before GPUMD was called.
These records are the small, explicit boundary shared by those components.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from nepflow.domain.identities import StructureIdentity
from nepflow.domain.models import ModelRunRecord
from nepflow.domain.units import (
    VIRIAL_CONVENTION_POSITIVE_COMPRESSION,
    VIRIAL_TENSOR_CONVENTION_CARTESIAN_3X3,
)
from nepflow.errors import ValidationError
from nepflow.io.hashing import sha256_canonical_json
from nepflow.io.json import to_jsonable
from nepflow.mlip.simulation import StaticPredictionRequest

VALIDATION_CASE_SCHEMA = "nepflow.validation_case.v2"
VALIDATION_PREPARATION_SCHEMA = "nepflow.validation_preparation.v2"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

AtomMapping = tuple[tuple[int, int, int, int], ...]


def _replicates(value: Any) -> tuple[int, int, int]:
    values = tuple(int(item) for item in value)
    if len(values) != 3:
        raise ValidationError("validation case replicates must contain exactly three values")
    return values[0], values[1], values[2]


def _replication_mapping(
    atom_count: int,
    replicates: tuple[int, int, int],
) -> AtomMapping:
    """Return the deterministic reference-atom/replica provenance mapping."""

    return tuple(
        (reference_index, tx, ty, tz)
        for tx in range(replicates[0])
        for ty in range(replicates[1])
        for tz in range(replicates[2])
        for reference_index in range(atom_count)
    )


def _immutable_array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{label} is not numeric") from exc
    if array.shape != shape:
        raise ValidationError(f"{label} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValidationError(f"{label} contains non-finite values")
    result = np.array(array, copy=True)
    result.setflags(write=False)
    return result


def _pbc(value: Any) -> tuple[bool, bool, bool]:
    if isinstance(value, bool):
        return (value, value, value)
    values = tuple(bool(item) for item in value)
    if len(values) != 3:
        raise ValidationError("validation case pbc must contain exactly three flags")
    return values[0], values[1], values[2]


@dataclass(frozen=True, slots=True)
class ValidationReference:
    """Authoritative DFT labels and geometry for one validation case.

    This typed nested record intentionally has no independent persisted schema;
    ``ValidationCaseSpec`` owns the serialized case contract.
    """

    structure: StructureIdentity
    species: tuple[str, ...]
    positions_angstrom: np.ndarray
    cell_angstrom: np.ndarray
    pbc: tuple[bool, bool, bool]
    energy_ev: float
    forces_ev_per_angstrom: np.ndarray
    virial_ev: np.ndarray | None = None
    metadata: Mapping[str, Any] | None = None
    virial_convention: str = VIRIAL_CONVENTION_POSITIVE_COMPRESSION
    virial_tensor_convention: str = VIRIAL_TENSOR_CONVENTION_CARTESIAN_3X3

    def __post_init__(self) -> None:
        species = tuple(str(value) for value in self.species)
        if not species:
            raise ValidationError("validation reference must contain at least one atom")
        object.__setattr__(self, "species", species)
        object.__setattr__(
            self,
            "positions_angstrom",
            _immutable_array(
                self.positions_angstrom,
                (len(species), 3),
                "validation reference positions",
            ),
        )
        object.__setattr__(
            self,
            "cell_angstrom",
            _immutable_array(self.cell_angstrom, (3, 3), "validation reference cell"),
        )
        object.__setattr__(self, "pbc", _pbc(self.pbc))
        try:
            energy = float(self.energy_ev)
        except (TypeError, ValueError) as exc:
            raise ValidationError("validation reference energy is not numeric") from exc
        if not np.isfinite(energy):
            raise ValidationError("validation reference energy is not finite")
        object.__setattr__(self, "energy_ev", energy)
        object.__setattr__(
            self,
            "forces_ev_per_angstrom",
            _immutable_array(
                self.forces_ev_per_angstrom,
                (len(species), 3),
                "validation reference forces",
            ),
        )
        if self.virial_ev is not None:
            object.__setattr__(
                self,
                "virial_ev",
                _immutable_array(self.virial_ev, (3, 3), "validation reference virial"),
            )
        if self.virial_convention != VIRIAL_CONVENTION_POSITIVE_COMPRESSION:
            raise ValidationError(
                "validation reference virial must use the positive-compression convention"
            )
        if self.virial_tensor_convention != VIRIAL_TENSOR_CONVENTION_CARTESIAN_3X3:
            raise ValidationError(
                "validation reference virial must use Cartesian 3x3 tensor ordering"
            )
        if self.metadata is not None:
            object.__setattr__(self, "metadata", to_jsonable(dict(self.metadata)))

    @property
    def structure_id(self) -> str:
        return self.structure.structure_id

    @property
    def atom_count(self) -> int:
        return len(self.species)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "structure": self.structure.to_dict(),
            "species": list(self.species),
            "positions_angstrom": self.positions_angstrom.tolist(),
            "cell_angstrom": self.cell_angstrom.tolist(),
            "pbc": list(self.pbc),
            "energy_ev": self.energy_ev,
            "forces_ev_per_angstrom": self.forces_ev_per_angstrom.tolist(),
            "virial_ev": None if self.virial_ev is None else self.virial_ev.tolist(),
        }
        if self.metadata is not None:
            result["metadata"] = to_jsonable(self.metadata)
        return result

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ValidationReference":
        structure_value = value.get("structure", {})
        if isinstance(structure_value, Mapping):
            structure_id = structure_value.get("structure_id")
        else:
            structure_id = value.get("structure_id")
        if not isinstance(structure_id, str) or not structure_id.strip():
            raise ValidationError("persisted validation reference is missing structure_id")
        return cls(
            structure=StructureIdentity(
                structure_id,
                str(
                    structure_value.get("structure_id_version", "structure-v1")
                    if isinstance(structure_value, Mapping)
                    else "structure-v1"
                ),
            ),
            species=tuple(value["species"]),
            positions_angstrom=value["positions_angstrom"],
            cell_angstrom=value["cell_angstrom"],
            pbc=tuple(value["pbc"]),
            energy_ev=value["energy_ev"],
            forces_ev_per_angstrom=value["forces_ev_per_angstrom"],
            virial_ev=value.get("virial_ev"),
            metadata=value.get("metadata"),
            virial_convention=str(
                value.get("virial_convention") or VIRIAL_CONVENTION_POSITIVE_COMPRESSION
            ),
            virial_tensor_convention=str(
                value.get("virial_tensor_convention") or VIRIAL_TENSOR_CONVENTION_CARTESIAN_3X3
            ),
        )


@dataclass(frozen=True, slots=True)
class ValidationCaseSpec:
    """One immutable model/dataset-bound GPUMD validation case."""

    case_id: str
    ordinal: int
    model_run_id: str
    dataset_id: str
    reference: ValidationReference
    input_path: Path
    working_directory: Path
    output_path: Path
    protocol_key: str
    protocol_sha256: str
    replicates: tuple[int, int, int] = (1, 1, 1)
    virial_requested: bool = False
    schema_version: str = VALIDATION_CASE_SCHEMA
    atom_mapping: AtomMapping = ()
    scientific_job_run_id: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != VALIDATION_CASE_SCHEMA:
            raise ValidationError(
                f"unsupported validation case schema {self.schema_version!r}; "
                f"expected {VALIDATION_CASE_SCHEMA!r}"
            )
        for name in ("case_id", "model_run_id", "dataset_id"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValidationError(f"validation case {name} must not be blank")
            object.__setattr__(self, name, value)
        if not isinstance(self.protocol_key, str) or not self.protocol_key.strip():
            raise ValidationError("validation case protocol_key must not be blank")
        object.__setattr__(self, "protocol_key", self.protocol_key.strip())
        if (
            not isinstance(self.protocol_sha256, str)
            or _SHA256.fullmatch(self.protocol_sha256) is None
        ):
            raise ValidationError(
                "validation case protocol_sha256 must be a lowercase SHA-256 digest"
            )
        if self.scientific_job_run_id is not None:
            if (
                not isinstance(self.scientific_job_run_id, str)
                or not self.scientific_job_run_id.strip()
            ):
                raise ValidationError(
                    "validation case scientific_job_run_id must be nonblank when populated"
                )
            object.__setattr__(self, "scientific_job_run_id", self.scientific_job_run_id.strip())
        if self.ordinal < 0:
            raise ValidationError("validation case ordinal cannot be negative")
        replicates = tuple(int(value) for value in self.replicates)
        if len(replicates) != 3 or any(value < 1 for value in replicates):
            raise ValidationError("validation case replicates must be three positive integers")
        object.__setattr__(self, "replicates", replicates)
        mapping = tuple(tuple(int(component) for component in item) for item in self.atom_mapping)
        expected_count = self.reference.atom_count * int(np.prod(replicates))
        if not mapping:
            mapping = _replication_mapping(self.reference.atom_count, replicates)
        if len(mapping) != expected_count or any(len(item) != 4 for item in mapping):
            raise ValidationError(
                "validation case atom_mapping must contain exactly reference_atoms * replication_product entries"
            )
        counts = [0] * self.reference.atom_count
        seen: set[tuple[int, int, int, int]] = set()
        for reference_index, tx, ty, tz in mapping:
            if not 0 <= reference_index < self.reference.atom_count:
                raise ValidationError(
                    "validation case atom_mapping contains an invalid reference index"
                )
            if not (
                0 <= tx < replicates[0] and 0 <= ty < replicates[1] and 0 <= tz < replicates[2]
            ):
                raise ValidationError("validation case atom_mapping contains an invalid replica")
            key = (reference_index, tx, ty, tz)
            if key in seen:
                raise ValidationError("validation case atom_mapping contains a duplicate replica")
            seen.add(key)
            counts[reference_index] += 1
        expected_per_atom = int(np.prod(replicates))
        if counts != [expected_per_atom] * self.reference.atom_count:
            raise ValidationError(
                "validation case atom_mapping must include every reference atom once per replica"
            )
        if seen != set(_replication_mapping(self.reference.atom_count, replicates)):
            raise ValidationError(
                "validation case atom_mapping does not cover the declared replication factors"
            )
        object.__setattr__(self, "atom_mapping", mapping)
        object.__setattr__(self, "input_path", Path(self.input_path))
        object.__setattr__(self, "working_directory", Path(self.working_directory))
        object.__setattr__(self, "output_path", Path(self.output_path))
        expected_case_id = "validation_case_" + sha256_canonical_json(
            {
                "schema_version": VALIDATION_CASE_SCHEMA,
                "protocol_key": self.protocol_key,
                "protocol_sha256": self.protocol_sha256,
                "ordinal": int(self.ordinal),
                "model_run_id": str(self.model_run_id),
                "dataset_id": str(self.dataset_id),
                "structure_id": self.reference.structure_id,
                "replicates": [int(value) for value in self.replicates],
                "virial_requested": bool(self.virial_requested),
            }
        )
        if self.case_id != expected_case_id:
            raise ValidationError("validation case_id does not match its content identity")

    @classmethod
    def create(
        cls,
        *,
        ordinal: int,
        model_run_id: str,
        dataset_id: str,
        reference: ValidationReference,
        input_path: Path,
        working_directory: Path,
        output_path: Path,
        protocol_key: str,
        protocol_sha256: str,
        replicates: tuple[int, int, int] = (1, 1, 1),
        virial_requested: bool = False,
    ) -> "ValidationCaseSpec":
        payload = {
            "schema_version": VALIDATION_CASE_SCHEMA,
            "protocol_key": protocol_key,
            "protocol_sha256": protocol_sha256,
            "ordinal": int(ordinal),
            "model_run_id": str(model_run_id),
            "dataset_id": str(dataset_id),
            "structure_id": reference.structure_id,
            "replicates": [int(value) for value in replicates],
            "virial_requested": bool(virial_requested),
        }
        case_id = "validation_case_" + sha256_canonical_json(payload)
        return cls(
            case_id=case_id,
            ordinal=ordinal,
            model_run_id=model_run_id,
            dataset_id=dataset_id,
            reference=reference,
            input_path=input_path,
            working_directory=working_directory,
            output_path=output_path,
            protocol_key=protocol_key,
            protocol_sha256=protocol_sha256,
            replicates=replicates,
            virial_requested=virial_requested,
        )

    @property
    def structure_id(self) -> str:
        return self.reference.structure_id

    @property
    def atom_count(self) -> int:
        return self.reference.atom_count

    @property
    def cell_angstrom(self) -> np.ndarray:
        return self.reference.cell_angstrom

    @property
    def pbc(self) -> tuple[bool, bool, bool]:
        return self.reference.pbc

    @property
    def replication_mapping(self) -> AtomMapping:
        """Compatibility spelling for explicit replica provenance."""

        return self.atom_mapping

    @property
    def expected_species(self) -> tuple[str, ...]:
        return tuple(self.reference.species[item[0]] for item in self.atom_mapping)

    @property
    def expected_positions_angstrom(self) -> np.ndarray:
        positions = np.asarray(self.reference.positions_angstrom, dtype=float)
        cell = np.asarray(self.reference.cell_angstrom, dtype=float)
        return np.asarray(
            [
                positions[index] + tx * cell[0] + ty * cell[1] + tz * cell[2]
                for index, tx, ty, tz in self.atom_mapping
            ],
            dtype=float,
        )

    @property
    def expected_cell_angstrom(self) -> np.ndarray:
        return (
            np.asarray(self.reference.cell_angstrom, dtype=float)
            * np.asarray(self.replicates, dtype=float)[:, None]
        )

    def static_prediction_request(self, model: ModelRunRecord) -> StaticPredictionRequest:
        """Create the existing MLIP static-prediction request for this case."""

        if model.model_run_id != self.model_run_id:
            raise ValidationError("validation case model_run_id does not match the supplied model")
        if model.identity.dataset_id != self.dataset_id:
            raise ValidationError("validation case dataset_id does not match the supplied model")
        return StaticPredictionRequest(
            structure=self.reference.structure,
            model=model,
            input_path=self.input_path,
            working_directory=self.working_directory,
            atom_count=self.atom_count * int(np.prod(self.replicates)),
            virial_requested=self.virial_requested,
            species=self.reference.species,
            positions_angstrom=self.reference.positions_angstrom,
            cell_angstrom=self.reference.cell_angstrom,
            pbc=self.reference.pbc,
            expected_species=self.expected_species,
            expected_positions_angstrom=self.expected_positions_angstrom,
            expected_cell_angstrom=self.expected_cell_angstrom,
            expected_pbc=self.reference.pbc,
            atom_mapping=tuple(item[0] for item in self.atom_mapping),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "ordinal": self.ordinal,
            "model_run_id": self.model_run_id,
            "dataset_id": self.dataset_id,
            "protocol_key": self.protocol_key,
            "protocol_sha256": self.protocol_sha256,
            "structure_id": self.structure_id,
            "input_path": str(self.input_path),
            "working_directory": str(self.working_directory),
            "output_path": str(self.output_path),
            "scientific_job_run_id": self.scientific_job_run_id,
            "replicates": list(self.replicates),
            "virial_requested": self.virial_requested,
            "reference": self.reference.to_dict(),
            "atom_mapping": [
                {
                    "reference_index": reference_index,
                    "replica": [tx, ty, tz],
                }
                for reference_index, tx, ty, tz in self.atom_mapping
            ],
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ValidationCaseSpec":
        try:
            reference = ValidationReference.from_mapping(value["reference"])
            if "atom_mapping" not in value:
                raise ValidationError("persisted validation case is missing 'atom_mapping'")
            raw_mapping = value["atom_mapping"]
            if not isinstance(raw_mapping, (list, tuple)):
                raise ValidationError("persisted validation case atom_mapping must be a list")
            mapping = tuple(
                (
                    int(item["reference_index"]),
                    int(item["replica"][0]),
                    int(item["replica"][1]),
                    int(item["replica"][2]),
                )
                for item in raw_mapping
            )
            return cls(
                case_id=str(value["case_id"]),
                ordinal=int(value["ordinal"]),
                model_run_id=str(value["model_run_id"]),
                dataset_id=str(value["dataset_id"]),
                reference=reference,
                input_path=Path(str(value["input_path"])),
                working_directory=Path(str(value["working_directory"])),
                output_path=Path(str(value["output_path"])),
                protocol_key=str(value["protocol_key"]),
                protocol_sha256=str(value["protocol_sha256"]),
                replicates=_replicates(value.get("replicates", (1, 1, 1))),
                virial_requested=bool(value.get("virial_requested", False)),
                schema_version=str(value["schema_version"]),
                atom_mapping=mapping,
                scientific_job_run_id=(
                    None
                    if value.get("scientific_job_run_id") is None
                    else str(value["scientific_job_run_id"])
                ),
            )
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValidationError(f"persisted validation case is missing {exc.args[0]!r}") from exc


@dataclass(frozen=True, slots=True)
class ValidationPreparation:
    """Resolved model/dataset pair and its deterministic case matrix."""

    model_run_id: str
    dataset_id: str
    model_path: Path
    dataset_path: Path
    cases: tuple[ValidationCaseSpec, ...]
    protocol_key: str
    protocol_sha256: str
    schema_version: str = VALIDATION_PREPARATION_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != VALIDATION_PREPARATION_SCHEMA:
            raise ValidationError(
                f"unsupported validation preparation schema {self.schema_version!r}; "
                f"expected {VALIDATION_PREPARATION_SCHEMA!r}"
            )
        if not str(self.model_run_id).strip() or not str(self.dataset_id).strip():
            raise ValidationError("validation preparation requires model and dataset IDs")
        if not isinstance(self.protocol_key, str) or not self.protocol_key.strip():
            raise ValidationError("validation preparation protocol_key must not be blank")
        object.__setattr__(self, "protocol_key", self.protocol_key.strip())
        if (
            not isinstance(self.protocol_sha256, str)
            or _SHA256.fullmatch(self.protocol_sha256) is None
        ):
            raise ValidationError(
                "validation preparation protocol_sha256 must be a lowercase SHA-256 digest"
            )
        object.__setattr__(self, "model_path", Path(self.model_path))
        object.__setattr__(self, "dataset_path", Path(self.dataset_path))
        cases = tuple(self.cases)
        if tuple(case.ordinal for case in cases) != tuple(range(len(cases))):
            raise ValidationError("validation cases must have contiguous deterministic ordinals")
        for case in cases:
            if case.model_run_id != self.model_run_id or case.dataset_id != self.dataset_id:
                raise ValidationError("validation case identity does not match preparation")
            if (
                case.protocol_key != self.protocol_key
                or case.protocol_sha256 != self.protocol_sha256
            ):
                raise ValidationError(
                    "validation case protocol identity does not match preparation"
                )
            if case.scientific_job_run_id is None:
                raise ValidationError("validation preparation cannot contain an unbound case")
        object.__setattr__(self, "cases", cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_run_id": self.model_run_id,
            "dataset_id": self.dataset_id,
            "protocol_key": self.protocol_key,
            "protocol_sha256": self.protocol_sha256,
            "model_path": str(self.model_path),
            "dataset_path": str(self.dataset_path),
            "cases": [case.to_dict() for case in self.cases],
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ValidationPreparation":
        try:
            cases = tuple(ValidationCaseSpec.from_mapping(item) for item in value["cases"])
            return cls(
                model_run_id=str(value["model_run_id"]),
                dataset_id=str(value["dataset_id"]),
                model_path=Path(str(value["model_path"])),
                dataset_path=Path(str(value["dataset_path"])),
                cases=cases,
                protocol_key=str(value["protocol_key"]),
                protocol_sha256=str(value["protocol_sha256"]),
                schema_version=str(value["schema_version"]),
            )
        except KeyError as exc:
            raise ValidationError(
                f"persisted validation preparation is missing {exc.args[0]!r}"
            ) from exc


# ``ValidationCase`` is the concise public spelling used by callers that do
# not need to distinguish the immutable specification from runtime status.
ValidationCase = ValidationCaseSpec


__all__ = [
    "VALIDATION_CASE_SCHEMA",
    "VALIDATION_PREPARATION_SCHEMA",
    "ValidationCaseSpec",
    "ValidationCase",
    "ValidationPreparation",
    "ValidationReference",
    "AtomMapping",
]
