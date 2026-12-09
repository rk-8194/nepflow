"""Bounded, model-derived preparation of GPUMD melting configurations.

This module deliberately has no reference-temperature or target-property input.
It searches a versioned, finite temperature policy using only a verified
equilibrium relaxation, the candidate NEP artifact, and measured GPUMD output.
The policy is provisional: failure to find a verified solid/liquid overlap is
an undetermined scientific result, not evidence that the model has no melting
point.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib.resources import files
from io import StringIO
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.io import write as ase_write
from ase.neighborlist import neighbor_list

from nepflow.domain.identities import canonical_structure_text
from nepflow.errors import ConfigurationError, MlipError, StateError
from nepflow.hpc.process import ProcessRunner
from nepflow.io.atomic import atomic_write_text
from nepflow.io.hashing import sha256_bytes, sha256_canonical_json, sha256_file
from nepflow.io.json import canonical_json_bytes, dumps, loads, read_json_object
from nepflow.job_library import MaterializedJob, verify_materialized_job
from nepflow.mlip.gpumd.lattice import is_relaxation_key, relaxation_key_for_phase
from nepflow.mlip.nep.artifacts import parse_nep_cutoff_angstrom
from nepflow.stages.validation.preparation import cell_perpendicular_heights_angstrom

from .melting import (
    _copy_exact,
    _format_number,
    _frame_time_ps,
    _q6_scores,
    _read_frames,
    _required_hash,
    _validate_frame,
    _write_trial_model,
)


_SETTINGS_SCHEMA = "nepflow.melting_preparation.v1"
_SUMMARY_SCHEMA = "nepflow.melting_preparation_summary.v1"
_CHECKPOINT_SCHEMA = "nepflow.melting_preparation_checkpoint.v2"
_INTERFACE_SEED_DISTANCE_FRACTION = 0.25
_Q6_REFERENCE_CUTOFF_FACTOR = 1.12
_Q6_REFERENCE_MIN_NEIGHBORS = 4
_SLAB_BINS = 16

_SETTINGS_FIELDS = frozenset(
    {
        "schema_version",
        "temperature_min_K",
        "temperature_max_K",
        "temperature_growth_factor",
        "max_temperature_probes",
        "max_preparation_candidates",
        "timestep_fs",
        "equilibration_steps",
        "production_steps",
        "sample_stride",
        "thermo_stride",
        "thermostat_period_steps",
        "barostat_period_steps",
        "minimum_transverse_A",
        "minimum_phase_thickness_A",
        "max_atoms",
        "max_total_preparation_md_steps",
        "solid_order_fraction_min",
        "liquid_order_fraction_max",
        "solid_msd_max_A2",
        "liquid_msd_min_A2",
        "minimum_interface_distance_A",
        "max_lateral_strain_fraction",
        "max_mean_pressure_error_GPa",
        "max_mean_temperature_error_fraction",
        "classifier_overlap_limit",
        "random_seed",
    }
)


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ConfigurationError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise ConfigurationError(f"{label} must be finite")
    return result


def _integer(value: object, label: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigurationError(f"{label} must be an integer at least {minimum}")
    return value


def _sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise StateError(f"{label} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True)
class MeltingPreparationSettings:
    """Strict typed form of the literal v2 bounded-preparation policy."""

    schema_version: str
    temperature_min_K: float
    temperature_max_K: float
    temperature_growth_factor: float
    max_temperature_probes: int
    max_preparation_candidates: int
    timestep_fs: float
    equilibration_steps: int
    production_steps: int
    sample_stride: int
    thermo_stride: int
    thermostat_period_steps: int
    barostat_period_steps: int
    minimum_transverse_A: float
    minimum_phase_thickness_A: float
    max_atoms: int
    max_total_preparation_md_steps: int
    solid_order_fraction_min: float
    liquid_order_fraction_max: float
    solid_msd_max_A2: float
    liquid_msd_min_A2: float
    minimum_interface_distance_A: float
    max_lateral_strain_fraction: float
    max_mean_pressure_error_GPa: float
    max_mean_temperature_error_fraction: float
    classifier_overlap_limit: float
    random_seed: int
    _literal_sha256: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.schema_version != _SETTINGS_SCHEMA:
            raise ConfigurationError("unsupported melting preparation settings schema")
        for name in (
            "temperature_min_K",
            "temperature_max_K",
            "temperature_growth_factor",
            "timestep_fs",
            "minimum_transverse_A",
            "minimum_phase_thickness_A",
            "solid_order_fraction_min",
            "liquid_order_fraction_max",
            "solid_msd_max_A2",
            "liquid_msd_min_A2",
            "minimum_interface_distance_A",
            "max_lateral_strain_fraction",
            "max_mean_pressure_error_GPa",
            "max_mean_temperature_error_fraction",
            "classifier_overlap_limit",
        ):
            value = _finite(getattr(self, name), name)
            if value <= 0.0:
                raise ConfigurationError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        for name in (
            "max_temperature_probes",
            "max_preparation_candidates",
            "equilibration_steps",
            "production_steps",
            "sample_stride",
            "thermo_stride",
            "thermostat_period_steps",
            "barostat_period_steps",
            "max_atoms",
            "max_total_preparation_md_steps",
        ):
            _integer(getattr(self, name), name)
        _integer(self.random_seed, "random_seed", minimum=0)
        if not 0.0 < self.temperature_min_K < self.temperature_max_K:
            raise ConfigurationError("temperature bounds must satisfy 0 < min < max")
        if self.temperature_growth_factor <= 1.0:
            raise ConfigurationError("temperature_growth_factor must be greater than one")
        for name in (
            "solid_order_fraction_min",
            "liquid_order_fraction_max",
            "max_lateral_strain_fraction",
            "classifier_overlap_limit",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ConfigurationError(f"{name} must lie in [0, 1]")
        if self.solid_order_fraction_min <= self.liquid_order_fraction_max:
            raise ConfigurationError("solid and liquid order thresholds must be separated")
        if self.solid_msd_max_A2 >= self.liquid_msd_min_A2:
            raise ConfigurationError("solid and liquid MSD thresholds must be separated")
        for stride in (self.sample_stride, self.thermo_stride):
            if self.production_steps % stride != 0:
                raise ConfigurationError("production_steps must be divisible by output strides")
        for period in (self.thermostat_period_steps, self.barostat_period_steps):
            if self.equilibration_steps % period != 0 or self.production_steps % period != 0:
                raise ConfigurationError(
                    "MD steps must be divisible by thermostat/barostat periods"
                )
        if self.barostat_period_steps < 200:
            raise ConfigurationError("barostat_period_steps must be at least 200")
        if self.max_total_preparation_md_steps < self.equilibration_steps + self.production_steps:
            raise ConfigurationError("preparation MD budget is smaller than one segment")

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, object],
        *,
        literal_bytes: bytes | None = None,
    ) -> "MeltingPreparationSettings":
        if set(value) != _SETTINGS_FIELDS:
            raise ConfigurationError("melting preparation settings fields are not exact")
        settings = cls(**value)  # type: ignore[arg-type]
        digest = sha256_bytes(literal_bytes or canonical_json_bytes(settings.to_mapping()))
        object.__setattr__(settings, "_literal_sha256", digest)
        return settings

    def to_mapping(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in (
                "schema_version",
                "temperature_min_K",
                "temperature_max_K",
                "temperature_growth_factor",
                "max_temperature_probes",
                "max_preparation_candidates",
                "timestep_fs",
                "equilibration_steps",
                "production_steps",
                "sample_stride",
                "thermo_stride",
                "thermostat_period_steps",
                "barostat_period_steps",
                "minimum_transverse_A",
                "minimum_phase_thickness_A",
                "max_atoms",
                "max_total_preparation_md_steps",
                "solid_order_fraction_min",
                "liquid_order_fraction_max",
                "solid_msd_max_A2",
                "liquid_msd_min_A2",
                "minimum_interface_distance_A",
                "max_lateral_strain_fraction",
                "max_mean_pressure_error_GPa",
                "max_mean_temperature_error_fraction",
                "classifier_overlap_limit",
                "random_seed",
            )
        }

    @property
    def settings_sha256(self) -> str:
        return self._literal_sha256 or sha256_bytes(canonical_json_bytes(self.to_mapping()))

    @property
    def segment_steps(self) -> int:
        return self.equilibration_steps + self.production_steps


def load_melting_preparation_settings(
    path: Path | None = None,
) -> MeltingPreparationSettings:
    """Load and hash the packaged literal v2 policy, or an explicit policy file."""

    if path is None:
        resource = files("nepflow.job_library").joinpath(
            "gpumd", "two_phase_melting", "v2", "preparation.json"
        )
        data = resource.read_bytes()
    else:
        source = Path(path)
        if source.is_symlink() or not source.is_file():
            raise ConfigurationError(f"melting preparation settings are not a file: {source}")
        data = source.read_bytes()
    try:
        value = loads(data.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ConfigurationError("melting preparation settings are not valid UTF-8 JSON") from exc
    if not isinstance(value, Mapping):
        raise ConfigurationError("melting preparation settings must be a JSON object")
    return MeltingPreparationSettings.from_mapping(value, literal_bytes=data)


def probe_temperatures(settings: MeltingPreparationSettings) -> tuple[float, ...]:
    """Return the finite, model-independent geometric temperature probe sequence."""

    values = [settings.temperature_min_K]
    while len(values) < settings.max_temperature_probes and values[-1] < settings.temperature_max_K:
        values.append(
            min(settings.temperature_max_K, values[-1] * settings.temperature_growth_factor)
        )
    return tuple(values)


def preparation_run_in(
    temperature: float,
    settings: MeltingPreparationSettings,
    *,
    mode: str,
) -> str:
    """Render one concrete GPUMD preparation segment input."""

    t = _format_number(temperature)
    if mode == "iso":
        ensemble = f"ensemble npt_mttk temp {t} {t} iso 0 0"
    elif mode == "aniso":
        ensemble = f"ensemble npt_mttk temp {t} {t} aniso 0 0"
    elif mode == "z":
        ensemble = f"ensemble npt_mttk temp {t} {t} z 0 0"
    elif mode == "nvt":
        ensemble = f"ensemble nvt_mttk temp {t} {t}"
    else:
        raise ConfigurationError(f"invalid melting preparation mode: {mode}")
    ensemble += f" tperiod {settings.thermostat_period_steps}"
    if mode != "nvt":
        ensemble += f" pperiod {settings.barostat_period_steps}"
    return "\n".join(
        (
            "potential nep.txt",
            f"time_step {_format_number(settings.timestep_fs)}",
            ensemble,
            f"run {settings.equilibration_steps}",
            ensemble,
            f"dump_thermo {settings.thermo_stride}",
            f"dump_xyz {settings.sample_stride} trajectory.xyz precision double",
            f"dump_restart {settings.production_steps}",
            f"run {settings.production_steps}",
            "",
        )
    )


@dataclass(frozen=True, slots=True)
class PhaseEvidence:
    """Raw and reduced evidence for one fixed-cell phase classification."""

    classification: Literal["solid", "liquid", "indeterminate"]
    temperature_K: float
    order_fraction_mean: float
    msd_A2: float
    diffusion_sustained: bool
    q6_cutoff_A: float
    order_threshold: float
    q6_median: float
    q6_min: float
    q6_max: float
    pressure_components_GPa: tuple[float, ...]
    pressure_error_GPa: float
    frame_times_ps: tuple[float, ...]
    order_fraction_series: tuple[float, ...]
    msd_series_A2: tuple[float, ...]
    final_window_start: int
    rule: str
    reason: str | None = None
    thermo_temperature_mean_K: float = 0.0
    thermo_temperature_std_K: float = 0.0

    def __post_init__(self) -> None:
        if self.classification not in {"solid", "liquid", "indeterminate"}:
            raise MlipError("invalid preparation phase classification")
        for name in (
            "temperature_K",
            "order_fraction_mean",
            "msd_A2",
            "q6_cutoff_A",
            "order_threshold",
            "q6_median",
            "q6_min",
            "q6_max",
            "pressure_error_GPa",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise MlipError(f"phase evidence {name} is nonfinite")
            object.__setattr__(self, name, value)
        for name in ("thermo_temperature_mean_K", "thermo_temperature_std_K"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise MlipError(f"phase evidence {name} is invalid")
            object.__setattr__(self, name, value)
        if len(self.pressure_components_GPa) != 6:
            raise MlipError("phase evidence pressure must contain six components")
        times = tuple(float(value) for value in self.frame_times_ps)
        orders = tuple(float(value) for value in self.order_fraction_series)
        msd = tuple(float(value) for value in self.msd_series_A2)
        if not times or len(times) != len(orders) or len(times) != len(msd):
            raise MlipError("phase evidence series are incomplete")
        if any(right <= left for left, right in zip(times, times[1:])):
            raise MlipError("phase evidence times are not strictly increasing")
        object.__setattr__(self, "frame_times_ps", times)
        object.__setattr__(self, "order_fraction_series", orders)
        object.__setattr__(self, "msd_series_A2", msd)
        object.__setattr__(
            self,
            "pressure_components_GPa",
            tuple(float(v) for v in self.pressure_components_GPa),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "temperature_K": self.temperature_K,
            "order_fraction_mean": self.order_fraction_mean,
            "msd_A2": self.msd_A2,
            "diffusion_sustained": self.diffusion_sustained,
            "q6_cutoff_A": self.q6_cutoff_A,
            "order_threshold": self.order_threshold,
            "q6_median": self.q6_median,
            "q6_min": self.q6_min,
            "q6_max": self.q6_max,
            "pressure_components_GPa": list(self.pressure_components_GPa),
            "pressure_error_GPa": self.pressure_error_GPa,
            "frame_times_ps": list(self.frame_times_ps),
            "order_fraction_series": list(self.order_fraction_series),
            "msd_series_A2": list(self.msd_series_A2),
            "final_window_start": self.final_window_start,
            "rule": self.rule,
            "reason": self.reason,
            "thermo_temperature_mean_K": self.thermo_temperature_mean_K,
            "thermo_temperature_std_K": self.thermo_temperature_std_K,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PhaseEvidence":
        return cls(
            classification=value["classification"],
            temperature_K=value["temperature_K"],
            order_fraction_mean=value["order_fraction_mean"],
            msd_A2=value["msd_A2"],
            diffusion_sustained=value["diffusion_sustained"],
            q6_cutoff_A=value["q6_cutoff_A"],
            order_threshold=value["order_threshold"],
            q6_median=value["q6_median"],
            q6_min=value["q6_min"],
            q6_max=value["q6_max"],
            pressure_components_GPa=tuple(value["pressure_components_GPa"]),
            pressure_error_GPa=value["pressure_error_GPa"],
            frame_times_ps=tuple(value["frame_times_ps"]),
            order_fraction_series=tuple(value["order_fraction_series"]),
            msd_series_A2=tuple(value["msd_series_A2"]),
            final_window_start=value["final_window_start"],
            rule=value["rule"],
            reason=value.get("reason"),
            thermo_temperature_mean_K=value.get("thermo_temperature_mean_K", 0.0),
            thermo_temperature_std_K=value.get("thermo_temperature_std_K", 0.0),
        )


@dataclass(frozen=True, slots=True)
class PreparationSegment:
    """Immutable evidence for one sequential GPUMD preparation segment."""

    segment_id: str
    phase: str
    temperature_K: float
    mode: str
    seed: int
    steps: int
    directory: Path
    input_geometry_sha256: str
    model_xyz_sha256: str
    nep_txt_sha256: str
    output_geometry_sha256: str
    trajectory_sha256: str
    thermo_sha256: str
    run_in_sha256: str
    stdout_sha256: str
    stderr_sha256: str
    restart_sha256: str
    evidence: PhaseEvidence | None = None

    def __post_init__(self) -> None:
        if not self.segment_id.strip() or not self.phase.strip() or not self.mode.strip():
            raise MlipError("preparation segment identity fields must be nonblank")
        if self.seed < 0 or self.steps <= 0:
            raise MlipError("preparation segment seed/steps are invalid")
        if not math.isfinite(float(self.temperature_K)) or self.temperature_K <= 0.0:
            raise MlipError("preparation segment temperature is invalid")
        for name in (
            "input_geometry_sha256",
            "model_xyz_sha256",
            "nep_txt_sha256",
            "output_geometry_sha256",
            "trajectory_sha256",
            "thermo_sha256",
            "run_in_sha256",
            "stdout_sha256",
            "stderr_sha256",
            "restart_sha256",
        ):
            _sha256(getattr(self, name), f"segment {name}")
        object.__setattr__(self, "directory", Path(self.directory))

    def to_dict(self) -> dict[str, object]:
        return {
            "segment_id": self.segment_id,
            "phase": self.phase,
            "temperature_K": self.temperature_K,
            "mode": self.mode,
            "seed": self.seed,
            "steps": self.steps,
            "directory": str(self.directory),
            "input_geometry_sha256": self.input_geometry_sha256,
            "model_xyz_sha256": self.model_xyz_sha256,
            "nep_txt_sha256": self.nep_txt_sha256,
            "output_geometry_sha256": self.output_geometry_sha256,
            "trajectory_sha256": self.trajectory_sha256,
            "thermo_sha256": self.thermo_sha256,
            "run_in_sha256": self.run_in_sha256,
            "stdout_sha256": self.stdout_sha256,
            "stderr_sha256": self.stderr_sha256,
            "restart_sha256": self.restart_sha256,
            "evidence": None if self.evidence is None else self.evidence.to_dict(),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PreparationSegment":
        raw_evidence = value.get("evidence")
        return cls(
            segment_id=value["segment_id"],
            phase=value["phase"],
            temperature_K=value["temperature_K"],
            mode=value["mode"],
            seed=value["seed"],
            steps=value["steps"],
            directory=Path(value["directory"]),
            input_geometry_sha256=value["input_geometry_sha256"],
            model_xyz_sha256=value["model_xyz_sha256"],
            nep_txt_sha256=value["nep_txt_sha256"],
            output_geometry_sha256=value["output_geometry_sha256"],
            trajectory_sha256=value["trajectory_sha256"],
            thermo_sha256=value["thermo_sha256"],
            run_in_sha256=value["run_in_sha256"],
            stdout_sha256=value["stdout_sha256"],
            stderr_sha256=value["stderr_sha256"],
            restart_sha256=value["restart_sha256"],
            evidence=(
                None
                if raw_evidence is None
                else PhaseEvidence.from_mapping(raw_evidence)
            ),
        )


@dataclass(frozen=True, slots=True)
class PreparedMeltingSlab:
    """Verified v2 handoff for the later bounded coexistence driver."""

    solid_reference_path: Path
    liquid_reference_path: Path
    two_phase_path: Path
    temperature_K: float
    solid_probe_temperature_K: float
    liquid_probe_temperature_K: float
    source_hashes: Mapping[str, str]
    calibrated_cutoff_A: float
    calibrated_threshold: float
    solid_evidence: PhaseEvidence
    liquid_evidence: PhaseEvidence
    segments: tuple[PreparationSegment, ...]
    preparation_summary_path: Path
    job_run_id: str
    model_run_id: str
    settings_sha256: str
    total_charged_steps: int
    abandoned: tuple[Mapping[str, object], ...] = ()
    geometry: Mapping[str, object] = field(default_factory=dict)
    classifier_overlap: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "temperature_K",
            "solid_probe_temperature_K",
            "liquid_probe_temperature_K",
            "calibrated_cutoff_A",
            "calibrated_threshold",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise MlipError(f"prepared melting slab {name} is invalid")
        if self.solid_evidence.classification != "solid":
            raise MlipError("prepared slab requires verified solid evidence")
        if self.liquid_evidence.classification != "liquid":
            raise MlipError("prepared slab requires verified liquid evidence")
        if not 0.0 <= self.classifier_overlap <= 1.0:
            raise MlipError("prepared slab classifier overlap is invalid")
        if (
            not isinstance(self.job_run_id, str)
            or not self.job_run_id.strip()
            or not isinstance(self.model_run_id, str)
            or not self.model_run_id.strip()
        ):
            raise MlipError("prepared slab run identities are invalid")
        _sha256(self.settings_sha256, "prepared slab settings_sha256")
        if (
            isinstance(self.total_charged_steps, bool)
            or not isinstance(self.total_charged_steps, int)
            or self.total_charged_steps < 0
        ):
            raise MlipError("prepared slab charged-step total is invalid")
        hashes = {
            str(key): _sha256(value, f"source_hashes.{key}")
            for key, value in self.source_hashes.items()
        }
        object.__setattr__(self, "source_hashes", MappingProxyType(dict(sorted(hashes.items()))))
        object.__setattr__(self, "segments", tuple(self.segments))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PreparedMeltingSlab":
        if value.get("schema_version") != _SUMMARY_SCHEMA or value.get("status") != "prepared":
            raise StateError("unsupported prepared melting summary schema")
        return cls(
            solid_reference_path=Path(value["solid_reference_path"]),
            liquid_reference_path=Path(value["liquid_reference_path"]),
            two_phase_path=Path(value["two_phase_path"]),
            temperature_K=value["temperature_K"],
            solid_probe_temperature_K=value["solid_probe_temperature_K"],
            liquid_probe_temperature_K=value["liquid_probe_temperature_K"],
            source_hashes=value["source_hashes"],
            calibrated_cutoff_A=value["calibrated_cutoff_A"],
            calibrated_threshold=value["calibrated_threshold"],
            solid_evidence=PhaseEvidence.from_mapping(value["solid_evidence"]),
            liquid_evidence=PhaseEvidence.from_mapping(value["liquid_evidence"]),
            segments=tuple(PreparationSegment.from_mapping(item) for item in value["segments"]),
            preparation_summary_path=Path(value["preparation_summary_path"]),
            job_run_id=value["job_run_id"],
            model_run_id=value["model_run_id"],
            settings_sha256=value["settings_sha256"],
            total_charged_steps=value["total_charged_steps"],
            abandoned=tuple(value.get("abandoned", ())),
            geometry=value.get("geometry", {}),
            classifier_overlap=value.get("classifier_overlap", 0.0),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": _SUMMARY_SCHEMA,
            "status": "prepared",
            "solid_reference_path": str(self.solid_reference_path),
            "liquid_reference_path": str(self.liquid_reference_path),
            "two_phase_path": str(self.two_phase_path),
            "temperature_K": self.temperature_K,
            "solid_probe_temperature_K": self.solid_probe_temperature_K,
            "liquid_probe_temperature_K": self.liquid_probe_temperature_K,
            "source_hashes": dict(self.source_hashes),
            "calibrated_cutoff_A": self.calibrated_cutoff_A,
            "calibrated_threshold": self.calibrated_threshold,
            "solid_evidence": self.solid_evidence.to_dict(),
            "liquid_evidence": self.liquid_evidence.to_dict(),
            "segments": [segment.to_dict() for segment in self.segments],
            "preparation_summary_path": str(self.preparation_summary_path),
            "job_run_id": self.job_run_id,
            "model_run_id": self.model_run_id,
            "settings_sha256": self.settings_sha256,
            "total_md_steps": self.total_charged_steps,
            "total_charged_steps": self.total_charged_steps,
            "abandoned": [dict(item) for item in self.abandoned],
            "geometry": dict(self.geometry),
            "classifier_overlap": self.classifier_overlap,
        }


@dataclass(frozen=True, slots=True)
class _Q6Policy:
    q6_min_neighbors: int


@dataclass(frozen=True, slots=True)
class _SlabPolicy:
    slab_bins: int = _SLAB_BINS
    interface_separation_factor: float = 1.0


@dataclass(frozen=True, slots=True)
class _EquilibriumContext:
    phase: str
    element: str
    model_run_id: str
    job_run_id: str
    source_model_path: Path
    source_nep_path: Path
    relaxed_path: Path
    source_model_sha256: str
    source_nep_sha256: str
    relaxed_sha256: str
    cutoff_A: float
    seed_structure_id: str
    seed_artifact_sha256: str
    bulk: Atoms
    seed_nearest_neighbor_A: float
    seed_q6_cutoff_A: float
    seed_q6_median: float
    coordination: int
    repeats: tuple[int, int, int]


class _BoundedUndetermined(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _regular_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file() or not os.path.isfile(path):
        raise MlipError(f"{label} is not a regular file: {path}")
    return path


def _structure_hash(atoms: Atoms) -> str:
    return sha256_bytes(canonical_structure_text(atoms).encode("utf-8"))


def _read_one_structure(path: Path, label: str) -> Atoms:
    frames = _read_frames(path, label)
    if len(frames) != 1:
        raise MlipError(f"{label} must contain exactly one structure")
    return frames[0]


def _orthorhombic_lengths(atoms: Atoms, label: str) -> np.ndarray:
    _validate_frame(atoms, label)
    cell = np.asarray(atoms.cell.array, dtype=float)
    scale = max(float(np.max(np.abs(cell))), 1.0)
    if float(np.max(np.abs(cell - np.diag(np.diag(cell))))) > 1.0e-8 * scale:
        raise MlipError(f"{label} must be orthorhombic")
    lengths = np.diag(cell)
    if np.any(lengths <= 0.0):
        raise MlipError(f"{label} must have positive orthorhombic lengths")
    return lengths


def _validate_hcp_basal_symmetry(atoms: Atoms, label: str) -> None:
    lengths = _orthorhombic_lengths(atoms, label)
    basal_a = lengths[0]
    basal_b = lengths[1] / math.sqrt(3.0)
    if not math.isclose(basal_a, basal_b, rel_tol=0.0, abs_tol=1.0e-6):
        raise MlipError(f"{label} lost HCP basal symmetry")


def _validate_seed_metadata(atoms: Atoms) -> tuple[str, str, int, tuple[int, int, int]]:
    phase = atoms.info.get("phase")
    if not isinstance(phase, str) or phase not in {"bcc", "fcc", "hcp"}:
        raise MlipError("equilibrium input lacks a supported phase identity")
    seed_id = atoms.info.get("source_seed_structure_id")
    seed_hash = atoms.info.get("source_seed_artifact_sha256")
    frame_index = atoms.info.get("source_seed_frame_index")
    if not isinstance(seed_id, str) or not seed_id.strip():
        raise MlipError("equilibrium input lacks source seed identity")
    _sha256(seed_hash, "source_seed_artifact_sha256")
    if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
        raise MlipError("equilibrium input has an invalid source seed frame index")
    repeats: list[int] = []
    for name in ("repeat_x", "repeat_y", "repeat_z"):
        value = atoms.info.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
            raise MlipError(f"equilibrium input lacks valid {name} metadata")
        repeats.append(int(value))
    return phase, seed_hash, frame_index, (repeats[0], repeats[1], repeats[2])


def _derive_seed_shell(atoms: Atoms) -> tuple[float, int, float]:
    """Derive one nearest-neighbour shell from the verified 0 K geometry."""

    heights = cell_perpendicular_heights_angstrom(atoms.cell.array)
    radius = 0.49 * float(np.min(heights))
    centers, _vectors, distances = neighbor_list("ijd", atoms, radius, self_interaction=False)
    distances = np.asarray(distances, dtype=float)
    centers = np.asarray(centers, dtype=np.intp)
    if distances.size == 0 or not np.isfinite(distances).all():
        raise MlipError("relaxed seed has no finite neighbour shell")
    nearest = np.full(len(atoms), np.inf, dtype=float)
    for center, distance in zip(centers, distances):
        nearest[center] = min(nearest[center], distance)
    if not np.isfinite(nearest).all() or np.any(nearest <= 1.0e-12):
        raise MlipError("relaxed seed has an incomplete nearest-neighbour shell")
    nearest_distance = float(np.median(nearest))
    if float(np.max(nearest) - np.min(nearest)) / nearest_distance > 0.05:
        raise MlipError("relaxed seed nearest-neighbour distances are not consistent")
    cutoff = float(np.max(nearest) * _Q6_REFERENCE_CUTOFF_FACTOR)
    shell_counts = np.bincount(
        centers[distances <= cutoff], minlength=len(atoms)
    )
    if np.any(shell_counts < _Q6_REFERENCE_MIN_NEIGHBORS) or len(set(shell_counts.tolist())) != 1:
        raise MlipError("relaxed seed nearest-neighbour coordination is not validated")
    return cutoff, int(shell_counts[0]), nearest_distance


def _scaled_q6_cutoff(seed: Atoms, frame: Atoms, seed_cutoff: float) -> float:
    seed_volume_per_atom = abs(float(np.linalg.det(seed.cell.array))) / len(seed)
    frame_volume_per_atom = abs(float(np.linalg.det(frame.cell.array))) / len(frame)
    if seed_volume_per_atom <= 0.0 or frame_volume_per_atom <= 0.0:
        raise MlipError("cannot scale Q6 shell radius from a degenerate cell")
    cutoff = seed_cutoff * (frame_volume_per_atom / seed_volume_per_atom) ** (1.0 / 3.0)
    heights = cell_perpendicular_heights_angstrom(frame.cell.array)
    if cutoff >= 0.5 * float(np.min(heights)):
        raise MlipError("thermal Q6 cutoff exceeds the unique periodic-image range")
    return float(cutoff)


def _validate_trajectory_identity(frames: tuple[Atoms, ...], reference: Atoms) -> None:
    if len(frames) < 4:
        raise MlipError("phase trajectory has insufficient frames")
    symbols = reference.get_chemical_symbols()
    cell = np.asarray(reference.cell.array, dtype=float)
    for frame in frames:
        _validate_frame(frame, "phase trajectory frame")
        if len(frame) != len(reference) or frame.get_chemical_symbols() != symbols:
            raise MlipError("phase trajectory atom order/species do not match its input")
        if not np.allclose(frame.cell.array, cell, rtol=0.0, atol=1.0e-8):
            raise MlipError("MSD verification requires a fixed cell")


def _fractional_msd(frames: tuple[Atoms, ...]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    times = tuple(_frame_time_ps(frame) for frame in frames)
    if any(right <= left for left, right in zip(times, times[1:])):
        raise MlipError("phase trajectory times must be strictly increasing")
    initial = frames[0]
    cell = np.asarray(initial.cell.array, dtype=float)
    masses = np.asarray(initial.get_masses(), dtype=float)
    if not np.isfinite(masses).all() or np.any(masses <= 0.0):
        raise MlipError("phase trajectory contains invalid atomic masses")
    previous = initial.get_scaled_positions(wrap=True)
    accumulated = np.zeros_like(previous)
    values: list[float] = []
    for frame in frames:
        current = frame.get_scaled_positions(wrap=True)
        delta = current - previous
        delta -= np.rint(delta)
        accumulated += delta
        displacement = accumulated @ cell
        displacement -= np.average(displacement, axis=0, weights=masses)
        values.append(float(np.mean(np.sum(displacement * displacement, axis=1))))
        previous = current
    return times, tuple(values)


def _read_thermo(path: Path) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    _regular_file(path, "thermo.out")
    try:
        data = np.loadtxt(path, dtype=float)
    except (OSError, ValueError) as exc:
        raise MlipError(f"could not parse thermo.out: {path}") from exc
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.ndim != 2 or data.shape[1] not in {12, 18} or data.shape[0] < 2:
        raise MlipError("GPUMD thermo.out has an unsupported or incomplete native shape")
    if not np.isfinite(data).all():
        raise MlipError("GPUMD thermo.out contains nonfinite values")
    final = data[data.shape[0] // 2 :]
    pressure = final[:, 3:9]
    means = np.mean(pressure, axis=0)
    error = float(np.max(np.abs(means)))
    return (
        final[:, 0],
        means,
        error,
        float(np.mean(final[:, 0])),
        float(np.std(final[:, 0])),
    )


def _classify_phase_trajectory(
    trajectory_path: Path,
    reference: Atoms,
    *,
    seed_reference: Atoms,
    seed_cutoff_A: float,
    order_threshold: float,
    coordination: int,
    temperature_K: float,
    settings: MeltingPreparationSettings,
    preliminary: bool,
) -> PhaseEvidence:
    frames = _read_frames(trajectory_path, "phase trajectory")
    _validate_trajectory_identity(frames, reference)
    times, msd = _fractional_msd(frames)
    expected_interval_ps = settings.timestep_fs * settings.sample_stride / 1000.0
    if any(
        not math.isclose(
            right - left,
            expected_interval_ps,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        for left, right in zip(times, times[1:])
    ):
        raise MlipError("phase trajectory timestamps do not match the fixed sample stride")
    start = len(frames) // 2
    policy = _Q6Policy(_Q6_REFERENCE_MIN_NEIGHBORS)
    orders: list[float] = []
    all_scores: list[np.ndarray] = []
    for frame in frames:
        cutoff = _scaled_q6_cutoff(seed_reference, frame, seed_cutoff_A)
        scores = _q6_scores(frame, cutoff, policy)
        all_scores.append(scores)
        orders.append(float(np.mean(scores >= order_threshold)))
    order_window = tuple(orders[start:])
    msd_window = tuple(msd[start:])
    time_window = tuple(times[start:])
    if len(time_window) < 2:
        raise MlipError("phase trajectory final window is insufficient")
    slope = float(np.polyfit(np.asarray(time_window), np.asarray(msd_window), 1)[0])
    first_msd = float(np.mean(msd[: max(1, start)]))
    last_msd = float(np.mean(msd_window))
    sustained = slope > 0.0 and last_msd > first_msd + 0.1
    mean_order = float(np.mean(order_window))
    if (
        mean_order >= settings.solid_order_fraction_min
        and last_msd <= settings.solid_msd_max_A2
    ):
        classification: Literal["solid", "liquid", "indeterminate"] = "solid"
        reason = None
    elif (
        mean_order <= settings.liquid_order_fraction_max
        and last_msd >= settings.liquid_msd_min_A2
        and sustained
    ):
        classification = "liquid"
        reason = None
    else:
        classification = "indeterminate"
        reason = "order_and_diffusion_thresholds_not_jointly_satisfied"
    scores = np.concatenate(all_scores[start:])
    (
        _thermo_temperatures,
        pressure,
        pressure_error,
        thermo_temperature_mean,
        thermo_temperature_std,
    ) = _read_thermo(trajectory_path.parent / "thermo.out")
    rule = (
        "preliminary seed-Q6 threshold=0.8*relaxed-seed-median; "
        "final-half fixed-cell fractional-unwrapped MSD with COM removal"
        if preliminary
        else "final-half calibrated Q6 distribution and sustained fixed-cell diffusion"
    )
    return PhaseEvidence(
        classification=classification,
        temperature_K=temperature_K,
        order_fraction_mean=mean_order,
        msd_A2=last_msd,
        diffusion_sustained=sustained,
        q6_cutoff_A=_scaled_q6_cutoff(seed_reference, frames[-1], seed_cutoff_A),
        order_threshold=order_threshold,
        q6_median=float(np.median(scores)),
        q6_min=float(np.min(scores)),
        q6_max=float(np.max(scores)),
        pressure_components_GPa=tuple(float(value) for value in pressure),
        pressure_error_GPa=pressure_error,
        frame_times_ps=time_window,
        order_fraction_series=order_window,
        msd_series_A2=msd_window,
        final_window_start=start,
        rule=rule,
        reason=reason,
        thermo_temperature_mean_K=thermo_temperature_mean,
        thermo_temperature_std_K=thermo_temperature_std,
    )


def _temperature_evidence_is_acceptable(
    evidence: PhaseEvidence,
    requested_temperature_K: float,
    settings: MeltingPreparationSettings,
) -> bool:
    return (
        abs(evidence.thermo_temperature_mean_K - requested_temperature_K)
        / requested_temperature_K
        <= settings.max_mean_temperature_error_fraction
    )


def _calibrate_classifier(
    solid_trajectory: Path,
    liquid_trajectory: Path,
    *,
    seed_reference: Atoms,
    seed_cutoff_A: float,
    coordination: int,
    temperature_K: float,
    settings: MeltingPreparationSettings,
) -> tuple[float, float, float, PhaseEvidence, PhaseEvidence]:
    solid_frames = _read_frames(solid_trajectory, "solid calibration trajectory")
    liquid_frames = _read_frames(liquid_trajectory, "liquid calibration trajectory")
    policy = _Q6Policy(_Q6_REFERENCE_MIN_NEIGHBORS)
    solid_scores = np.concatenate(
        [
            _q6_scores(
                frame,
                _scaled_q6_cutoff(seed_reference, frame, seed_cutoff_A),
                policy,
            )
            for frame in solid_frames[len(solid_frames) // 2 :]
        ]
    )
    liquid_scores = np.concatenate(
        [
            _q6_scores(
                frame,
                _scaled_q6_cutoff(seed_reference, frame, seed_cutoff_A),
                policy,
            )
            for frame in liquid_frames[len(liquid_frames) // 2 :]
        ]
    )
    solid_median = float(np.median(solid_scores))
    liquid_median = float(np.median(liquid_scores))
    if not solid_median > liquid_median:
        raise MlipError("common-temperature Q6 calibration has reversed medians")
    low = min(float(np.min(solid_scores)), float(np.min(liquid_scores)))
    high = max(float(np.max(solid_scores)), float(np.max(liquid_scores)))
    if not high > low:
        raise MlipError("common-temperature Q6 calibration has no score range")
    bins = np.linspace(low, high, 33)
    solid_hist, _ = np.histogram(solid_scores, bins=bins)
    liquid_hist, _ = np.histogram(liquid_scores, bins=bins)
    overlap = float(
        np.minimum(
            solid_hist.astype(float) / len(solid_scores),
            liquid_hist.astype(float) / len(liquid_scores),
        ).sum()
    )
    if overlap > settings.classifier_overlap_limit:
        raise MlipError("calibrated solid/liquid Q6 distributions overlap beyond the policy limit")
    threshold = (solid_median + liquid_median) / 2.0
    solid_evidence = _classify_phase_trajectory(
        solid_trajectory,
        _read_frames(solid_trajectory, "solid calibration trajectory")[0],
        seed_reference=seed_reference,
        seed_cutoff_A=seed_cutoff_A,
        order_threshold=threshold,
        coordination=coordination,
        temperature_K=temperature_K,
        settings=settings,
        preliminary=False,
    )
    liquid_evidence = _classify_phase_trajectory(
        liquid_trajectory,
        _read_frames(liquid_trajectory, "liquid calibration trajectory")[0],
        seed_reference=seed_reference,
        seed_cutoff_A=seed_cutoff_A,
        order_threshold=threshold,
        coordination=coordination,
        temperature_K=temperature_K,
        settings=settings,
        preliminary=False,
    )
    return seed_cutoff_A, threshold, overlap, solid_evidence, liquid_evidence


def _write_atoms(path: Path, atoms: Atoms, label: str) -> str:
    rendered = StringIO()
    try:
        ase_write(rendered, atoms, format="extxyz", write_info=True, write_results=False)
    except Exception as exc:
        raise MlipError(f"could not serialize {label}") from exc
    atomic_write_text(path, rendered.getvalue(), encoding="utf-8")
    return _required_hash(path, label)


def _segment_summary_path(directory: Path) -> Path:
    return directory / "segment_summary.json"


def _verify_segment_artifacts(
    segment: PreparationSegment,
    *,
    settings: MeltingPreparationSettings | None = None,
    expected_nep_sha256: str | None = None,
) -> None:
    expected = {
        "model.xyz": segment.model_xyz_sha256,
        "nep.txt": segment.nep_txt_sha256,
        "run.in": segment.run_in_sha256,
        "trajectory.xyz": segment.trajectory_sha256,
        "thermo.out": segment.thermo_sha256,
        "restart.xyz": segment.restart_sha256,
        "stdout.log": segment.stdout_sha256,
        "stderr.log": segment.stderr_sha256,
    }
    for name, digest in expected.items():
        _regular_file(segment.directory / name, name)
        if _required_hash(segment.directory / name, name) != digest:
            raise StateError(f"preparation segment artifact changed: {name}")
    model = _read_one_structure(segment.directory / "model.xyz", "preparation model")
    if _structure_hash(model) != segment.input_geometry_sha256:
        raise StateError("preparation segment input structure identity changed")
    if expected_nep_sha256 is not None and segment.nep_txt_sha256 != expected_nep_sha256:
        raise StateError("preparation segment NEP identity differs from the bound artifact")
    if settings is not None:
        if segment.steps != settings.segment_steps:
            raise StateError("preparation segment step count differs from settings")
        if segment.run_in_sha256 != _required_hash(segment.directory / "run.in", "run.in"):
            raise StateError("preparation segment run.in identity changed")
        expected_run_in = preparation_run_in(
            segment.temperature_K, settings, mode=segment.mode
        )
        if (segment.directory / "run.in").read_text(encoding="utf-8") != expected_run_in:
            raise StateError("preparation segment run.in differs from settings")
    trajectory = _read_frames(segment.directory / "trajectory.xyz", "preparation trajectory")
    if settings is not None:
        expected_frames = settings.production_steps // settings.sample_stride
        if len(trajectory) != expected_frames:
            raise StateError("preparation trajectory frame count differs from settings")
    _read_thermo(segment.directory / "thermo.out")
    if (
        _structure_hash(_read_one_structure(segment.directory / "restart.xyz", "restart.xyz"))
        != segment.output_geometry_sha256
    ):
        raise StateError("preparation segment output geometry identity changed")
    raw = read_json_object(
        _regular_file(_segment_summary_path(segment.directory), "segment summary"),
        error_type=StateError,
    )
    raw_segment = PreparationSegment.from_mapping(raw)
    if raw_segment.to_dict() != replace(segment, evidence=None).to_dict():
        raise StateError("preparation segment summary identity changed")


def _attach_segment_evidence(
    segment: PreparationSegment,
    evidence: PhaseEvidence,
) -> PreparationSegment:
    return replace(segment, evidence=evidence)


def execute_preparation_segment(
    input_geometry: Atoms | Path,
    segment_directory: Path,
    *,
    phase: str,
    temperature_K: float,
    mode: str,
    seed: int,
    settings: MeltingPreparationSettings,
    nep_source: Path,
    nep_sha256: str,
    gpumd_command: tuple[str, ...],
) -> PreparationSegment:
    """Execute or verify one unique, deterministic GPUMD preparation segment."""

    directory = Path(segment_directory)
    summary_path = _segment_summary_path(directory)
    if directory.exists():
        if directory.is_symlink() or not directory.is_dir() or not summary_path.is_file():
            raise StateError("partial preparation segment cannot be reused")
        segment = PreparationSegment.from_mapping(
            read_json_object(summary_path, error_type=StateError)
        )
        if segment.directory.resolve() != directory.resolve():
            raise StateError("preparation segment directory identity changed")
        _verify_segment_artifacts(
            segment,
            settings=settings,
            expected_nep_sha256=nep_sha256,
        )
        return segment
    if isinstance(input_geometry, Path):
        atoms = _read_one_structure(input_geometry, "preparation input geometry")
    else:
        atoms = input_geometry.copy()
        _validate_frame(atoms, "preparation input geometry")
    if not gpumd_command or any(
        not isinstance(token, str) or not token.strip() for token in gpumd_command
    ):
        raise ConfigurationError("gpumd_command must be a nonempty argv tuple")
    if temperature_K <= 0.0 or seed < 0:
        raise ConfigurationError("preparation segment temperature/seed is invalid")
    run_in = preparation_run_in(temperature_K, settings, mode=mode)
    input_hash = _structure_hash(atoms)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        _write_trial_model(atoms, directory / "model.xyz", temperature_K, seed)
        _copy_exact(Path(nep_source), directory / "nep.txt", nep_sha256)
        atomic_write_text(directory / "run.in", run_in, encoding="utf-8")
        runner = ProcessRunner()
        try:
            process = runner.run(gpumd_command, cwd=directory, check=True, capture_output=True)
        except Exception as exc:
            atomic_write_text(directory / "stdout.log", str(getattr(exc, "stdout", None) or ""))
            atomic_write_text(directory / "stderr.log", str(getattr(exc, "stderr", None) or ""))
            raise MlipError(f"GPUMD preparation segment failed: {phase}/{temperature_K}") from exc
        atomic_write_text(directory / "stdout.log", process.stdout or "")
        atomic_write_text(directory / "stderr.log", process.stderr or "")
        for name in ("trajectory.xyz", "thermo.out", "restart.xyz"):
            output = directory / name
            if output.is_symlink() or not output.is_file() or output.stat().st_size == 0:
                raise MlipError(f"GPUMD preparation output is missing or empty: {output}")
        trajectory = _read_frames(directory / "trajectory.xyz", "preparation trajectory")
        if len(trajectory) < max(2, settings.production_steps // settings.sample_stride // 2):
            raise MlipError(
                "preparation trajectory does not contain the requested production evidence"
            )
        restart = _read_one_structure(directory / "restart.xyz", "preparation restart")
        if (
            len(restart) != len(atoms)
            or restart.get_chemical_symbols() != atoms.get_chemical_symbols()
        ):
            raise MlipError("preparation restart changes atom count or species order")
        output_hash = _structure_hash(restart)
        segment = PreparationSegment(
            segment_id=directory.name,
            phase=phase,
            temperature_K=float(temperature_K),
            mode=mode,
            seed=seed,
            steps=settings.segment_steps,
            directory=directory,
            input_geometry_sha256=input_hash,
            output_geometry_sha256=output_hash,
            model_xyz_sha256=_required_hash(directory / "model.xyz", "model.xyz"),
            nep_txt_sha256=_required_hash(directory / "nep.txt", "nep.txt"),
            trajectory_sha256=_required_hash(directory / "trajectory.xyz", "trajectory.xyz"),
            thermo_sha256=_required_hash(directory / "thermo.out", "thermo.out"),
            run_in_sha256=_required_hash(directory / "run.in", "run.in"),
            stdout_sha256=_required_hash(directory / "stdout.log", "stdout.log"),
            stderr_sha256=_required_hash(directory / "stderr.log", "stderr.log"),
            restart_sha256=_required_hash(directory / "restart.xyz", "restart.xyz"),
        )
        atomic_write_text(summary_path, dumps(segment.to_dict()), encoding="utf-8")
        return segment
    except BaseException:
        # A directory without a verified summary is intentionally left in place
        # so a restart can reject it rather than accidentally reusing partial data.
        raise


def join_slabs(solid: Atoms, liquid: Atoms) -> Atoms:
    """Join two orthorhombic periodic halves without deleting or scaling atoms."""

    s = solid.copy()
    l = liquid.copy()
    s.wrap()
    l.wrap()
    a = np.asarray(s.cell.array)
    b = np.asarray(l.cell.array)
    if not np.allclose(a, np.diag(np.diag(a)), rtol=0, atol=1e-8):
        raise MlipError("solid is not orthorhombic")
    if not np.allclose(b, np.diag(np.diag(b)), rtol=0, atol=1e-8):
        raise MlipError("liquid is not orthorhombic")
    if not np.allclose(np.diag(a)[:2], np.diag(b)[:2], rtol=0, atol=1e-7):
        raise MlipError("slab transverse dimensions differ")
    l.translate((0.0, 0.0, float(a[2, 2])))
    result = s + l
    result.set_cell(np.diag([a[0, 0], a[1, 1], a[2, 2] + b[2, 2]]))
    result.pbc = True
    result.wrap()
    result.calc = None
    return result


def _cross_interface_separations(solid: Atoms, liquid: Atoms) -> tuple[float, float]:
    a = np.diag(np.asarray(solid.cell.array, dtype=float))
    liquid_lengths = np.diag(np.asarray(liquid.cell.array, dtype=float))
    total_z = a[2] + liquid_lengths[2]
    solid_positions = solid.get_positions(wrap=True)
    liquid_positions = liquid.get_positions(wrap=True) + np.array([0.0, 0.0, a[2]])
    seam_a = math.inf
    seam_b = math.inf
    for first in solid_positions:
        for second in liquid_positions:
            delta = second - first
            delta[:2] -= np.rint(delta[:2] / a[:2]) * a[:2]
            direct_z = float(delta[2])
            distance = float(np.linalg.norm(delta))
            periodic_delta = delta.copy()
            periodic_delta[2] = direct_z - total_z
            periodic_distance = float(np.linalg.norm(periodic_delta))
            seam_a = min(seam_a, distance)
            seam_b = min(seam_b, periodic_distance)
    return seam_a, seam_b


def _match_liquid_lateral_cell(
    solid: Atoms,
    liquid: Atoms,
    settings: MeltingPreparationSettings,
) -> Atoms:
    solid_lengths = _orthorhombic_lengths(solid, "solid bulk")
    liquid_lengths = _orthorhombic_lengths(liquid, "liquid bulk")
    strain = np.abs(solid_lengths[:2] - liquid_lengths[:2]) / liquid_lengths[:2]
    if np.any(strain > settings.max_lateral_strain_fraction):
        raise _BoundedUndetermined("liquid_lateral_strain_exceeds_policy")
    matched = liquid.copy()
    matched.set_cell(
        np.diag([solid_lengths[0], solid_lengths[1], liquid_lengths[2]]),
        scale_atoms=True,
    )
    matched.pbc = True
    matched.wrap()
    return matched


def _select_interface_join(
    solid: Atoms,
    liquid: Atoms,
    *,
    settings: MeltingPreparationSettings,
    seed_nearest_neighbor_A: float,
) -> tuple[Atoms, tuple[float, float, float], tuple[float, float]]:
    threshold = max(
        settings.minimum_interface_distance_A,
        _INTERFACE_SEED_DISTANCE_FRACTION * seed_nearest_neighbor_A,
    )
    candidates: list[tuple[float, int, int, int, int, Atoms, tuple[float, float]]] = []
    for index, (fx, fy, fz) in enumerate(
        ( (x, y, z) for x in range(4) for y in range(4) for z in range(4) )
    ):
        shifted = liquid.copy()
        lengths = np.diag(np.asarray(shifted.cell.array, dtype=float))
        shifted.translate(
            (fx * lengths[0] / 4.0, fy * lengths[1] / 4.0, fz * lengths[2] / 4.0)
        )
        joined = join_slabs(solid, shifted)
        centers, neighbours, distances = neighbor_list(
            "ijd",
            joined,
            threshold,
            self_interaction=False,
        )
        solid_count = len(solid)
        cross_interface_overlap = any(
            (int(center) < solid_count) != (int(neighbour) < solid_count)
            and float(distance) < threshold
            for center, neighbour, distance in zip(centers, neighbours, distances)
        )
        if cross_interface_overlap:
            continue
        seams = _cross_interface_separations(solid, shifted)
        minimum = min(seams)
        if minimum >= threshold:
            candidates.append((minimum, -index, fx, fy, fz, joined, seams))
    if not candidates:
        raise _BoundedUndetermined("no_interface_translation_meets_separation_policy")
    _minimum, _order, fx, fy, fz, joined, seams = max(
        candidates, key=lambda item: item[:5]
    )
    return joined, (fx / 4.0, fy / 4.0, fz / 4.0), seams


def _validate_final_slab(
    slab: Atoms,
    *,
    seed_reference: Atoms,
    seed_cutoff_A: float,
    coordination: int,
    cutoff: float,
    threshold: float,
) -> np.ndarray:
    from .melting import _validate_slab_geometry

    labels = _q6_scores(slab, cutoff, _Q6Policy(_Q6_REFERENCE_MIN_NEIGHBORS)) >= threshold
    try:
        _validate_slab_geometry(slab, labels, cutoff, _SlabPolicy())
    except MlipError as exc:
        if any(
            phrase in str(exc)
            for phrase in (
                "does not contain both phase labels",
                "not an unambiguous planar slab",
                "interface separation is insufficient",
            )
        ):
            raise _BoundedUndetermined("coexistence_slab_topology_not_verified") from exc
        raise
    scaled = slab.get_scaled_positions(wrap=True)
    bins = np.floor(scaled[:, 2] * _SLAB_BINS).astype(int) % _SLAB_BINS
    occupancy = np.bincount(bins, minlength=_SLAB_BINS)
    if np.any(occupancy == 0):
        raise _BoundedUndetermined("coexistence_slab_has_empty_spatial_bins")
    phase_bins = np.array(
        [float(np.mean(labels[bins == index])) >= 0.5 for index in range(_SLAB_BINS)],
        dtype=bool,
    )
    if int(np.sum(phase_bins != np.roll(phase_bins, 1))) != 2:
        raise _BoundedUndetermined("coexistence_slab_does_not_have_two_interfaces")
    return labels


def _segment_seed(settings: MeltingPreparationSettings, segment_id: str) -> int:
    digest = sha256_canonical_json({"random_seed": settings.random_seed, "segment": segment_id})
    return settings.random_seed + int(digest[:12], 16)


def preparation_checkpoint_payload(
    *,
    job: MaterializedJob,
    settings: MeltingPreparationSettings,
    source_hashes: Mapping[str, str],
    total_steps: int,
    segments: Sequence[PreparationSegment],
    pending: Mapping[str, object] | None,
    abandoned: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    return {
        "schema_version": _CHECKPOINT_SCHEMA,
        "job_run_id": job.job_run_id,
        "model_run_id": job.model_run_id,
        "settings_sha256": settings.settings_sha256,
        "source_hashes": dict(source_hashes),
        "total_md_steps": total_steps,
        "segments": [segment.to_dict() for segment in segments],
        "pending": None if pending is None else dict(pending),
        "abandoned": [dict(item) for item in abandoned],
    }


def _segment_directory_is_allowed(
    path: Path,
    *,
    job: MaterializedJob,
    current_attempt_directory: Path,
    segment_id: str,
    allow_missing: bool = False,
) -> bool:
    current_component = Path(path.anchor) if path.is_absolute() else Path()
    for component in path.parts[1:] if path.is_absolute() else path.parts:
        current_component = current_component / component
        if current_component.is_symlink():
            raise StateError("preparation checkpoint segment path contains a symlink")
    if path.is_symlink() or (not path.exists() and not allow_missing) or (
        path.exists() and not path.is_dir()
    ):
        return False
    attempts_root = (job.working_directory / "attempts").resolve()
    current_attempt = current_attempt_directory.resolve()
    if current_attempt.parent != attempts_root:
        raise StateError("preparation attempt directory is outside the scientific job")
    if path.name != segment_id or path.parent.name != "preparation_segments":
        return False
    attempt_directory = path.parent.parent
    if attempt_directory.parent.resolve() != attempts_root:
        return False
    try:
        attempt_number = int(attempt_directory.name.removeprefix("attempt_"))
        current_number = int(current_attempt.name.removeprefix("attempt_"))
    except ValueError as exc:
        raise StateError("preparation attempt directory name is malformed") from exc
    if attempt_number < 0 or attempt_number > current_number:
        return False
    return True


def _descriptor_from_segment(segment: PreparationSegment) -> dict[str, object]:
    return {
        "segment_id": segment.segment_id,
        "directory": str(segment.directory),
        "phase": segment.phase,
        "temperature_K": segment.temperature_K,
        "mode": segment.mode,
        "seed": segment.seed,
        "steps": segment.steps,
        "input_geometry_sha256": segment.input_geometry_sha256,
    }


def _validate_descriptor(
    value: Mapping[str, object],
    *,
    job: MaterializedJob,
    settings: MeltingPreparationSettings,
    current_attempt_directory: Path,
    seen_directories: set[Path],
    allow_missing: bool = False,
) -> dict[str, object]:
    required = {
        "segment_id",
        "directory",
        "phase",
        "temperature_K",
        "mode",
        "seed",
        "steps",
        "input_geometry_sha256",
    }
    if set(value) != required:
        raise StateError("preparation checkpoint descriptor fields are not exact")
    segment_id = value["segment_id"]
    directory_value = value["directory"]
    if (
        not isinstance(segment_id, str)
        or not segment_id.strip()
        or not isinstance(directory_value, str)
    ):
        raise StateError("preparation checkpoint descriptor identity is malformed")
    directory = Path(directory_value)
    if not directory.is_absolute():
        raise StateError("preparation checkpoint descriptor path must be absolute")
    if not _segment_directory_is_allowed(
        directory,
        job=job,
        current_attempt_directory=current_attempt_directory,
        segment_id=segment_id,
        allow_missing=allow_missing,
    ):
        raise StateError("preparation checkpoint descriptor path is not an allowed segment path")
    resolved = directory.resolve()
    if resolved in seen_directories:
        raise StateError("preparation checkpoint reuses a physical segment directory")
    seen_directories.add(resolved)
    if (
        not isinstance(value["phase"], str)
        or not value["phase"].strip()
        or not isinstance(value["mode"], str)
        or not value["mode"].strip()
    ):
        raise StateError("preparation checkpoint descriptor phase/mode is malformed")
    if value["mode"] not in {"iso", "aniso", "z", "nvt"}:
        raise StateError("preparation checkpoint descriptor mode is invalid")
    if (
        isinstance(value["seed"], bool)
        or not isinstance(value["seed"], int)
        or value["seed"] < 0
        or value["steps"] != settings.segment_steps
    ):
        raise StateError("preparation checkpoint descriptor budget is invalid")
    temperature = _finite(value["temperature_K"], "preparation descriptor temperature")
    if temperature <= 0.0 or not isinstance(value["input_geometry_sha256"], str):
        raise StateError("preparation checkpoint descriptor is invalid")
    _sha256(value["input_geometry_sha256"], "preparation descriptor input geometry")
    return dict(value)


def load_preparation_checkpoint(
    payload: Mapping[str, object] | None,
    *,
    job: MaterializedJob,
    settings: MeltingPreparationSettings,
    source_hashes: Mapping[str, str],
    current_attempt_directory: Path,
) -> tuple[list[PreparationSegment], int, dict[str, object] | None, list[dict[str, object]]]:
    if payload is None:
        return [], 0, None, []
    if not isinstance(payload, Mapping):
        raise StateError("melting preparation checkpoint is not an object")
    if set(payload) != {
        "schema_version",
        "job_run_id",
        "model_run_id",
        "settings_sha256",
        "source_hashes",
        "total_md_steps",
        "segments",
        "pending",
        "abandoned",
    } or payload.get("schema_version") != _CHECKPOINT_SCHEMA:
        raise StateError("unsupported melting preparation checkpoint schema")
    if (
        payload.get("job_run_id") != job.job_run_id
        or payload.get("model_run_id") != job.model_run_id
        or payload.get("settings_sha256") != settings.settings_sha256
        or payload.get("source_hashes") != dict(source_hashes)
    ):
        raise StateError("melting preparation checkpoint identity differs")
    pending_value = payload.get("pending")
    abandoned_value = payload.get("abandoned")
    if abandoned_value is None or not isinstance(abandoned_value, list):
        raise StateError("melting preparation checkpoint abandoned records are malformed")
    seen_directories: set[Path] = set()
    abandoned = [
        _validate_descriptor(
            item,
            job=job,
            settings=settings,
            current_attempt_directory=current_attempt_directory,
            seen_directories=seen_directories,
            allow_missing=True,
        )
        for item in abandoned_value
        if isinstance(item, Mapping)
    ]
    if len(abandoned) != len(abandoned_value):
        raise StateError("preparation checkpoint abandoned record is malformed")
    descriptor_ids = [str(item["segment_id"]) for item in abandoned]
    if len(set(descriptor_ids)) != len(descriptor_ids):
        raise StateError("preparation checkpoint segment IDs are not unique")
    for descriptor in abandoned:
        if int(descriptor["seed"]) != _segment_seed(settings, str(descriptor["segment_id"])):
            raise StateError("preparation checkpoint abandoned seed is not deterministic")
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        raise StateError("melting preparation checkpoint segments are malformed")
    if any(not isinstance(item, Mapping) for item in raw_segments):
        raise StateError("melting preparation checkpoint segment is malformed")
    segments = [PreparationSegment.from_mapping(item) for item in raw_segments]
    total = payload.get("total_md_steps")
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise StateError("melting preparation checkpoint MD budget is malformed")
    if total > settings.max_total_preparation_md_steps:
        raise StateError("melting preparation checkpoint exceeds the MD budget")
    segment_ids: set[str] = set(descriptor_ids)
    for segment in segments:
        if segment.segment_id in segment_ids:
            raise StateError("preparation checkpoint segment IDs are not unique")
        segment_ids.add(segment.segment_id)
        descriptor = _validate_descriptor(
            _descriptor_from_segment(segment),
            job=job,
            settings=settings,
            current_attempt_directory=current_attempt_directory,
            seen_directories=seen_directories,
        )
        if segment.seed != descriptor["seed"]:
            raise StateError("preparation checkpoint segment descriptor differs")
        _verify_segment_artifacts(
            segment,
            settings=settings,
            expected_nep_sha256=source_hashes["nep.txt"],
        )
        if segment.seed != _segment_seed(settings, segment.segment_id):
            raise StateError("preparation checkpoint segment seed is not deterministic")
    pending = None
    if pending_value is not None:
        if not isinstance(pending_value, Mapping):
            raise StateError("melting preparation checkpoint pending record is malformed")
        pending = _validate_descriptor(
            pending_value,
            job=job,
            settings=settings,
            current_attempt_directory=current_attempt_directory,
            seen_directories=seen_directories,
            allow_missing=True,
        )
        if str(pending["segment_id"]) in segment_ids:
            raise StateError("preparation checkpoint pending segment ID is duplicated")
        if int(pending["seed"]) != _segment_seed(settings, str(pending["segment_id"])):
            raise StateError("preparation checkpoint pending seed is not deterministic")
        segment_ids.add(str(pending["segment_id"]))
    expected_total = settings.segment_steps * (
        len(segments) + len(abandoned) + int(pending is not None)
    )
    if total != expected_total:
        raise StateError("preparation checkpoint charged-step invariant is invalid")
    return segments, total, pending, abandoned


def _undetermined_summary(
    path: Path,
    *,
    job: MaterializedJob,
    settings: MeltingPreparationSettings,
    source_hashes: Mapping[str, str],
    reason: str,
    segments: Sequence[PreparationSegment],
    total_steps: int,
    probes: Sequence[Mapping[str, object]],
    geometry: Mapping[str, object],
    abandoned: Sequence[Mapping[str, object]] = (),
) -> None:
    complete_hashes = dict(source_hashes)
    for segment in segments:
        summary = _segment_summary_path(segment.directory)
        if summary.is_file():
            complete_hashes[f"segments/{segment.segment_id}/segment_summary.json"] = _required_hash(
                summary, "segment summary"
            )
    atomic_write_text(
        path,
        dumps(
            {
                "schema_version": _SUMMARY_SCHEMA,
                "status": "undetermined",
                "reason": reason,
                "job_run_id": job.job_run_id,
                "model_run_id": job.model_run_id,
                "settings_sha256": settings.settings_sha256,
                "source_hashes": complete_hashes,
                "total_md_steps": total_steps,
                "total_charged_steps": total_steps,
                "probes": list(probes),
                "segments": [segment.to_dict() for segment in segments],
                "abandoned": [dict(item) for item in abandoned],
                "geometry": dict(geometry),
            }
        ),
        encoding="utf-8",
    )


def _prepare_equilibrium(
    job: MaterializedJob,
    attempt_directory: Path,
    settings: MeltingPreparationSettings,
    *,
    automatic_metadata: Mapping[str, object] | None = None,
) -> _EquilibriumContext:
    verify_materialized_job(job)
    if (automatic_metadata is None and not is_relaxation_key(job.key)) or not job.model_run_id:
        raise MlipError("melting preparation requires a model-bound equilibrium relaxation")
    working_model = _regular_file(
        job.working_directory / "model.xyz", "materialized equilibrium model"
    )
    working_nep = _regular_file(job.working_directory / "nep.txt", "materialized NEP artifact")
    if _required_hash(working_model, "materialized equilibrium model") != job.input_sha256.get(
        "model_xyz"
    ):
        raise MlipError("materialized equilibrium model hash differs from its job identity")
    if _required_hash(working_nep, "materialized NEP artifact") != job.input_sha256.get("nep_txt"):
        raise MlipError("materialized NEP artifact hash differs from its job identity")
    attempt_model = _regular_file(attempt_directory / "model.xyz", "equilibrium attempt model")
    attempt_nep = _regular_file(attempt_directory / "nep.txt", "equilibrium attempt NEP")
    if _required_hash(attempt_model, "equilibrium attempt model") != job.input_sha256["model_xyz"]:
        raise MlipError("equilibrium attempt model hash differs from materialized identity")
    if _required_hash(attempt_nep, "equilibrium attempt NEP") != job.input_sha256["nep_txt"]:
        raise MlipError("equilibrium attempt NEP hash differs from materialized identity")
    initial = _read_one_structure(working_model, "materialized equilibrium model")
    if automatic_metadata is None:
        phase, seed_hash, _frame_index, repeats = _validate_seed_metadata(initial)
        expected_key = relaxation_key_for_phase(phase)
        if expected_key != job.key:
            raise MlipError("equilibrium protocol does not match its phase evidence")
    else:
        if job.key.canonical != "gpumd:two_phase_melting:v2":
            raise StateError("automatic preparation requires the v2 melting job")
        phase = automatic_metadata.get("phase")
        seed_hash = automatic_metadata.get("seed_artifact_sha256")
        seed_id = automatic_metadata.get("seed_structure_id")
        equilibrium_job_run_id = automatic_metadata.get("equilibrium_job_run_id")
        seed_frame_index = automatic_metadata.get("seed_frame_index")
        raw_repeats = automatic_metadata.get("repeats")
        if (
            not isinstance(phase, str)
            or phase not in {"bcc", "fcc", "hcp"}
            or not isinstance(seed_hash, str)
        ):
            raise MlipError("automatic equilibrium provenance is incomplete")
        if (
            not isinstance(seed_id, str)
            or not seed_id.strip()
            or not isinstance(equilibrium_job_run_id, str)
            or not equilibrium_job_run_id.strip()
            or not isinstance(seed_frame_index, int)
            or isinstance(seed_frame_index, bool)
            or seed_frame_index < 0
            or not isinstance(seed_hash, str)
        ):
            raise MlipError("automatic equilibrium provenance is incomplete")
        _sha256(seed_hash, "seed_artifact_sha256")
        if (
            not isinstance(raw_repeats, (list, tuple))
            or len(raw_repeats) != 3
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in raw_repeats
            )
        ):
            raise MlipError("automatic equilibrium provenance is incomplete")
        repeats = tuple(int(value) for value in raw_repeats)
    symbols = initial.get_chemical_symbols()
    if len(set(symbols)) != 1:
        raise MlipError("melting preparation requires a unary equilibrium seed")
    if automatic_metadata is None:
        relaxed_path = _regular_file(
            attempt_directory / "relaxed.xyz", "completed relaxed equilibrium"
        )
        relaxed = _read_frames(relaxed_path, "completed relaxed equilibrium")[-1]
    else:
        # v2's materialized model_xyz is the already verified relaxed output.
        # The original seed metadata is bound separately in equilibrium.json.
        relaxed_path = attempt_model
        relaxed = _read_one_structure(relaxed_path, "automatic relaxed equilibrium")
        if (
            automatic_metadata.get("model_run_id") != job.model_run_id
            or automatic_metadata.get("relaxed_output_sha256")
            != job.input_sha256["model_xyz"]
            or automatic_metadata.get("relaxed_structure_sha256") != _structure_hash(relaxed)
        ):
            raise StateError("automatic equilibrium input differs from bound provenance")
    if len(relaxed) != len(initial) or relaxed.get_chemical_symbols() != symbols:
        raise MlipError("relaxed equilibrium changes atom count or species order")
    _orthorhombic_lengths(relaxed, "relaxed equilibrium")
    cutoff = parse_nep_cutoff_angstrom(working_nep)
    heights = cell_perpendicular_heights_angstrom(relaxed.cell.array)
    if np.any(heights <= 2.0 * cutoff):
        raise MlipError("relaxed equilibrium cell is below the NEP unique-image cutoff")
    seed_cutoff, coordination, nearest = _derive_seed_shell(relaxed)
    seed_q6 = _q6_scores(relaxed, seed_cutoff, _Q6Policy(coordination))
    target_lateral = max(settings.minimum_transverse_A, 2.0 * cutoff)
    target_z = max(settings.minimum_phase_thickness_A, 2.0 * cutoff)
    lengths = _orthorhombic_lengths(relaxed, "relaxed equilibrium")
    perpendicular_heights = cell_perpendicular_heights_angstrom(relaxed.cell.array)
    needed = tuple(
        max(1, int(math.floor(target / length)) + 1)
        for target, length in zip(
            (target_lateral, target_lateral, target_z), perpendicular_heights
        )
    )
    if 2 * len(relaxed) * math.prod(needed) > settings.max_atoms:
        raise _BoundedUndetermined("replicated_coexistence_geometry_exceeds_atom_budget")
    bulk = relaxed.repeat(needed)
    bulk_heights = cell_perpendicular_heights_angstrom(bulk.cell.array)
    if (
        bulk_heights[0] <= target_lateral
        or bulk_heights[1] <= target_lateral
        or bulk_heights[2] <= target_z
    ):
        raise MlipError("replicated coexistence geometry does not meet thickness limits")
    return _EquilibriumContext(
        phase=phase,
        element=symbols[0],
        model_run_id=str(job.model_run_id),
        job_run_id=job.job_run_id,
        source_model_path=working_model,
        source_nep_path=working_nep,
        relaxed_path=relaxed_path,
        source_model_sha256=job.input_sha256["model_xyz"],
        source_nep_sha256=job.input_sha256["nep_txt"],
        relaxed_sha256=_required_hash(relaxed_path, "completed relaxed equilibrium"),
        cutoff_A=float(cutoff),
        seed_structure_id=(
            str(initial.info["source_seed_structure_id"])
            if automatic_metadata is None
            else str(automatic_metadata["seed_structure_id"])
        ),
        seed_artifact_sha256=seed_hash,
        bulk=bulk,
        seed_nearest_neighbor_A=nearest,
        seed_q6_cutoff_A=seed_cutoff,
        seed_q6_median=float(np.median(seed_q6)),
        coordination=coordination,
        repeats=needed,
    )


def prepare_coexistence(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    gpumd_command: tuple[str, ...],
    settings: MeltingPreparationSettings,
    equilibrium_metadata: Mapping[str, object] | None,
    checkpoint_state: Mapping[str, object] | None,
    save_checkpoint: Callable[[dict[str, object]], None],
) -> PreparedMeltingSlab | None:
    """Prepare verified pure-element references and a coexistence slab.

    ``None`` is returned only after a bounded scientific search is exhausted;
    the attempt directory then contains ``preparation_summary.json`` with the
    reason, consumed budget, probe evidence, and every verified segment hash.
    """

    if not isinstance(settings, MeltingPreparationSettings):
        raise ConfigurationError("settings must be MeltingPreparationSettings")
    if not gpumd_command or any(
        not isinstance(token, str) or not token.strip() for token in gpumd_command
    ):
        raise ConfigurationError("gpumd_command must be a nonempty argv tuple")
    attempt_directory = Path(attempt_directory)
    if attempt_directory.is_symlink() or not attempt_directory.is_dir():
        raise StateError("equilibrium attempt directory is not a regular directory")
    summary_path = attempt_directory / "preparation_summary.json"
    try:
        context = _prepare_equilibrium(
            job,
            attempt_directory,
            settings,
            automatic_metadata=equilibrium_metadata,
        )
    except _BoundedUndetermined as exc:
        early_source_hashes = {
            "equilibrium_model.xyz": job.input_sha256["model_xyz"],
            "equilibrium_relaxed.xyz": job.input_sha256["model_xyz"],
            "nep.txt": job.input_sha256["nep_txt"],
            "equilibrium_job_manifest.json": job.manifest_sha256,
            "preparation_settings.json": settings.settings_sha256,
        }
        save_checkpoint(
            preparation_checkpoint_payload(
                job=job,
                settings=settings,
                source_hashes=early_source_hashes,
                total_steps=0,
                segments=(),
                pending=None,
                abandoned=(),
            )
        )
        _undetermined_summary(
            summary_path,
            job=job,
            settings=settings,
            source_hashes={
                "equilibrium_model.xyz": job.input_sha256["model_xyz"],
                "equilibrium_relaxed.xyz": job.input_sha256["model_xyz"],
                "nep.txt": job.input_sha256["nep_txt"],
                "equilibrium_job_manifest.json": job.manifest_sha256,
                "preparation_settings.json": settings.settings_sha256,
            },
            reason=exc.reason,
            segments=(),
            total_steps=0,
            probes=(),
            geometry={},
        )
        return None
    source_hashes = {
        "equilibrium_model.xyz": context.source_model_sha256,
        "equilibrium_relaxed.xyz": context.relaxed_sha256,
        "nep.txt": context.source_nep_sha256,
        "equilibrium_job_manifest.json": job.manifest_sha256,
        "preparation_settings.json": settings.settings_sha256,
    }
    geometry = {
        "phase": context.phase,
        "element": context.element,
        "cutoff_A": context.cutoff_A,
        "seed_q6_cutoff_A": context.seed_q6_cutoff_A,
        "seed_volume_per_atom_A3": abs(float(np.linalg.det(context.bulk.cell.array)))
        / len(context.bulk),
        "seed_nearest_neighbor_A": context.seed_nearest_neighbor_A,
        "seed_coordination": context.coordination,
        "seed_structure_id": context.seed_structure_id,
        "seed_artifact_sha256": context.seed_artifact_sha256,
        "repeat_x": context.repeats[0],
        "repeat_y": context.repeats[1],
        "repeat_z": context.repeats[2],
        "minimum_transverse_A": settings.minimum_transverse_A,
        "minimum_phase_thickness_A": settings.minimum_phase_thickness_A,
        "max_atoms": settings.max_atoms,
    }
    if 2 * len(context.bulk) > settings.max_atoms:
        save_checkpoint(
            preparation_checkpoint_payload(
                job=job,
                settings=settings,
                source_hashes=source_hashes,
                total_steps=0,
                segments=(),
                pending=None,
                abandoned=(),
            )
        )
        _undetermined_summary(
            summary_path,
            job=job,
            settings=settings,
            source_hashes=source_hashes,
            reason="replicated_coexistence_geometry_exceeds_atom_budget",
            segments=(),
            total_steps=0,
            probes=(),
            geometry=geometry,
        )
        return None
    segments, total_steps, pending, abandoned = load_preparation_checkpoint(
        checkpoint_state,
        job=job,
        settings=settings,
        source_hashes=source_hashes,
        current_attempt_directory=attempt_directory,
    )
    if pending is not None:
        pending_directory = Path(str(pending["directory"]))
        pending_summary = _segment_summary_path(pending_directory)
        if pending_summary.is_file():
            adopted = PreparationSegment.from_mapping(
                read_json_object(pending_summary, error_type=StateError)
            )
            if _descriptor_from_segment(adopted) != pending:
                raise StateError("pending preparation segment descriptor differs from its summary")
            _verify_segment_artifacts(
                adopted,
                settings=settings,
                expected_nep_sha256=source_hashes["nep.txt"],
            )
            segments.append(adopted)
            pending = None
            save_checkpoint(
                preparation_checkpoint_payload(
                    job=job,
                    settings=settings,
                    source_hashes=source_hashes,
                    total_steps=total_steps,
                    segments=segments,
                    pending=None,
                    abandoned=abandoned,
                )
            )
        else:
            abandoned.append(dict(pending))
            pending = None
            save_checkpoint(
                preparation_checkpoint_payload(
                    job=job,
                    settings=settings,
                    source_hashes=source_hashes,
                    total_steps=total_steps,
                    segments=segments,
                    pending=None,
                    abandoned=abandoned,
                )
            )
    segment_by_id = {segment.segment_id: segment for segment in segments}
    replayed_ids: set[str] = set()
    visited_ids: set[str] = set()

    def save_state() -> None:
        save_checkpoint(
            preparation_checkpoint_payload(
                job=job,
                settings=settings,
                source_hashes=source_hashes,
                total_steps=total_steps,
                segments=segments,
                pending=None,
                abandoned=abandoned,
            )
        )
    probes: list[dict[str, object]] = []

    def run_segment(
        segment_id: str,
        phase: str,
        temperature: float,
        mode: str,
        input_atoms: Atoms,
    ) -> tuple[PreparationSegment, Atoms]:
        nonlocal total_steps
        existing = segment_by_id.get(segment_id)
        directory = attempt_directory / "preparation_segments" / segment_id
        if existing is not None:
            if directory.exists() and directory.resolve() != existing.directory.resolve():
                raise StateError(
                    "replayed preparation segment has an untracked current-attempt path"
                )
            if existing.input_geometry_sha256 != _structure_hash(input_atoms):
                raise StateError("reused preparation segment input geometry identity differs")
            if existing.phase != phase or existing.mode != mode or not math.isclose(
                existing.temperature_K, temperature, rel_tol=0.0, abs_tol=1.0e-12
            ):
                raise StateError("replayed preparation segment descriptor differs")
            expected_seed = _segment_seed(settings, segment_id)
            if existing.seed != expected_seed or existing.steps != settings.segment_steps:
                raise StateError("replayed preparation segment seed or budget differs")
            _verify_segment_artifacts(
                existing,
                settings=settings,
                expected_nep_sha256=context.source_nep_sha256,
            )
            replayed_ids.add(segment_id)
            visited_ids.add(segment_id)
            existing_output = _read_one_structure(
                existing.directory / "restart.xyz", "preparation restart"
            )
            if context.phase == "hcp" and phase in {"bulk", "solid", "coexistence"}:
                _validate_hcp_basal_symmetry(existing_output, "HCP preparation restart")
            return existing, existing_output
        if total_steps + settings.segment_steps > settings.max_total_preparation_md_steps:
            raise _BoundedUndetermined("preparation_MD_budget_exhausted")
        if directory.exists():
            if (
                directory.is_symlink()
                or not directory.is_dir()
                or not _segment_summary_path(directory).is_file()
            ):
                raise StateError("untracked preparation segment path is partial or invalid")
            raise StateError("untracked preparation segment cannot be reused")
        next_total_steps = total_steps + settings.segment_steps
        seed = _segment_seed(settings, segment_id)
        input_hash = _structure_hash(input_atoms)
        descriptor = {
            "segment_id": segment_id,
            "directory": str(directory),
            "phase": phase,
            "temperature_K": temperature,
            "mode": mode,
            "seed": seed,
            "steps": settings.segment_steps,
            "input_geometry_sha256": input_hash,
        }
        save_checkpoint(
            preparation_checkpoint_payload(
                job=job,
                settings=settings,
                source_hashes=source_hashes,
                total_steps=next_total_steps,
                segments=segments,
                pending=descriptor,
                abandoned=abandoned,
            )
        )
        segment = execute_preparation_segment(
            input_atoms,
            directory,
            phase=phase,
            temperature_K=temperature,
            mode=mode,
            seed=seed,
            settings=settings,
            nep_source=context.source_nep_path,
            nep_sha256=context.source_nep_sha256,
            gpumd_command=gpumd_command,
        )
        if segment.input_geometry_sha256 != input_hash:
            raise StateError("preparation segment input geometry identity changed")
        output = _read_one_structure(directory / "restart.xyz", "preparation restart")
        if context.phase == "hcp" and phase in {"bulk", "solid", "coexistence"}:
            _validate_hcp_basal_symmetry(output, "HCP preparation restart")
        segments.append(segment)
        segment_by_id[segment_id] = segment
        visited_ids.add(segment_id)
        total_steps = next_total_steps
        save_checkpoint(
            preparation_checkpoint_payload(
                job=job,
                settings=settings,
                source_hashes=source_hashes,
                total_steps=total_steps,
                segments=segments,
                pending=None,
                abandoned=abandoned,
            )
        )
        return segment, output

    try:
        threshold = 0.8 * context.seed_q6_median
        solid_probe: tuple[PreparationSegment, Atoms, PhaseEvidence] | None = None
        liquid_probe: tuple[PreparationSegment, Atoms, PhaseEvidence] | None = None
        current = context.bulk.copy()
        coordination = context.coordination
        for index, temperature in enumerate(probe_temperatures(settings), start=1):
            mode = "aniso" if context.phase == "hcp" else "iso"
            equilibrated_segment, equilibrated = run_segment(
                f"probe_{index:02d}_equilibrate",
                "bulk",
                temperature,
                mode,
                current,
            )
            nvt_segment, nvt_frame = run_segment(
                f"probe_{index:02d}_nvt",
                "bulk",
                temperature,
                "nvt",
                equilibrated,
            )
            save_state()
            evidence = _classify_phase_trajectory(
                nvt_segment.directory / "trajectory.xyz",
                equilibrated,
                seed_reference=context.bulk,
                seed_cutoff_A=context.seed_q6_cutoff_A,
                order_threshold=threshold,
                coordination=coordination,
                temperature_K=temperature,
                settings=settings,
                preliminary=True,
            )
            prior_evidence = segment_by_id[nvt_segment.segment_id].evidence
            if prior_evidence is not None and prior_evidence.to_dict() != evidence.to_dict():
                raise StateError("replayed preparation evidence differs from the journal")
            nvt_segment = _attach_segment_evidence(nvt_segment, evidence)
            segments[segments.index(segment_by_id[nvt_segment.segment_id])] = nvt_segment
            segment_by_id[nvt_segment.segment_id] = nvt_segment
            save_state()
            if not _temperature_evidence_is_acceptable(evidence, temperature, settings):
                evidence = replace(
                    evidence,
                    classification="indeterminate",
                    reason="measured_temperature_outside_requested_tolerance",
                )
                nvt_segment = _attach_segment_evidence(nvt_segment, evidence)
                segments[segments.index(segment_by_id[nvt_segment.segment_id])] = nvt_segment
                segment_by_id[nvt_segment.segment_id] = nvt_segment
                save_state()
            probes.append(
                {
                    "temperature_K": temperature,
                    "equilibrium_segment": equilibrated_segment.segment_id,
                    "nvt_segment": nvt_segment.segment_id,
                    "classification": evidence.classification,
                    "evidence": evidence.to_dict(),
                }
            )
            if evidence.classification == "solid":
                solid_probe = (nvt_segment, nvt_frame, evidence)
            elif evidence.classification == "liquid" and liquid_probe is None:
                liquid_probe = (nvt_segment, nvt_frame, evidence)
            current = nvt_frame
            if liquid_probe is not None:
                break
        if solid_probe is None or liquid_probe is None:
            raise _BoundedUndetermined("no_verified_solid_and_liquid_probe_pair")
        if liquid_probe[2].temperature_K <= solid_probe[2].temperature_K:
            raise _BoundedUndetermined("verified_probe_temperatures_do_not_form_an_interval")
        candidate_temperatures = _candidate_temperatures(
            solid_probe[2].temperature_K,
            liquid_probe[2].temperature_K,
            settings.max_preparation_candidates,
        )
        for candidate_index, temperature in enumerate(candidate_temperatures, start=1):
            solid_mode = "aniso" if context.phase == "hcp" else "iso"
            _solid_eq_segment, solid_eq = run_segment(
                f"candidate_{candidate_index:02d}_solid_equilibrate",
                "solid",
                temperature,
                solid_mode,
                context.bulk,
            )
            solid_nvt_segment, _solid_nvt = run_segment(
                f"candidate_{candidate_index:02d}_solid_nvt",
                "solid",
                temperature,
                "nvt",
                solid_eq,
            )
            save_state()
            solid_evidence = _classify_phase_trajectory(
                solid_nvt_segment.directory / "trajectory.xyz",
                solid_eq,
                seed_reference=context.bulk,
                seed_cutoff_A=context.seed_q6_cutoff_A,
                order_threshold=threshold,
                coordination=coordination,
                temperature_K=temperature,
                settings=settings,
                preliminary=True,
            )
            prior_evidence = segment_by_id[solid_nvt_segment.segment_id].evidence
            if prior_evidence is not None and prior_evidence.to_dict() != solid_evidence.to_dict():
                raise StateError("replayed solid evidence differs from the journal")
            solid_nvt_segment = _attach_segment_evidence(solid_nvt_segment, solid_evidence)
            segments[segments.index(segment_by_id[solid_nvt_segment.segment_id])] = (
                solid_nvt_segment
            )
            segment_by_id[solid_nvt_segment.segment_id] = solid_nvt_segment
            save_state()
            if (
                solid_evidence.classification != "solid"
                or not _temperature_evidence_is_acceptable(
                    solid_evidence, temperature, settings
                )
            ):
                continue
            try:
                liquid_matched = _match_liquid_lateral_cell(
                    solid_eq,
                    liquid_probe[1],
                    settings,
                )
            except _BoundedUndetermined:
                continue
            _liquid_eq_segment, liquid_eq = run_segment(
                f"candidate_{candidate_index:02d}_liquid_equilibrate",
                "liquid",
                temperature,
                "z",
                liquid_matched,
            )
            liquid_nvt_segment, _liquid_nvt = run_segment(
                f"candidate_{candidate_index:02d}_liquid_nvt",
                "liquid",
                temperature,
                "nvt",
                liquid_eq,
            )
            save_state()
            liquid_evidence = _classify_phase_trajectory(
                liquid_nvt_segment.directory / "trajectory.xyz",
                liquid_eq,
                seed_reference=context.bulk,
                seed_cutoff_A=context.seed_q6_cutoff_A,
                order_threshold=threshold,
                coordination=coordination,
                temperature_K=temperature,
                settings=settings,
                preliminary=True,
            )
            prior_evidence = segment_by_id[liquid_nvt_segment.segment_id].evidence
            if prior_evidence is not None and prior_evidence.to_dict() != liquid_evidence.to_dict():
                raise StateError("replayed liquid evidence differs from the journal")
            liquid_nvt_segment = _attach_segment_evidence(liquid_nvt_segment, liquid_evidence)
            segments[segments.index(segment_by_id[liquid_nvt_segment.segment_id])] = (
                liquid_nvt_segment
            )
            segment_by_id[liquid_nvt_segment.segment_id] = liquid_nvt_segment
            save_state()
            if (
                liquid_evidence.classification != "liquid"
                or not _temperature_evidence_is_acceptable(
                    liquid_evidence, temperature, settings
                )
            ):
                continue
            pressure_limit = settings.max_mean_pressure_error_GPa
            if (
                solid_evidence.pressure_error_GPa > pressure_limit
                or liquid_evidence.pressure_error_GPa > pressure_limit
                or max(
                    abs(a - b)
                    for a, b in zip(
                        solid_evidence.pressure_components_GPa,
                        liquid_evidence.pressure_components_GPa,
                    )
                )
                > pressure_limit
            ):
                continue
            try:
                (
                    _candidate_cutoff,
                    candidate_threshold,
                    candidate_overlap,
                    candidate_solid,
                    candidate_liquid,
                ) = _calibrate_classifier(
                    solid_nvt_segment.directory / "trajectory.xyz",
                    liquid_nvt_segment.directory / "trajectory.xyz",
                    seed_reference=context.bulk,
                    seed_cutoff_A=context.seed_q6_cutoff_A,
                    coordination=coordination,
                    temperature_K=temperature,
                    settings=settings,
                )
            except MlipError as exc:
                if str(exc) not in {
                    "common-temperature Q6 calibration has reversed medians",
                    "common-temperature Q6 calibration has no score range",
                    "calibrated solid/liquid Q6 distributions overlap beyond the policy limit",
                }:
                    raise
                continue
            if (
                candidate_solid.classification != "solid"
                or candidate_liquid.classification != "liquid"
                or not _temperature_evidence_is_acceptable(
                    candidate_solid, temperature, settings
                )
                or not _temperature_evidence_is_acceptable(
                    candidate_liquid, temperature, settings
                )
                or candidate_solid.pressure_error_GPa > pressure_limit
                or candidate_liquid.pressure_error_GPa > pressure_limit
                or max(
                    abs(a - b)
                    for a, b in zip(
                        candidate_solid.pressure_components_GPa,
                        candidate_liquid.pressure_components_GPa,
                    )
                )
                > pressure_limit
            ):
                continue
            solid_atoms = _read_frames(
                solid_nvt_segment.directory / "trajectory.xyz", "verified solid production"
            )[-1].copy()
            liquid_atoms = _read_frames(
                liquid_nvt_segment.directory / "trajectory.xyz", "verified liquid production"
            )[-1].copy()
            solid_lengths = _orthorhombic_lengths(solid_atoms, "verified solid")
            liquid_lengths = _orthorhombic_lengths(liquid_atoms, "verified liquid")
            if not np.allclose(
                solid_lengths[:2], liquid_lengths[:2], rtol=0.0, atol=1.0e-7
            ):
                continue
            if len(solid_atoms) + len(liquid_atoms) > settings.max_atoms:
                raise _BoundedUndetermined("coexistence_slab_exceeds_atom_budget")
            try:
                slab, translation, seam_distances = _select_interface_join(
                    solid_atoms,
                    liquid_atoms,
                    settings=settings,
                    seed_nearest_neighbor_A=context.seed_nearest_neighbor_A,
                )
            except _BoundedUndetermined:
                continue
            slab_segment, _ = run_segment(
                f"candidate_{candidate_index:02d}_coexistence_equilibrate",
                "coexistence",
                temperature,
                "aniso" if context.phase == "hcp" else "iso",
                slab,
            )
            final_slab = _read_frames(
                slab_segment.directory / "trajectory.xyz", "coexistence trajectory"
            )[-1].copy()
            slab_cutoff = _scaled_q6_cutoff(
                context.bulk, final_slab, context.seed_q6_cutoff_A
            )
            try:
                labels = _validate_final_slab(
                    final_slab,
                    seed_reference=context.bulk,
                    seed_cutoff_A=context.seed_q6_cutoff_A,
                    coordination=coordination,
                    cutoff=slab_cutoff,
                    threshold=candidate_threshold,
                )
            except _BoundedUndetermined:
                continue
            if not labels.any() or labels.all():
                continue
            _, _, slab_pressure_error, slab_temperature, _ = _read_thermo(
                slab_segment.directory / "thermo.out"
            )
            if (
                slab_pressure_error > pressure_limit
                or abs(slab_temperature - temperature) / temperature
                > settings.max_mean_temperature_error_fraction
            ):
                continue
            cutoff = slab_cutoff
            calibrated_threshold = candidate_threshold
            classifier_overlap = candidate_overlap
            calibrated_solid = candidate_solid
            calibrated_liquid = candidate_liquid
            slab_solid_fraction = float(np.mean(labels))
            break
        else:
            raise _BoundedUndetermined("no_verified_common_temperature_coexistence")
        if not replayed_ids.issubset(visited_ids) or set(segment_by_id) != visited_ids:
            raise StateError("completed preparation segment lies outside the replayed sequence")
        geometry.update(
            {
                "solid_nvt_segment_id": solid_nvt_segment.segment_id,
                "liquid_nvt_segment_id": liquid_nvt_segment.segment_id,
                "coexistence_segment_id": slab_segment.segment_id,
                "solid_temperature_mean_K": calibrated_solid.thermo_temperature_mean_K,
                "liquid_temperature_mean_K": calibrated_liquid.thermo_temperature_mean_K,
                "coexistence_temperature_mean_K": slab_temperature,
                "coexistence_pressure_error_GPa": slab_pressure_error,
                "solid_phase_fraction": slab_solid_fraction,
                "liquid_phase_fraction": 1.0 - slab_solid_fraction,
                "calibrated_cutoff_A": cutoff,
                "calibrated_threshold": calibrated_threshold,
                "classifier_overlap": classifier_overlap,
                "interface_translation_fractional": list(translation),
                "interface_separation_A": list(seam_distances),
            }
        )
        final_slab.info.update(
            {
                "preparation_temperature_K": temperature,
                "preparation_phase": "coexistence",
                "interface_translation_fractional_xy": list(translation[:2]),
                "interface_separation_A": list(seam_distances),
                "interface_minimum_required_A": max(
                    settings.minimum_interface_distance_A,
                    _INTERFACE_SEED_DISTANCE_FRACTION * context.seed_nearest_neighbor_A,
                ),
                "interface_seed_distance_fraction": _INTERFACE_SEED_DISTANCE_FRACTION,
                "classifier_overlap": classifier_overlap,
            }
        )
        solid_output = solid_atoms.copy()
        liquid_output = liquid_atoms.copy()
        solid_output.info.update(
            {"preparation_temperature_K": temperature, "preparation_phase": "solid"}
        )
        liquid_output.info.update(
            {"preparation_temperature_K": temperature, "preparation_phase": "liquid"}
        )
        solid_path = attempt_directory / "solid_reference.xyz"
        liquid_path = attempt_directory / "liquid_reference.xyz"
        slab_path = attempt_directory / "two_phase.xyz"
        output_hashes = {
            "solid_reference.xyz": _write_atoms(solid_path, solid_output, "solid_reference.xyz"),
            "liquid_reference.xyz": _write_atoms(
                liquid_path, liquid_output, "liquid_reference.xyz"
            ),
            "two_phase.xyz": _write_atoms(slab_path, final_slab, "two_phase.xyz"),
        }
        source_hashes.update(output_hashes)
        source_hashes.update(
            {
                f"segments/{segment.segment_id}/segment_summary.json": _required_hash(
                    _segment_summary_path(segment.directory), "segment summary"
                )
                for segment in segments
            }
        )
        prepared = PreparedMeltingSlab(
            solid_reference_path=solid_path,
            liquid_reference_path=liquid_path,
            two_phase_path=slab_path,
            temperature_K=temperature,
            solid_probe_temperature_K=solid_probe[2].temperature_K,
            liquid_probe_temperature_K=liquid_probe[2].temperature_K,
            source_hashes=source_hashes,
            calibrated_cutoff_A=cutoff,
            calibrated_threshold=calibrated_threshold,
            solid_evidence=calibrated_solid,
            liquid_evidence=calibrated_liquid,
            segments=tuple(segments),
            preparation_summary_path=summary_path,
            job_run_id=job.job_run_id,
            model_run_id=str(job.model_run_id),
            settings_sha256=settings.settings_sha256,
            total_charged_steps=total_steps,
            abandoned=tuple(abandoned),
            geometry=geometry,
            classifier_overlap=classifier_overlap,
        )
        atomic_write_text(summary_path, dumps(prepared.to_dict()), encoding="utf-8")
        return prepared
    except _BoundedUndetermined as exc:
        if "visited_ids" in locals() and set(segment_by_id) != visited_ids:
            raise StateError(
                "completed preparation segment lies outside the replayed sequence"
            ) from exc
        _undetermined_summary(
            summary_path,
            job=job,
            settings=settings,
            source_hashes=source_hashes,
            reason=exc.reason,
            segments=segments,
            total_steps=total_steps,
            probes=probes,
            geometry=geometry,
            abandoned=abandoned,
        )
        return None


def _validate_attempt_origin(path: Path, *, job: MaterializedJob, current_attempt: Path) -> None:
    """Validate an artifact path before resolving it through the filesystem."""

    current = Path(path.anchor) if path.is_absolute() else Path()
    for component in path.parts[1:] if path.is_absolute() else path.parts:
        current = current / component
        if current.is_symlink():
            raise StateError("preparation summary path contains a symlink")
    if not path.is_absolute() or path.is_symlink():
        raise StateError("preparation summary path is not an allowed absolute path")
    attempts_root = (job.working_directory / "attempts").resolve()
    origin = path.parent
    if origin.name.startswith("attempt_") and origin.parent.resolve() == attempts_root:
        try:
            origin_number = int(origin.name.removeprefix("attempt_"))
            current_number = int(current_attempt.resolve().name.removeprefix("attempt_"))
        except ValueError as exc:
            raise StateError("preparation summary attempt directory name is malformed") from exc
        if origin_number < 0 or origin_number > current_number:
            raise StateError("preparation summary belongs to an invalid attempt")
        return
    raise StateError("preparation summary is outside the scientific job attempts")


def _summary_source_hashes(
    job: MaterializedJob,
    settings: MeltingPreparationSettings,
    segments: Sequence[PreparationSegment],
) -> dict[str, str]:
    expected = {
        "equilibrium_model.xyz": job.input_sha256["model_xyz"],
        "equilibrium_relaxed.xyz": job.input_sha256["model_xyz"],
        "nep.txt": job.input_sha256["nep_txt"],
        "equilibrium_job_manifest.json": job.manifest_sha256,
        "preparation_settings.json": settings.settings_sha256,
    }
    expected.update(
        {
            f"segments/{segment.segment_id}/segment_summary.json": _required_hash(
                _segment_summary_path(segment.directory), "segment summary"
            )
            for segment in segments
        }
    )
    return expected


def verify_preparation_summary(
    job: MaterializedJob,
    attempt_directory: Path,
    summary_path: Path,
    expected_sha256: str,
    settings: MeltingPreparationSettings,
    checkpoint_state: Mapping[str, object] | None,
) -> PreparedMeltingSlab | None:
    """Verify a published preparation summary and all of its raw evidence."""

    verify_materialized_job(job)
    attempt_directory = Path(attempt_directory)
    if attempt_directory.is_symlink() or not attempt_directory.is_dir():
        raise StateError("preparation verification attempt directory is invalid")
    summary_path = Path(summary_path)
    _validate_attempt_origin(summary_path, job=job, current_attempt=attempt_directory)
    _regular_file(summary_path, "preparation summary")
    if _required_hash(summary_path, "preparation summary") != _sha256(
        expected_sha256, "expected preparation summary hash"
    ):
        raise StateError("preparation summary hash differs from the journal")
    payload = read_json_object(summary_path, error_type=StateError)
    if payload.get("schema_version") != _SUMMARY_SCHEMA:
        raise StateError("unsupported preparation summary schema")
    if (
        payload.get("job_run_id") != job.job_run_id
        or payload.get("model_run_id") != job.model_run_id
        or payload.get("settings_sha256") != settings.settings_sha256
    ):
        raise StateError("preparation summary identity differs from the bound job")
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        raise StateError("preparation summary segments are malformed")
    if any(not isinstance(item, Mapping) for item in raw_segments):
        raise StateError("preparation summary segment is malformed")
    segments = [PreparationSegment.from_mapping(item) for item in raw_segments]
    if len({segment.segment_id for segment in segments}) != len(segments):
        raise StateError("preparation summary segment IDs are not unique")
    base_source_hashes = _summary_source_hashes(job, settings, ())
    source_hashes = payload.get("source_hashes")
    if not isinstance(source_hashes, Mapping):
        raise StateError("preparation summary source hashes are malformed")
    for key, digest in source_hashes.items():
        _sha256(digest, f"preparation summary source hash {key}")
    expected_segment_keys = {
        f"segments/{segment.segment_id}/segment_summary.json" for segment in segments
    }
    status = payload.get("status")
    expected_output_keys = (
        {"solid_reference.xyz", "liquid_reference.xyz", "two_phase.xyz"}
        if status == "prepared"
        else set()
    )
    for key, digest in base_source_hashes.items():
        if source_hashes.get(key) != digest:
            raise StateError(f"preparation summary base provenance differs: {key}")
    expected_source_keys = set(base_source_hashes) | expected_segment_keys | expected_output_keys
    if any(key not in expected_source_keys for key in source_hashes) or set(
        source_hashes
    ) != expected_source_keys:
        raise StateError("preparation summary source hash keys are not exact")
    expected_checkpoint_source_hashes = {
        key: base_source_hashes[key]
        for key in (
            "equilibrium_model.xyz",
            "equilibrium_relaxed.xyz",
            "nep.txt",
            "equilibrium_job_manifest.json",
            "preparation_settings.json",
        )
    }
    if checkpoint_state is None:
        raise StateError("preparation summary has no nested preparation journal")
    checkpoint_segments, checkpoint_total, pending, abandoned = load_preparation_checkpoint(
        checkpoint_state,
        job=job,
        settings=settings,
        source_hashes=expected_checkpoint_source_hashes,
        current_attempt_directory=attempt_directory,
    )
    if pending is not None:
        raise StateError("published preparation summary has a pending segment")
    if [segment.segment_id for segment in checkpoint_segments] != [
        segment.segment_id for segment in segments
    ]:
        raise StateError("preparation summary segments differ from the nested journal")
    if payload.get("total_charged_steps") != checkpoint_total:
        raise StateError("preparation summary charged-step total differs from the journal")
    if payload.get("total_md_steps") != payload.get("total_charged_steps"):
        raise StateError("preparation summary MD-step fields differ")
    if payload.get("abandoned") != abandoned:
        raise StateError("preparation summary abandoned descriptors differ from the journal")
    for segment in segments:
        _verify_segment_artifacts(
            segment,
            settings=settings,
            expected_nep_sha256=job.input_sha256["nep_txt"],
        )
        key = f"segments/{segment.segment_id}/segment_summary.json"
        if source_hashes[key] != _required_hash(
            _segment_summary_path(segment.directory), "segment summary"
        ):
            raise StateError("preparation segment summary hash differs from the publication")

    if status == "undetermined":
        return None
    if status != "prepared":
        raise StateError("preparation summary status is invalid")
    prepared = PreparedMeltingSlab.from_mapping(payload)
    if prepared.total_charged_steps != checkpoint_total or prepared.abandoned != tuple(abandoned):
        raise StateError("prepared summary journal fields differ from the nested journal")
    expected_output_names = {
        "solid_reference.xyz": prepared.solid_reference_path,
        "liquid_reference.xyz": prepared.liquid_reference_path,
        "two_phase.xyz": prepared.two_phase_path,
    }
    origin = summary_path.parent.resolve()
    for key, path in expected_output_names.items():
        _validate_attempt_origin(path, job=job, current_attempt=attempt_directory)
        if path.parent.resolve() != origin or path.name != key:
            raise StateError("prepared phase output path is not in the summary attempt")
        _regular_file(path, key)
        if source_hashes[key] != _required_hash(path, key):
            raise StateError("prepared phase output hash differs from the publication")

    by_id = {segment.segment_id: segment for segment in segments}
    geometry = prepared.geometry
    solid_id = geometry.get("solid_nvt_segment_id")
    liquid_id = geometry.get("liquid_nvt_segment_id")
    coexistence_id = geometry.get("coexistence_segment_id")
    if any(
        not isinstance(value, str) or value not in by_id
        for value in (solid_id, liquid_id, coexistence_id)
    ):
        raise StateError("prepared summary selected segment IDs are invalid")
    assert isinstance(solid_id, str)
    assert isinstance(liquid_id, str)
    assert isinstance(coexistence_id, str)
    solid_segment = by_id[solid_id]
    liquid_segment = by_id[liquid_id]
    coexistence_segment = by_id[coexistence_id]
    bulk_segment = next((segment for segment in segments if segment.phase == "bulk"), None)
    if bulk_segment is None:
        raise StateError("prepared summary is missing the bulk seed segment")
    seed_reference = _read_one_structure(bulk_segment.directory / "model.xyz", "seed reference")
    try:
        seed_cutoff = float(geometry["seed_q6_cutoff_A"])
        coordination = int(geometry["seed_coordination"])
    except (KeyError, TypeError, ValueError) as exc:
        raise StateError("prepared summary seed Q6 provenance is incomplete") from exc
    calibrated_cutoff, threshold, overlap, solid_evidence, liquid_evidence = _calibrate_classifier(
        solid_segment.directory / "trajectory.xyz",
        liquid_segment.directory / "trajectory.xyz",
        seed_reference=seed_reference,
        seed_cutoff_A=seed_cutoff,
        coordination=coordination,
        temperature_K=prepared.temperature_K,
        settings=settings,
    )
    if (
        calibrated_cutoff != seed_cutoff
        or solid_evidence.to_dict() != prepared.solid_evidence.to_dict()
        or liquid_evidence.to_dict() != prepared.liquid_evidence.to_dict()
        or not math.isclose(threshold, prepared.calibrated_threshold, rel_tol=0.0, abs_tol=1.0e-12)
        or not math.isclose(overlap, prepared.classifier_overlap, rel_tol=0.0, abs_tol=1.0e-12)
    ):
        raise StateError("prepared classifier evidence cannot be replayed")
    if (
        geometry.get("calibrated_cutoff_A") != prepared.calibrated_cutoff_A
        or geometry.get("calibrated_threshold") != prepared.calibrated_threshold
        or geometry.get("classifier_overlap") != prepared.classifier_overlap
    ):
        raise StateError("prepared classifier geometry provenance differs")
    pressure_limit = settings.max_mean_pressure_error_GPa
    if (
        solid_evidence.classification != "solid"
        or liquid_evidence.classification != "liquid"
        or not _temperature_evidence_is_acceptable(
            solid_evidence, prepared.temperature_K, settings
        )
        or not _temperature_evidence_is_acceptable(
            liquid_evidence, prepared.temperature_K, settings
        )
        or solid_evidence.pressure_error_GPa > pressure_limit
        or liquid_evidence.pressure_error_GPa > pressure_limit
        or max(
            abs(a - b)
            for a, b in zip(
                solid_evidence.pressure_components_GPa,
                liquid_evidence.pressure_components_GPa,
            )
        )
        > pressure_limit
    ):
        raise StateError("prepared phase evidence fails the pressure or temperature policy")
    solid_frame = _read_frames(
        solid_segment.directory / "trajectory.xyz", "verified solid production"
    )[-1]
    liquid_frame = _read_frames(
        liquid_segment.directory / "trajectory.xyz", "verified liquid production"
    )[-1]
    if _structure_hash(
        _read_one_structure(prepared.solid_reference_path, "solid reference")
    ) != _structure_hash(solid_frame):
        raise StateError("solid reference does not match its verified NVT frame")
    if _structure_hash(
        _read_one_structure(prepared.liquid_reference_path, "liquid reference")
    ) != _structure_hash(liquid_frame):
        raise StateError("liquid reference does not match its verified NVT frame")
    coexistence_frame = _read_frames(
        coexistence_segment.directory / "trajectory.xyz", "coexistence trajectory"
    )[-1]
    if _structure_hash(
        _read_one_structure(prepared.two_phase_path, "two-phase slab")
    ) != _structure_hash(coexistence_frame):
        raise StateError("two-phase output does not match its verified coexistence frame")
    expected_slab_cutoff = _scaled_q6_cutoff(
        seed_reference, coexistence_frame, seed_cutoff
    )
    if not math.isclose(
        expected_slab_cutoff, prepared.calibrated_cutoff_A, rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise StateError("prepared slab cutoff cannot be replayed from the verified frame")
    slab_temperature = _read_thermo(coexistence_segment.directory / "thermo.out")[3]
    slab_pressure_error = _read_thermo(coexistence_segment.directory / "thermo.out")[2]
    labels = _validate_final_slab(
        coexistence_frame,
        seed_reference=seed_reference,
        seed_cutoff_A=seed_cutoff,
        coordination=coordination,
        cutoff=prepared.calibrated_cutoff_A,
        threshold=prepared.calibrated_threshold,
    )
    if (
        not labels.any()
        or labels.all()
        or slab_pressure_error > pressure_limit
        or abs(slab_temperature - prepared.temperature_K) / prepared.temperature_K
        > settings.max_mean_temperature_error_fraction
    ):
        raise StateError("prepared coexistence evidence fails the policy")
    return prepared


def _candidate_temperatures(low: float, high: float, maximum: int) -> tuple[float, ...]:
    values: list[float] = []
    for value in (
        (low + high) / 2.0,
        (3.0 * low + high) / 4.0,
        (low + 3.0 * high) / 4.0,
        low,
        high,
    ):
        if low <= value <= high and value not in values:
            values.append(value)
    return tuple(values[:maximum])


__all__ = [
    "MeltingPreparationSettings",
    "PhaseEvidence",
    "PreparedMeltingSlab",
    "PreparationSegment",
    "execute_preparation_segment",
    "join_slabs",
    "load_melting_preparation_settings",
    "load_preparation_checkpoint",
    "preparation_checkpoint_payload",
    "preparation_run_in",
    "prepare_coexistence",
    "probe_temperatures",
    "verify_preparation_summary",
]
