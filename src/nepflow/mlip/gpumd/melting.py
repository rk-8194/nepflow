"""Typed two-phase GPUMD melting driver and deterministic phase analysis."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.neighborlist import neighbor_list
from ase.units import fs, kB
from scipy.special import sph_harm_y

from nepflow.domain.models import ModelRunRecord
from nepflow.domain.properties import PropertyObservation
from nepflow.errors import ConfigurationError, MlipError, StateError
from nepflow.hpc.process import ProcessRunner
from nepflow.io.atomic import atomic_write_bytes, atomic_write_text
from nepflow.io.hashing import sha256_bytes, sha256_canonical_json, sha256_file
from nepflow.io.json import canonical_json_bytes, dumps, loads, read_json_object
from nepflow.job_library import (
    JobInputBinding,
    JobKey,
    JobRegistry,
    JobRequest,
    MaterializedJob,
    materialize_job,
    verify_materialized_job,
)
from nepflow.mlip.gpumd.backend import GpumdBackend

from .lattice import _model_potential

if TYPE_CHECKING:
    from nepflow.stages.validation.targets import ResolvedPropertyTarget


_KEY = JobKey("gpumd", "two_phase_melting", "v1")
_AUTO_KEY = JobKey("gpumd", "two_phase_melting", "v2")
_CHECKPOINT_SCHEMA = "nepflow.melting_driver_checkpoint.v1"
_RESULT_SCHEMA = "nepflow.two_phase_melting_result.v1"
_ALGORITHM_VERSION = "nepflow.two_phase_melting_algorithm.v1"
_Q6_L = 6
_SHA256_LENGTH = 64


def _sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != _SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise MlipError(f"{label} must be a lowercase SHA-256 digest")
    return value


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


def _positive_int(value: object, label: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigurationError(f"{label} must be an integer at least {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class MeltingProtocol:
    """Verified fixed methodology plus the bound physical search request."""

    temperature_low_K: float
    temperature_high_K: float
    pressure_GPa: float
    timestep_fs: float
    equilibration_steps: int
    production_steps: int
    sample_stride: int
    thermo_stride: int
    restart_stride: int
    thermostat_period_steps: int
    barostat_period_steps: int
    max_trials: int
    max_ambiguous_repeats: int
    target_bracket_width_K: float
    max_total_production_steps: int
    classifier_overlap_limit: float
    trend_min_abs_per_ps: float
    block_size_frames: int
    bootstrap_replicates: int
    confidence_level: float
    random_seed: int
    q6_neighbor_gap_ratio: float
    q6_min_neighbors: int
    q6_histogram_bins: int
    q6_reference_min_atoms: int
    slab_bins: int
    min_phase_fraction: float
    interface_separation_factor: float
    orthorhombic_tolerance: float
    composition_tolerance: float
    reference_pressure_tolerance_GPa: float
    reference_temperature_difference_max_K: float
    algorithm_version: str
    settings_sha256: str
    driver_sha256: str
    request_sha256: str
    trial_temperature_K: float | None = None

    def __post_init__(self) -> None:
        low = _finite(self.temperature_low_K, "temperature_low_K")
        high = _finite(self.temperature_high_K, "temperature_high_K")
        if not 0.0 < low < high:
            raise ConfigurationError("melting temperature bracket must satisfy 0 < low < high")
        object.__setattr__(self, "temperature_low_K", low)
        object.__setattr__(self, "temperature_high_K", high)
        object.__setattr__(self, "pressure_GPa", _finite(self.pressure_GPa, "pressure_GPa"))
        positive_floats = (
            "timestep_fs",
            "target_bracket_width_K",
            "q6_neighbor_gap_ratio",
            "interface_separation_factor",
        )
        for name in positive_floats:
            value = _finite(getattr(self, name), name)
            if value <= 0.0:
                raise ConfigurationError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        for name in (
            "equilibration_steps",
            "production_steps",
            "sample_stride",
            "thermo_stride",
            "restart_stride",
            "thermostat_period_steps",
            "barostat_period_steps",
            "max_trials",
            "max_ambiguous_repeats",
            "max_total_production_steps",
            "block_size_frames",
            "bootstrap_replicates",
            "q6_min_neighbors",
            "q6_histogram_bins",
            "q6_reference_min_atoms",
            "slab_bins",
            "random_seed",
        ):
            object.__setattr__(self, name, _positive_int(getattr(self, name), name))
        if self.max_trials < 3 or self.bootstrap_replicates < 3 or self.slab_bins < 2:
            raise ConfigurationError("melting settings do not provide sufficient scientific budget")
        if self.barostat_period_steps < 200:
            raise ConfigurationError("GPUMD MTTK barostat period must be at least 200 timesteps")
        if self.production_steps < 5 * self.sample_stride * self.block_size_frames:
            raise ConfigurationError("production_steps must provide at least five analysis blocks")
        if self.production_steps % self.sample_stride != 0:
            raise ConfigurationError("production_steps must be divisible by sample_stride")
        if not 0.0 < self.classifier_overlap_limit < 1.0:
            raise ConfigurationError("classifier_overlap_limit must lie in (0, 1)")
        if not 0.0 < self.confidence_level < 1.0:
            raise ConfigurationError("confidence_level must lie in (0, 1)")
        if self.trend_min_abs_per_ps <= 0.0:
            raise ConfigurationError("trend_min_abs_per_ps must be positive")
        for name in (
            "min_phase_fraction",
            "orthorhombic_tolerance",
            "composition_tolerance",
            "reference_pressure_tolerance_GPa",
        ):
            value = _finite(getattr(self, name), name)
            if value < 0.0:
                raise ConfigurationError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        if not 0.0 < self.min_phase_fraction < 0.5:
            raise ConfigurationError("min_phase_fraction must lie in (0, 0.5)")
        if (
            _finite(
                self.reference_temperature_difference_max_K,
                "reference_temperature_difference_max_K",
            )
            < 0.0
        ):
            raise ConfigurationError("reference_temperature_difference_max_K must be nonnegative")
        object.__setattr__(
            self,
            "reference_temperature_difference_max_K",
            float(self.reference_temperature_difference_max_K),
        )
        if self.algorithm_version != _ALGORITHM_VERSION:
            raise ConfigurationError("unsupported two-phase melting algorithm version")
        for name in ("settings_sha256", "driver_sha256", "request_sha256"):
            object.__setattr__(self, name, _sha256(getattr(self, name), name))
        if self.trial_temperature_K is not None:
            trial_temperature = _finite(self.trial_temperature_K, "trial_temperature_K")
            if trial_temperature <= 0.0:
                raise ConfigurationError("trial_temperature_K must be positive")
            object.__setattr__(self, "trial_temperature_K", trial_temperature)

    def for_temperature(self, temperature_K: float) -> "MeltingProtocol":
        """Return the same verified methodology bound to one trial temperature."""

        return replace(self, trial_temperature_K=_finite(temperature_K, "trial_temperature_K"))


@dataclass(frozen=True, slots=True)
class PhaseGrowthResult:
    """One classified, fully audited two-phase production trajectory."""

    temperature_K: float
    classification: Literal["freezing", "melting", "ambiguous"]
    slope_solid_fraction_per_ps: float
    confidence_interval: tuple[float, float]
    sample_count: int
    initial_solid_fraction: float
    final_solid_fraction: float
    trajectory_sha256: str
    q6_neighbor_cutoff_A: float | None = None
    calibration_solid_median: float | None = None
    calibration_liquid_median: float | None = None
    threshold: float | None = None
    block_size_frames: int | None = None
    bootstrap_replicates: int | None = None
    frame_times_ps: tuple[float, ...] = ()
    solid_fractions: tuple[float, ...] = ()
    source_hashes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        temperature = _finite(self.temperature_K, "temperature_K")
        if temperature <= 0.0:
            raise MlipError("phase-growth temperature must be positive")
        object.__setattr__(self, "temperature_K", temperature)
        if self.classification not in {"freezing", "melting", "ambiguous"}:
            raise MlipError("unsupported phase-growth classification")
        object.__setattr__(
            self,
            "slope_solid_fraction_per_ps",
            _finite(self.slope_solid_fraction_per_ps, "slope_solid_fraction_per_ps"),
        )
        interval = tuple(
            _finite(value, "confidence_interval") for value in self.confidence_interval
        )
        if len(interval) != 2 or interval[0] > interval[1]:
            raise MlipError("confidence_interval must be an ordered pair")
        object.__setattr__(self, "confidence_interval", interval)
        object.__setattr__(self, "sample_count", _positive_int(self.sample_count, "sample_count"))
        for name in ("initial_solid_fraction", "final_solid_fraction"):
            value = _finite(getattr(self, name), name)
            if not 0.0 <= value <= 1.0:
                raise MlipError(f"{name} must lie in [0, 1]")
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "trajectory_sha256", _sha256(self.trajectory_sha256, "trajectory_sha256")
        )
        times = tuple(_finite(value, "frame_times_ps") for value in self.frame_times_ps)
        fractions = tuple(_finite(value, "solid_fractions") for value in self.solid_fractions)
        if times and len(times) != len(fractions):
            raise MlipError("phase-growth times and fractions must have equal lengths")
        if any(right <= left for left, right in zip(times, times[1:])):
            raise MlipError("phase-growth timestamps must be strictly increasing")
        if any(value < 0.0 or value > 1.0 for value in fractions):
            raise MlipError("phase-growth fractions must lie in [0, 1]")
        object.__setattr__(self, "frame_times_ps", times)
        object.__setattr__(self, "solid_fractions", fractions)
        hashes = {
            str(key): _sha256(value, f"source_hashes.{key}")
            for key, value in self.source_hashes.items()
        }
        object.__setattr__(self, "source_hashes", MappingProxyType(dict(sorted(hashes.items()))))

    def to_dict(self) -> dict[str, object]:
        return {
            "temperature_K": self.temperature_K,
            "classification": self.classification,
            "slope_solid_fraction_per_ps": self.slope_solid_fraction_per_ps,
            "confidence_interval": list(self.confidence_interval),
            "sample_count": self.sample_count,
            "initial_solid_fraction": self.initial_solid_fraction,
            "final_solid_fraction": self.final_solid_fraction,
            "trajectory_sha256": self.trajectory_sha256,
            "q6_neighbor_cutoff_A": self.q6_neighbor_cutoff_A,
            "calibration_solid_median": self.calibration_solid_median,
            "calibration_liquid_median": self.calibration_liquid_median,
            "threshold": self.threshold,
            "block_size_frames": self.block_size_frames,
            "bootstrap_replicates": self.bootstrap_replicates,
            "frame_times_ps": list(self.frame_times_ps),
            "solid_fractions": list(self.solid_fractions),
            "source_hashes": dict(self.source_hashes),
        }


@dataclass(frozen=True, slots=True)
class MeltingDriverResult:
    """Terminal bounded-bracket result from one driver allocation."""

    scientific_job_run_id: str
    model_run_id: str
    status: Literal["converged", "undetermined"]
    lower_K: float
    upper_K: float
    melting_temperature_K: float | None
    bracket_half_width_K: float | None
    reason: str
    trials: tuple[PhaseGrowthResult, ...]
    source_hashes: Mapping[str, str]

    def __post_init__(self) -> None:
        for name in ("scientific_job_run_id", "model_run_id", "reason"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise MlipError(f"melting result {name} must be nonblank")
        if self.status not in {"converged", "undetermined"}:
            raise MlipError("unsupported melting result status")
        lower = _finite(self.lower_K, "lower_K")
        upper = _finite(self.upper_K, "upper_K")
        if not 0.0 < lower < upper:
            raise MlipError("melting result bracket must satisfy 0 < lower < upper")
        object.__setattr__(self, "lower_K", lower)
        object.__setattr__(self, "upper_K", upper)
        if self.status == "converged":
            if self.melting_temperature_K is None or self.bracket_half_width_K is None:
                raise MlipError("converged melting result requires a bracket estimate")
            midpoint = _finite(self.melting_temperature_K, "melting_temperature_K")
            half_width = _finite(self.bracket_half_width_K, "bracket_half_width_K")
            if not math.isclose(midpoint, (lower + upper) / 2.0, rel_tol=0.0, abs_tol=1.0e-12):
                raise MlipError("melting temperature must be the exact bracket midpoint")
            if not math.isclose(half_width, (upper - lower) / 2.0, rel_tol=0.0, abs_tol=1.0e-12):
                raise MlipError("melting bracket half-width is inconsistent")
            object.__setattr__(self, "melting_temperature_K", midpoint)
            object.__setattr__(self, "bracket_half_width_K", half_width)
        elif self.melting_temperature_K is not None or self.bracket_half_width_K is not None:
            raise MlipError("undetermined melting result must not contain a numeric estimate")
        trials = tuple(self.trials)
        if not all(isinstance(trial, PhaseGrowthResult) for trial in trials):
            raise MlipError("melting result trials must contain PhaseGrowthResult values")
        object.__setattr__(self, "trials", trials)
        hashes = {
            str(key): _sha256(value, f"source_hashes.{key}")
            for key, value in self.source_hashes.items()
        }
        object.__setattr__(self, "source_hashes", MappingProxyType(dict(sorted(hashes.items()))))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": _RESULT_SCHEMA,
            "scientific_job_run_id": self.scientific_job_run_id,
            "model_run_id": self.model_run_id,
            "status": self.status,
            "lower_K": self.lower_K,
            "upper_K": self.upper_K,
            "melting_temperature_K": self.melting_temperature_K,
            "bracket_half_width_K": self.bracket_half_width_K,
            "reason": self.reason,
            "trials": [trial.to_dict() for trial in self.trials],
            "source_hashes": dict(self.source_hashes),
        }


def _read_frames(path: Path, label: str) -> tuple[Atoms, ...]:
    if path.is_symlink() or not path.is_file() or not os.path.isfile(path):
        raise MlipError(f"{label} is not a regular file: {path}")
    try:
        frames = ase_read(str(path), index=":", format="extxyz")
    except Exception as exc:
        raise MlipError(f"could not parse {label}: {path}") from exc
    if isinstance(frames, Atoms):
        frames = [frames]
    if not frames:
        raise MlipError(f"{label} contains no frames: {path}")
    result = tuple(frames)
    for frame in result:
        _validate_frame(frame, label)
    return result


def _validate_frame(frame: Atoms, label: str) -> None:
    if len(frame) == 0:
        raise MlipError(f"{label} contains an empty frame")
    cell = np.asarray(frame.cell.array, dtype=float)
    positions = np.asarray(frame.positions, dtype=float)
    if (
        cell.shape != (3, 3)
        or not np.isfinite(cell).all()
        or abs(float(np.linalg.det(cell))) <= 0.0
    ):
        raise MlipError(f"{label} cell must be finite and nondegenerate")
    if positions.shape != (len(frame), 3) or not np.isfinite(positions).all():
        raise MlipError(f"{label} positions must be finite with shape (N, 3)")
    if not all(bool(value) for value in frame.pbc):
        raise MlipError(f"{label} must be fully periodic")


def _composition(atoms: Atoms) -> dict[str, float]:
    counts: dict[str, int] = {}
    for symbol in atoms.get_chemical_symbols():
        counts[symbol] = counts.get(symbol, 0) + 1
    return {symbol: count / len(atoms) for symbol, count in counts.items()}


def _same_composition(left: Atoms, right: Atoms, tolerance: float) -> bool:
    left_comp = _composition(left)
    right_comp = _composition(right)
    return set(left_comp) == set(right_comp) and all(
        abs(left_comp[symbol] - right_comp[symbol]) <= tolerance for symbol in left_comp
    )


def _reference_condition(atoms: Atoms, field: str) -> float:
    value = atoms.info.get(field)
    return _finite(value, f"reference {field}")


def _derive_q6_cutoff(solid: Atoms, protocol: MeltingProtocol) -> float:
    """Determine the first separated neighbor shell from the solid reference."""

    _validate_frame(solid, "solid reference")
    if len(solid) < protocol.q6_reference_min_atoms:
        raise MlipError("solid reference contains too few atoms")
    heights = 1.0 / np.linalg.norm(np.asarray(solid.cell.reciprocal()), axis=1)
    radius = min(
        3.0 * (solid.get_volume() / len(solid)) ** (1.0 / 3.0),
        0.499 * float(np.min(heights)),
    )
    distances = np.sort(
        np.asarray(neighbor_list("d", solid, radius, self_interaction=False), dtype=float)
    )
    if distances.size < 2 or not np.isfinite(distances).all() or distances[0] <= 1e-12:
        raise MlipError("solid reference has insufficient neighbor-shell geometry")
    gaps = np.flatnonzero(distances[1:] / distances[:-1] >= protocol.q6_neighbor_gap_ratio)
    if gaps.size == 0:
        raise MlipError("solid reference has no calibrated neighbor-shell separation")
    index = int(gaps[0])
    return float((distances[index] + distances[index + 1]) / 2.0)


def _q6_scores(frame: Atoms, cutoff: float, protocol: MeltingProtocol) -> np.ndarray:
    """Compute local Q6 from periodic neighbor vectors, without all-pairs loops."""
    _validate_frame(frame, "Q6 frame")
    heights = 1.0 / np.linalg.norm(np.asarray(frame.cell.reciprocal()), axis=1)
    if cutoff >= 0.5 * float(np.min(heights)):
        raise MlipError("Q6 cutoff exceeds the unique periodic-image range")
    centers, vectors, distances = neighbor_list("iDd", frame, cutoff, self_interaction=False)
    centers = np.asarray(centers, dtype=np.intp)
    vectors = np.asarray(vectors, dtype=float)
    distances = np.asarray(distances, dtype=float)
    if not np.isfinite(distances).all() or np.any(distances <= 1e-12):
        raise MlipError("invalid Q6 neighbor distance")
    counts = np.bincount(centers, minlength=len(frame))
    if np.any(counts < protocol.q6_min_neighbors):
        raise MlipError("Q6 frame contains an atom with insufficient neighbors")
    polar = np.arccos(np.clip(vectors[:, 2] / distances, -1.0, 1.0))
    azimuth = np.arctan2(vectors[:, 1], vectors[:, 0])
    q_squared = np.zeros(len(frame), dtype=float)
    for m in range(-_Q6_L, _Q6_L + 1):
        harmonics = sph_harm_y(_Q6_L, m, polar, azimuth)
        summed = np.zeros(len(frame), dtype=complex)
        np.add.at(summed, centers, harmonics)
        q_squared += np.abs(summed / counts) ** 2
    scores = np.sqrt(4.0 * math.pi / (2.0 * _Q6_L + 1.0) * q_squared)
    if not np.isfinite(scores).all():
        raise MlipError("Q6 score is nonfinite")
    return scores


def _calibrate_classifier(
    solid_reference_path: Path,
    liquid_reference_path: Path,
    protocol: MeltingProtocol,
) -> tuple[float, float, float, float]:
    solid = _read_frames(solid_reference_path, "solid reference")
    liquid = _read_frames(liquid_reference_path, "liquid reference")
    if len(solid) != 1 or len(liquid) != 1:
        raise MlipError("solid and liquid references must each contain one snapshot")
    if not _same_composition(solid[0], liquid[0], protocol.composition_tolerance):
        raise MlipError("solid and liquid references have incompatible compositions")
    cutoff = _derive_q6_cutoff(solid[0], protocol)
    solid_scores = _q6_scores(solid[0], cutoff, protocol)
    liquid_scores = _q6_scores(liquid[0], cutoff, protocol)
    if (
        len(solid_scores) < protocol.q6_reference_min_atoms
        or len(liquid_scores) < protocol.q6_reference_min_atoms
    ):
        raise MlipError("phase references contain too few atoms for Q6 calibration")
    solid_median = float(np.median(solid_scores))
    liquid_median = float(np.median(liquid_scores))
    if not solid_median > liquid_median:
        raise MlipError("solid Q6 median is not greater than liquid Q6 median")
    low = min(float(np.min(solid_scores)), float(np.min(liquid_scores)))
    high = max(float(np.max(solid_scores)), float(np.max(liquid_scores)))
    if not high > low:
        raise MlipError("Q6 reference distributions have no separation")
    bins = np.linspace(low, high, protocol.q6_histogram_bins + 1)
    solid_hist, _ = np.histogram(solid_scores, bins=bins)
    liquid_hist, _ = np.histogram(liquid_scores, bins=bins)
    solid_hist = solid_hist.astype(float) / len(solid_scores)
    liquid_hist = liquid_hist.astype(float) / len(liquid_scores)
    overlap = float(np.minimum(solid_hist, liquid_hist).sum())
    if overlap > protocol.classifier_overlap_limit:
        raise MlipError("solid/liquid Q6 distributions overlap beyond the calibrated limit")
    return cutoff, solid_median, liquid_median, (solid_median + liquid_median) / 2.0


def _frame_time_ps(frame: Atoms) -> float:
    for key, scale in (
        ("Time", 0.001),
        ("time_ps", 1.0),
        ("time_fs", 0.001),
        ("time", 0.001),
    ):
        if key in frame.info:
            value = _finite(frame.info[key], f"trajectory {key}") * scale
            if value < 0.0:
                raise MlipError("trajectory timestamps must be nonnegative")
            return value
    raise MlipError("trajectory frame is missing GPUMD time metadata")


def _trajectory_fractions(
    frames: tuple[Atoms, ...],
    *,
    reference: Atoms,
    cutoff: float,
    threshold: float,
    protocol: MeltingProtocol,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    symbols = reference.get_chemical_symbols()
    times: list[float] = []
    fractions: list[float] = []
    for frame in frames:
        if len(frame) != len(reference) or frame.get_chemical_symbols() != symbols:
            raise MlipError("trajectory frame atom count/species differs from the two-phase input")
        if tuple(bool(value) for value in frame.pbc) != tuple(
            bool(value) for value in reference.pbc
        ):
            raise MlipError("trajectory frame periodicity differs from the two-phase input")
        times.append(_frame_time_ps(frame))
        scores = _q6_scores(frame, cutoff, protocol)
        fractions.append(float(np.mean(scores >= threshold)))
    if len(times) < protocol.block_size_frames:
        raise MlipError("trajectory has fewer frames than one analysis block")
    expected_count = protocol.production_steps // protocol.sample_stride
    if len(times) != expected_count:
        raise MlipError("trajectory frame count does not match production sampling settings")
    if any(right <= left for left, right in zip(times, times[1:])):
        raise MlipError("trajectory timestamps must be strictly increasing")
    expected_interval_ps = protocol.timestep_fs * protocol.sample_stride / 1000.0
    if any(
        not math.isclose(right - left, expected_interval_ps, rel_tol=0.0, abs_tol=1.0e-9)
        for left, right in zip(times, times[1:])
    ):
        raise MlipError("trajectory timestamps do not match timestep and sample stride")
    return tuple(times), tuple(fractions)


def _slope(times: np.ndarray, fractions: np.ndarray) -> float:
    centered = times - float(np.mean(times))
    denominator = float(np.sum(centered * centered))
    if denominator <= 0.0:
        raise MlipError("phase-growth timestamps have no variance")
    return float(np.sum(centered * (fractions - float(np.mean(fractions)))) / denominator)


def _bootstrap_interval(
    block_times: np.ndarray,
    block_fractions: np.ndarray,
    protocol: MeltingProtocol,
) -> tuple[float, float]:
    return _bootstrap_slope_interval(
        block_times,
        block_fractions,
        bootstrap_replicates=protocol.bootstrap_replicates,
        confidence_level=protocol.confidence_level,
        random_seed=protocol.random_seed,
    )


def _bootstrap_slope_interval(
    block_times: np.ndarray,
    block_fractions: np.ndarray,
    *,
    bootstrap_replicates: int,
    confidence_level: float,
    random_seed: int,
) -> tuple[float, float]:
    """Bootstrap a block-slope interval for calibrated phase fractions."""

    rng = np.random.default_rng(random_seed)
    values = np.empty(bootstrap_replicates, dtype=float)
    for index in range(len(values)):
        sample = rng.integers(0, len(block_times), size=len(block_times))
        values[index] = _slope(block_times[sample], block_fractions[sample])
    alpha = (1.0 - confidence_level) / 2.0
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))


def _validate_slab_geometry(
    two_phase: Atoms,
    solid_fraction_labels: np.ndarray,
    cutoff: float,
    protocol: MeltingProtocol,
) -> None:
    lengths = np.linalg.norm(np.asarray(two_phase.cell.array, dtype=float), axis=1)
    labels = np.asarray(solid_fraction_labels, dtype=bool)
    if not 0.0 < float(np.mean(labels)) < 1.0:
        raise MlipError("two-phase structure does not contain both phase labels")
    candidate_axes: list[int] = []
    scaled = two_phase.get_scaled_positions(wrap=True)
    for axis in range(3):
        bins = np.floor(scaled[:, axis] * protocol.slab_bins).astype(int) % protocol.slab_bins
        occupancy = np.bincount(bins, minlength=protocol.slab_bins)
        if np.any(occupancy == 0):
            continue
        phase_by_bin = np.array(
            [float(np.mean(labels[bins == index])) >= 0.5 for index in range(protocol.slab_bins)],
            dtype=bool,
        )
        transitions = int(np.sum(phase_by_bin != np.roll(phase_by_bin, 1)))
        if transitions == 2:
            candidate_axes.append(axis)
    if len(candidate_axes) != 1:
        raise MlipError("two-phase structure is not an unambiguous planar slab with two interfaces")
    axis = candidate_axes[0]
    if lengths[axis] <= protocol.interface_separation_factor * cutoff:
        raise MlipError("two-phase interface separation is insufficient for the derived Q6 cutoff")


def classify_phase_growth(
    trajectory_path: Path,
    solid_reference_path: Path,
    liquid_reference_path: Path,
    protocol: MeltingProtocol,
    *,
    reference: Atoms,
) -> PhaseGrowthResult:
    """Calibrate Q6 against pure references and classify a production trajectory."""

    cutoff, solid_median, liquid_median, threshold = _calibrate_classifier(
        Path(solid_reference_path), Path(liquid_reference_path), protocol
    )
    trajectory = _read_frames(Path(trajectory_path), "two-phase trajectory")
    times, fractions = _trajectory_fractions(
        trajectory,
        reference=reference,
        cutoff=cutoff,
        threshold=threshold,
        protocol=protocol,
    )
    if any(
        fraction < protocol.min_phase_fraction or fraction > 1.0 - protocol.min_phase_fraction
        for fraction in fractions
    ):
        raise MlipError("two-phase trajectory loses a phase before classification")
    times_array = np.asarray(times, dtype=float)
    fraction_array = np.asarray(fractions, dtype=float)
    block_count = len(fractions) // protocol.block_size_frames
    if block_count < 5:
        raise MlipError("phase-growth trajectory must provide at least five analysis blocks")
    usable = block_count * protocol.block_size_frames
    block_times = times_array[:usable].reshape(block_count, protocol.block_size_frames).mean(axis=1)
    block_fractions = (
        fraction_array[:usable].reshape(block_count, protocol.block_size_frames).mean(axis=1)
    )
    slope = _slope(block_times, block_fractions)
    interval = _bootstrap_interval(block_times, block_fractions, protocol)
    if interval[0] > protocol.trend_min_abs_per_ps:
        classification: Literal["freezing", "melting", "ambiguous"] = "freezing"
    elif interval[1] < -protocol.trend_min_abs_per_ps:
        classification = "melting"
    else:
        classification = "ambiguous"
    trajectory_sha256 = sha256_file(trajectory_path, error_type=MlipError)
    if trajectory_sha256 is None:  # pragma: no cover - required file
        raise MlipError("could not hash phase-growth trajectory")
    if protocol.trial_temperature_K is None:
        raise MlipError("phase-growth classification requires an explicit trial temperature")
    return PhaseGrowthResult(
        temperature_K=protocol.trial_temperature_K,
        classification=classification,
        slope_solid_fraction_per_ps=slope,
        confidence_interval=interval,
        sample_count=len(fractions),
        initial_solid_fraction=fractions[0],
        final_solid_fraction=fractions[-1],
        trajectory_sha256=trajectory_sha256,
        q6_neighbor_cutoff_A=cutoff,
        calibration_solid_median=solid_median,
        calibration_liquid_median=liquid_median,
        threshold=threshold,
        block_size_frames=protocol.block_size_frames,
        bootstrap_replicates=protocol.bootstrap_replicates,
        frame_times_ps=times,
        solid_fractions=fractions,
        source_hashes={
            "trajectory.xyz": trajectory_sha256,
            "solid_reference.xyz": _required_hash(solid_reference_path, "solid reference"),
            "liquid_reference.xyz": _required_hash(liquid_reference_path, "liquid reference"),
        },
    )


_SETTING_NAMES = frozenset(
    {
        "schema_version",
        "algorithm_version",
        "timestep_fs",
        "equilibration_steps",
        "production_steps",
        "sample_stride",
        "thermo_stride",
        "restart_stride",
        "thermostat_period_steps",
        "barostat_period_steps",
        "max_trials",
        "max_ambiguous_repeats",
        "target_bracket_width_K",
        "max_total_production_steps",
        "classifier_overlap_limit",
        "trend_min_abs_per_ps",
        "block_size_frames",
        "bootstrap_replicates",
        "confidence_level",
        "random_seed",
        "q6_neighbor_gap_ratio",
        "q6_min_neighbors",
        "q6_histogram_bins",
        "q6_reference_min_atoms",
        "slab_bins",
        "min_phase_fraction",
        "interface_separation_factor",
        "orthorhombic_tolerance",
        "composition_tolerance",
        "reference_pressure_tolerance_GPa",
        "reference_temperature_difference_max_K",
    }
)


def _settings_protocol(
    settings: Mapping[str, Any],
    request: Mapping[str, Any],
    *,
    settings_sha256: str,
    driver_sha256: str,
    request_sha256: str,
) -> MeltingProtocol:
    if set(settings) != _SETTING_NAMES:
        raise ConfigurationError("two-phase melting settings have an unsupported schema")
    if settings.get("schema_version") != "nepflow.two_phase_melting_settings.v1":
        raise ConfigurationError("unsupported two-phase melting settings schema")
    if not isinstance(request, Mapping) or set(request) != {
        "temperature_low_K",
        "temperature_high_K",
        "pressure_GPa",
    }:
        raise ConfigurationError("melting_request.json has an unsupported schema")
    return MeltingProtocol(
        temperature_low_K=request["temperature_low_K"],
        temperature_high_K=request["temperature_high_K"],
        pressure_GPa=request["pressure_GPa"],
        timestep_fs=settings["timestep_fs"],
        equilibration_steps=settings["equilibration_steps"],
        production_steps=settings["production_steps"],
        sample_stride=settings["sample_stride"],
        thermo_stride=settings["thermo_stride"],
        restart_stride=settings["restart_stride"],
        thermostat_period_steps=settings["thermostat_period_steps"],
        barostat_period_steps=settings["barostat_period_steps"],
        max_trials=settings["max_trials"],
        max_ambiguous_repeats=settings["max_ambiguous_repeats"],
        target_bracket_width_K=settings["target_bracket_width_K"],
        max_total_production_steps=settings["max_total_production_steps"],
        classifier_overlap_limit=settings["classifier_overlap_limit"],
        trend_min_abs_per_ps=settings["trend_min_abs_per_ps"],
        block_size_frames=settings["block_size_frames"],
        bootstrap_replicates=settings["bootstrap_replicates"],
        confidence_level=settings["confidence_level"],
        random_seed=settings["random_seed"],
        q6_neighbor_gap_ratio=settings["q6_neighbor_gap_ratio"],
        q6_min_neighbors=settings["q6_min_neighbors"],
        q6_histogram_bins=settings["q6_histogram_bins"],
        q6_reference_min_atoms=settings["q6_reference_min_atoms"],
        slab_bins=settings["slab_bins"],
        min_phase_fraction=settings["min_phase_fraction"],
        interface_separation_factor=settings["interface_separation_factor"],
        orthorhombic_tolerance=settings["orthorhombic_tolerance"],
        composition_tolerance=settings["composition_tolerance"],
        reference_pressure_tolerance_GPa=settings["reference_pressure_tolerance_GPa"],
        reference_temperature_difference_max_K=settings["reference_temperature_difference_max_K"],
        algorithm_version=settings["algorithm_version"],
        settings_sha256=settings_sha256,
        driver_sha256=driver_sha256,
        request_sha256=request_sha256,
    )


def load_melting_protocol(job: MaterializedJob) -> MeltingProtocol:
    """Load only the verified literal settings and bound request for a job."""

    if job.key != _KEY:
        raise MlipError("materialized job is not a two-phase melting job")
    verify_materialized_job(job)
    settings_path = job.working_directory / "settings.json"
    driver_path = job.working_directory / "driver.py"
    request_path = job.working_directory / "melting_request.json"
    settings = read_json_object(settings_path, error_type=MlipError)
    request = read_json_object(request_path, error_type=MlipError)
    settings_sha256 = sha256_file(settings_path, error_type=MlipError)
    driver_sha256 = sha256_file(driver_path, error_type=MlipError)
    request_sha256 = sha256_file(request_path, error_type=MlipError)
    if settings_sha256 is None or driver_sha256 is None or request_sha256 is None:
        raise MlipError("two-phase melting resources could not be hashed")
    if job.input_sha256.get("melting_request_json") != request_sha256:
        raise MlipError("materialized melting request hash changed")
    return _settings_protocol(
        settings,
        request,
        settings_sha256=settings_sha256,
        driver_sha256=driver_sha256,
        request_sha256=request_sha256,
    )


def _melting_working_directory(
    structure_path: Path,
    model: ModelRunRecord,
    identity: Mapping[str, str],
) -> Path:
    identity_hash = sha256_canonical_json(dict(identity))
    return (
        structure_path.parent
        / ".nepflow"
        / model.model_run_id
        / "two_phase_melting_v1"
        / identity_hash
    )


def _write_bound_request(path: Path, payload: Mapping[str, object]) -> str:
    data = canonical_json_bytes(payload) + b"\n"
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise StateError(
                f"existing melting request conflicts with the requested identity: {path}"
            )
    else:
        atomic_write_bytes(path, data)
    return sha256_bytes(data)


def _validate_reference_conditions(
    solid: Atoms,
    liquid: Atoms,
    protocol: MeltingProtocol,
) -> None:
    solid_pressure = _reference_condition(solid, "pressure_GPa")
    liquid_pressure = _reference_condition(liquid, "pressure_GPa")
    if (
        abs(solid_pressure - protocol.pressure_GPa) > protocol.reference_pressure_tolerance_GPa
        or abs(liquid_pressure - protocol.pressure_GPa) > protocol.reference_pressure_tolerance_GPa
        or abs(solid_pressure - liquid_pressure) > protocol.reference_pressure_tolerance_GPa
    ):
        raise ConfigurationError(
            "solid/liquid reference pressures are incompatible with the request"
        )
    solid_temperature = _reference_condition(solid, "temperature_K")
    liquid_temperature = _reference_condition(liquid, "temperature_K")
    if solid_temperature < 0.0 or liquid_temperature < 0.0:
        raise ConfigurationError("reference temperatures must be nonnegative")
    if (
        abs(solid_temperature - liquid_temperature)
        > protocol.reference_temperature_difference_max_K
    ):
        raise ConfigurationError("solid/liquid reference temperatures are incompatible")


def _validate_melting_inputs(
    two_phase: Atoms,
    solid: Atoms,
    liquid: Atoms,
    protocol: MeltingProtocol,
) -> None:
    cell = np.asarray(two_phase.cell.array, dtype=float)
    lengths = np.linalg.norm(cell, axis=1)
    scale = max(float(np.max(lengths)), 1.0)
    off_diagonal = cell - np.diag(np.diag(cell))
    if float(np.max(np.abs(off_diagonal))) > protocol.orthorhombic_tolerance * scale:
        raise ConfigurationError("two-phase structure must use an orthorhombic cell")
    if not _same_composition(
        two_phase, solid, protocol.composition_tolerance
    ) or not _same_composition(two_phase, liquid, protocol.composition_tolerance):
        raise ConfigurationError(
            "two-phase and reference structures have incompatible compositions"
        )
    if not _same_composition(solid, liquid, protocol.composition_tolerance):
        raise ConfigurationError("solid and liquid references have incompatible compositions")
    _validate_reference_conditions(solid, liquid, protocol)


def prepare_melting_job(
    model: ModelRunRecord,
    target: ResolvedPropertyTarget,
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> MaterializedJob:
    """Materialize one driver from a supplied, pre-equilibrated two-phase slab.

    This boundary deliberately does not construct or equilibrate an interface;
    the bound two-phase structure must already contain the intended solid/liquid
    planar slab and two periodic interfaces.
    """

    if target.protocol_key != _KEY or target.protocol_sha256 != registry.definition_hash(_KEY):
        raise ConfigurationError("target does not use gpumd:two_phase_melting:v1")
    if target.target.quantity != "melting_temperature":
        raise ConfigurationError("two-phase melting requires quantity=melting_temperature")
    melting_inputs = target.target.melting_inputs
    if (
        melting_inputs is None
        or target.solid_reference_path is None
        or target.liquid_reference_path is None
    ):
        raise ConfigurationError("two-phase melting requires verified solid and liquid references")
    potential_path, potential_sha256 = _model_potential(model)
    definition_sha256 = registry.definition_hash(_KEY)
    solid_path = Path(target.solid_reference_path)
    liquid_path = Path(target.liquid_reference_path)
    two_phase_path = Path(target.structure_path)
    source_paths = (two_phase_path, solid_path, liquid_path, potential_path)
    source_labels = ("two-phase structure", "solid reference", "liquid reference", "NEP artifact")
    source_hashes: list[str] = []
    for path, label in zip(source_paths, source_labels):
        if path.is_symlink() or not path.is_file() or not os.path.isfile(path):
            raise MlipError(f"{label} is not a regular file: {path}")
        source_hashes.append(_required_hash(path, label))
    if (
        source_hashes[0] != target.structure_sha256
        or source_hashes[1] != melting_inputs.solid_reference_sha256
        or source_hashes[2] != melting_inputs.liquid_reference_sha256
        or source_hashes[3] != potential_sha256
    ):
        raise MlipError("two-phase melting source hash does not match authoritative identity")
    two_phase = _read_frames(two_phase_path, "two-phase structure")
    solid = _read_frames(solid_path, "solid reference")
    liquid = _read_frames(liquid_path, "liquid reference")
    if len(two_phase) != 1 or len(solid) != 1 or len(liquid) != 1:
        raise ConfigurationError(
            "two-phase melting inputs must each contain one structure snapshot"
        )
    settings_bytes = registry.resource_bytes(_KEY, "settings.json")
    driver_bytes = registry.resource_bytes(_KEY, "driver.py")
    settings = loads(settings_bytes.decode("utf-8"))
    if not isinstance(settings, Mapping):
        raise ConfigurationError("packaged two-phase settings must be an object")
    request_payload = {
        "temperature_low_K": melting_inputs.temperature_low_K,
        "temperature_high_K": melting_inputs.temperature_high_K,
        "pressure_GPa": target.target.pressure_GPa,
    }
    request_sha256 = sha256_bytes(canonical_json_bytes(request_payload) + b"\n")
    protocol = _settings_protocol(
        settings,
        request_payload,
        settings_sha256=sha256_bytes(settings_bytes),
        driver_sha256=sha256_bytes(driver_bytes),
        request_sha256=request_sha256,
    )
    _validate_frame(two_phase[0], "two-phase structure")
    _validate_frame(solid[0], "solid reference")
    _validate_frame(liquid[0], "liquid reference")
    _validate_melting_inputs(two_phase[0], solid[0], liquid[0], protocol)
    cutoff, solid_median, liquid_median, threshold = _calibrate_classifier(
        solid_path, liquid_path, protocol
    )
    del solid_median, liquid_median
    two_phase_scores = _q6_scores(two_phase[0], cutoff, protocol)
    _validate_slab_geometry(two_phase[0], two_phase_scores >= threshold, cutoff, protocol)
    identity = {
        "two_phase_sha256": source_hashes[0],
        "solid_reference_sha256": source_hashes[1],
        "liquid_reference_sha256": source_hashes[2],
        "nep_sha256": source_hashes[3],
        "request_sha256": request_sha256,
        "definition_sha256": definition_sha256,
        "backend_identity": _melting_backend_identity(backend.command),
    }
    working_directory = _melting_working_directory(two_phase_path, model, identity)
    request_source = working_directory.parent / f"{working_directory.name}.melting_request.json"
    request_sha256 = _write_bound_request(request_source, request_payload)
    return materialize_job(
        JobRequest(
            key=_KEY,
            working_directory=working_directory,
            parameters={},
            inputs=(
                JobInputBinding("two_phase_xyz", two_phase_path, source_hashes[0]),
                JobInputBinding("solid_reference_xyz", solid_path, source_hashes[1]),
                JobInputBinding("liquid_reference_xyz", liquid_path, source_hashes[2]),
                JobInputBinding("nep_txt", potential_path, source_hashes[3]),
                JobInputBinding("melting_request_json", request_source, request_sha256),
            ),
            backend_identity=identity["backend_identity"],
            model_run_id=model.model_run_id,
        ),
        registry=registry,
    )


def _required_hash(path: Path, label: str) -> str:
    value = sha256_file(path, error_type=MlipError)
    if value is None:  # pragma: no cover - required file
        raise MlipError(f"could not hash {label}: {path}")
    return value


def _melting_backend_identity(command: tuple[str, ...]) -> str:
    return "gpumd-melting:" + canonical_json_bytes(
        {
            "gpumd_command": list(command),
            "algorithm_sha256": _required_hash(Path(__file__), "melting algorithm"),
        }
    ).decode("utf-8")


def _load_materialized_job(
    path: Path,
    registry: JobRegistry | None = None,
    *,
    expected_key: JobKey = _KEY,
) -> MaterializedJob:
    """Reconstruct and verify a materialized job from its immutable manifest."""

    if expected_key not in {_KEY, _AUTO_KEY}:
        raise StateError("unsupported melting materialized-job key")

    root = Path(path)
    manifest_path = root / "scientific_job_manifest.json"
    manifest = read_json_object(manifest_path, error_type=StateError)
    context = manifest.get("context")
    key_payload = context.get("key") if isinstance(context, Mapping) else None
    if not isinstance(key_payload, Mapping):
        raise StateError("materialized melting job manifest has no key")
    key = JobKey(key_payload["engine"], key_payload["protocol"], key_payload["version"])
    active_registry = registry or JobRegistry()
    definition = active_registry.resolve(key)
    if key != expected_key or manifest.get("definition_sha256") != active_registry.definition_hash(
        key
    ):
        raise StateError("materialized melting job definition identity changed")
    if manifest.get("expected_outputs") != [
        {"name": item.name, "relative_path": item.relative_path, "required": item.required}
        for item in definition.outputs
    ]:
        raise StateError("materialized melting job output definition changed")
    if not isinstance(context, Mapping):
        raise StateError("materialized melting job context is malformed")
    job = MaterializedJob(
        job_run_id=manifest["job_run_id"],
        key=key,
        working_directory=root,
        definition_sha256=manifest["definition_sha256"],
        input_sha256=manifest["input_sha256"],
        rendered_sha256=manifest["rendered_sha256"],
        backend_identity=context["backend_identity"],
        model_run_id=context["model_run_id"],
        expected_outputs=definition.outputs,
        manifest_path=manifest_path,
        manifest_sha256=_required_hash(manifest_path, "scientific job manifest"),
    )
    return verify_materialized_job(job)


def _attempt_inputs(job: MaterializedJob, attempt_directory: Path) -> dict[str, Path]:
    names = {
        "two_phase_xyz": "two_phase.xyz",
        "solid_reference_xyz": "solid_reference.xyz",
        "liquid_reference_xyz": "liquid_reference.xyz",
        "nep_txt": "nep.txt",
        "melting_request_json": "melting_request.json",
    }
    result: dict[str, Path] = {}
    for name, relative_path in names.items():
        path = attempt_directory / relative_path
        if path.is_symlink() or not path.is_file():
            raise MlipError(f"attempt input is missing or not regular: {path}")
        if _required_hash(path, relative_path) != job.input_sha256[name]:
            raise MlipError(f"attempt input hash differs from the materialized job: {path}")
        result[name] = path
    for name in ("driver.py", "settings.json"):
        path = attempt_directory / name
        if path.is_symlink() or not path.is_file():
            raise MlipError(f"attempt resource is missing or not regular: {path}")
    if _required_hash(attempt_directory / "settings.json", "settings.json") != _required_hash(
        job.working_directory / "settings.json", "settings.json"
    ):
        raise MlipError("attempt settings resource differs from the materialized job")
    if _required_hash(attempt_directory / "driver.py", "driver.py") != _required_hash(
        job.working_directory / "driver.py", "driver.py"
    ):
        raise MlipError("attempt driver resource differs from the materialized job")
    return result


def _write_trial_model(source: Atoms, path: Path, temperature_K: float, seed: int) -> str:
    atoms = source.copy()
    rng = np.random.default_rng(seed)
    masses = np.asarray(atoms.get_masses(), dtype=float)
    degrees_of_freedom = 3 * len(atoms) - 3
    if degrees_of_freedom <= 0 or not np.isfinite(masses).all() or np.any(masses <= 0.0):
        raise MlipError("two-phase structure contains invalid atomic masses")
    velocities = rng.normal(size=(len(atoms), 3)) * np.sqrt(kB * temperature_K / masses)[:, None]
    velocities -= np.average(velocities, axis=0, weights=masses)
    kinetic_energy = 0.5 * float(np.sum(masses[:, None] * velocities * velocities))
    target_kinetic_energy = 0.5 * degrees_of_freedom * kB * temperature_K
    if not math.isfinite(kinetic_energy) or kinetic_energy <= 0.0:
        raise MlipError("deterministic trial velocities have zero kinetic energy")
    velocities *= math.sqrt(target_kinetic_energy / kinetic_energy)
    # ASE's internal velocity unit is converted to Angstrom/fs for GPUMD's
    # native ``vel`` extended-XYZ property after the exact rescaling.
    velocities *= fs
    if not np.isfinite(velocities).all():
        raise MlipError("deterministic trial velocities are nonfinite")
    if "vel" in atoms.arrays:
        atoms.set_array("vel", velocities)
    else:
        atoms.new_array("vel", velocities)
    from io import StringIO

    buffer = StringIO()
    try:
        ase_write(buffer, atoms, format="extxyz", write_info=False, write_results=False)
    except Exception as exc:
        raise MlipError("could not serialize deterministic trial model") from exc
    atomic_write_text(path, buffer.getvalue(), encoding="utf-8")
    return _required_hash(path, "trial model")


def _format_number(value: float) -> str:
    return format(float(value), ".17g")


def _trial_run_in(temperature_K: float, protocol: MeltingProtocol) -> str:
    temperature = _format_number(temperature_K)
    pressure = _format_number(protocol.pressure_GPa)
    return "\n".join(
        (
            "potential nep.txt",
            f"time_step {_format_number(protocol.timestep_fs)}",
            f"ensemble npt_mttk temp {temperature} {temperature} iso {pressure} {pressure} "
            f"tperiod {protocol.thermostat_period_steps} pperiod {protocol.barostat_period_steps}",
            f"run {protocol.equilibration_steps}",
            f"ensemble npt_mttk temp {temperature} {temperature} iso {pressure} {pressure} "
            f"tperiod {protocol.thermostat_period_steps} pperiod {protocol.barostat_period_steps}",
            f"dump_thermo {protocol.thermo_stride}",
            f"dump_xyz {protocol.sample_stride} trajectory.xyz precision double",
            f"dump_restart {protocol.restart_stride}",
            f"run {protocol.production_steps}",
            "",
        )
    )


def _copy_exact(source: Path, target: Path, expected_sha256: str) -> str:
    data = source.read_bytes()
    actual = sha256_bytes(data)
    if actual != expected_sha256:
        raise MlipError(f"source hash changed before trial materialization: {source}")
    if target.exists():
        if target.is_symlink() or not target.is_file() or target.read_bytes() != data:
            raise StateError(f"trial input conflicts with immutable source: {target}")
    else:
        atomic_write_bytes(target, data)
    return actual


def _phase_result_from_mapping(value: Mapping[str, Any]) -> PhaseGrowthResult:
    return PhaseGrowthResult(
        temperature_K=value["temperature_K"],
        classification=value["classification"],
        slope_solid_fraction_per_ps=value["slope_solid_fraction_per_ps"],
        confidence_interval=tuple(value["confidence_interval"]),
        sample_count=value["sample_count"],
        initial_solid_fraction=value["initial_solid_fraction"],
        final_solid_fraction=value["final_solid_fraction"],
        trajectory_sha256=value["trajectory_sha256"],
        q6_neighbor_cutoff_A=value.get("q6_neighbor_cutoff_A"),
        calibration_solid_median=value.get("calibration_solid_median"),
        calibration_liquid_median=value.get("calibration_liquid_median"),
        threshold=value.get("threshold"),
        block_size_frames=value.get("block_size_frames"),
        bootstrap_replicates=value.get("bootstrap_replicates"),
        frame_times_ps=tuple(value.get("frame_times_ps", ())),
        solid_fractions=tuple(value.get("solid_fractions", ())),
        source_hashes=value.get("source_hashes", {}),
    )


def _trial_summary(
    trial_id: str,
    temperature_K: float,
    seed: int,
    result: PhaseGrowthResult,
    trial_directory: Path,
) -> dict[str, object]:
    return {
        "schema_version": "nepflow.two_phase_melting_trial.v1",
        "trial_id": trial_id,
        "temperature_K": temperature_K,
        "seed": seed,
        "run_in_sha256": _required_hash(trial_directory / "run.in", "trial run.in"),
        "model_xyz_sha256": _required_hash(trial_directory / "model.xyz", "trial model.xyz"),
        "nep_txt_sha256": _required_hash(trial_directory / "nep.txt", "trial nep.txt"),
        "trajectory_sha256": _required_hash(trial_directory / "trajectory.xyz", "trajectory.xyz"),
        "thermo_sha256": _required_hash(trial_directory / "thermo.out", "thermo.out"),
        "restart_sha256": _required_hash(trial_directory / "restart.xyz", "restart.xyz"),
        "result": result.to_dict(),
    }


def _load_trial_summary(path: Path) -> tuple[str, float, PhaseGrowthResult]:
    payload = read_json_object(path, error_type=StateError)
    if payload.get("schema_version") != "nepflow.two_phase_melting_trial.v1":
        raise StateError("unsupported two-phase trial summary schema")
    result = payload.get("result")
    if not isinstance(result, Mapping):
        raise StateError("two-phase trial summary result is malformed")
    return (
        str(payload["trial_id"]),
        _finite(payload["temperature_K"], "trial temperature"),
        _phase_result_from_mapping(result),
    )


def _verify_trial_artifacts(directory: Path, summary: Mapping[str, Any]) -> None:
    for filename, field_name in (
        ("run.in", "run_in_sha256"),
        ("model.xyz", "model_xyz_sha256"),
        ("nep.txt", "nep_txt_sha256"),
        ("trajectory.xyz", "trajectory_sha256"),
        ("thermo.out", "thermo_sha256"),
        ("restart.xyz", "restart_sha256"),
    ):
        if _required_hash(directory / filename, filename) != summary.get(field_name):
            raise StateError(f"two-phase melting trial {filename} hash changed")


def _run_trial(
    *,
    trial_id: str,
    temperature_K: float,
    seed: int,
    attempt_directory: Path,
    inputs: Mapping[str, Path],
    job: MaterializedJob,
    protocol: MeltingProtocol,
    gpumd_command: tuple[str, ...],
) -> PhaseGrowthResult:
    trial_directory = attempt_directory / "trials" / trial_id
    if trial_directory.exists():
        if trial_directory.is_symlink() or not trial_directory.is_dir():
            raise StateError(f"trial directory is not a regular directory: {trial_directory}")
        summary_path = trial_directory / "trial_summary.json"
        if not summary_path.is_file():
            raise StateError("partial trial directory cannot be reused")
        summary = read_json_object(summary_path, error_type=StateError)
        _verify_trial_artifacts(trial_directory, summary)
        _trial_id, summary_temperature, result = _load_trial_summary(summary_path)
        if _trial_id != trial_id or not math.isclose(
            summary_temperature, temperature_K, rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise StateError("trial summary identity differs from requested trial")
        return result
    trial_directory.mkdir(parents=True, exist_ok=False)
    model_sha256 = _write_trial_model(
        _read_frames(inputs["two_phase_xyz"], "two-phase structure")[0],
        trial_directory / "model.xyz",
        temperature_K,
        seed,
    )
    if model_sha256 != _required_hash(trial_directory / "model.xyz", "trial model"):
        raise MlipError("trial model hash changed during preparation")
    _copy_exact(inputs["nep_txt"], trial_directory / "nep.txt", job.input_sha256["nep_txt"])
    run_in = _trial_run_in(temperature_K, protocol)
    atomic_write_text(trial_directory / "run.in", run_in, encoding="utf-8")
    runner = ProcessRunner()
    try:
        process = runner.run(gpumd_command, cwd=trial_directory, check=True, capture_output=True)
    except Exception as exc:
        if hasattr(exc, "stdout"):
            atomic_write_text(trial_directory / "stdout.log", str(getattr(exc, "stdout") or ""))
            atomic_write_text(trial_directory / "stderr.log", str(getattr(exc, "stderr") or ""))
        raise MlipError(f"GPUMD two-phase trial failed: {trial_id}") from exc
    atomic_write_text(trial_directory / "stdout.log", process.stdout or "")
    atomic_write_text(trial_directory / "stderr.log", process.stderr or "")
    for filename in ("trajectory.xyz", "thermo.out", "restart.xyz"):
        output = trial_directory / filename
        if output.is_symlink() or not output.is_file() or output.stat().st_size == 0:
            raise MlipError(f"GPUMD trial is missing required output: {output}")
    trial_protocol = protocol.for_temperature(temperature_K)
    result = classify_phase_growth(
        trial_directory / "trajectory.xyz",
        inputs["solid_reference_xyz"],
        inputs["liquid_reference_xyz"],
        trial_protocol,
        reference=_read_frames(inputs["two_phase_xyz"], "two-phase structure")[0],
    )
    trial_hashes = dict(result.source_hashes)
    trial_hashes.update(
        {
            "run.in": _required_hash(trial_directory / "run.in", "trial run.in"),
            "model.xyz": _required_hash(trial_directory / "model.xyz", "trial model.xyz"),
            "nep.txt": _required_hash(trial_directory / "nep.txt", "trial nep.txt"),
            "thermo.out": _required_hash(trial_directory / "thermo.out", "thermo.out"),
            "restart.xyz": _required_hash(trial_directory / "restart.xyz", "restart.xyz"),
        }
    )
    result = replace(result, source_hashes=trial_hashes)
    summary = _trial_summary(trial_id, temperature_K, seed, result, trial_directory)
    atomic_write_text(trial_directory / "trial_summary.json", dumps(summary), encoding="utf-8")
    return result


def _job_source_hashes(job: MaterializedJob, protocol: MeltingProtocol) -> dict[str, str]:
    return {
        **dict(job.input_sha256),
        "settings.json": protocol.settings_sha256,
        "driver.py": protocol.driver_sha256,
    }


def _checkpoint_payload(
    job: MaterializedJob,
    attempt_directory: Path,
    protocol: MeltingProtocol,
    trials: Sequence[tuple[str, float, PhaseGrowthResult]],
    lower_K: float,
    upper_K: float,
    previous_attempt_id: str | None,
    *,
    trial_directories: Mapping[str, Path],
    pending_trial: Mapping[str, object] | None,
) -> dict[str, object]:
    return {
        "schema_version": _CHECKPOINT_SCHEMA,
        "job_run_id": job.job_run_id,
        "model_run_id": job.model_run_id,
        "definition_sha256": job.definition_sha256,
        "manifest_sha256": job.manifest_sha256,
        "algorithm_version": protocol.algorithm_version,
        "backend_identity": job.backend_identity,
        "attempt_id": attempt_directory.name,
        "previous_attempt_id": previous_attempt_id,
        "pending_trial": pending_trial,
        "source_hashes": _job_source_hashes(job, protocol),
        "lower_K": lower_K,
        "upper_K": upper_K,
        "trials": [
            {
                "trial_id": trial_id,
                "temperature_K": temperature_K,
                "trial_directory": str(trial_directories[trial_id]),
                "run_in_sha256": result.source_hashes["run.in"],
                "output_sha256": {
                    name: result.source_hashes[f"{name}"]
                    for name in ("trajectory.xyz", "thermo.out", "restart.xyz")
                },
                "summary_sha256": _required_hash(
                    trial_directories[trial_id] / "trial_summary.json",
                    "trial summary",
                ),
                "result": result.to_dict(),
            }
            for trial_id, temperature_K, result in trials
        ],
    }


def _save_checkpoint(path: Path, payload: Mapping[str, object]) -> None:
    atomic_write_text(path, dumps(payload), encoding="utf-8")


def _validate_checkpoint(
    path: Path,
    job: MaterializedJob,
    protocol: MeltingProtocol,
) -> tuple[
    list[tuple[str, float, PhaseGrowthResult]],
    float,
    float,
    str | None,
    dict[str, Path],
]:
    payload = read_json_object(path, error_type=StateError)
    if payload.get("schema_version") != _CHECKPOINT_SCHEMA:
        raise StateError("unsupported two-phase melting checkpoint schema")
    expected = {
        "job_run_id": job.job_run_id,
        "model_run_id": job.model_run_id,
        "definition_sha256": job.definition_sha256,
        "manifest_sha256": job.manifest_sha256,
        "algorithm_version": protocol.algorithm_version,
        "backend_identity": job.backend_identity,
        "source_hashes": _job_source_hashes(job, protocol),
    }
    for name, value in expected.items():
        if payload.get(name) != value:
            raise StateError(f"two-phase melting checkpoint identity differs: {name}")
    attempt_id = payload.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id.strip():
        raise StateError("two-phase melting checkpoint lacks its originating attempt ID")
    previous_attempt_id = payload.get("previous_attempt_id")
    if previous_attempt_id is not None and (
        not isinstance(previous_attempt_id, str) or not previous_attempt_id.strip()
    ):
        raise StateError("two-phase melting checkpoint previous attempt ID is malformed")
    raw_trials = payload.get("trials")
    if not isinstance(raw_trials, list):
        raise StateError("two-phase melting checkpoint trials are malformed")
    trials: list[tuple[str, float, PhaseGrowthResult]] = []
    trial_directories: dict[str, Path] = {}
    attempts_root = (job.working_directory / "attempts").resolve()
    for raw_trial in raw_trials:
        if not isinstance(raw_trial, Mapping):
            raise StateError("two-phase melting checkpoint trial is malformed")
        trial_id = raw_trial.get("trial_id")
        trial_directory = raw_trial.get("trial_directory")
        if (
            not isinstance(trial_id, str)
            or not trial_id.strip()
            or not isinstance(trial_directory, str)
        ):
            raise StateError("two-phase melting checkpoint trial identity is malformed")
        directory = Path(trial_directory)
        if (
            not directory.resolve().is_relative_to(attempts_root)
            or directory.name != trial_id
            or directory.parent.name != "trials"
            or trial_id in trial_directories
        ):
            raise StateError("two-phase melting checkpoint trial identity is invalid")
        summary_path = directory / "trial_summary.json"
        if directory.is_symlink() or not directory.is_dir() or not summary_path.is_file():
            raise StateError("two-phase melting checkpoint trial artifacts are missing")
        if _required_hash(summary_path, "trial summary") != raw_trial.get("summary_sha256"):
            raise StateError("two-phase melting checkpoint trial summary hash changed")
        summary_trial_id, summary_temperature, summary_result = _load_trial_summary(summary_path)
        if summary_trial_id != trial_id or not math.isclose(
            summary_temperature,
            _finite(raw_trial.get("temperature_K"), "checkpoint trial temperature"),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise StateError("two-phase melting checkpoint trial summary identity changed")
        summary = read_json_object(summary_path, error_type=StateError)
        _verify_trial_artifacts(directory, summary)
        if raw_trial.get("run_in_sha256") != summary.get("run_in_sha256"):
            raise StateError("two-phase melting checkpoint run.in hash changed")
        output_hashes = raw_trial.get("output_sha256")
        if not isinstance(output_hashes, Mapping) or any(
            output_hashes.get(name) != summary.get(field)
            for name, field in (
                ("trajectory.xyz", "trajectory_sha256"),
                ("thermo.out", "thermo_sha256"),
                ("restart.xyz", "restart_sha256"),
            )
        ):
            raise StateError("two-phase melting checkpoint output hashes changed")
        raw_result = raw_trial.get("result")
        if not isinstance(raw_result, Mapping) or raw_result != summary_result.to_dict():
            raise StateError("two-phase melting checkpoint trial result changed")
        trials.append((trial_id, summary_temperature, summary_result))
        trial_directories[trial_id] = directory.resolve()
    pending = payload.get("pending_trial")
    if pending is not None:
        if not isinstance(pending, Mapping):
            raise StateError("invalid pending trial checkpoint record")
        trial_id = pending["trial_id"]
        temperature = _finite(pending["temperature_K"], "pending trial temperature")
        directory = Path(pending["trial_directory"])
        if (
            not isinstance(trial_id, str)
            or trial_id in trial_directories
            or directory.name != trial_id
            or directory.parent.name != "trials"
            or not directory.resolve().is_relative_to(
                (job.working_directory / "attempts").resolve()
            )
        ):
            raise StateError("pending trial identity is invalid")
        summary_path = directory / "trial_summary.json"
        if summary_path.exists():
            if summary_path.is_symlink() or not summary_path.is_file():
                raise StateError("pending trial summary is not a regular file")
            summary = read_json_object(summary_path, error_type=StateError)
            _verify_trial_artifacts(directory, summary)
            saved_id, saved_temperature, result = _load_trial_summary(summary_path)
            if (
                saved_id != trial_id
                or saved_temperature != temperature
                or result.temperature_K != temperature
                or summary["seed"] != pending["seed"]
                or summary["run_in_sha256"]
                != sha256_bytes(_trial_run_in(temperature, protocol).encode("utf-8"))
                or summary["nep_txt_sha256"] != job.input_sha256["nep_txt"]
            ):
                raise StateError("pending trial summary differs from checkpoint")
            trials.append((trial_id, temperature, result))
            trial_directories[trial_id] = directory.resolve()
        # No complete summary: leave the partial trial in its original attempt.
        # Replay schedules the same trial and seed in the new attempt.
    lower = _finite(payload.get("lower_K"), "checkpoint lower_K")
    upper = _finite(payload.get("upper_K"), "checkpoint upper_K")
    if not 0.0 < lower < upper:
        raise StateError("two-phase melting checkpoint bracket is invalid")
    return trials, lower, upper, str(attempt_id), trial_directories


def _result_source_hashes(
    job: MaterializedJob,
    protocol: MeltingProtocol,
    trials: Sequence[tuple[str, float, PhaseGrowthResult]],
) -> dict[str, str]:
    hashes = _job_source_hashes(job, protocol)
    for trial_id, _temperature, result in trials:
        for name, value in result.source_hashes.items():
            hashes[f"trials/{trial_id}/{name}"] = value
    return hashes


def _write_result(path: Path, result: MeltingDriverResult) -> None:
    atomic_write_text(path, dumps(result.to_dict()), encoding="utf-8")


def run_two_phase_melting(
    job: MaterializedJob,
    attempt_directory: Path,
    protocol: MeltingProtocol,
    *,
    gpumd_command: tuple[str, ...],
) -> MeltingDriverResult:
    """Run bounded NPT trials in one worker allocation and checkpoint every step."""

    if job.key != _KEY:
        raise MlipError("materialized job is not a two-phase melting job")
    verify_materialized_job(job)
    attempt_directory = Path(attempt_directory)
    if attempt_directory.is_symlink() or not attempt_directory.is_dir():
        raise StateError("scientific attempt directory is not a regular directory")
    if not gpumd_command or any(
        not isinstance(token, str) or not token.strip() for token in gpumd_command
    ):
        raise ConfigurationError("gpumd_command must be a nonempty argv tuple")
    if job.backend_identity != _melting_backend_identity(gpumd_command):
        raise StateError("melting command differs from materialized backend identity")
    inputs = _attempt_inputs(job, attempt_directory)
    loaded_protocol = load_melting_protocol(job)
    if protocol != loaded_protocol:
        raise StateError("supplied melting protocol differs from verified materialized resources")
    two_phase = _read_frames(inputs["two_phase_xyz"], "two-phase structure")[0]
    solid = _read_frames(inputs["solid_reference_xyz"], "solid reference")[0]
    liquid = _read_frames(inputs["liquid_reference_xyz"], "liquid reference")[0]
    _validate_melting_inputs(two_phase, solid, liquid, protocol)
    cutoff, _solid_median, _liquid_median, threshold = _calibrate_classifier(
        inputs["solid_reference_xyz"], inputs["liquid_reference_xyz"], protocol
    )
    _validate_slab_geometry(
        two_phase, _q6_scores(two_phase, cutoff, protocol) >= threshold, cutoff, protocol
    )
    attempt_directory = attempt_directory.resolve()
    checkpoint = attempt_directory / "melting_checkpoint.json"
    trials: list[tuple[str, float, PhaseGrowthResult]] = []
    trial_directories: dict[str, Path] = {}
    previous_attempt_id: str | None = None
    if checkpoint.exists():
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise StateError("melting checkpoint is not a regular file")
        trials, _, _, previous_attempt_id, trial_directories = _validate_checkpoint(
            checkpoint, job, protocol
        )
    lower = protocol.temperature_low_K
    upper = protocol.temperature_high_K
    completed = {trial_id: (temperature, result) for trial_id, temperature, result in trials}
    replayed: set[str] = set()

    def save(pending_trial: Mapping[str, object] | None = None) -> None:
        _save_checkpoint(
            checkpoint,
            _checkpoint_payload(
                job,
                attempt_directory,
                protocol,
                trials,
                lower,
                upper,
                previous_attempt_id,
                trial_directories=trial_directories,
                pending_trial=pending_trial,
            ),
        )

    def trial(trial_id: str, temperature: float) -> PhaseGrowthResult:
        existing = completed.get(trial_id)
        if existing is not None:
            if existing[0] != temperature or existing[1].temperature_K != temperature:
                raise StateError("checkpoint trial temperature differs from replay")
            replayed.add(trial_id)
            return existing[1]
        if set(completed) != replayed:
            raise StateError("checkpoint contains trials outside the replayed bracket sequence")
        if len(trials) >= protocol.max_trials:
            raise _Undetermined("max_trials")
        if (len(trials) + 1) * protocol.production_steps > protocol.max_total_production_steps:
            raise _Undetermined("production_budget_exhausted")
        seed = protocol.random_seed + len(trials) + 1
        directory = attempt_directory / "trials" / trial_id
        save(
            {
                "trial_id": trial_id,
                "temperature_K": temperature,
                "seed": seed,
                "trial_directory": str(directory),
            }
        )
        result = _run_trial(
            trial_id=trial_id,
            temperature_K=temperature,
            seed=seed,
            attempt_directory=attempt_directory,
            inputs=inputs,
            job=job,
            protocol=protocol,
            gpumd_command=gpumd_command,
        )
        trials.append((trial_id, temperature, result))
        trial_directories[trial_id] = directory
        completed[trial_id] = (temperature, result)
        replayed.add(trial_id)
        save()
        return result

    def finish(status: Literal["converged", "undetermined"], reason: str) -> MeltingDriverResult:
        if set(completed) != replayed:
            raise StateError("checkpoint contains unreplayed trials")
        save()
        result = MeltingDriverResult(
            job.job_run_id,
            str(job.model_run_id),
            status,
            lower,
            upper,
            (lower + upper) / 2.0 if status == "converged" else None,
            (upper - lower) / 2.0 if status == "converged" else None,
            reason,
            tuple(item[2] for item in trials),
            _result_source_hashes(job, protocol, trials),
        )
        _write_result(attempt_directory / "melting_result.json", result)
        return result

    # Write a local checkpoint even before the first trial. Existing complete
    # trials keep their originating artifact locations.
    save()
    try:
        low_result = trial("trial_0001_low", protocol.temperature_low_K)
        high_result = trial("trial_0002_high", protocol.temperature_high_K)
        if low_result.classification != "freezing" or high_result.classification != "melting":
            return finish("undetermined", "invalid_initial_bracket")

        iteration = 0
        while upper - lower > protocol.target_bracket_width_K:
            iteration += 1
            midpoint = (lower + upper) / 2.0
            midpoint_id = f"midpoint_{iteration:04d}"
            measured = trial(midpoint_id, midpoint)
            for repeat in range(1, protocol.max_ambiguous_repeats + 1):
                if measured.classification != "ambiguous":
                    break
                measured = trial(f"{midpoint_id}_ambiguous_{repeat:02d}", midpoint)
            if measured.classification == "ambiguous":
                return finish("undetermined", "ambiguous_trial_unresolved")
            if measured.classification == "freezing":
                lower = midpoint
            else:
                upper = midpoint
            save()
        return finish("converged", "bracket_converged")
    except _Undetermined as exc:
        return finish("undetermined", exc.reason)
    except MlipError as exc:
        return finish("undetermined", f"trial_execution_failed:{exc}")


class _Undetermined(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _result_from_mapping(value: Mapping[str, Any]) -> MeltingDriverResult:
    if value.get("schema_version") != _RESULT_SCHEMA:
        raise StateError("unsupported two-phase melting result schema")
    raw_trials = value.get("trials")
    if not isinstance(raw_trials, list):
        raise StateError("two-phase melting result trials are malformed")
    trials = tuple(
        _phase_result_from_mapping(item) for item in raw_trials if isinstance(item, Mapping)
    )
    if len(trials) != len(raw_trials):
        raise StateError("two-phase melting result trial is malformed")
    return MeltingDriverResult(
        scientific_job_run_id=value["scientific_job_run_id"],
        model_run_id=value["model_run_id"],
        status=value["status"],
        lower_K=value["lower_K"],
        upper_K=value["upper_K"],
        melting_temperature_K=value.get("melting_temperature_K"),
        bracket_half_width_K=value.get("bracket_half_width_K"),
        reason=value["reason"],
        trials=trials,
        source_hashes=value["source_hashes"],
    )


def parse_melting_result(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model_run_id: str,
) -> tuple[MeltingDriverResult, PropertyObservation | None]:
    """Parse the verified terminal result and expose an observation only on convergence."""

    if job.key != _KEY or job.model_run_id != model_run_id:
        raise MlipError("melting result job/model identity does not match")
    verify_materialized_job(job)
    attempt_directory = Path(attempt_directory)
    if attempt_directory.is_symlink() or not attempt_directory.is_dir():
        raise StateError("melting attempt directory is not a regular directory")
    result_path = attempt_directory / "melting_result.json"
    if result_path.is_symlink() or not result_path.is_file():
        raise MlipError("melting_result.json is missing")
    result = _result_from_mapping(read_json_object(result_path, error_type=MlipError))
    if result.scientific_job_run_id != job.job_run_id or result.model_run_id != model_run_id:
        raise MlipError("melting result identity differs from the materialized job")
    protocol = load_melting_protocol(job)
    checkpoint = attempt_directory / "melting_checkpoint.json"
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise StateError("melting checkpoint is missing or not a regular file")
    trials, lower, upper, _attempt_id, _trial_directories = _validate_checkpoint(
        checkpoint, job, protocol
    )
    if tuple(item[2] for item in trials) != result.trials:
        raise StateError("melting checkpoint trial results differ from melting result")
    if _result_source_hashes(job, protocol, trials) != dict(result.source_hashes):
        raise StateError("melting checkpoint source hashes differ from melting result")
    if lower != result.lower_K or upper != result.upper_K:
        raise StateError("melting checkpoint bounds differ from melting result")
    if result.status == "converged":
        if upper - lower > protocol.target_bracket_width_K:
            raise StateError("converged melting result exceeds the target bracket width")
        endpoint_results = {temperature: trial for _trial_id, temperature, trial in trials}
        lower_result = endpoint_results.get(lower)
        upper_result = endpoint_results.get(upper)
        if (
            lower_result is None
            or upper_result is None
            or lower_result.classification != "freezing"
            or upper_result.classification != "melting"
        ):
            raise StateError("converged melting result lacks final endpoint classifications")
    if result.status != "converged":
        return result, None
    result_sha256 = _required_hash(result_path, "melting_result.json")
    source_hashes = dict(result.source_hashes)
    source_hashes["melting_result.json"] = result_sha256
    pressure = protocol.pressure_GPa
    if result.melting_temperature_K is None or result.bracket_half_width_K is None:
        raise StateError("converged melting result is missing its bracket estimate")
    observation = PropertyObservation(
        property_id=f"melting_temperature:{job.job_run_id}",
        quantity="melting_temperature",
        model_run_id=model_run_id,
        scientific_job_run_id=job.job_run_id,
        value=float(result.melting_temperature_K),
        unit="K",
        protocol_key=job.key.canonical,
        protocol_sha256=job.definition_sha256,
        conditions={
            "pressure_GPa": pressure,
            "lower_K": result.lower_K,
            "upper_K": result.upper_K,
            "bracket_half_width_K": result.bracket_half_width_K,
            "status": result.status,
        },
        source_sha256=source_hashes,
    )
    return result, observation


def build_melting_driver_command(
    job: MaterializedJob,
    *,
    gpumd_command: tuple[str, ...],
    python_executable: str,
) -> tuple[str, ...]:
    if not python_executable.strip() or not gpumd_command:
        raise ConfigurationError("melting driver command requires Python and GPUMD argv")
    if job.backend_identity != _melting_backend_identity(gpumd_command):
        raise StateError("melting command differs from materialized backend identity")
    return (
        python_executable,
        "driver.py",
        "--job-working-directory",
        str(job.working_directory.resolve()),
        "--attempt-directory",
        ".",
        "--job-run-id",
        job.job_run_id,
        "--model-run-id",
        str(job.model_run_id),
        "--gpumd-command-json",
        canonical_json_bytes(list(gpumd_command)).decode("utf-8"),
    )


__all__ = [
    "MeltingDriverResult",
    "MeltingProtocol",
    "PhaseGrowthResult",
    "build_melting_driver_command",
    "classify_phase_growth",
    "load_melting_protocol",
    "parse_melting_result",
    "prepare_melting_job",
    "run_two_phase_melting",
]
