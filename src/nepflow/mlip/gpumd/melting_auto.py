"""Candidate-bound automatic two-phase melting for GPUMD.

The v2 worker owns preparation and growth search in one allocation.  It never
uses a target reference value as a simulation input: the target is only used by
the validation layer after this module has published a verified observation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np

from nepflow.domain.identities import canonical_structure_text
from nepflow.domain.models import ModelRunRecord
from nepflow.domain.properties import PropertyObservation
from nepflow.errors import ConfigurationError, MlipError, StateError
from nepflow.hpc.process import ProcessRunner
from nepflow.io.atomic import atomic_write_text
from nepflow.io.hashing import sha256_bytes, sha256_file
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
from nepflow.mlip.gpumd.elastic import _validate_equilibrium_source
from nepflow.mlip.gpumd.lattice import (
    LatticeMeasurement,
    _model_potential,
    _reference_metadata,
    _read_structure,
    _working_directory,
)
from nepflow.mlip.gpumd.melting import (
    PhaseGrowthResult,
    _bootstrap_slope_interval,
    _frame_time_ps,
    _q6_scores,
    _read_frames,
    _slope,
    _trial_run_in,
    _validate_slab_geometry,
    _write_trial_model,
)
from nepflow.mlip.gpumd.melting_preparation import (
    MeltingPreparationSettings,
    PreparedMeltingSlab,
    load_melting_preparation_settings,
    _read_thermo,
    prepare_coexistence,
    probe_temperatures,
    verify_preparation_summary,
)


AUTO_MELTING_KEY = JobKey("gpumd", "two_phase_melting", "v2")
_RESULT_SCHEMA = "nepflow.two_phase_melting_result.v2"
_CHECKPOINT_SCHEMA = "nepflow.melting_driver_checkpoint.v2"
_SETTINGS_SCHEMA = "nepflow.two_phase_melting_settings.v2"
_ALGORITHM_VERSION = "nepflow.two_phase_melting_algorithm.v2"


@dataclass(frozen=True, slots=True)
class AutomaticMeltingSettings:
    """Strict, literal settings used by the v2 growth worker."""

    values: Mapping[str, object]
    literal_sha256: str

    @classmethod
    def from_path(cls, path: Path) -> "AutomaticMeltingSettings":
        if path.is_symlink() or not path.is_file():
            raise ConfigurationError(f"automatic melting settings are not a file: {path}")
        raw = path.read_bytes()
        value = loads(raw.decode("utf-8"))
        if not isinstance(value, Mapping) or value.get("schema_version") != _SETTINGS_SCHEMA:
            raise ConfigurationError("unsupported automatic melting settings schema")
        required = {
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
            "max_total_growth_md_steps",
            "max_endpoint_probes",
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
        if set(value) != required or value.get("algorithm_version") != _ALGORITHM_VERSION:
            raise ConfigurationError("automatic melting settings fields are not exact")
        return cls(value, sha256_bytes(raw))

    def number(self, name: str) -> float:
        value = self.values[name]
        if isinstance(value, bool):
            raise ConfigurationError(f"automatic melting setting {name} is not numeric")
        result = float(value)
        if not math.isfinite(result):
            raise ConfigurationError(f"automatic melting setting {name} is nonfinite")
        return result

    def integer(self, name: str) -> int:
        value = self.values[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigurationError(f"automatic melting setting {name} must be positive")
        return value


@dataclass(frozen=True, slots=True)
class GrowthBracket:
    lower_K: float | None = None
    upper_K: float | None = None

    def update(self, result: PhaseGrowthResult) -> "GrowthBracket":
        temperature = result.temperature_K
        if result.classification == "ambiguous":
            return self
        lower, upper = self.lower_K, self.upper_K
        if result.classification == "freezing":
            lower = temperature if lower is None else max(lower, temperature)
        elif result.classification == "melting":
            upper = temperature if upper is None else min(upper, temperature)
        else:
            raise MlipError("invalid phase-growth classification")
        if lower is not None and upper is not None and lower >= upper:
            raise MlipError("inconsistent phase-growth classifications")
        return GrowthBracket(lower, upper)


@dataclass(frozen=True, slots=True)
class AutomaticMeltingResult:
    scientific_job_run_id: str
    model_run_id: str
    status: Literal["converged", "undetermined"]
    lower_K: float | None
    upper_K: float | None
    melting_temperature_K: float | None
    bracket_half_width_K: float | None
    reason: str
    trials: tuple[PhaseGrowthResult, ...]
    source_hashes: Mapping[str, str]
    preparation_summary_path: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.scientific_job_run_id, str)
            or not self.scientific_job_run_id.strip()
            or not isinstance(self.model_run_id, str)
            or not self.model_run_id.strip()
            or self.status not in {"converged", "undetermined"}
            or not isinstance(self.reason, str)
            or not self.reason.strip()
        ):
            raise MlipError("invalid automatic melting result status or reason")
        for name in ("lower_K", "upper_K", "melting_temperature_K", "bracket_half_width_K"):
            value = getattr(self, name)
            if value is not None:
                numeric = float(value)
                if not math.isfinite(numeric) or numeric <= 0.0:
                    raise MlipError(f"automatic melting {name} is invalid")
                object.__setattr__(self, name, numeric)
        if self.status == "converged":
            if self.lower_K is None or self.upper_K is None:
                raise MlipError("converged automatic melting result requires a bracket")
            if not self.lower_K < self.upper_K:
                raise MlipError("automatic melting bracket is not ordered")
            midpoint = (self.lower_K + self.upper_K) / 2.0
            half_width = (self.upper_K - self.lower_K) / 2.0
            if self.melting_temperature_K != midpoint or self.bracket_half_width_K != half_width:
                raise MlipError("automatic melting midpoint is not derived from the bracket")
        elif self.melting_temperature_K is not None or self.bracket_half_width_K is not None:
            raise MlipError("undetermined automatic melting result must not contain an estimate")
        object.__setattr__(
            self,
            "source_hashes",
            {str(key): str(value) for key, value in self.source_hashes.items()},
        )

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
            "preparation_summary_path": self.preparation_summary_path,
        }


def _code_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        "driver.py": sha256_file(
            root.parent.parent / "job_library" / "gpumd" / "two_phase_melting" / "v2" / "driver.py",
            error_type=MlipError,
        ),
        "melting_auto.py": sha256_file(Path(__file__), error_type=MlipError),
        "melting_preparation.py": sha256_file(
            root / "melting_preparation.py", error_type=MlipError
        ),
        "melting.py": sha256_file(root / "melting.py", error_type=MlipError),
    }


def _automatic_backend_identity(command: tuple[str, ...]) -> str:
    if not command or any(not isinstance(item, str) or not item.strip() for item in command):
        raise ConfigurationError("GPUMD command must be a nonempty argv tuple")
    return "gpumd-automatic-melting:" + canonical_json_bytes(
        {"gpumd_command": list(command), "code_sha256": _code_hashes()}
    ).decode("utf-8")


def _model_structure_metadata(path: Path) -> dict[str, object]:
    atoms = _read_structure(path, "automatic melting starting structure")
    if len(set(atoms.get_chemical_symbols())) != 1:
        raise ConfigurationError("automatic melting requires a unary phase")
    phase, repeats = _reference_metadata(atoms)
    return {"phase": phase, "repeats": list(repeats)}


def prepare_automatic_melting_job(
    model: ModelRunRecord,
    target: "ResolvedPropertyTarget",
    equilibrium: LatticeMeasurement,
    equilibrium_path: Path,
    *,
    backend: GpumdBackend,
    registry: JobRegistry,
) -> MaterializedJob:
    """Bind v2 to a verified model-specific equilibrium relaxation."""

    if (
        target.protocol_key != AUTO_MELTING_KEY
        or target.protocol_sha256 != registry.definition_hash(AUTO_MELTING_KEY)
    ):
        raise ConfigurationError("automatic melting target does not use the v2 protocol")
    if target.target.quantity != "melting_temperature" or target.target.melting_inputs is not None:
        raise ConfigurationError("automatic v2 melting does not accept supplied melting inputs")
    if target.target.pressure_GPa != 0.0:
        raise ConfigurationError("automatic v2 melting is fixed at 0 GPa")
    _validate_equilibrium_source(
        model,
        target,
        equilibrium,
        Path(equilibrium_path),
        backend=backend,
        registry=registry,
    )
    relaxed_path = Path(equilibrium_path)
    potential_path, potential_sha256 = _model_potential(model)
    metadata = _model_structure_metadata(target.structure_path)
    equilibrium_payload = {
        "equilibrium_job_run_id": equilibrium.scientific_job_run_id,
        "phase": target.target.phase,
        "model_run_id": model.model_run_id,
        "relaxed_output_sha256": equilibrium.output_sha256,
        "relaxed_structure_sha256": equilibrium.final_structure_sha256,
        "seed_structure_id": target.seed_structure_id,
        "seed_artifact_sha256": target.seed_artifact_sha256,
        "seed_frame_index": target.seed_frame_index,
        "repeats": metadata["repeats"],
    }
    request_bytes = canonical_json_bytes(equilibrium_payload) + b"\n"
    request_path = (
        relaxed_path.parent
        / ".nepflow"
        / model.model_run_id
        / "automatic_melting_request.json"
    )
    request_path.parent.mkdir(parents=True, exist_ok=True)
    if request_path.exists() and request_path.read_bytes() != request_bytes:
        raise StateError("automatic melting equilibrium request identity changed")
    if not request_path.exists():
        atomic_write_text(request_path, request_bytes.decode("utf-8"), encoding="utf-8")
    definition_sha256 = registry.definition_hash(AUTO_MELTING_KEY)
    working_directory = _working_directory(
        relaxed_path,
        model,
        "two_phase_melting_v2",
        equilibrium.output_sha256,
        definition_sha256,
    )
    # The request is deliberately not derived from reference_value, property_id,
    # tolerance, or scoring policy, so those changes cannot alter this identity.
    return materialize_job(
        JobRequest(
            key=AUTO_MELTING_KEY,
            working_directory=working_directory,
            parameters={},
            inputs=(
                JobInputBinding("model_xyz", relaxed_path, equilibrium.output_sha256),
                JobInputBinding("nep_txt", potential_path, potential_sha256),
                JobInputBinding("equilibrium_json", request_path, sha256_bytes(request_bytes)),
            ),
            backend_identity=_automatic_backend_identity(tuple(backend.command)),
            model_run_id=model.model_run_id,
        ),
        registry=registry,
    )


def build_automatic_melting_driver_command(
    job: MaterializedJob,
    *,
    gpumd_command: tuple[str, ...],
    python_executable: str,
) -> tuple[str, ...]:
    if not python_executable.strip() or job.backend_identity != _automatic_backend_identity(
        gpumd_command
    ):
        raise StateError("automatic melting command differs from materialized backend identity")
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


def _attempt_inputs(job: MaterializedJob, attempt_directory: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for name in ("model_xyz", "nep_txt", "equilibrium_json"):
        relative = {
            "model_xyz": "model.xyz",
            "nep_txt": "nep.txt",
            "equilibrium_json": "equilibrium.json",
        }[name]
        path = attempt_directory / relative
        if path.is_symlink() or not path.is_file():
            raise MlipError(f"automatic melting attempt input is missing: {path}")
        if sha256_file(path, error_type=MlipError) != job.input_sha256[name]:
            raise MlipError(f"automatic melting attempt input hash differs: {path}")
        result[name] = path
    for name in ("driver.py", "settings.json", "preparation.json"):
        path = attempt_directory / name
        expected = job.working_directory / name
        if (
            path.is_symlink()
            or not path.is_file()
            or sha256_file(path, error_type=MlipError)
            != sha256_file(expected, error_type=MlipError)
        ):
            raise MlipError(f"automatic melting attempt resource differs: {path}")
    return result


def _analysis_namespace(settings: AutomaticMeltingSettings) -> SimpleNamespace:
    values = settings.values
    return SimpleNamespace(
        timestep_fs=values["timestep_fs"],
        pressure_GPa=0.0,
        equilibration_steps=values["equilibration_steps"],
        production_steps=values["production_steps"],
        sample_stride=values["sample_stride"],
        thermo_stride=values["thermo_stride"],
        restart_stride=values["restart_stride"],
        thermostat_period_steps=values["thermostat_period_steps"],
        barostat_period_steps=values["barostat_period_steps"],
        q6_min_neighbors=values["q6_min_neighbors"],
        slab_bins=values["slab_bins"],
        interface_separation_factor=values["interface_separation_factor"],
    )


def _bootstrap_interval(
    times: np.ndarray,
    fractions: np.ndarray,
    settings: AutomaticMeltingSettings,
) -> tuple[float, float]:
    return _bootstrap_slope_interval(
        times,
        fractions,
        bootstrap_replicates=settings.integer("bootstrap_replicates"),
        confidence_level=settings.number("confidence_level"),
        random_seed=settings.integer("random_seed"),
    )


def _classify_growth(
    trajectory_path: Path,
    slab: PreparedMeltingSlab,
    temperature_K: float,
    settings: AutomaticMeltingSettings,
) -> PhaseGrowthResult:
    frames = _read_frames(trajectory_path, "automatic melting trajectory")
    _read_thermo(trajectory_path.parent / "thermo.out")
    reference = _read_frames(slab.two_phase_path, "prepared two-phase slab")[0]
    protocol = _analysis_namespace(settings)
    initial_scores = _q6_scores(reference, slab.calibrated_cutoff_A, protocol)
    _validate_slab_geometry(
        reference,
        initial_scores >= slab.calibrated_threshold,
        slab.calibrated_cutoff_A,
        protocol,
    )
    times: list[float] = []
    fractions: list[float] = []
    for frame in frames:
        if (
            len(frame) != len(reference)
            or frame.get_chemical_symbols() != reference.get_chemical_symbols()
        ):
            raise MlipError("automatic melting trajectory identity differs from prepared slab")
        times.append(_frame_time_ps(frame))
        fractions.append(
            float(
                np.mean(
                    _q6_scores(frame, slab.calibrated_cutoff_A, protocol)
                    >= slab.calibrated_threshold
                )
            )
        )
    expected = settings.integer("production_steps") // settings.integer("sample_stride")
    if len(times) != expected or any(right <= left for left, right in zip(times, times[1:])):
        raise MlipError("automatic melting trajectory sampling does not match v2 settings")
    first_lost = next(
        (
            index
            for index, value in enumerate(fractions)
            if value < settings.number("min_phase_fraction")
            or value > 1.0 - settings.number("min_phase_fraction")
        ),
        len(fractions),
    )
    usable_count = first_lost if first_lost < len(fractions) else len(fractions)
    block_size = settings.integer("block_size_frames")
    block_count = usable_count // block_size
    if block_count < 5:
        classification: Literal["freezing", "melting", "ambiguous"] = "ambiguous"
        slope = 0.0
        interval = (0.0, 0.0)
    else:
        usable = block_count * block_size
        time_array = np.asarray(times[:usable], dtype=float)
        fraction_array = np.asarray(fractions[:usable], dtype=float)
        block_times = time_array.reshape(block_count, block_size).mean(axis=1)
        block_fractions = fraction_array.reshape(block_count, block_size).mean(axis=1)
        slope = _slope(block_times, block_fractions)
        interval = _bootstrap_interval(block_times, block_fractions, settings)
        minimum = settings.number("trend_min_abs_per_ps")
        if interval[0] > minimum:
            classification = "freezing"
        elif interval[1] < -minimum:
            classification = "melting"
        else:
            classification = "ambiguous"
        if first_lost < len(fractions) and classification == "ambiguous":
            classification = "ambiguous"
    digest = sha256_file(trajectory_path, error_type=MlipError)
    return PhaseGrowthResult(
        temperature_K=temperature_K,
        classification=classification,
        slope_solid_fraction_per_ps=slope,
        confidence_interval=interval,
        sample_count=len(fractions[:usable_count]),
        initial_solid_fraction=fractions[0],
        final_solid_fraction=fractions[usable_count - 1],
        trajectory_sha256=digest,
        q6_neighbor_cutoff_A=slab.calibrated_cutoff_A,
        calibration_solid_median=slab.solid_evidence.q6_median,
        calibration_liquid_median=slab.liquid_evidence.q6_median,
        threshold=slab.calibrated_threshold,
        block_size_frames=block_size,
        bootstrap_replicates=settings.integer("bootstrap_replicates"),
        frame_times_ps=tuple(times[:usable_count]),
        solid_fractions=tuple(fractions[:usable_count]),
        source_hashes={"trajectory.xyz": digest},
    )


def _run_trial(
    job: MaterializedJob,
    attempt_directory: Path,
    slab: PreparedMeltingSlab,
    settings: AutomaticMeltingSettings,
    temperature_K: float,
    trial_id: str,
    seed: int,
    gpumd_command: tuple[str, ...],
) -> PhaseGrowthResult:
    trial_directory = attempt_directory / "growth_trials" / trial_id
    if trial_directory.exists():
        summary = read_json_object(trial_directory / "trial_summary.json", error_type=StateError)
        result = _phase_growth_from_mapping(summary["result"])
        if (
            sha256_file(trial_directory / "trajectory.xyz", error_type=MlipError)
            != result.trajectory_sha256
        ):
            raise StateError("automatic melting trial trajectory hash changed")
        return result
    trial_directory.mkdir(parents=True, exist_ok=False)
    source = _read_frames(slab.two_phase_path, "prepared two-phase slab")[0]
    _write_trial_model(source, trial_directory / "model.xyz", temperature_K, seed)
    nep_source = next(
        path
        for path in (attempt_directory / "nep.txt", slab.two_phase_path.parent / "nep.txt")
        if path.is_file()
    )
    nep_hash = sha256_file(nep_source, error_type=MlipError)
    data = nep_source.read_bytes()
    if (
        trial_directory.joinpath("nep.txt").exists()
        and trial_directory.joinpath("nep.txt").read_bytes() != data
    ):
        raise StateError("automatic melting trial NEP changed")
    trial_directory.joinpath("nep.txt").write_bytes(data)
    protocol = _analysis_namespace(settings)
    atomic_write_text(
        trial_directory / "run.in",
        _trial_run_in(temperature_K, protocol),
        encoding="utf-8",
    )
    process = ProcessRunner().run(
        gpumd_command,
        cwd=trial_directory,
        check=True,
        capture_output=True,
    )
    atomic_write_text(trial_directory / "stdout.log", process.stdout or "", encoding="utf-8")
    atomic_write_text(trial_directory / "stderr.log", process.stderr or "", encoding="utf-8")
    for filename in ("trajectory.xyz", "thermo.out", "restart.xyz"):
        path = trial_directory / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise MlipError(f"automatic melting trial output is missing: {path}")
    result = _classify_growth(trial_directory / "trajectory.xyz", slab, temperature_K, settings)
    result = PhaseGrowthResult(
        **{
            **result.to_dict(),
            "source_hashes": {
                **result.source_hashes,
                "model.xyz": sha256_file(
                    trial_directory / "model.xyz", error_type=MlipError
                ),
                "nep.txt": nep_hash,
                "run.in": sha256_file(trial_directory / "run.in", error_type=MlipError),
                "thermo.out": sha256_file(
                    trial_directory / "thermo.out", error_type=MlipError
                ),
                "restart.xyz": sha256_file(
                    trial_directory / "restart.xyz", error_type=MlipError
                ),
            },
        }
    )
    atomic_write_text(
        trial_directory / "trial_summary.json",
        dumps(
            {
                "trial_id": trial_id,
                "temperature_K": temperature_K,
                "seed": seed,
                "result": result.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    return result


def _phase_growth_from_mapping(value: Mapping[str, object]) -> PhaseGrowthResult:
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


def _result_from_mapping(value: Mapping[str, object]) -> AutomaticMeltingResult:
    if value.get("schema_version") != _RESULT_SCHEMA:
        raise StateError("unsupported automatic melting result schema")
    return AutomaticMeltingResult(
        scientific_job_run_id=value["scientific_job_run_id"],
        model_run_id=value["model_run_id"],
        status=value["status"],
        lower_K=value.get("lower_K"),
        upper_K=value.get("upper_K"),
        melting_temperature_K=value.get("melting_temperature_K"),
        bracket_half_width_K=value.get("bracket_half_width_K"),
        reason=value["reason"],
        trials=tuple(_phase_growth_from_mapping(item) for item in value.get("trials", ())),
        source_hashes=value.get("source_hashes", {}),
        preparation_summary_path=value.get("preparation_summary_path"),
    )


def _write_result(path: Path, result: AutomaticMeltingResult) -> None:
    atomic_write_text(path, dumps(result.to_dict()), encoding="utf-8")


def run_automatic_melting(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    gpumd_command: tuple[str, ...],
) -> AutomaticMeltingResult:
    if job.key != AUTO_MELTING_KEY:
        raise MlipError("materialized job is not automatic v2 melting")
    verify_materialized_job(job)
    if job.backend_identity != _automatic_backend_identity(gpumd_command):
        raise StateError("automatic melting command differs from materialized backend identity")
    attempt_directory = Path(attempt_directory)
    inputs = _attempt_inputs(job, attempt_directory)
    settings = AutomaticMeltingSettings.from_path(attempt_directory / "settings.json")
    preparation_settings = load_melting_preparation_settings(attempt_directory / "preparation.json")
    metadata = read_json_object(inputs["equilibrium_json"], error_type=StateError)
    allowed = {
        "equilibrium_job_run_id",
        "phase",
        "model_run_id",
        "relaxed_output_sha256",
        "relaxed_structure_sha256",
        "seed_structure_id",
        "seed_artifact_sha256",
        "seed_frame_index",
        "repeats",
    }
    if set(metadata) != allowed or metadata.get("model_run_id") != job.model_run_id:
        raise StateError("automatic melting equilibrium provenance is malformed")
    if metadata.get("relaxed_output_sha256") != job.input_sha256["model_xyz"]:
        raise StateError("automatic melting relaxed-output provenance differs from the input")
    relaxed = _read_structure(inputs["model_xyz"], "automatic melting equilibrium input")
    relaxed_structure_sha256 = sha256_bytes(canonical_structure_text(relaxed).encode("utf-8"))
    if metadata.get("relaxed_structure_sha256") != relaxed_structure_sha256:
        raise StateError("automatic melting relaxed-structure provenance differs from the input")
    checkpoint_path = attempt_directory / "melting_checkpoint.json"
    checkpoint: dict[str, object] = {
        "schema_version": _CHECKPOINT_SCHEMA,
        "job_run_id": job.job_run_id,
        "model_run_id": job.model_run_id,
        "settings_sha256": settings.literal_sha256,
        "preparation_settings_sha256": preparation_settings.settings_sha256,
        "input_hashes": dict(job.input_sha256),
        "status": "preparing",
    }
    if checkpoint_path.is_file():
        previous = read_json_object(checkpoint_path, error_type=StateError)
        if (
            previous.get("schema_version") != _CHECKPOINT_SCHEMA
            or previous.get("job_run_id") != job.job_run_id
            or previous.get("model_run_id") != job.model_run_id
            or previous.get("settings_sha256") != settings.literal_sha256
            or previous.get("preparation_settings_sha256")
            != preparation_settings.settings_sha256
            or previous.get("input_hashes") != dict(job.input_sha256)
        ):
            raise StateError("automatic melting checkpoint identity differs")
        checkpoint.update(previous)

    def save_checkpoint(**updates: object) -> None:
        checkpoint.update(updates)
        atomic_write_text(checkpoint_path, dumps(checkpoint), encoding="utf-8")

    save_checkpoint(status="preparing")
    preparation_state = checkpoint.get("preparation")
    if preparation_state is not None and not isinstance(preparation_state, Mapping):
        raise StateError("automatic melting nested preparation checkpoint is malformed")
    prepared: PreparedMeltingSlab | None
    verified_summary = False
    summary_reference = checkpoint.get("preparation_summary_path")
    summary_digest = checkpoint.get("preparation_summary_sha256")
    if summary_reference is not None or summary_digest is not None:
        if not isinstance(summary_reference, str) or not isinstance(summary_digest, str):
            raise StateError("automatic melting preparation publication is malformed")
        prepared = verify_preparation_summary(
            job,
            attempt_directory,
            Path(summary_reference),
            summary_digest,
            preparation_settings,
            preparation_state,
        )
        verified_summary = True
    else:
        prepared = prepare_coexistence(
            job,
            attempt_directory,
            gpumd_command=gpumd_command,
            settings=preparation_settings,
            equilibrium_metadata=metadata,
            checkpoint_state=preparation_state,
            save_checkpoint=lambda value: save_checkpoint(preparation=value),
        )
        summary_path = attempt_directory / "preparation_summary.json"
        summary_digest = sha256_file(summary_path, error_type=MlipError)
        prepared = verify_preparation_summary(
            job,
            attempt_directory,
            summary_path,
            summary_digest,
            preparation_settings,
            checkpoint.get("preparation")
            if isinstance(checkpoint.get("preparation"), Mapping)
            else None,
        )
        summary_reference = str(summary_path)
        verified_summary = True
        save_checkpoint(
            preparation_summary_path=summary_reference,
            preparation_summary_sha256=summary_digest,
        )
    if not verified_summary:
        raise StateError("automatic melting preparation was not verified")
    source_hashes = {
        **dict(job.input_sha256),
        "settings.json": sha256_file(
            attempt_directory / "settings.json", error_type=MlipError
        ),
        "preparation.json": sha256_file(
            attempt_directory / "preparation.json", error_type=MlipError
        ),
        "preparation_summary.json": sha256_file(
            Path(str(summary_reference)), error_type=MlipError
        ),
    }
    if prepared is None:
        summary = read_json_object(
            Path(str(summary_reference)), error_type=StateError
        )
        result = AutomaticMeltingResult(
            job.job_run_id,
            job.model_run_id,
            "undetermined",
            None,
            None,
            None,
            None,
            str(summary.get("reason", "preparation_undetermined")),
            (),
            source_hashes,
            str(summary_reference),
        )
        _write_result(attempt_directory / "melting_result.json", result)
        save_checkpoint(
            status="undetermined",
            result_sha256=sha256_file(
                attempt_directory / "melting_result.json", error_type=MlipError
            ),
            source_hashes=dict(source_hashes),
        )
        return result
    save_checkpoint(
        status="prepared",
        preparation_summary_path=str(prepared.preparation_summary_path),
        preparation_summary_sha256=sha256_file(
            prepared.preparation_summary_path, error_type=MlipError
        ),
        preparation_source_hashes=dict(prepared.source_hashes),
        source_hashes=dict(source_hashes),
    )
    lower_hint = max(
        preparation_settings.temperature_min_K,
        min(preparation_settings.temperature_max_K, prepared.solid_probe_temperature_K),
    )
    upper_hint = max(
        preparation_settings.temperature_min_K,
        min(preparation_settings.temperature_max_K, prepared.liquid_probe_temperature_K),
    )
    temperatures = [lower_hint, upper_hint]
    temperatures.extend(
        value
        for value in probe_temperatures(preparation_settings)
        if value not in temperatures
    )
    trials: list[PhaseGrowthResult] = []
    bracket = GrowthBracket()
    classifications: dict[float, str] = {}
    consumed = 0
    consumed_production = 0
    max_trials = settings.integer("max_trials")
    max_steps = settings.integer("max_total_growth_md_steps")
    max_production_steps = settings.integer("max_total_production_steps")
    for temperature in temperatures:
        if len(trials) >= settings.integer("max_endpoint_probes") or len(trials) >= max_trials:
            break
        segment_steps = settings.integer("equilibration_steps") + settings.integer(
            "production_steps"
        )
        if (
            consumed + segment_steps > max_steps
            or consumed_production + settings.integer("production_steps") > max_production_steps
        ):
            break
        trial_id = f"growth_{len(trials) + 1:02d}"
        save_checkpoint(
            status="trial_pending",
            trials=[trial.to_dict() for trial in trials],
            pending_trial={"trial_id": trial_id, "temperature_K": temperature},
            consumed_growth_md_steps=consumed,
            consumed_production_steps=consumed_production,
            source_hashes=dict(source_hashes),
        )
        result = _run_trial(
            job,
            attempt_directory,
            prepared,
            settings,
            temperature,
            trial_id,
            settings.integer("random_seed") + len(trials),
            gpumd_command,
        )
        previous = classifications.get(temperature)
        if (
            previous is not None
            and previous != result.classification
            and result.classification != "ambiguous"
        ):
            raise MlipError("contradictory automatic melting classifications at one temperature")
        if result.classification != "ambiguous":
            classifications[temperature] = result.classification
        trials.append(result)
        consumed += segment_steps
        consumed_production += settings.integer("production_steps")
        bracket = bracket.update(result)
        if bracket.lower_K is not None and bracket.upper_K is not None:
            break
    while (
        bracket.lower_K is not None
        and bracket.upper_K is not None
        and bracket.upper_K - bracket.lower_K
        > settings.number("target_bracket_width_K")
    ):
        segment_steps = settings.integer("equilibration_steps") + settings.integer(
            "production_steps"
        )
        if (
            len(trials) >= max_trials
            or consumed + segment_steps > max_steps
            or consumed_production + settings.integer("production_steps") > max_production_steps
        ):
            break
        temperature = (bracket.lower_K + bracket.upper_K) / 2.0
        trial_id = f"growth_{len(trials) + 1:02d}"
        save_checkpoint(
            status="trial_pending",
            trials=[trial.to_dict() for trial in trials],
            pending_trial={"trial_id": trial_id, "temperature_K": temperature},
            consumed_growth_md_steps=consumed,
            consumed_production_steps=consumed_production,
            source_hashes=dict(source_hashes),
        )
        result = _run_trial(
            job,
            attempt_directory,
            prepared,
            settings,
            temperature,
            trial_id,
            settings.integer("random_seed") + len(trials),
            gpumd_command,
        )
        if result.classification == "ambiguous":
            break
        trials.append(result)
        consumed += segment_steps
        consumed_production += settings.integer("production_steps")
        bracket = bracket.update(result)
    converged = (
        bracket.lower_K is not None
        and bracket.upper_K is not None
        and bracket.upper_K - bracket.lower_K
        <= settings.number("target_bracket_width_K")
    )
    provenance_hashes = {
        **source_hashes,
        **{f"preparation/{name}": digest for name, digest in prepared.source_hashes.items()},
    }
    for index, trial in enumerate(trials, start=1):
        provenance_hashes.update(
            {f"growth/{index:02d}/{name}": digest for name, digest in trial.source_hashes.items()}
        )
    result = AutomaticMeltingResult(
        job.job_run_id,
        job.model_run_id,
        "converged" if converged else "undetermined",
        bracket.lower_K,
        bracket.upper_K,
        (bracket.lower_K + bracket.upper_K) / 2.0 if converged else None,
        (bracket.upper_K - bracket.lower_K) / 2.0 if converged else None,
        "bracket_width_reached" if converged else "growth_search_undetermined",
        tuple(trials),
        provenance_hashes,
        str(prepared.preparation_summary_path),
    )
    _write_result(attempt_directory / "melting_result.json", result)
    save_checkpoint(
        status=result.status,
        bracket={"lower_K": result.lower_K, "upper_K": result.upper_K},
        consumed_growth_md_steps=consumed,
        consumed_production_steps=consumed_production,
        trials=[trial.to_dict() for trial in trials],
        source_hashes=dict(result.source_hashes),
    )
    return result


def parse_automatic_melting_result(
    job: MaterializedJob,
    attempt_directory: Path,
    *,
    model_run_id: str,
) -> tuple[AutomaticMeltingResult, PropertyObservation | None]:
    if job.key != AUTO_MELTING_KEY or job.model_run_id != model_run_id:
        raise MlipError("automatic melting result identity does not match the requested model")
    verify_materialized_job(job)
    inputs = _attempt_inputs(job, Path(attempt_directory))
    result_path = Path(attempt_directory) / "melting_result.json"
    result = _result_from_mapping(read_json_object(result_path, error_type=StateError))
    if result.scientific_job_run_id != job.job_run_id or result.model_run_id != model_run_id:
        raise StateError("automatic melting result identity changed")
    for key, digest in result.source_hashes.items():
        if key in {"model_xyz", "nep_txt", "equilibrium_json"}:
            if sha256_file(inputs[key], error_type=MlipError) != digest:
                raise StateError("automatic melting result input hash changed")
        if (
            key == "settings.json"
            and sha256_file(Path(attempt_directory) / key, error_type=MlipError) != digest
        ):
            raise StateError("automatic melting settings provenance changed")
        if (
            key == "preparation.json"
            and sha256_file(Path(attempt_directory) / key, error_type=MlipError) != digest
        ):
            raise StateError("automatic melting preparation settings provenance changed")
        if (
            key == "preparation_summary.json"
            and sha256_file(Path(result.preparation_summary_path), error_type=MlipError)
            != digest
        ):
            raise StateError("automatic melting preparation summary changed")
        if key.startswith("growth/"):
            parts = key.split("/", 2)
            if len(parts) != 3:
                raise StateError("automatic melting growth provenance key is malformed")
            path = (
                Path(attempt_directory)
                / "growth_trials"
                / f"growth_{int(parts[1]):02d}"
                / parts[2]
            )
            if sha256_file(path, error_type=MlipError) != digest:
                raise StateError("automatic melting raw trial provenance changed")
        if key.startswith("preparation/"):
            # The shared preparation verifier resolves each physical segment and
            # output path from the published summary, including earlier attempts.
            continue
    checkpoint = read_json_object(
        Path(attempt_directory) / "melting_checkpoint.json", error_type=StateError
    )
    if (
        checkpoint.get("schema_version") != _CHECKPOINT_SCHEMA
        or checkpoint.get("status") != result.status
    ):
        raise StateError("automatic melting checkpoint does not match the result")
    preparation_settings = load_melting_preparation_settings(
        Path(attempt_directory) / "preparation.json"
    )
    if result.preparation_summary_path is None:
        raise StateError("automatic melting result has no preparation summary")
    verify_preparation_summary(
        job,
        Path(attempt_directory),
        Path(result.preparation_summary_path),
        result.source_hashes["preparation_summary.json"],
        preparation_settings,
        checkpoint.get("preparation")
        if isinstance(checkpoint.get("preparation"), Mapping)
        else None,
    )
    replay = GrowthBracket()
    for index, trial in enumerate(result.trials, start=1):
        summary = read_json_object(
            Path(attempt_directory)
            / "growth_trials"
            / f"growth_{index:02d}"
            / "trial_summary.json",
            error_type=StateError,
        )
        if _phase_growth_from_mapping(summary.get("result", {})).to_dict() != trial.to_dict():
            raise StateError("automatic melting trial summary differs from the result")
        replay = replay.update(trial)
    if replay.lower_K != result.lower_K or replay.upper_K != result.upper_K:
        raise StateError("automatic melting bracket cannot be replayed from trial evidence")
    if result.status == "undetermined":
        return result, None
    observation = PropertyObservation(
        property_id="automatic:melting_temperature",
        quantity="melting_temperature",
        model_run_id=model_run_id,
        scientific_job_run_id=job.job_run_id,
        value=result.melting_temperature_K,
        unit="K",
        protocol_key=job.key.canonical,
        protocol_sha256=job.definition_sha256,
        conditions={
            "pressure_GPa": 0.0,
            "lower_K": result.lower_K,
            "upper_K": result.upper_K,
            "bracket_half_width_K": result.bracket_half_width_K,
            "status": result.status,
        },
        source_sha256=result.source_hashes,
    )
    return result, observation


__all__ = [
    "AUTO_MELTING_KEY",
    "AutomaticMeltingResult",
    "AutomaticMeltingSettings",
    "GrowthBracket",
    "build_automatic_melting_driver_command",
    "parse_automatic_melting_result",
    "prepare_automatic_melting_job",
    "run_automatic_melting",
]
