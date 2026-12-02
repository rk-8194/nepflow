"""Focused tests for strict scientific-job materialisation."""

from pathlib import Path

import pytest

from nepflow.errors import ArtifactError, ConfigurationError, StateError
from nepflow.io.hashing import sha256_bytes
from nepflow.job_library import (
    JobInputBinding,
    JobKey,
    JobRegistry,
    JobRequest,
    materialize_job,
    render_job_template,
)

FIXTURE_ROOT = Path(__file__).parents[2] / "fixtures" / "job_library"


def _request(
    root: Path,
    *,
    key: JobKey | None = None,
    parameters: dict[str, str | int | float | bool] | None = None,
    inputs: tuple[JobInputBinding, ...] | None = None,
    backend_identity: str = "fixture-backend/1",
) -> JobRequest:
    key = key or JobKey("gpumd", "static_prediction", "v1")
    if inputs is None:
        structure = root / "source-model.xyz"
        potential = root / "source-nep.txt"
        structure.write_bytes(b"structure")
        potential.write_bytes(b"potential")
        inputs = (
            JobInputBinding("structure", structure, sha256_bytes(structure.read_bytes())),
            JobInputBinding("potential", potential, sha256_bytes(potential.read_bytes())),
        )
    return JobRequest(
        key=key,
        working_directory=root / "job",
        parameters=parameters or {"model_name": "nep.txt", "temperature": 300.0},
        inputs=inputs,
        backend_identity=backend_identity,
    )


def test_rendering_is_strict_and_text_only(tmp_path: Path) -> None:
    registry = JobRegistry(FIXTURE_ROOT)
    definition = registry.resolve(JobKey("gpumd", "static_prediction", "v1"))

    rendered = render_job_template(
        definition,
        "run.in",
        {"model_name": "nep.txt", "temperature": 300.0},
        registry=registry,
    )
    assert b"temperature 300.0" in rendered
    with pytest.raises(ConfigurationError):
        render_job_template(definition, "run.in", {"model_name": "nep.txt"}, registry=registry)


def test_materialize_is_reproducible_and_driver_is_not_executed(tmp_path: Path) -> None:
    registry = JobRegistry(FIXTURE_ROOT)
    first = materialize_job(_request(tmp_path), registry=registry)
    before = first.manifest_path.read_bytes()
    second = materialize_job(_request(tmp_path), registry=registry)

    assert first.job_run_id == second.job_run_id
    assert first.manifest_path.read_bytes() == before
    assert (first.working_directory / "run.in").read_text(encoding="utf-8").startswith("potential")

    toy_root = tmp_path / "toy-inputs"
    toy_root.mkdir()
    data = toy_root / "data.csv"
    metadata = toy_root / "meta.json"
    data.write_text("x,y\n1,2\n", encoding="utf-8")
    metadata.write_text("{}", encoding="utf-8")
    toy_request = JobRequest(
        key=JobKey("toy", "python_driver", "v1"),
        working_directory=tmp_path / "toy-job",
        parameters={"scale": 2, "verbose": False},
        inputs=(
            JobInputBinding("dataset", data, sha256_bytes(data.read_bytes())),
            JobInputBinding("metadata", metadata, sha256_bytes(metadata.read_bytes())),
        ),
        backend_identity="python/3.11",
    )
    materialized = materialize_job(toy_request, registry=registry)
    assert (materialized.working_directory / "driver.py").is_file()
    assert not (materialized.working_directory / "fixture driver").exists()


def test_changed_input_or_template_cannot_overwrite_existing_job(tmp_path: Path) -> None:
    registry = JobRegistry(FIXTURE_ROOT)
    request = _request(tmp_path)
    materialize_job(request, registry=registry)
    (tmp_path / "source-nep.txt").write_bytes(b"changed")
    changed = JobRequest(
        key=request.key,
        working_directory=request.working_directory,
        parameters=request.parameters,
        inputs=(
            request.inputs[0],
            JobInputBinding(
                "potential",
                tmp_path / "source-nep.txt",
                sha256_bytes(b"changed"),
            ),
        ),
        backend_identity=request.backend_identity,
    )
    with pytest.raises(StateError):
        materialize_job(changed, registry=registry)
    assert (request.working_directory / "nep.txt").read_bytes() == b"potential"


@pytest.mark.parametrize(
    "parameters",
    [
        {"model_name": "nep.txt"},
        {"model_name": "nep.txt", "temperature": "300"},
        {"model_name": "nep.txt", "temperature": float("nan")},
        {"model_name": "nep.txt", "temperature": 300.0, "unknown": 1},
    ],
)
def test_invalid_parameters_fail_before_writing(
    tmp_path: Path, parameters: dict[str, object]
) -> None:
    with pytest.raises(ConfigurationError):
        materialize_job(
            _request(tmp_path, parameters=parameters), registry=JobRegistry(FIXTURE_ROOT)
        )
    assert not (tmp_path / "job").exists()


def test_bad_input_hash_and_path_escape_are_explicit(tmp_path: Path) -> None:
    source = tmp_path / "source.xyz"
    source.write_bytes(b"source")
    request = _request(
        tmp_path,
        inputs=(
            JobInputBinding("structure", source, "0" * 64),
            JobInputBinding("potential", source, sha256_bytes(source.read_bytes())),
        ),
    )
    with pytest.raises(ArtifactError):
        materialize_job(request, registry=JobRegistry(FIXTURE_ROOT))

    with pytest.raises(ConfigurationError):
        JobInputBinding("bad/name", source, sha256_bytes(source.read_bytes()))
