"""Focused tests for exact packaged scientific-job registry resolution."""

from pathlib import Path

import pytest

from nepflow.errors import ArtifactError, ConfigurationError
from nepflow.job_library import JobKey, JobRegistry

FIXTURE_ROOT = Path(__file__).parents[2] / "fixtures" / "job_library"


def test_registry_resolves_both_engine_families_without_engine_branches() -> None:
    registry = JobRegistry(FIXTURE_ROOT)
    gpumd = registry.resolve(JobKey("gpumd", "static_prediction", "v1"))
    driver = registry.resolve(JobKey("toy", "python_driver", "v1"))

    assert gpumd.kind == "template"
    assert driver.kind == "driver"
    assert registry.resource_bytes(gpumd.key, "run.in").startswith(b"potential")
    assert registry.resource_bytes(driver.key, "driver.py").startswith(b'"""Fixture')
    assert registry.definition_hash(gpumd.key) == registry.definition_hash(gpumd.key)


def test_unknown_exact_key_and_missing_version_are_configuration_errors() -> None:
    registry = JobRegistry(FIXTURE_ROOT)

    with pytest.raises(ConfigurationError):
        registry.resolve(JobKey("gpumd", "static_prediction", "v2"))
    with pytest.raises(ConfigurationError):
        registry.resolve(JobKey("unknown", "protocol", "v1"))


def test_protocol_identity_collision_is_an_artifact_error(tmp_path: Path) -> None:
    root = tmp_path / "library" / "gpumd" / "static_prediction" / "v1"
    root.mkdir(parents=True)
    (root / "protocol.json").write_text(
        (FIXTURE_ROOT / "gpumd/static_prediction/v1/protocol.json").read_text(
            encoding="utf-8"
        ).replace('"engine": "gpumd"', '"engine": "other"'),
        encoding="utf-8",
    )
    (root / "run.in").write_bytes(b"placeholder")

    with pytest.raises(ArtifactError):
        JobRegistry(tmp_path / "library").resolve(JobKey("gpumd", "static_prediction", "v1"))


def test_definition_hash_changes_when_a_declared_resource_changes(tmp_path: Path) -> None:
    source = FIXTURE_ROOT / "toy"
    target = tmp_path / "library" / "toy"
    target.parent.mkdir(parents=True)
    import shutil

    shutil.copytree(source, target)
    key = JobKey("toy", "python_driver", "v1")
    registry = JobRegistry(tmp_path / "library")
    first = registry.definition_hash(key)
    (target / "python_driver/v1/defaults.txt").write_text("format=csv\n", encoding="utf-8")
    assert registry.definition_hash(key) != first
