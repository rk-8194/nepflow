"""Integration coverage for scientific-worker launcher turnover and resume."""

from __future__ import annotations

from pathlib import Path

from nepflow.hpc.jobs import (
    ReconciledJobResult,
    SchedulerJobState,
    SlurmJobRecord,
    SubmissionResult,
)
from nepflow.hpc.resources import JobResources
from nepflow.hpc.scientific_jobs import (
    ScientificExecutionSpec,
    ScientificJobEvidence,
    TrackedScientificJobExecutor,
)
from nepflow.io.hashing import sha256_bytes, sha256_file
from nepflow.job_library import JobInputBinding, JobKey, JobRegistry, JobRequest, materialize_job
from nepflow.state.store import StateStore

FIXTURE_ROOT = Path(__file__).parents[2] / "fixtures" / "job_library"


class ResumeScheduler:
    def __init__(self) -> None:
        self.submit_count = 0
        self.states = [
            SchedulerJobState.PENDING,
            SchedulerJobState.RUNNING,
            SchedulerJobState.COMPLETED,
        ]
        self.job_id = "9001"
        self.job_name = ""

    def submit_script(self, script_path, **kwargs) -> SubmissionResult:
        self.submit_count += 1
        self.job_name = kwargs["job_name"]
        Path(kwargs["cwd"]).joinpath("out.xyz").write_bytes(b"driver-output")
        return SubmissionResult(self.job_id, "submitted", "", ("sbatch", str(script_path)))

    def find_job_by_name(self, job_name: str, **_kwargs):
        self.job_name = job_name
        return SlurmJobRecord(
            job_id=self.job_id,
            name=job_name,
            state=SchedulerJobState.RUNNING,
        )

    def reconcile(self, job_id: str, **_kwargs) -> ReconciledJobResult:
        state = self.states.pop(0)
        return ReconciledJobResult(
            job_id=job_id,
            job=SlurmJobRecord(
                job_id=job_id,
                name=self.job_name,
                state=state,
                exit_code=0 if state is SchedulerJobState.COMPLETED else None,
            ),
            source="fake",
        )


def test_reopened_executor_reconciles_same_driver_worker_without_resubmission(
    tmp_path: Path,
) -> None:
    source = tmp_path / "data.csv"
    metadata = tmp_path / "meta.json"
    source.write_bytes(b"x,y\n1,2\n")
    metadata.write_bytes(b"{}")
    job = materialize_job(
        JobRequest(
            key=JobKey("toy", "python_driver", "v1"),
            working_directory=tmp_path / "job",
            parameters={"scale": 2, "verbose": False},
            inputs=(
                JobInputBinding("dataset", source, sha256_bytes(source.read_bytes())),
                JobInputBinding("metadata", metadata, sha256_bytes(metadata.read_bytes())),
            ),
            backend_identity="python/3.11",
        ),
        registry=JobRegistry(FIXTURE_ROOT),
    )
    spec = ScientificExecutionSpec(
        job=job,
        command=("python", "driver.py", "--config", "driver_config.txt"),
        resources=JobResources(nodes=1),
        max_attempts=1,
    )

    def verify(materialized, attempt_directory: Path) -> ScientificJobEvidence:
        output = attempt_directory / materialized.expected_outputs[0].relative_path
        return ScientificJobEvidence(
            output_sha256={materialized.expected_outputs[0].name: sha256_file(output)},
            metadata={"driver": True},
        )

    scheduler = ResumeScheduler()
    state_path = tmp_path / "state.db"
    with StateStore(state_path) as store:
        first = TrackedScientificJobExecutor(scheduler=scheduler, state_store=store)
        assert first.reconcile_once(spec, verify_outputs=verify).status == "submitted"

    with StateStore(state_path) as reopened:
        second = TrackedScientificJobExecutor(scheduler=scheduler, state_store=reopened)
        assert second.reconcile_once(spec, verify_outputs=verify).status == "submitted"
        assert second.reconcile_once(spec, verify_outputs=verify).status == "running"
        assert second.reconcile_once(spec, verify_outputs=verify).status == "completed"
        assert scheduler.submit_count == 1
