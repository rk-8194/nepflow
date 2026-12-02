"""Unit tests for the shared tracked scientific-job executor."""

from __future__ import annotations

from pathlib import Path

import pytest

from nepflow.errors import ArtifactError, SchedulerError, StateError
from nepflow.hpc.jobs import (
    AccountingResult,
    CancellationResult,
    QueueQueryResult,
    QueueStatusResult,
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
from nepflow.workflow.resubmission import SelfResubmitExit

FIXTURE_ROOT = Path(__file__).parents[2] / "fixtures" / "job_library"


class FakeScheduler:
    """Small scheduler double with explicit queue/accounting evidence."""

    def __init__(
        self,
        states: list[SchedulerJobState],
        *,
        crash_after_submit: bool = False,
    ) -> None:
        self.states = list(states)
        self.crash_after_submit = crash_after_submit
        self.submit_calls: list[dict[str, object]] = []
        self.reconcile_calls: list[str] = []
        self.find_calls: list[str] = []
        self.next_job_id = 101

    def submit_script(self, script_path, **kwargs) -> SubmissionResult:
        self.submit_calls.append({"script_path": Path(script_path), **kwargs})
        job_id = str(self.next_job_id)
        self.next_job_id += 1
        attempt_directory = Path(kwargs["cwd"])
        (attempt_directory / "out.xyz").write_bytes(b"fixture-output")
        if self.crash_after_submit:
            raise SchedulerError("submission response lost", kind="transport")
        return SubmissionResult(
            job_id=job_id,
            stdout=f"Submitted batch job {job_id}\n",
            stderr="",
            command=("sbatch", str(script_path)),
        )

    def reconcile(self, job_id: str, **_kwargs) -> ReconciledJobResult:
        self.reconcile_calls.append(job_id)
        state = self.states.pop(0) if self.states else SchedulerJobState.RUNNING
        return ReconciledJobResult(
            job_id=job_id,
            job=SlurmJobRecord(
                job_id=job_id,
                name="fixture",
                state=state,
                exit_code=0 if state is SchedulerJobState.COMPLETED else None,
            ),
            source="fake",
        )

    def find_job_by_name(self, job_name: str, **_kwargs) -> SlurmJobRecord | None:
        self.find_calls.append(job_name)
        return None

    def cancel(self, job_id: str, **_kwargs) -> CancellationResult:
        return CancellationResult(job_id, "", "", ("scancel", job_id))

    def queue_status(self, job_id: str, **_kwargs) -> QueueStatusResult:
        return QueueStatusResult(job_id, None)

    def accounting_status(self, job_id: str, **_kwargs) -> AccountingResult:
        return AccountingResult(job_id, None)

    def list_active_jobs(self, **_kwargs) -> QueueQueryResult:
        return QueueQueryResult(())


def _materialized(tmp_path: Path, key: JobKey) -> object:
    registry = JobRegistry(FIXTURE_ROOT)
    if key.engine == "gpumd":
        structure = tmp_path / "model.xyz"
        potential = tmp_path / "nep.txt"
        structure.write_bytes(b"structure")
        potential.write_bytes(b"potential")
        inputs = (
            JobInputBinding("structure", structure, sha256_bytes(structure.read_bytes())),
            JobInputBinding("potential", potential, sha256_bytes(potential.read_bytes())),
        )
        parameters = {"model_name": "nep.txt", "temperature": 300.0}
    else:
        dataset = tmp_path / "data.csv"
        metadata = tmp_path / "meta.json"
        dataset.write_bytes(b"x,y\n1,2\n")
        metadata.write_bytes(b"{}")
        inputs = (
            JobInputBinding("dataset", dataset, sha256_bytes(dataset.read_bytes())),
            JobInputBinding("metadata", metadata, sha256_bytes(metadata.read_bytes())),
        )
        parameters = {"scale": 2, "verbose": False}
    return materialize_job(
        JobRequest(
            key=key,
            working_directory=tmp_path / "job",
            parameters=parameters,
            inputs=inputs,
            backend_identity="fixture-backend/1",
        ),
        registry=registry,
    )


def _spec(
    job,
    command: tuple[str, ...] = ("fixture-engine", "--input", "run.in"),
) -> ScientificExecutionSpec:
    return ScientificExecutionSpec(
        job=job,
        command=command,
        resources=JobResources(nodes=1, mpi_ranks=1),
        site_prologue=(),
        max_attempts=2,
    )


def _verifier(job, attempt_directory: Path) -> ScientificJobEvidence:
    output = attempt_directory / job.expected_outputs[0].relative_path
    if not output.is_file():
        raise ArtifactError(f"missing output: {output}")
    return ScientificJobEvidence(
        output_sha256={job.expected_outputs[0].name: sha256_file(output)},
        metadata={"verified": True},
    )


def test_pending_running_completed_has_one_submission_and_verified_evidence(tmp_path: Path) -> None:
    job = _materialized(tmp_path, JobKey("gpumd", "static_prediction", "v1"))
    scheduler = FakeScheduler(
        [SchedulerJobState.PENDING, SchedulerJobState.RUNNING, SchedulerJobState.COMPLETED]
    )
    with StateStore(tmp_path / "state.db") as store:
        executor = TrackedScientificJobExecutor(scheduler=scheduler, state_store=store)
        spec = _spec(job)
        first = executor.reconcile_once(spec, verify_outputs=_verifier)
        assert first.status == "submitted"
        assert executor.reconcile_once(spec, verify_outputs=_verifier).status == "submitted"
        assert executor.reconcile_once(spec, verify_outputs=_verifier).status == "running"
        completed = executor.reconcile_once(spec, verify_outputs=_verifier)
        assert completed.status == "completed"
        assert completed.evidence is not None
        assert len(scheduler.submit_calls) == 1
        assert len(store.list_events(entity_type="scientific_job_attempt")) == 4


def test_changed_manifest_is_rejected_before_active_reconciliation(tmp_path: Path) -> None:
    job = _materialized(tmp_path, JobKey("gpumd", "static_prediction", "v1"))
    scheduler = FakeScheduler([SchedulerJobState.RUNNING])
    with StateStore(tmp_path / "state.db") as store:
        executor = TrackedScientificJobExecutor(scheduler=scheduler, state_store=store)
        spec = _spec(job)
        executor.reconcile_once(spec, verify_outputs=_verifier)
        job.manifest_path.write_text("{}", encoding="utf-8")
        with pytest.raises(StateError):
            executor.reconcile_once(spec, verify_outputs=_verifier)


def test_failed_output_is_not_completed_and_retry_uses_new_directory(tmp_path: Path) -> None:
    job = _materialized(tmp_path, JobKey("gpumd", "static_prediction", "v1"))
    scheduler = FakeScheduler([SchedulerJobState.FAILED, SchedulerJobState.COMPLETED])
    with StateStore(tmp_path / "state.db") as store:
        executor = TrackedScientificJobExecutor(scheduler=scheduler, state_store=store)
        spec = _spec(job)
        failed = executor.reconcile_once(spec, verify_outputs=_verifier)
        assert failed.status == "retryable_failed"
        completed = executor.reconcile_once(spec, verify_outputs=_verifier)
        assert completed.status == "submitted"
        assert scheduler.submit_calls[0]["cwd"] != scheduler.submit_calls[1]["cwd"]


def test_driver_definition_uses_the_same_executor_api(tmp_path: Path) -> None:
    job = _materialized(tmp_path, JobKey("toy", "python_driver", "v1"))
    scheduler = FakeScheduler([SchedulerJobState.COMPLETED])
    with StateStore(tmp_path / "state.db") as store:
        executor = TrackedScientificJobExecutor(scheduler=scheduler, state_store=store)
        result = executor.reconcile_once(
            _spec(job, ("python", "driver.py", "--config", "driver_config.txt")),
            verify_outputs=_verifier,
        )
        assert result.status == "submitted"
        assert scheduler.submit_calls[0]["cwd"] == tmp_path / "job" / "attempts" / "attempt_0001"


def test_submission_window_without_active_job_is_uncertain_and_not_resubmitted(
    tmp_path: Path,
) -> None:
    job = _materialized(tmp_path, JobKey("gpumd", "static_prediction", "v1"))
    scheduler = FakeScheduler([], crash_after_submit=True)
    with StateStore(tmp_path / "state.db") as store:
        executor = TrackedScientificJobExecutor(scheduler=scheduler, state_store=store)
        spec = _spec(job)
        with pytest.raises(SchedulerError):
            executor.reconcile_once(spec, verify_outputs=_verifier)
        with pytest.raises(StateError, match="submission_result_unavailable"):
            executor.reconcile_once(spec, verify_outputs=_verifier)
        assert len(scheduler.submit_calls) == 1


def test_zero_polling_interval_detects_unchanged_scheduler(tmp_path: Path) -> None:
    job = _materialized(tmp_path, JobKey("gpumd", "static_prediction", "v1"))
    scheduler = FakeScheduler([SchedulerJobState.PENDING, SchedulerJobState.PENDING])
    with StateStore(tmp_path / "state.db") as store:
        executor = TrackedScientificJobExecutor(scheduler=scheduler, state_store=store)
        with pytest.raises(StateError, match="no progress"):
            executor.reconcile_until_terminal(
                [_spec(job)],
                verifiers={job.job_run_id: _verifier},
                max_concurrent=1,
                poll_interval_seconds=0,
                slurm_deadline=None,
            )


def test_deadline_requests_launcher_turnover_without_cancelling_worker(tmp_path: Path) -> None:
    job = _materialized(tmp_path, JobKey("gpumd", "static_prediction", "v1"))
    scheduler = FakeScheduler([SchedulerJobState.PENDING])
    with StateStore(tmp_path / "state.db") as store:
        executor = TrackedScientificJobExecutor(scheduler=scheduler, state_store=store)
        with pytest.raises(SelfResubmitExit):
            executor.reconcile_until_terminal(
                [_spec(job)],
                verifiers={job.job_run_id: _verifier},
                max_concurrent=1,
                poll_interval_seconds=10,
                slurm_deadline=0,
                clock=lambda: 0,
                sleeper=lambda _seconds: None,
            )
        assert scheduler.submit_calls == []
