"""Stable public API for packaged, scheduler-neutral scientific jobs."""

from .materialize import materialize_job, render_job_template, verify_materialized_job
from .models import (
    JobDefinition,
    JobFileSpec,
    JobInputBinding,
    JobKey,
    JobParameterSpec,
    JobRequest,
    MaterializedJob,
)
from .registry import JobRegistry

__all__ = [
    "JobDefinition",
    "JobFileSpec",
    "JobInputBinding",
    "JobKey",
    "JobParameterSpec",
    "JobRegistry",
    "JobRequest",
    "MaterializedJob",
    "materialize_job",
    "render_job_template",
    "verify_materialized_job",
]
