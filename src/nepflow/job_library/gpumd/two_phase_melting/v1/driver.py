"""Runnable GPUMD two-phase melting worker for one tracked allocation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nepflow.mlip.gpumd.melting import (
    _load_materialized_job,
    load_melting_protocol,
    run_two_phase_melting,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the NEPFlow GPUMD two-phase melting driver")
    parser.add_argument("--job-working-directory", required=True, type=Path)
    parser.add_argument("--attempt-directory", required=True, type=Path)
    parser.add_argument("--job-run-id", required=True)
    parser.add_argument("--model-run-id", required=True)
    parser.add_argument("--gpumd-command-json", required=True)
    parser.add_argument("--checkpoint-path", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        command = json.loads(args.gpumd_command_json)
        if not isinstance(command, list) or not command or not all(
            isinstance(token, str) and token.strip() for token in command
        ):
            raise ValueError("GPUMD command must be a nonempty string array")
        job = _load_materialized_job(args.job_working_directory)
        if job.job_run_id != args.job_run_id or job.model_run_id != args.model_run_id:
            raise ValueError("driver arguments do not match the materialized job identity")
        protocol = load_melting_protocol(job)
        run_two_phase_melting(
            job,
            args.attempt_directory,
            protocol,
            gpumd_command=tuple(command),
            checkpoint_path=args.checkpoint_path,
        )
        return 0
    except Exception as exc:
        print(f"two-phase melting driver failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
