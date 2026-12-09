"""CLI entry point for the bounded automatic GPUMD melting driver."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nepflow.mlip.gpumd.melting import _load_materialized_job
from nepflow.mlip.gpumd.melting_auto import AUTO_MELTING_KEY, run_automatic_melting


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one automatic GPUMD melting job")
    parser.add_argument("--job-working-directory", type=Path, required=True)
    parser.add_argument("--attempt-directory", type=Path, required=True)
    parser.add_argument("--job-run-id", required=True)
    parser.add_argument("--model-run-id", required=True)
    parser.add_argument("--gpumd-command-json", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        command = json.loads(args.gpumd_command_json)
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(token, str) or not token.strip() for token in command)
        ):
            raise ValueError("GPUMD command must be a nonempty JSON argv list")
        job = _load_materialized_job(
            args.job_working_directory,
            expected_key=AUTO_MELTING_KEY,
        )
        if job.job_run_id != args.job_run_id or job.model_run_id != args.model_run_id:
            raise ValueError("driver arguments do not match materialized job identity")
        run_automatic_melting(
            job,
            args.attempt_directory.resolve(),
            gpumd_command=tuple(command),
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - the worker must return a nonzero status.
        print(f"automatic melting driver failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
