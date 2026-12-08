"""Submission argument and race control checks without contacting a real scheduler."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("gpu", ["a100", "h200"])
def test_single_submission_requests_supported_gpu_and_preserves_overrides(tmp_path, gpu):
    scheduler = tmp_path / "sbatch"
    scheduler.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    scheduler.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "slurm/submit_job.sh"),
            gpu,
            "max_frames=32",
            "data.sequences=[MOT20-01]",
        ],
        env=os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "--parsable",
        f"--gres=gpu:{gpu}:1",
        "slurm/detect.sbatch",
        "max_frames=32",
        "data.sequences=[MOT20-01]",
    ]


def test_single_submission_rejects_unsupported_gpu():
    result = subprocess.run(
        ["bash", str(ROOT / "slurm/submit_job.sh"), "p100"], capture_output=True, text=True
    )
    assert result.returncode == 2


def test_one_job_race_does_not_exit_before_work(tmp_path):
    (tmp_path / "jobs").write_text("123\n")
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; source "$1"; echo continued',
            "test",
            str(ROOT / "slurm/race.sh"),
        ],
        env=os.environ | {"RACE_DIR": str(tmp_path), "SLURM_JOB_ID": "123"},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0 and "continued" in result.stdout
    assert (tmp_path / "winner/job").read_text().strip() == "123"


def test_losing_race_does_not_run_payload(tmp_path):
    (tmp_path / "winner").mkdir()
    (tmp_path / "winner/job").write_text("123\n")
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; source "$1"; echo payload',
            "test",
            str(ROOT / "slurm/race.sh"),
        ],
        env=os.environ | {"RACE_DIR": str(tmp_path), "SLURM_JOB_ID": "456"},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0 and "payload" not in result.stdout


@pytest.mark.parametrize("script", ["detect.sbatch", "visualize.sbatch"])
def test_missing_environment_points_to_compute_node_setup(tmp_path, script):
    (tmp_path / "slurm").mkdir()
    (tmp_path / "slurm/race.sh").write_text((ROOT / "slurm/race.sh").read_text())
    gpu_info = tmp_path / "nvidia-smi"
    gpu_info.write_text("#!/bin/bash\nexit 0\n")
    gpu_info.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "slurm" / script)],
        env=os.environ
        | {
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "SLURM_SUBMIT_DIR": str(tmp_path),
            "SLURM_JOB_ID": "123",
            "RACE_DIR": "",
            "SLURM_JOB_PARTITION": "gpu",
        },
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 1
    assert "bash slurm/setup_explorer.sh" in result.stderr
    assert "compute-node job" in result.stderr
    assert "Run uv sync --locked on the login node first" not in result.stderr
