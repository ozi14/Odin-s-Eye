#!/bin/bash
# CPU-only visualization; submit from the repository root after mkdir -p slurm/logs.
#SBATCH --job-name=oe-viz
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
test -x .venv/bin/python || { echo 'Run uv sync --locked first' >&2; exit 1; }
.venv/bin/python -u scripts/30_visualize.py "$@"
