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
if [[ ! -x .venv/bin/python ]]; then
  echo 'Environment missing. Run bash slurm/setup_explorer.sh inside a compute-node job first.' >&2
  echo 'See slurm/README.md; do not install dependencies on the Explorer login node.' >&2
  exit 1
fi
.venv/bin/python -u scripts/30_visualize.py "$@"
