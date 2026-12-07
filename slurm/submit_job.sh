#!/bin/bash
# Single-job alternative to submit_race.sh. Run from anywhere inside the checkout.
# Usage: bash slurm/submit_job.sh [a100|h200] [Hydra overrides...]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
gpu=${1:-a100}
if (( $# )); then shift; fi
case "$gpu" in
  a100|h200) ;;
  *) echo 'GPU must be a100 or h200' >&2; exit 2 ;;
esac
command -v sbatch >/dev/null || { echo 'sbatch is only available on Explorer' >&2; exit 1; }
mkdir -p slurm/logs
# CLI options override the template's default A100 request.
sbatch --parsable --gres="gpu:$gpu:1" slurm/detect.sbatch "$@"
