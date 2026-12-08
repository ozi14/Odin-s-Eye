# Explorer HPC jobs

Everything heavy (detection now, training later) runs on Explorer; development stays on the Mac.
The same code runs on every GPU type: `device: auto` picks `cuda:0`, fp16 is used on CUDA.

## One-time setup (compute node)

Use the login node to request an allocation, not to install dependencies or import PyTorch.
Its memory limit can SIGKILL the filterpy build and `import torch`. Once the allocation opens
a shell on a GPU compute node, run setup there:

```bash
ssh northeastern
srun --partition=gpu --gres=gpu:a100:1 --pty bash
# The following runs inside the allocated compute-node shell:
bash <(curl -fsSL https://raw.githubusercontent.com/ozi14/Odin-s-Eye/v4-phase1/slurm/setup_explorer.sh)
```
`setup_explorer.sh` installs uv, clones the repo to `/scratch/$USER/odins-eye`, runs `uv sync`,
and downloads MOT20 there. If you already have a checkout, run `bash slurm/setup_explorer.sh`
from that checkout inside the compute-node allocation instead. Release the interactive
allocation with `exit` when setup finishes. Upload the detector weights from the Mac:

```bash
cat "data/weights/yolo26m_ft1_v3_1280.pt" | ssh northeastern 'cat > /scratch/$USER/odins-eye/data/weights/yolo26m_ft1_v3_1280.pt'
```

`/scratch` is purged after inactivity: everything there must be reproducible (code from git, data
from the official site), and results are copied back to the Mac right after a run.

## Running a job: first free GPU wins (H200 or A100)

```bash
cd /scratch/$USER/odins-eye && git pull --ff-only
# If dependencies changed, sync them inside a compute-node allocation before submitting.
slurm/submit_race.sh slurm/detect.sbatch                                  # full Step 3
slurm/submit_race.sh slurm/detect.sbatch max_frames=32 data.sequences=[MOT20-01]   # smoke test
squeue -u $USER
```
`submit_race.sh` submits one copy per GPU type (`--gres=gpu:h200:1`, `--gres=gpu:a100:1`), each to
`gpu-short,gpu`; the first copy to start cancels the others. Templates target A100/H200 GPUs.
The current lock uses the CUDA 12.6 PyTorch build on Linux to match Explorer's driver (ADR-003);
do not replace it with the PyPI CUDA 13 build.

## Submit one job (no race)

Prepare the environment inside a compute-node allocation using the setup instructions above.
For later dependency updates, run `uv sync --locked` inside a compute-node allocation too.
The detector template defaults to one A100; the wrapper creates the log directory and explicitly
selects either supported target:

```bash
bash slurm/submit_job.sh a100 max_frames=32 'data.sequences=[MOT20-01]'
bash slurm/submit_job.sh h200
```

The compute job checks CUDA before starting, uses `.venv/bin/python` directly, and does not
download packages or data. Hydra overrides are passed through as separate arguments.
For direct `sbatch`, first run `mkdir -p slurm/logs`; SLURM opens the log before the script starts.
Account/QOS/partition access varies by allocation; supply any required `sbatch --account=...`
or partition override when submitting directly.

Visualization needs no GPU. Submit from the repository root:

```bash
mkdir -p slurm/logs
sbatch slurm/visualize.sbatch sequence=MOT20-01 mode=combined end=125
```

The CPU template defaults to partition `short`; override it with your allocation's CPU partition
if needed. See [the visualization guide](../docs/visualization.md) for input paths and outputs.

## Fresh setup, verification and detection in one GPU job

`slurm/step3_fresh.sbatch` runs setup, environment verification, a smoke test and full detection
on the allocated GPU node. Use it when starting from a fresh scratch directory instead of
installing anything on the login node. Follow the staging/weights instructions at the top of
that script. It expects a fresh `/scratch/$USER/odins-eye` clone target and a staging directory
at `/scratch/$USER/staging`; do not point it at an existing working checkout.

Logs: `slurm/logs/<job-name>-<jobid>.out`. Copy results back to the Mac:

```bash
rsync -av northeastern:/scratch/ucar.t/odins-eye/data/interim/detections/ data/interim/detections/
rsync -av northeastern:/scratch/ucar.t/odins-eye/experiments/ experiments/
```
