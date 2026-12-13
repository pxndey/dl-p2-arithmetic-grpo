#!/bin/bash
#SBATCH --job-name=p2_trials
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/YOUR_NETID/deep_learning/slurm_logs/p2_trials_%j.out
#SBATCH --error=/scratch/YOUR_NETID/deep_learning/slurm_logs/p2_trials_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL
#
# Runs run_trials.py (four trials, then the best one retrained on all of train.csv; about 1 h 45 min on an A100).
# Everything it prints, including the result tables, goes to the .out log. Finished steps are skipped, so a requeued
# or resubmitted job continues where the last one stopped.
#
# Submit (from anywhere):
#     sbatch /scratch/YOUR_NETID/deep_learning/dl-p2-arithmetic-grpo/thiago_mac/run_hpc_trials.sbatch
# Options for run_trials.py go in ARGS, e.g.:   ARGS="--trials tens_e5x3,rev_e5x3" sbatch .../run_hpc_trials.sbatch
# Follow the progress:   tail -f /scratch/YOUR_NETID/deep_learning/slurm_logs/p2_trials_<jobid>.out
#
# Environment: the same Singularity overlay + conda environment as the Jupyter sessions. Override on the command line
# if yours differ, e.g.  OVERLAY=/scratch/$USER/x.ext3 CONDA_ENV=base sbatch ...   USE_CONTAINER=0 uses the active python.

set -euo pipefail
WORKDIR=${WORKDIR:-/scratch/YOUR_NETID/deep_learning/dl-p2-arithmetic-grpo/thiago_mac}
cd "$WORKDIR"
[ -f run_trials.py ] || { echo "run_trials.py not found in $WORKDIR"; exit 1; }

export OVERLAY=${OVERLAY:-/scratch/$USER/deep_learning/overlay-15GB-500K.ext3}
export IMAGE=${IMAGE:-/share/apps/images/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif}
export CONDA_ENV=${CONDA_ENV:-dl}
# Model cache: the default Hugging Face location (what the Jupyter runs used) unless HF_HOME is set or this folder exists.
if [ -z "${HF_HOME:-}" ] && [ -d "/scratch/$USER/hf_cache" ]; then export HF_HOME=/scratch/$USER/hf_cache; fi
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "Job ${SLURM_JOB_ID:-local} on $(hostname), started $(date)"
nvidia-smi || true

CMD="python -u run_trials.py ${ARGS:-}"

if [ "${USE_CONTAINER:-1}" = "1" ]; then
    [ -f "$OVERLAY" ] || { echo "Overlay not found: $OVERLAY (set OVERLAY=... or USE_CONTAINER=0)"; exit 1; }
    singularity exec --nv --overlay "$OVERLAY:ro" "$IMAGE" /bin/bash -c "source /ext3/miniforge3/bin/activate $CONDA_ENV; $CMD"
else
    /bin/bash -c "$CMD"
fi
echo "Finished $(date)."
