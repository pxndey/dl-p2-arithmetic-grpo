#!/bin/bash
#SBATCH --job-name=p2-hpc-nb
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#
# Executes hpc_quick.ipynb (one training run; default) or, with NOTEBOOK=hpc_pipeline, the full comparison notebook,
# from top to bottom as a batch job. The result, with all printed output and plots, is saved as <name>_executed.ipynb. Steps that already finished (in a Jupyter session or an earlier job)
# are skipped, so the job can be resubmitted after a timeout.
#
# Submit from the thiago_mac/ folder, with YOUR Slurm account (list them with `my_slurm_accounts`):
#     mkdir -p logs
#     sbatch --account=<your_account> --partition=<gpu_partition> run_hpc_notebook.sbatch
#
# Environment: the same Singularity overlay + conda environment as the Jupyter sessions. Override the defaults
# below on the command line if yours differ, e.g.  OVERLAY=/scratch/$USER/x.ext3 CONDA_ENV=base sbatch ...
# Set USE_CONTAINER=0 to run with whatever `python` / `jupyter` is active when you submit (e.g. a plain conda env).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
NB=${NOTEBOOK:-hpc_quick}     # hpc_quick (one training) or hpc_pipeline (all comparisons)
[ -f "$NB.ipynb" ] || { echo "Submit this job from the thiago_mac/ folder."; exit 1; }

export OVERLAY=${OVERLAY:-/scratch/$USER/deep_learning/overlay-15GB-500K.ext3}
export IMAGE=${IMAGE:-/share/apps/images/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif}
export CONDA_ENV=${CONDA_ENV:-dl}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export TOKENIZERS_PARALLELISM=false SKIP_PIP=1 PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" logs
nvidia-smi || true

# The kernel is described by a kernel.json written to a temporary folder (JUPYTER_PATH), pointing at this python.
# `python -m ipykernel install` is not used: inside the overlay it fails copying its resource files (Permission denied).
# --allow-errors is NOT set: the job stops at the first failing cell and the error is in the .err log.
export NB
read -r -d '' CMD <<'EOS' || true
set -e
KDIR=$(mktemp -d)
mkdir -p "$KDIR/kernels/p2-hpc-job"
python -c 'import json, sys; json.dump({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"], "display_name": "p2-hpc-job", "language": "python"}, open(sys.argv[1], "w"))' "$KDIR/kernels/p2-hpc-job/kernel.json"
export JUPYTER_PATH="$KDIR"
python -m nbconvert --to notebook --execute "$NB.ipynb" --output "${NB}_executed.ipynb" --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=p2-hpc-job
EOS

if [ "${USE_CONTAINER:-1}" = "1" ]; then
    [ -f "$OVERLAY" ] || { echo "Overlay not found: $OVERLAY (set OVERLAY=... or USE_CONTAINER=0)"; exit 1; }
    singularity exec --nv --overlay "$OVERLAY:ro" "$IMAGE" /bin/bash -c "source /ext3/miniforge3/bin/activate $CONDA_ENV; $CMD"
else
    /bin/bash -c "$CMD"
fi
echo "Done. Open ${NB}_executed.ipynb for the tables, plots and the path of the submission file."
