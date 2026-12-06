#!/bin/bash
# Learning-rate x steps sweep on the run-D setup (steps prompt, medium+hard, G=8).
# One 600-step run per LR, adapter saved every 100 steps; every checkpoint is evaluated on validation.
# Note: the LR decays linearly to 0 at step 600, so checkpoint-200 is not identical to a 200-step run.
# Launch with:  nohup caffeinate -dimsu ./sweep_lr.sh > runs/sweep_lr.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
STEPS=600; EVERY=100
COMMON="--prompt steps --difficulties medium,hard --num-gen 8 --steps $STEPS --save-every $EVERY"
mkdir -p runs/sweep

for LR in 2e-5 5e-5 2e-4 4e-4 1e-4; do
  R=runs/sweep/lr$LR
  echo "=== [$(date '+%F %T')] TRAIN lr=$LR"
  if ! python baseline.py train $COMMON --lr $LR --output $R > $R.train.log 2>&1; then
    echo "=== FAILED lr=$LR (see $R.train.log)"; tail -5 $R.train.log; continue
  fi
  for CK in $(ls -d $R/checkpoint-* | sort -t- -k2 -n); do
    python baseline.py predict --adapter $CK --prompt steps --data validation.csv --output $CK/val.csv > $CK/eval.log 2>&1
    echo "lr=$LR step=${CK##*-} $(grep -E '^(all|easy|medium|hard)' $CK/eval.log | cut -d' ' -f1-2 | tr '\n' ' ')"
  done
done
echo "=== [$(date '+%F %T')] ALL DONE"
