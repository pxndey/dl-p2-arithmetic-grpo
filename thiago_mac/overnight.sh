#!/bin/bash
# Overnight pipeline on Apple Silicon (MPS). Launch with:
#   nohup caffeinate -dimsu ./overnight.sh > runs/overnight.log 2>&1 &
# Each stage logs to its own file under runs/; a failed stage does not stop later ones.
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
mkdir -p runs

stage() {  # stage <name> <cmd...>
  local name=$1; shift
  echo "=== [$(date '+%F %T')] START $name: $*"
  "$@" > "runs/$name.log" 2>&1 && echo "=== [$(date '+%F %T')] OK $name" || echo "=== [$(date '+%F %T')] FAILED $name (see runs/$name.log)"
  tail -6 "runs/$name.log"
}

# 1. Frozen base model on validation (64 and 128 tokens)
stage base_val64  python baseline.py predict --data validation.csv --max-tokens 64 --output runs/base/val_64.csv
stage base_val128 python baseline.py predict --data validation.csv --output runs/base/val_128.csv

# 2. Supplied GRPO baseline (150 steps, 64 tokens) + eval
R=runs/baseline_s150_t64
stage train_baseline python baseline.py train --steps 150 --max-tokens 64 --output $R
stage eval_baseline  python baseline.py predict --adapter $R/adapter --data validation.csv --max-tokens 64 --output $R/val.csv

# 3. Longer run (1000 steps, 128 tokens) + eval + test submission
R=runs/long_s1000_t128
stage train_long  python baseline.py train --steps 1000 --output $R
stage eval_long   python baseline.py predict --adapter $R/adapter --data validation.csv --output $R/val.csv
stage submit_long python baseline.py predict --adapter $R/adapter --data test.csv --output $R/submission.csv

echo "=== [$(date '+%F %T')] ALL DONE"
