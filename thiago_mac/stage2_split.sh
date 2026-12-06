#!/bin/bash
# Stage 2: continue run D's adapter with the 'split' prompt (break up 2-digit x 2-digit multiplications),
# training on hard questions only. Runs after sweep_lr.sh. Launch with:
#   nohup caffeinate -dimsu ./stage2_split.sh > runs/stage2_split.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
INIT="runs/D_B+G8/adapter"
while pgrep -f sweep_lr.sh >/dev/null; do sleep 60; done
mkdir -p runs/stage2
show() { grep -E '^(all|easy|medium|hard)' "$1" | cut -d' ' -f1-2 | tr '\n' ' '; echo; }

# 0. Run D with the split prompt, no extra training (full validation)
python baseline.py predict --adapter "$INIT" --prompt split --data validation.csv --output runs/stage2/D_split_val.csv > runs/stage2/D_split_val.log 2>&1
echo "D + split prompt (no training): $(show runs/stage2/D_split_val.log)"

# 1. Continue training from D with the split prompt, hard only, at two learning rates
for LR in 5e-5 1e-4; do
  R=runs/stage2/F_split_hard_lr$LR
  echo "=== [$(date '+%F %T')] TRAIN $R"
  if ! python baseline.py train --init-adapter "$INIT" --prompt split --difficulties hard --num-gen 8 --lr $LR --steps 300 --save-every 100 --output $R > $R.train.log 2>&1; then
    echo "=== FAILED (see $R.train.log)"; tail -5 $R.train.log; continue
  fi
  for CK in $(ls -d $R/checkpoint-* | sort -t- -k2 -n); do
    python baseline.py predict --adapter $CK --prompt split --data validation.csv --output $CK/val.csv > $CK/eval.log 2>&1
    echo "lr=$LR step=${CK##*-}: $(show $CK/eval.log)"
  done
done
echo "=== [$(date '+%F %T')] ALL DONE"
