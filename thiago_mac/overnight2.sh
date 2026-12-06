#!/bin/bash
# Second overnight batch: controlled variations, each changes one thing vs the previous run.
# Waits for overnight.sh to finish (shares the GPU). Launch with:
#   nohup caffeinate -dimsu ./overnight2.sh > runs/overnight2.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
STEPS=400
DEADLINE=0645   # don't start a new run after this time (HHMM), so everything ends by ~8 AM

while pgrep -f overnight.sh >/dev/null; do sleep 60; done
echo "=== [$(date '+%F %T')] overnight.sh finished, starting batch 2"

run() {  # run <name> <extra train args...>
  local name=$1; shift; local R=runs/$name
  if [[ $(date +%H%M) > $DEADLINE && $(date +%H%M) < 1200 ]]; then echo "=== SKIP $name (past deadline)"; return; fi
  echo "=== [$(date '+%F %T')] START $name: $*"
  if python baseline.py train --steps $STEPS --output $R "$@" > runs/$name.train.log 2>&1; then
    python baseline.py predict --adapter $R/adapter --data validation.csv --output $R/val.csv > runs/$name.eval.log 2>&1
    echo "=== [$(date '+%F %T')] DONE $name"; grep -E "^(all|easy|medium|hard)" runs/$name.eval.log
  else
    echo "=== [$(date '+%F %T')] FAILED $name (see runs/$name.train.log)"; tail -5 runs/$name.train.log
  fi
}

run A_steps_lr1e-4          --prompt steps --lr 1e-4
run B_A+medhard             --prompt steps --lr 1e-4 --difficulties medium,hard
run C_B+partial             --prompt steps --lr 1e-4 --difficulties medium,hard --reward partial
run D_B+G8                  --prompt steps --lr 1e-4 --difficulties medium,hard --num-gen 8
run E_B+partial+attn_r7     --prompt steps --lr 1e-4 --difficulties medium,hard --reward partial --targets attn --rank 7

echo "=== [$(date '+%F %T')] ALL DONE"
