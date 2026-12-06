#!/bin/bash
# Stage 2b: rerun of stage 2 with --max-prompt-len 256 (G1/G3 had the question truncated away).
# (90% of run D's validation errors). Continues from run D's adapter. Runs after sweep_lr.sh.
#   G1  split prompt, lr 5e-5   (prompt that breaks up the multiplication + focused data)
#   G2  steps prompt, lr 5e-5   (same data, D's prompt -> isolates the prompt's effect)
#   G3  split prompt, lr 1e-4   (learning-rate check)
# Launch with:  nohup caffeinate -dimsu ./stage2_form.sh > runs/stage2_form.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
INIT="runs/D_B+G8/adapter"
FORM='\d\d \* \d\d [-+] \d+'

mkdir -p runs/stage2


run() {  # run <name> <prompt> <lr>
  local R=runs/stage2/$1
  echo "=== [$(date '+%F %T')] TRAIN $1 (prompt=$2 lr=$3)"
  if ! python baseline.py train --init-adapter "$INIT" --prompt $2 --lr $3 --difficulties hard --expr-regex "$FORM" \
       --num-gen 8 --max-prompt-len 256 --steps 300 --save-every 100 --output $R > $R.train.log 2>&1; then
    echo "=== FAILED (see $R.train.log)"; tail -5 $R.train.log; return
  fi
  for CK in $(ls -d $R/checkpoint-* | sort -t- -k2 -n); do
    python baseline.py predict --adapter $CK --prompt $2 --data validation.csv --output $CK/val.csv > $CK/eval.log 2>&1
    python eval_forms.py $CK/val.csv
  done
}
run H1_split_lr5e-5_fullprompt split 5e-5
run H2_steps_lr5e-5_fullprompt steps 5e-5
echo "=== [$(date '+%F %T')] ALL DONE"
