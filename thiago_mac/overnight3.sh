#!/bin/bash
# Overnight 3 (2026-12-06):
#   1. Longer focused GRPO (600 steps, a*b±c 2x2 form) on top of the current best (SFT->GRPO, Kaggle 0.90); full train.csv.
#      Checkpoint every 100 steps, each scored on validation (held-out is part of train.csv here, so not used).
#   2. Seed repeats of the held-out comparison D' vs D'->H2' (seeds 43, 44; seed 42 already in runs/heldout).
#      Trained on train_split.csv, scored on validation + heldout.
#   3. Run D recipe re-trained with the prompt-truncation bug fixed (--max-prompt-len 256), full train.csv.
# Launch with:  nohup caffeinate -dimsu ./overnight3.sh > runs/overnight3.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
FORM='\d\d \* \d\d [-+] \d+'
O=runs/overnight3; mkdir -p $O
val() {  # val <adapter> <out-prefix>
  python baseline.py predict --adapter $1 --prompt steps --data validation.csv --output $2.val.csv > $2.val.log 2>&1
  python eval_forms.py $2.val.csv
}

echo "=== [$(date '+%F %T')] 1. focused GRPO 600 steps on top of SFT->GRPO"
R=$O/best_focus600
if python baseline.py train --init-adapter runs/sft/sft_then_grpo/adapter --prompt steps --lr 5e-5 --difficulties hard --expr-regex "$FORM" \
     --num-gen 8 --max-prompt-len 256 --steps 600 --save-every 100 --output $R > $R.train.log 2>&1; then
  for CK in $(ls -d $R/checkpoint-* | sort -t- -k2 -n); do echo "--- step ${CK##*-}"; val $CK $CK/eval; done
else echo "=== FAILED (see $R.train.log)"; tail -5 $R.train.log; fi

echo "=== [$(date '+%F %T')] 2. seed repeats of D' vs H2' (train_split, scored on validation + heldout)"
for S in 43 44; do
  D=$O/Dp_s$S; H=$O/H2p_s$S
  echo "=== [$(date '+%F %T')] seed $S: D'"
  python baseline.py train --data train_split.csv --seed $S --prompt steps --lr 1e-4 --difficulties medium,hard --num-gen 8 --max-prompt-len 256 \
    --steps 400 --output $D > $D.train.log 2>&1 || { echo "=== FAILED (see $D.train.log)"; tail -5 $D.train.log; continue; }
  python baseline.py predict --adapter $D/adapter --data validation.csv --output $D.val.csv > $D.val.log 2>&1
  python baseline.py predict --adapter $D/adapter --data heldout.csv --output $D.heldout.csv > $D.heldout.log 2>&1
  echo "--- D' seed $S"; python eval_forms.py $D.val.csv $D.heldout.csv --combine
  echo "=== [$(date '+%F %T')] seed $S: H2' on top"
  python baseline.py train --data train_split.csv --seed $S --init-adapter $D/adapter --prompt steps --lr 5e-5 --difficulties hard --expr-regex "$FORM" \
    --num-gen 8 --max-prompt-len 256 --steps 300 --output $H > $H.train.log 2>&1 || { echo "=== FAILED (see $H.train.log)"; tail -5 $H.train.log; continue; }
  python baseline.py predict --adapter $H/adapter --data validation.csv --output $H.val.csv > $H.val.log 2>&1
  python baseline.py predict --adapter $H/adapter --data heldout.csv --output $H.heldout.csv > $H.heldout.log 2>&1
  echo "--- H2' seed $S"; python eval_forms.py $H.val.csv $H.heldout.csv --combine
done

echo "=== [$(date '+%F %T')] 3. run D recipe with full prompt (max-prompt-len 256)"
R=$O/D_fixed
if python baseline.py train --prompt steps --lr 1e-4 --difficulties medium,hard --num-gen 8 --max-prompt-len 256 --steps 400 --output $R > $R.train.log 2>&1; then
  val $R/adapter $R
else echo "=== FAILED (see $R.train.log)"; tail -5 $R.train.log; fi
echo "=== [$(date '+%F %T')] ALL DONE"
