#!/bin/bash
# TA-approved approach (2026-12-06): SFT on code-generated step-by-step traces of the training questions ('tens' format:
# 2-digit x 2-digit products split into tens and units), then GRPO with the per-step reward (reward.py step_reward).
# Two branches run in parallel (SFT on CPU: Apple MPS gives corrupted SFT gradients; GRPO on MPS):
#   H: trained on train_split.csv from runs/heldout/SFTp_GRPO -> scored on validation + heldout (honest comparison)
#   F: trained on train.csv from runs/sft/sft_then_grpo (current Kaggle 0.90 model) -> scored on validation (submission candidate)
# Launch with:  nohup caffeinate -dimsu ./trace_pipeline.sh > runs/trace_pipeline.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
O=runs/traces; mkdir -p $O
score() {  # score <name> <adapter> <heldout yes/no>
  python baseline.py predict --adapter $2 --prompt tens --data validation.csv --output $O/$1.val.csv > $O/$1.val.log 2>&1
  if [ "$3" = yes ]; then
    python baseline.py predict --adapter $2 --prompt tens --data heldout.csv --output $O/$1.heldout.csv > $O/$1.heldout.log 2>&1
    python eval_forms.py $O/$1.val.csv $O/$1.heldout.csv --combine
  else python eval_forms.py $O/$1.val.csv; fi
}
branch() {  # branch <tag> <data> <traces> <init adapter> <heldout yes/no>
  local T=$1
  echo "=== [$(date '+%F %T')] $T: SFT on traces (CPU)"
  python sft.py train --device cpu --adapter $4 --samples $3 --prompt tens --lr 1e-4 --epochs 2 --output $O/${T}_sft > $O/${T}_sft.train.log 2>&1 \
    || { echo "=== $T SFT FAILED"; tail -5 $O/${T}_sft.train.log; return; }
  echo "--- [$(date '+%F %T')] $T SFT only"; score ${T}_sft $O/${T}_sft/adapter $5
  echo "=== [$(date '+%F %T')] $T: GRPO with step reward on top"
  local R=$O/${T}_sft_grpo
  python baseline.py train --data $2 --init-adapter $O/${T}_sft/adapter --prompt tens --reward step --lr 5e-5 --difficulties medium,hard \
    --num-gen 8 --max-prompt-len 256 --steps 300 --save-every 100 --output $R > $R.train.log 2>&1 \
    || { echo "=== $T GRPO FAILED"; tail -5 $R.train.log; return; }
  for CK in $(ls -d $R/checkpoint-* | sort -t- -k2 -n); do echo "--- [$(date '+%F %T')] $T SFT+GRPO step ${CK##*-}"; score ${T}_grpo_${CK##*-} $CK $5; done
}
branch H train_split.csv $O/train_split.jsonl runs/heldout/SFTp_GRPO/adapter yes > $O/branch_H.log 2>&1 &
branch F train.csv       $O/train.jsonl       runs/sft/sft_then_grpo/adapter   no  > $O/branch_F.log 2>&1 &
wait
cat $O/branch_H.log $O/branch_F.log
echo "=== [$(date '+%F %T')] ALL DONE"
