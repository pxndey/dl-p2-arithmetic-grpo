#!/bin/bash
# Retrain the main recipes on train_split.csv (1600 rows) and score on validation.csv + heldout.csv (200 held-out
# training questions, 100 of them a*b±c 2x2). Launch with:
#   nohup caffeinate -dimsu ./heldout_pipeline.sh > runs/heldout_pipeline.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
O=runs/heldout; FORM='\d\d \* \d\d [-+] \d+'; mkdir -p $O
fail() { echo "=== FAILED: $1"; tail -5 "$2"; exit 1; }
score() {  # score <name> <adapter>
  python baseline.py predict --adapter $2 --data validation.csv --output $O/$1.val.csv > $O/$1.val.log 2>&1
  python baseline.py predict --adapter $2 --data heldout.csv   --output $O/$1.heldout.csv > $O/$1.heldout.log 2>&1
  echo "--- $1"; python eval_forms.py $O/$1.val.csv $O/$1.heldout.csv --combine
}
echo "=== [$(date '+%F %T')] D': run-D recipe on train_split"
python baseline.py train --data train_split.csv --prompt steps --lr 1e-4 --difficulties medium,hard --num-gen 8 --max-prompt-len 256 \
  --steps 400 --output $O/Dp > $O/Dp.train.log 2>&1 || fail Dp $O/Dp.train.log
score Dp $O/Dp/adapter

echo "=== [$(date '+%F %T')] H2': focused GRPO on top of D'"
python baseline.py train --data train_split.csv --init-adapter $O/Dp/adapter --prompt steps --lr 5e-5 --difficulties hard --expr-regex "$FORM" \
  --num-gen 8 --max-prompt-len 256 --steps 300 --output $O/H2p > $O/H2p.train.log 2>&1 || fail H2p $O/H2p.train.log
score H2p $O/H2p/adapter

echo "=== [$(date '+%F %T')] SFT': rejection-sampling SFT on top of D' (CPU), then GRPO"
python sft.py sample --adapter $O/Dp/adapter --data train_split.csv --output $O/sft_samples.jsonl > $O/sft_sample.log 2>&1 || fail sample $O/sft_sample.log
tail -1 $O/sft_sample.log
python sft.py train --device cpu --adapter $O/Dp/adapter --samples $O/sft_samples.jsonl --output $O/SFTp > $O/SFTp.train.log 2>&1 || fail SFTp $O/SFTp.train.log
score SFTp $O/SFTp/adapter
python baseline.py train --data train_split.csv --init-adapter $O/SFTp/adapter --prompt steps --lr 5e-5 --difficulties hard --expr-regex "$FORM" \
  --num-gen 8 --max-prompt-len 256 --steps 300 --output $O/SFTp_GRPO > $O/SFTp_GRPO.train.log 2>&1 || fail SFTp_GRPO $O/SFTp_GRPO.train.log
score SFTp_GRPO $O/SFTp_GRPO/adapter
echo "=== [$(date '+%F %T')] ALL DONE"
