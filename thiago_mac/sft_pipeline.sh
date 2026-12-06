#!/bin/bash
# Rejection-sampling SFT warm start on top of run D, then GRPO on top (same settings as H2 for a fair comparison).
# Launch with:  nohup caffeinate -dimsu ./sft_pipeline.sh > runs/sft_pipeline.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
INIT="runs/D_B+G8/adapter"; OUT=runs/sft; FORM='\d\d \* \d\d [-+] \d+'
mkdir -p $OUT


echo "=== [$(date '+%F %T')] 2. SFT on those solutions"
python sft.py train --device cpu --adapter "$INIT" --samples $OUT/samples.jsonl --output $OUT/sft_only > $OUT/sft_train.log 2>&1 || { echo FAILED; tail -5 $OUT/sft_train.log; exit 1; }
grep -E "SFT examples|step .*/" $OUT/sft_train.log | tail -2
python baseline.py predict --adapter $OUT/sft_only/adapter --data validation.csv --output $OUT/sft_only/val.csv > $OUT/sft_only/eval.log 2>&1
echo -n "SFT only: "; python eval_forms.py $OUT/sft_only/val.csv

echo "=== [$(date '+%F %T')] 3. GRPO on top of SFT (H2 settings)"
R=$OUT/sft_then_grpo
python baseline.py train --init-adapter $OUT/sft_only/adapter --prompt steps --lr 5e-5 --difficulties hard --expr-regex "$FORM" \
  --num-gen 8 --max-prompt-len 256 --steps 300 --save-every 100 --output $R > $R.train.log 2>&1 || { echo FAILED; tail -5 $R.train.log; exit 1; }
for CK in $(ls -d $R/checkpoint-* | sort -t- -k2 -n); do
  python baseline.py predict --adapter $CK --prompt steps --data validation.csv --output $CK/val.csv > $CK/eval.log 2>&1
  python eval_forms.py $CK/val.csv
done
echo "=== [$(date '+%F %T')] ALL DONE"
