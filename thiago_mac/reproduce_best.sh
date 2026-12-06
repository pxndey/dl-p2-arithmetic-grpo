#!/bin/bash
# Reproduces artifacts/trace-sft-adapter (99.0% validation) from scratch, in the order it was originally built.
# Needs train.csv / validation.csv / test.csv from the course zip in this folder, and .venv from setup_mac.sh.
# Total ~3.5 h on an M3 Pro. SFT steps run on CPU (Apple MPS returns corrupted gradients in plain SFT loops).
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
FORM='\d\d \* \d\d [-+] \d+'

# 1. GRPO, 'steps' prompt, medium+hard, G=8 (run D; originally trained with the starter max_prompt_length=128,
#    which truncates the 131-token prompt from the left; --max-prompt-len 256 fixes that and scores the same).
python baseline.py train --prompt steps --lr 1e-4 --difficulties medium,hard --num-gen 8 --steps 400 --output runs/D_B+G8
# 2. Rejection-sampling SFT: keep the model's own completions whose answer matches the training label.
python sft.py sample --adapter runs/D_B+G8/adapter --output runs/sft/samples.jsonl
python sft.py train --device cpu --adapter runs/D_B+G8/adapter --samples runs/sft/samples.jsonl --output runs/sft/sft_only
# 3. GRPO focused on the a*b-c (2-digit x 2-digit) form.
python baseline.py train --init-adapter runs/sft/sft_only/adapter --prompt steps --lr 5e-5 --difficulties hard --expr-regex "$FORM" \
  --num-gen 8 --max-prompt-len 256 --steps 300 --output runs/sft/sft_then_grpo
# 4. SFT on code-generated step-by-step traces of the training questions ('tens' prompt; TA-approved).
python make_traces.py --data train.csv --output runs/traces/train.jsonl
python sft.py train --device cpu --adapter runs/sft/sft_then_grpo/adapter --samples runs/traces/train.jsonl --prompt tens --lr 1e-4 --epochs 2 --output runs/traces/F_sft
# 5. Evaluate and write the submission (the prompt is read from the adapter's run_config.json).
python baseline.py predict --adapter runs/traces/F_sft/adapter --data validation.csv --output runs/traces/F_sft.val.csv
python eval_forms.py runs/traces/F_sft.val.csv
python baseline.py predict --adapter runs/traces/F_sft/adapter --data test.csv --output submission.csv
