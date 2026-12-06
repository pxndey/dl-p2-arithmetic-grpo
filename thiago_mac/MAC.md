# Project 2 — local Mac commands

```bash
cd project2_mac
./setup_mac.sh                                  # once: venv, libraries, model download
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false

# Quick check (5 validation questions)
python baseline.py predict --data validation.csv --limit 5 --output runs/check/val.csv

# Base model on validation (full, 300 questions)
python baseline.py predict --data validation.csv --output runs/base/val_128.csv
python baseline.py predict --data validation.csv --max-tokens 64 --output runs/base/val_64.csv

# Smoke test (short, 5 steps)
python baseline.py train --steps 5 --output runs/smoke

# Supplied GRPO baseline (150 steps, 64 tokens), then evaluate
python baseline.py train --steps 150 --max-tokens 64 --output runs/baseline_s150_t64
python baseline.py predict --adapter runs/baseline_s150_t64/adapter --data validation.csv --max-tokens 64 --output runs/baseline_s150_t64/val.csv

# Same baseline with 128 tokens, then evaluate
python baseline.py train --steps 150 --output runs/baseline_s150_t128
python baseline.py predict --adapter runs/baseline_s150_t128/adapter --data validation.csv --output runs/baseline_s150_t128/val.csv

# Test submission for a chosen run
python baseline.py predict --adapter runs/<run>/adapter --data test.csv --output runs/<run>/submission.csv
```

`--device auto` (default) picks cuda > mps > cpu; force with `--device mps` or `--device cpu`.
MPS/CPU run in FP32; the cluster (CUDA) runs BF16, so numbers can differ slightly between machines.
