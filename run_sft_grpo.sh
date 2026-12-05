#!/usr/bin/env bash
set -uo pipefail

cd /storage/pxndey/dl-p2/starter
export HF_HOME=/storage/pxndey/hf

{
  ../.venv/bin/python -u baseline_v2.py train \
    --init-adapter sft/adapter \
    --data train_mh.csv \
    --steps 150 \
    --generations 8 \
    --batch 2 \
    --accum 4 \
    --completion 96 \
    --lr 1e-5 \
    --temperature 1.2 \
    --beta 0.0 \
    --output run_sft_grpo
  echo "EXIT:$?"
} > run_sft_grpo.log 2>&1
