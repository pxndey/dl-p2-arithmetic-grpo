# HANDOFF — Deep Learning Project 2

_Last updated: 2026-12-04 21:16 EST_

## TL;DR

- **Task:** teach `Qwen/Qwen2.5-0.5B-Instruct` integer arithmetic with LoRA + GRPO, ≤1M trainable params.
- **Current submitted model:** SFT warm start → GRPO, **93.0% validation** (100 easy / 100 medium / 79 hard).
- **Kaggle:** `nyu-dl-f26-project-2`, submission ref `59367432`, **public LB 0.92777**.
- **Repo:** https://github.com/pxndey/dl-p2-arithmetic-grpo (public)
- **Right now:** a **Ray Tune sweep is running** on `homelab` in tmux session `p2sweep`.
  - Stage 1: 10 SFT configs.
  - Stage 2: 9 GRPO configs from the best SFT adapter.
  - ETA ~90 min from 21:15 EST (done ~22:45).
- **Next:** inspect sweep results, submit the best model if it beats 93%, then write the report.

## Machines and paths

| What | Where |
|---|---|
| Mac repo | `/Users/pxndey/nyu/f26/dl/p2` (git repo, `origin` = GitHub) |
| Homelab project | `/storage/pxndey/dl-p2` (ssh alias `homelab`) |
| Code / data / logs / adapters | `/storage/pxndey/dl-p2/starter` |
| Project env | `/storage/pxndey/dl-p2/.venv` — **uv-managed, no pip** |
| Ray env | `/storage/pxndey/dl-p2/.ray-venv` — Ray 2.60.1 |
| HF cache | `/storage/pxndey/hf` (always export `HF_HOME=/storage/pxndey/hf`) |
| Sweep outputs | `/storage/pxndey/dl-p2/sweeps` |
| GPU | RTX 2060 Mobile, 6 GB |

`homelab` has no conda. The project env is a uv venv; install with:

```bash
export PATH=/home/pxndey/.local/bin:$PATH
uv pip install --python /storage/pxndey/dl-p2/.venv/bin/python <pkg>
```

## The running sweep

Wrapper: `/storage/pxndey/dl-p2/starter/run_sweep.sh`
Ray script: `/storage/pxndey/dl-p2/starter/ray_sweep.py` (also in the repo at `sweeps/ray_sweep.py`)
Log: `/storage/pxndey/dl-p2/sweeps/sweep.log`

Monitor:

```bash
ssh homelab 'tail -f /storage/pxndey/dl-p2/sweeps/sweep.log'
ssh homelab 'nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'
ssh homelab 'tmux ls'
```

Outputs per trial: `sweeps/runs/<name>/{train.log,predict.log,validation.csv,result.json}`.
Final summaries: `sweeps/sft_best.json`, `sweeps/grpo_best.json`, `sweeps/sweep_summary.json`.

**Stage 1 — SFT configs** (all on `train_traces.jsonl`, batch 8 × accum 2):
- `q,v` r8, lr 1e-4, 2 epochs (baseline)
- `q,v` r14, lr 1e-4, 2 epochs
- `q,k,v,o` r7, lr 1e-4, 2 epochs
- `q,v,o` r9, lr 1e-4, 2 epochs
- `q,v` r8, lr 5e-5 / 2e-4, 2 epochs
- `q,v` r8, lr 1e-4, 1 / 3 epochs
- `q,v` r14, lr 5e-5, 3 epochs
- `q,k,v,o` r7, lr 2e-4, 2 epochs

**Stage 2 — GRPO configs** (from best SFT adapter, G=8 unless noted, batch 2 × accum 4, completion 96, beta 0):
- lr 5e-6 / 1e-5 / 2e-5, temp 1.2, `train_mh`, 150 steps
- lr 1e-5, temp 0.9 / 1.5, `train_mh`, 150 steps
- lr 1e-5, temp 1.2, `train_hard`, 150 steps
- lr 2e-5, temp 1.5, `train_hard`, 150 steps
- lr 1e-5, temp 1.2, `train_mh`, 100 steps
- lr 1e-5, temp 1.2, `train_hard`, 150 steps, G=16, accum 8

The sweep was smoke-tested (`--smoke`, 3 steps) before launch. It does **not** touch the submitted adapter or `submission.csv`.

## Results so far

| Run | Validation | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| Base Qwen 0.5B | 46.67% | 95% | 42% | 3% |
| Starter GRPO, 150 steps | 46.33% | 97% | 40% | 2% |
| Custom GRPO + reward_v2, medium/hard, G=8 | 47.33% | 95% | 44% | 3% |
| SFT warm start, 2 epochs | 93.00% | 100% | 100% | 79% |
| **SFT → GRPO, 150 steps** | **93.00%** | **100%** | **100%** | **79%** |

Kaggle public LB: **0.92777** (ref `59367432`). 4 submissions left today (5/day limit). Top LB is **1.00000**, with a cluster at 0.99444 / 0.98888 — big headroom on hard cases.

## Key technical findings

1. **TRL PEFT reference bug/behavior:** for a PEFT model, TRL's GRPO reference is the base model with the adapter disabled, not the SFT-initialized adapter. The default `beta=0.02` would pull the SFT policy back toward base. `baseline_v2.py` now exposes `--beta`; the warm-start GRPO run used `beta=0`.
2. **GRPO is nearly a no-op at 93% SFT:** the policy is confident, so most groups have zero reward variance. Only ~4 of 30 logged steps had nonzero grad norm; 1 of 300 greedy predictions changed. GRPO contribution: **0.0 pp**.
3. **The real ceiling is the trace format.** `make_traces.py` emits `76 * 92 = 6992` directly, so the 0.5B model has to memorize 2-digit products. A digit-wise decomposition (`76*90 + 76*2`, then sum) should teach an algorithm and is the most promising path to 0.99+.
4. **Solver-generated traces are a compliance gray area.** `make_traces.py` uses Python AST arithmetic to produce intermediate steps. Expressions/answers come only from `train.csv`, but the steps are solver-generated. This is disclosed in the README. The submitted model does all arithmetic at inference.
5. **The submitted adapter is SFT → GRPO**, so it does satisfy “must still perform GRPO”, even though the contribution is 0.0 pp.

## Commands

```bash
# SFT
cd /storage/pxndey/dl-p2/starter
export HF_HOME=/storage/pxndey/hf
../.venv/bin/python -u sft.py --data train_traces.jsonl --epochs 2 --batch 8 --accum 2 --lr 1e-4 --output sft

# GRPO from an adapter
../.venv/bin/python -u baseline_v2.py train --init-adapter sft/adapter --data train_mh.csv \
  --steps 150 --generations 8 --batch 2 --accum 4 --completion 96 \
  --lr 1e-5 --temperature 1.2 --beta 0.0 --output run_sft_grpo

# Predict / submit
../.venv/bin/python -u baseline_v2.py predict --adapter run_sft_grpo/adapter --data test.csv --output submission.csv
/storage/pxndey/dl-p2/.venv/bin/kaggle competitions submit nyu-dl-f26-project-2 \
  -f submission.csv -m "message" --wait 300
```

Current artifacts:
- `starter/sft/adapter` — SFT-only, 93.0%
- `starter/run_sft_grpo/adapter` — submitted SFT→GRPO, 93.0%
- `starter/submission.csv` — submitted, public 0.92777
- Repo mirrors: `artifacts/sft-adapter/`, `artifacts/sft-grpo-adapter/`, `submission.csv`

## Gotchas

- The project venv has **no pip**. Use `uv pip install --python /storage/pxndey/dl-p2/.venv/bin/python ...`.
- Kaggle CLI 2.2.5 needs `six`, installed manually. Auth is at `~/.kaggle/credentials.json`.
- Don’t overwrite `sft/`, `run_sft_grpo/`, or `submission.csv`; put new runs in new dirs.
- Global gitignore ignores `*.log`; the repo’s `.gitignore` negates `results/*.log`.
- `baseline_v2.py predict` currently uses 64 new tokens. The rules allow 128 if a longer trace is needed.
- If the sweep tmux session disappears, check `sweeps/sweep.log` for `EXIT:`; rerun with `bash run_sweep.sh` (it overwrites `sweeps/runs/*`).

## Next actions

1. Wait for the sweep (~22:45 EST). Read `sweeps/sft_best.json`, `sweeps/grpo_best.json`, `sweeps/sweep_summary.json`.
2. If the best trial beats 93%, evaluate it on `validation.csv`, generate `submission.csv`, submit (4 left today), and update `README.md` + `results/kaggle_submission.txt`.
3. If the sweep is flat, build `make_traces_v2.py` with digit-wise multiplication decomposition, regenerate `train_traces.jsonl`, retrain SFT, then GRPO. This is the highest-upside experiment.
4. Write the report (due 2026-12-15), including the 0.0 pp GRPO contribution and the trace-format analysis.
