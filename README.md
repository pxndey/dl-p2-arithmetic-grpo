# Deep Learning Project 2 — Arithmetic Reasoning with GRPO

**Status: submitted.** Best validation accuracy is **93.0%** from an SFT warm start followed by GRPO. `submission.csv` is in the repo root and scored **0.92777** on the Kaggle public leaderboard (ref `59367432`). The project report is still to be written.

_Last updated: 2026-12-04_

## TL;DR

| Item | State |
|---|---|
| Training host | `homelab` — Ubuntu 24.04, RTX 2060 Mobile (6 GB), Ryzen 7 4800H |
| Current GPU | Idle — no training or inference running |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Best checkpoint | `artifacts/sft-grpo-adapter/` (LoRA r=8, 540,672 trainable params) |
| Best validation | **93.0%** — easy 100%, medium 100%, hard 79% |
| GRPO contribution | **0.0 pp** vs the SFT warm start (1 of 300 greedy predictions changed) |
| Test submission | **`submission.csv`** — submitted, public LB **0.92777** (ref `59367432`); 600 rows, valid |
| Remaining work | Improve hard accuracy (top LB is 1.0); write report (due 2026-12-15) |

Nothing is currently running on the GPU. The full pipeline has been executed end-to-end.

## Results

All numbers are exact-match accuracy on the 300-row `validation.csv` (100 easy / 100 medium / 100 hard).

| Run | Method | Overall | Easy | Medium | Hard | Time | Peak GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| `base.log` | Base model, no adapter | 46.67% | 95% | 42% | 3% | — | — |
| `grpo.log` | Starter GRPO, 150 steps | 46.33% | 97% | 40% | 2% | 570 s | 1.17 GiB |
| `mh_g8.log` | GRPO + custom reward, medium/hard only, G=8 | 47.33% | 95% | 44% | 3% | 252 s | 1.28 GiB |
| `sft_eval.log` | SFT warm start, 2 epochs, 226 steps | 93.00% | 100% | 100% | 79% | 108 s train | 2.49 GiB |
| `sft_grpo_validation.csv` | **SFT → GRPO, 150 steps, G=8** | **93.00%** | **100%** | **100%** | **79%** | 241 s | 1.28 GiB |

The two GRPO-only runs were flat versus the base model: with almost no correct hard completions, group-relative advantages are mostly zero. The SFT warm start fixes the format and arithmetic first. GRPO on top of the SFT adapter preserved the 93% score but did not improve it — the SFT policy is already confident, so many groups have zero reward variance.

The 21 remaining validation errors are all hard two-step problems (e.g. `39 * 64 - 29` predicted as `2547` instead of `2467`). No easy or medium validation examples are missed.

**Kaggle:** the submitted file scored **0.92777** on the public leaderboard (submission `59367432`, 2026-12-05 UTC). The top score is currently **1.00000**, with several teams at 0.99444 / 0.98888, so there is meaningful room to improve hard accuracy before the 2026-12-13 deadline.

## What was tried

1. **Baseline evaluation** — 46.67% overall; near-zero hard accuracy.
2. **Starter GRPO** (`baseline.py train --steps 150`) — 46.33%; no improvement.
3. **Custom GRPO** (`baseline_v2.py` + `reward_v2.py` + `train_mh.csv`): 600 medium + 600 hard examples, 8 generations, completion length 96, temperature 0.9 — 47.33%; still no improvement.
4. **SFT warm start** (`sft.py` + `make_traces.py`): one step-by-step trace per provided training expression (1,800 traces), LoRA 2 epochs / 226 steps at lr 1e-4 — **93.0%**.
5. **GRPO from the SFT adapter** (`run_sft_grpo.sh`): 150 steps, G=8, batch 2 × accum 4, completion 96, lr 1e-5, temperature 1.2, KL beta 0 — **93.0%**, contribution 0.0 pp.

### Why beta=0 for the warm-started GRPO run

TRL's GRPO trainer implements the KL reference for a PEFT model by disabling the adapter, i.e. the reference is the **base** model, not the SFT-initialized adapter. With the default `beta=0.02`, the KL term would pull the SFT policy back toward the base model. The run therefore sets `beta=0` and relies on PPO-style clipping; this is exposed as `--beta` in `baseline_v2.py`.

## Repository layout

```
.
├── README.md                  # this file
├── submission.csv             # 600 test predictions from the final GRPO adapter
├── run_sft_grpo.sh            # exact command for the SFT → GRPO run
├── starter/                   # project code (course data files not redistributed)
│   ├── baseline.py            # provided starter train/predict script
│   ├── baseline_v2.py         # modified: multi-generation GRPO, init-from-adapter, --beta
│   ├── reward.py              # provided reward + answer parser
│   ├── reward_v2.py           # custom step-aware / weighted reward
│   ├── make_traces.py         # builds SFT traces from train.csv (AST post-order evaluation)
│   ├── sft.py                 # LoRA SFT warm-start trainer
│   ├── requirements.txt
│   └── README.md              # original starter README
├── analysis/
│   ├── check_sft_samples.py   # samples the SFT adapter to inspect completion diversity
│   └── diag_sft_grpo.py       # measures reward variance vs temperature before GRPO
├── results/                   # logs, validation predictions, submission traces
│   ├── base.log / base_validation.csv
│   ├── grpo.log / grpo_validation.csv
│   ├── mh_g8.log / mh_g8_validation.csv
│   ├── run.log / run_mh_g8.log
│   ├── sft.log / sft_eval.log / sft_stats.json / sft_validation.csv
│   ├── run_sft_grpo.log / sft_grpo_stats.json / sft_grpo_validation.csv
│   └── submission_traces.jsonl
└── artifacts/
    ├── sft-adapter/           # SFT-only checkpoint (93.0%)
    └── sft-grpo-adapter/      # final SFT → GRPO checkpoint (93.0%, submitted)
```

The provided `train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv`, course PDF, and starter zip are **not** committed. They come with the course starter package; place them in `starter/` to reproduce. The generated `train_mh.csv` and `train_traces.jsonl` are also excluded because they can be rebuilt from `train.csv`.

## Environment / reproduction

On `homelab`:

```bash
cd /storage/pxndey/dl-p2
python -m venv .venv
export HF_HOME=/storage/pxndey/hf
.venv/bin/pip install -r starter/requirements.txt

cd starter
../.venv/bin/python -u baseline.py predict --data validation.csv --output base_validation.csv
../.venv/bin/python -u baseline.py train --steps 150 --output run
../.venv/bin/python -u baseline.py predict --adapter run/adapter --data validation.csv --output grpo_validation.csv

# SFT warm start
../.venv/bin/python -u make_traces.py --data train.csv --output train_traces.jsonl
../.venv/bin/python -u sft.py --data train_traces.jsonl --epochs 2 --batch 8 --accum 2 --lr 1e-4 --output sft
../.venv/bin/python -u baseline_v2.py predict --adapter sft/adapter --data validation.csv --output sft_validation.csv

# GRPO initialized from the SFT adapter (see run_sft_grpo.sh)
../.venv/bin/python -u baseline_v2.py train \
  --init-adapter sft/adapter --data train_mh.csv \
  --steps 150 --generations 8 --batch 2 --accum 4 --completion 96 \
  --lr 1e-5 --temperature 1.2 --beta 0.0 --output run_sft_grpo
../.venv/bin/python -u baseline_v2.py predict --adapter run_sft_grpo/adapter --data validation.csv --output sft_grpo_validation.csv

# Final submission
../.venv/bin/python -u baseline_v2.py predict --adapter run_sft_grpo/adapter --data test.csv --output submission.csv
```

The final adapter uses LoRA rank 8, alpha 16, on `q_proj` and `v_proj`, for **540,672 trainable parameters** (cap: 1,000,000).

## Compliance notes

Project rules from `p2.pdf`:

- LoRA + **GRPO** are required. SFT is only an optional warm start: _"You must still perform GRPO and report its contribution separately."_
- Maximum 1M trainable parameters.
- No external training data, no additional generated labeled problems, no validation/test training.
- No calculators, Python arithmetic, symbolic solvers, external LLMs, or hand-coded arithmetic **at inference time**.
- Single greedy completion, at most 128 new tokens, fixed prompt template and parser.

Current state against those rules:

1. **GRPO has been run on top of the SFT adapter**, so the submitted checkpoint is SFT → GRPO, not SFT-only. GRPO contribution: 0.0 pp (1/300 greedy predictions changed).
2. **`make_traces.py` uses Python's AST evaluator to produce intermediate SFT steps.** The expressions and final answers come only from `train.csv`, but the decomposed steps are solver-generated. This is a gray area under the "no Python arithmetic" / "provided questions and answers only" rules. If strict compliance is preferred, rebuild the warm start from model-generated correct traces or skip SFT and tune GRPO directly.
3. Inference uses the fixed prompt/parser, one greedy completion per question, and 64 new tokens — within the 128-token limit.

## Next steps

- [x] Run GRPO initialized from `sft/adapter`.
- [x] Evaluate the GRPO adapter on `validation.csv`.
- [x] Predict `test.csv` → `submission.csv` (600 valid rows).
- [x] Submit to Kaggle — public LB 0.92777 (ref `59367432`).
- [ ] Improve hard accuracy above 79% (hard-only GRPO, more SFT epochs, or model-generated rejection-sampling traces).
- [ ] Write the project report (due 2026-12-15), including the 0.0 pp GRPO contribution.

## Logs and artifacts on the host

Everything lives in `/storage/pxndey/dl-p2/starter` on `homelab`:

- `run_sft_grpo/adapter/` — final submitted LoRA checkpoint (mirrored in `artifacts/sft-grpo-adapter/`)
- `run_sft_grpo/stats.json`, `run_sft_grpo/history.json` — GRPO run summary (mirrored in `results/`)
- `sft_grpo_validation.csv`, `sft_grpo_validation.jsonl` — final validation predictions
- `submission.csv`, `submission.jsonl` — final test predictions and traces
- `sft/adapter/` — SFT-only checkpoint (mirrored in `artifacts/sft-adapter/`)
- `base.log`, `grpo.log`, `mh_g8.log`, `run.log`, `run_mh_g8.log`, `sft.log`, `sft_eval.log` — earlier runs
- `train_traces.jsonl`, `train_mh.csv` — generated training data (rebuildable)
