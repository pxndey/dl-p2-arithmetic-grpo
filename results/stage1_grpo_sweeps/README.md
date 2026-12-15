> **Historical record.** This is the original README of the first pipeline (starter kit extensions, run on a homelab RTX 2060). File and folder names in it refer to the repository layout at commit `e21e71b`; the scripts it mentions that are no longer in the repo can be found there. The current layout is described in the [root README](../../README.md).

# Deep Learning Project 2 — Arithmetic Reasoning with GRPO

**Status: new best validation, mixed public result.** Best validation accuracy is **95.33%** (easy 100 / medium 100 / hard 86) from a `q,k,v,o` r=7 SFT warm start followed by GRPO. The sweep submission scored **0.91666** on the Kaggle public split, slightly below the original 93.0% model's **0.92777** — a 2-row difference on 180 public rows, within noise. Both files are kept; the original remains the best public score.

_Last updated: 2026-12-05_

## TL;DR

| Item | State |
|---|---|
| Training host | `homelab` — Ubuntu 24.04, RTX 2060 Mobile (6 GB), Ryzen 7 4800H |
| Current GPU | Idle — no training or inference running |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Best checkpoint | `artifacts/sweep-grpo-adapter/` (LoRA r=7 on q,k,v,o, 946,176 trainable params) |
| Best validation | **95.33%** — easy 100%, medium 100%, hard 86% |
| GRPO contribution | **+1.0 pp** over the best SFT warm start (94.33% → 95.33%); +2.33 pp over the original 93.0% |
| Test submission | `submission.csv` — public LB **0.92777** (ref `59367432`, 93.0% val model). `submission_sweep.csv` — public LB **0.91666** (ref `59404279`, 95.33% val model) |
| Remaining work | Choose the final Kaggle submission, write report (due 2026-12-15); optional digit-wise trace experiment |

Nothing is currently running on the GPU. The full pipeline has been executed end-to-end.

## Results

All numbers are exact-match accuracy on the 300-row `validation.csv` (100 easy / 100 medium / 100 hard).

| Run | Method | Public LB | Overall | Easy | Medium | Hard | Time | Peak GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base.log` | Base model, no adapter | — | 46.67% | 95% | 42% | 3% | — | — |
| `grpo.log` | Starter GRPO, 150 steps | — | 46.33% | 97% | 40% | 2% | 570 s | 1.17 GiB |
| `mh_g8.log` | GRPO + custom reward, medium/hard only, G=8 | — | 47.33% | 95% | 44% | 3% | 252 s | 1.28 GiB |
| `sft_eval.log` | SFT warm start, 2 epochs, 226 steps | — | 93.00% | 100% | 100% | 79% | 108 s train | 2.49 GiB |
| `sft_grpo_validation.csv` | SFT → GRPO, 150 steps, G=8 | **0.92777** | 93.00% | 100% | 100% | 79% | 241 s | 1.28 GiB |
| `sft_qkvo_r7_lr1e-4_e2` | SFT sweep best: q,k,v,o r=7 | — | 94.33% | 100% | 100% | 83% | 118 s train | 2.49 GiB |
| `grpo_lr2e-5_t1.5_hard_s150` | **GRPO sweep best: lr 2e-5, temp 1.5, hard-only** | 0.91666 | **95.33%** | **100%** | **100%** | **86%** | 438 s | 1.28 GiB |

The two GRPO-only runs were flat versus the base model: with almost no correct hard completions, group-relative advantages are mostly zero. The SFT warm start fixes the format and arithmetic first. The original GRPO on the 93% SFT adapter preserved 93%, but the sweep found a stronger setup: a higher-capacity SFT adapter (`q,k,v,o` r=7, 946,176 params) reached 94.33%, and GRPO at temperature 1.5 on hard-only data pushed validation to **95.33%** (+1.0 pp from GRPO, +2.33 pp overall).

The 14 remaining validation errors are all hard two-step problems (e.g. `39 * 64 - 29` predicted as `2547` instead of `2467`). No easy or medium validation examples are missed.

**Kaggle:** the original 93.0% model scored **0.92777** public (ref `59367432`). The 95.33% validation model scored **0.91666** public (ref `59404279`) — 2 fewer correct out of 180. The difference is within public-split noise, and the sweep model may still do better on the 420-row private split, but the original remains the best observed public score. Top LB is **1.00000**, with a cluster at 0.99444 / 0.98888.

## What was tried

1. **Baseline evaluation** — 46.67% overall; near-zero hard accuracy.
2. **Starter GRPO** (`baseline.py train --steps 150`) — 46.33%; no improvement.
3. **Custom GRPO** (`baseline_v2.py` + `reward_v2.py` + `train_mh.csv`): 600 medium + 600 hard examples, 8 generations, completion length 96, temperature 0.9 — 47.33%; still no improvement.
4. **SFT warm start** (`sft.py` + `make_traces.py`): one step-by-step trace per provided training expression (1,800 traces), LoRA 2 epochs / 226 steps at lr 1e-4 — **93.0%**.
5. **GRPO from the SFT adapter** (`run_sft_grpo.sh`): 150 steps, G=8, batch 2 × accum 4, completion 96, lr 1e-5, temperature 1.2, KL beta 0 — **93.0%**, contribution 0.0 pp.
6. **Ray Tune sweep**: 10 SFT configs (LoRA rank/targets, lr, epochs), then 9 GRPO configs from the best SFT adapter (lr, temperature, data mix, steps, G). Best: `q,k,v,o` r=7 SFT (94.33%) → GRPO lr 2e-5, temperature 1.5, hard-only data, 150 steps — **95.33%**, GRPO contribution +1.0 pp.

### Ray Tune sweep (2026-12-04)

The sweep ran sequentially on the single RTX 2060 with one trial per GPU, completed at 22:44 with `EXIT:0`, and used ~90 minutes total.

- SFT: 10 trials, best `sft_qkvo_r7_lr1e-4_e2` — LoRA r=7 on `q,k,v,o`, lr 1e-4, 2 epochs, **94.33%** (hard 83).
- GRPO: 9 trials from that adapter, best `grpo_lr2e-5_t1.5_hard_s150` — lr 2e-5, temperature 1.5, `train_hard.csv`, 150 steps, **95.33%** (hard 86).
- Full summaries: `sweeps/sft_best.json`, `sweeps/grpo_best.json`, `sweeps/sweep_summary.json`; per-trial metrics in `sweeps/results/`.

The sweep is also why `--beta` matters: the best GRPO run still uses `beta=0`, since TRL's PEFT reference would otherwise be the base model.

### Why beta=0 for the warm-started GRPO run

TRL's GRPO trainer implements the KL reference for a PEFT model by disabling the adapter, i.e. the reference is the **base** model, not the SFT-initialized adapter. With the default `beta=0.02`, the KL term would pull the SFT policy back toward the base model. The run therefore sets `beta=0` and relies on PPO-style clipping; this is exposed as `--beta` in `baseline_v2.py`.

## Repository layout

```
.
├── README.md                  # this file
├── submission.csv             # previous 93.0% submission (public LB 0.92777)
├── submission_sweep.csv       # new 95.33% sweep-best submission
├── run_sft_grpo.sh            # exact command for the original SFT → GRPO run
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
├── sweeps/
│   ├── ray_sweep.py           # Ray Tune sweep driver
│   ├── run_sweep.sh           # wrapper used on homelab
│   ├── sft_best.json          # best SFT trial
│   ├── grpo_best.json         # best GRPO trial
│   ├── sweep_summary.json     # all trial metrics
│   └── results/               # per-trial result.json
├── results/                   # logs, validation predictions, submission traces
│   ├── base.log / base_validation.csv
│   ├── grpo.log / grpo_validation.csv
│   ├── mh_g8.log / mh_g8_validation.csv
│   ├── run.log / run_mh_g8.log
│   ├── sft.log / sft_eval.log / sft_stats.json / sft_validation.csv
│   ├── run_sft_grpo.log / sft_grpo_stats.json / sft_grpo_validation.csv
│   ├── sweep.log / sweep_sft_best_validation.csv / sweep_grpo_best_validation.csv
│   ├── sweep_sft_best_train.log / sweep_grpo_best_train.log
│   └── submission_traces.jsonl
└── artifacts/
    ├── sft-adapter/           # SFT-only checkpoint (93.0%)
    ├── sft-grpo-adapter/      # original SFT → GRPO checkpoint (93.0%, previous submission)
    ├── sweep-sft-adapter/     # sweep best SFT (q,k,v,o r=7, 94.33%)
    └── sweep-grpo-adapter/    # sweep best GRPO (95.33%, new submission)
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

# Ray Tune sweep (best SFT + best GRPO; see sweeps/ray_sweep.py)
/storage/pxndey/dl-p2/.ray-venv/bin/python -u ray_sweep.py

# Best sweep model: q,k,v,o r=7 SFT -> GRPO lr 2e-5, temp 1.5, hard-only
SWEEP=/storage/pxndey/dl-p2/sweeps/runs/grpo_lr2e-5_t1.5_hard_s150/grpo/adapter
../.venv/bin/python -u baseline_v2.py predict --adapter "$SWEEP" --data validation.csv --output sweep_grpo_validation.csv
../.venv/bin/python -u baseline_v2.py predict --adapter "$SWEEP" --data test.csv --output submission_sweep.csv
```

The final sweep adapter uses LoRA rank 7, alpha 14, on `q_proj`, `k_proj`, `v_proj`, and `o_proj`, for **946,176 trainable parameters** (cap: 1,000,000).

## Compliance notes

Project rules from `p2.pdf`:

- LoRA + **GRPO** are required. SFT is only an optional warm start: _"You must still perform GRPO and report its contribution separately."_
- Maximum 1M trainable parameters.
- No external training data, no additional generated labeled problems, no validation/test training.
- No calculators, Python arithmetic, symbolic solvers, external LLMs, or hand-coded arithmetic **at inference time**.
- Single greedy completion, at most 128 new tokens, fixed prompt template and parser.

Current state against those rules:

1. **GRPO has been run on top of the SFT adapter**, and the best sweep checkpoint is SFT → GRPO. GRPO contribution: **+1.0 pp** over the best SFT (94.33% → 95.33%); the original 93% SFT pipeline got 0.0 pp from GRPO.
2. **`make_traces.py` uses Python's AST evaluator to produce intermediate SFT steps.** The expressions and final answers come only from `train.csv`, but the decomposed steps are solver-generated. This is a gray area under the "no Python arithmetic" / "provided questions and answers only" rules. If strict compliance is preferred, rebuild the warm start from model-generated correct traces or skip SFT and tune GRPO directly.
3. Inference uses the fixed prompt/parser, one greedy completion per question, and 64 new tokens — within the 128-token limit.

## Next steps

- [x] Run GRPO initialized from an SFT adapter.
- [x] Run the Ray Tune sweep (10 SFT + 9 GRPO configs).
- [x] Improve hard accuracy above 79% — best sweep model reaches 86% hard / 95.33% overall.
- [x] Submit `submission_sweep.csv` to Kaggle and record the new public score (0.91666, ref `59404279`).
- [ ] Choose the final Kaggle submission: original `submission.csv` (public 0.92777, val 93.0%) vs `submission_sweep.csv` (public 0.91666, val 95.33%).
- [ ] Write the project report (due 2026-12-15), including the +1.0 pp GRPO contribution and the trace-format analysis.
- [ ] Optional: digit-wise multiplication traces for a shot at 0.99+.

## Logs and artifacts on the host

Everything lives in `/storage/pxndey/dl-p2` on `homelab`:

- `sweeps/runs/grpo_lr2e-5_t1.5_hard_s150/grpo/adapter/` — best sweep GRPO checkpoint (mirrored in `artifacts/sweep-grpo-adapter/`)
- `sweeps/runs/sft_qkvo_r7_lr1e-4_e2/sft/adapter/` — best sweep SFT checkpoint (mirrored in `artifacts/sweep-sft-adapter/`)
- `sweeps/sft_best.json`, `sweeps/grpo_best.json`, `sweeps/sweep_summary.json` — sweep results (mirrored)
- `sweeps/sweep.log` — full Ray Tune log (mirrored in `results/`)
- `run_sft_grpo/adapter/` — original submitted LoRA checkpoint (mirrored in `artifacts/sft-grpo-adapter/`)
- `run_sft_grpo/stats.json`, `run_sft_grpo/history.json` — original GRPO run summary
- `sft_grpo_validation.csv`, `sft_grpo_validation.jsonl` — original validation predictions
- `submission.csv`, `submission.jsonl` — previous test predictions and traces
- `sft/adapter/` — original SFT-only checkpoint (mirrored in `artifacts/sft-adapter/`)
- `base.log`, `grpo.log`, `mh_g8.log`, `run.log`, `run_mh_g8.log`, `sft.log`, `sft_eval.log` — earlier runs
- `train_traces.jsonl`, `train_mh.csv` — generated training data (rebuildable)
