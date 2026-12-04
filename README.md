# Deep Learning Project 2 — Arithmetic Reasoning with GRPO

**Status: in progress.** Best validation accuracy is **93.0%** from an SFT warm-start adapter. GRPO has not yet been run on top of that adapter, and **no `submission.csv` exists yet**.

_Last updated: 2026-12-04_

## TL;DR

| Item | State |
|---|---|
| Training host | `homelab` — Ubuntu 24.04, RTX 2060 Mobile (6 GB), Ryzen 7 4800H |
| Current GPU | Idle — no training or inference running |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Best checkpoint | `artifacts/sft-adapter/` (LoRA r=8, 540,672 trainable params) |
| Best validation | **93.0%** — easy 100%, medium 100%, hard 79% |
| Test submission | **Not generated** |
| Required next step | Run **GRPO** starting from the SFT adapter, re-evaluate, then predict `test.csv` |
| Deadline | Competition 2026-12-13 · Report 2026-12-15 |

Nothing is currently running on the GPU. The last job (SFT validation eval) finished at 18:43 on 2026-12-04. The previous agent stopped there without writing a handoff or producing a test submission.

## Results

All numbers are exact-match accuracy on the 300-row `validation.csv` (100 easy / 100 medium / 100 hard).

| Run | Method | Overall | Easy | Medium | Hard | Time | Peak GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| `base.log` | Base model, no adapter | 46.67% | 95% | 42% | 3% | — | — |
| `grpo.log` | Starter GRPO, 150 steps | 46.33% | 97% | 40% | 2% | 570 s | 1.17 GiB |
| `mh_g8.log` | GRPO + custom reward, medium/hard only, G=8, 150 steps | 47.33% | 95% | 44% | 3% | 252 s | 1.28 GiB |
| `sft_eval.log` | SFT warm start, 2 epochs, 226 steps | **93.00%** | **100%** | **100%** | **79%** | 108 s train | 2.49 GiB |

The two GRPO-only runs were effectively flat versus the base model. GRPO from the base model gets almost no correct hard completions, so the group-relative advantage is mostly zero. The SFT warm start fixes that by teaching the answer format and multi-step arithmetic first — which is exactly why the next GRPO run should start from it.

The 21 remaining validation errors are all hard two-step problems (e.g. `39 * 64 - 29` predicted as `2547` instead of `2467`). No easy or medium validation examples are missed.

## What has been tried

1. **Baseline evaluation** — 46.67% overall; near-zero hard accuracy.
2. **Starter GRPO** (`baseline.py train --steps 150`) — 46.33%; no improvement.
3. **Custom GRPO** (`baseline_v2.py` + `reward_v2.py` + `train_mh.csv`): filtered training to the 600 medium + 600 hard examples, 8 generations per prompt, completion length 96, temperature 0.9 — 47.33%; still no improvement.
4. **SFT warm start** (`sft.py` + `make_traces.py`): generated one step-by-step trace per provided training expression (1,800 traces), then trained LoRA for 2 epochs / 226 steps at lr 1e-4. This is the 93% checkpoint.
5. **Not yet done:** GRPO initialized from the SFT adapter, evaluation of that run, and test-set prediction.

## Repository layout

```
.
├── README.md                  # this file
├── starter/                   # project code (course data files not redistributed)
│   ├── baseline.py            # provided starter train/predict script
│   ├── baseline_v2.py         # modified: multi-generation GRPO, init-from-adapter, weighted reward
│   ├── reward.py              # provided reward + answer parser
│   ├── reward_v2.py           # custom step-aware / weighted reward
│   ├── make_traces.py         # builds SFT traces from train.csv (AST post-order evaluation)
│   ├── sft.py                 # LoRA SFT warm-start trainer
│   ├── requirements.txt
│   └── README.md              # original starter README
├── results/                   # logs and validation predictions from homelab
│   ├── base.log / base_validation.csv
│   ├── grpo.log / grpo_validation.csv
│   ├── mh_g8.log / mh_g8_validation.csv
│   ├── run.log / run_mh_g8.log
│   └── sft.log / sft_eval.log / sft_stats.json / sft_validation.csv
└── artifacts/
    └── sft-adapter/           # best LoRA checkpoint (adapter_config + adapter_model.safetensors)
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
```

The current adapter is `sft/adapter` on the host and `artifacts/sft-adapter/` in this repo. It was trained with LoRA rank 8, alpha 16, on `q_proj` and `v_proj`, for **540,672 trainable parameters** (cap: 1,000,000).

## Compliance notes

Project rules from `p2.pdf`:

- LoRA + **GRPO** are required. SFT is only an optional warm start: _"You must still perform GRPO and report its contribution separately."_
- Maximum 1M trainable parameters.
- No external training data, no additional generated labeled problems, no validation/test training.
- No calculators, Python arithmetic, symbolic solvers, external LLMs, or hand-coded arithmetic **at inference time**.
- Single greedy completion, at most 128 new tokens, fixed prompt template and parser.

Two things to be aware of before submitting:

1. **The 93% model is SFT-only, so it does not yet satisfy the GRPO requirement.** The GRPO runs above were from the base model and did not help. GRPO from `sft/adapter` still needs to be run and reported.
2. **`make_traces.py` uses Python's AST evaluator to produce intermediate SFT steps.** The expressions and final answers come only from `train.csv`, but the decomposed steps are solver-generated. This is a gray area under the "no Python arithmetic" / "provided questions and answers only" rules. If strict compliance is preferred, rebuild the warm start from model-generated correct traces or skip SFT and tune GRPO directly.

## Next steps

- [ ] Run GRPO initialized from `sft/adapter` (proposed: 150–300 steps, G=8, lr 2e-5, KL on).
- [ ] Evaluate the GRPO adapter on `validation.csv`; keep the better of SFT vs SFT+GRPO.
- [ ] Predict `test.csv` with a single greedy completion, ≤128 new tokens → `submission.csv`.
- [ ] Record the GRPO contribution separately for the report.
- [ ] Write the project report (due 2026-12-15).

## Logs and artifacts on the host

Everything lives in `/storage/pxndey/dl-p2/starter` on `homelab`:

- `sft/adapter/` — best LoRA checkpoint (mirrored here)
- `sft/stats.json`, `sft/history.json` — training summary (mirrored in `results/`)
- `sft_eval.log`, `sft_validation.csv` — 93% evaluation (mirrored)
- `base.log`, `grpo.log`, `mh_g8.log`, `run.log`, `run_mh_g8.log` — earlier runs (mirrored)
- `train_traces.jsonl`, `train_mh.csv` — generated training data (rebuildable)
