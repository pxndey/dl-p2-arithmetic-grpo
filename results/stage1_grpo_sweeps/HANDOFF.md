> **Historical record** of the first pipeline; paths refer to the repository layout at commit `e21e71b`.

# HANDOFF — Deep Learning Project 2

_Last updated: 2026-12-05 13:49 EST_

## TL;DR

- **Task:** teach `Qwen/Qwen2.5-0.5B-Instruct` integer arithmetic with LoRA + GRPO, ≤1M trainable params.
- **Best validation:** **95.33%** (easy 100 / medium 100 / hard 86) from the Ray Tune sweep.
  - SFT: `q,k,v,o` r=7, lr 1e-4, 2 epochs → 94.33% (hard 83), 946,176 params.
  - GRPO on top: lr 2e-5, temp 1.5, hard-only, 150 steps → **95.33%** (GRPO +1.0 pp).
- **Previous Kaggle submission:** `submission.csv`, ref `59367432`, public LB **0.92777** (93.0% val model).
- **New submission:** `submission_sweep.csv`, ref `59404279`, public LB **0.91666** (95.33% val model). Two fewer correct on the 180-row public split; both files are kept.
- **Repo:** https://github.com/pxndey/dl-p2-arithmetic-grpo (public)
- **Machine:** `homelab` rebooted on 2026-12-05 after being offline ~13 h. The sweep had already finished cleanly (`EXIT:0` at 2026-12-04 22:44) before the shutdown, so nothing needs rerunning.

## Sweep status — complete

The Ray Tune sweep finished in ~90 min on 2026-12-04. Full log ends with `EXIT:0`.

| Stage | Best config | Overall | Easy | Medium | Hard |
|---|---|---:|---:|---:|---:|
| SFT (10 trials) | `sft_qkvo_r7_lr1e-4_e2` | 94.33% | 100% | 100% | 83% |
| GRPO (9 trials) | `grpo_lr2e-5_t1.5_hard_s150` | **95.33%** | 100% | 100% | **86%** |

Best adapters:
- SFT: `/storage/pxndey/dl-p2/sweeps/runs/sft_qkvo_r7_lr1e-4_e2/sft/adapter` → repo `artifacts/sweep-sft-adapter/`
- GRPO: `/storage/pxndey/dl-p2/sweeps/runs/grpo_lr2e-5_t1.5_hard_s150/grpo/adapter` → repo `artifacts/sweep-grpo-adapter/`

Summaries:
- `/storage/pxndey/dl-p2/sweeps/sft_best.json`
- `/storage/pxndey/dl-p2/sweeps/grpo_best.json`
- `/storage/pxndey/dl-p2/sweeps/sweep_summary.json`
- `/storage/pxndey/dl-p2/sweeps/results/*/result.json` (per-trial)

Trial config surface: LoRA rank/targets (r 7–14 under the 1M cap), SFT lr/epochs, GRPO lr 5e-6–2e-5, temperature 0.9–1.5, `train_mh` vs `train_hard`, 100/150 steps, G=8/16.

## Current artifacts

| What | Path |
|---|---|
| Submission 1 (best public) | `starter/submission.csv` — 93.0% model, public **0.92777**, ref `59367432` |
| Submission 2 (best validation) | `starter/submission_sweep.csv` — 95.33% model, public **0.91666**, ref `59404279` |
| Best GRPO adapter | `sweeps/runs/grpo_lr2e-5_t1.5_hard_s150/grpo/adapter/` → repo `artifacts/sweep-grpo-adapter/` |
| Best SFT adapter | `sweeps/runs/sft_qkvo_r7_lr1e-4_e2/sft/adapter/` → repo `artifacts/sweep-sft-adapter/` |
| Original SFT→GRPO | `starter/run_sft_grpo/adapter/` → repo `artifacts/sft-grpo-adapter/` |
| Original SFT | `starter/sft/adapter/` → repo `artifacts/sft-adapter/` |
| Validation set | `starter/validation.csv` |
| Kaggle creds | `~/.kaggle/credentials.json` |

## Submission results

Both submissions are COMPLETE on Kaggle:

| ref | file | model | Validation | Public LB |
|---|---|---|---:|---:|
| `59367432` | `submission.csv` | original SFT→GRPO, r=8 q/v | 93.0% | **0.92777** |
| `59404279` | `submission_sweep.csv` | sweep best, r=7 q,k,v,o + GRPO | **95.33%** | 0.91666 |

The public split is 180 rows; the difference is 2 rows, well within noise. Recommendation: keep **`submission_sweep.csv`** as the final candidate because validation is the more reliable estimate (300 rows) and the private split is 420 rows. If prioritizing observed public score only, select `submission.csv`. The final choice is made in the Kaggle UI.

Regenerate the sweep submission if needed:

```bash
cd /storage/pxndey/dl-p2/starter
export HF_HOME=/storage/pxndey/hf
../.venv/bin/python -u baseline_v2.py predict \
  --adapter /storage/pxndey/dl-p2/sweeps/runs/grpo_lr2e-5_t1.5_hard_s150/grpo/adapter \
  --data test.csv --output submission_sweep.csv
```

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

`homelab` has no conda. Install packages with:

```bash
export PATH=/home/pxndey/.local/bin:$PATH
uv pip install --python /storage/pxndey/dl-p2/.venv/bin/python <pkg>
```

## Results so far

| Run | Validation | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| Base Qwen 0.5B | 46.67% | 95% | 42% | 3% |
| Starter GRPO, 150 steps | 46.33% | 97% | 40% | 2% |
| Custom GRPO + reward_v2, medium/hard, G=8 | 47.33% | 95% | 44% | 3% |
| SFT warm start, 2 epochs (r=8 q,v) | 93.00% | 100% | 100% | 79% |
| SFT → GRPO, 150 steps (r=8 q,v) | 93.00% | 100% | 100% | 79% |
| SFT sweep best (r=7 q,k,v,o) | 94.33% | 100% | 100% | 83% |
| **SFT → GRPO sweep best** | **95.33%** | **100%** | **100%** | **86%** |

Kaggle public LB: **0.92777** for the 93.0% model (ref `59367432`) and **0.91666** for the 95.33% sweep model (ref `59404279`). Top LB is 1.00000, cluster at 0.99444 / 0.98888.

## Key technical findings

1. **TRL PEFT reference:** for a PEFT model, TRL's GRPO reference is the base model with the adapter disabled, not the SFT-initialized adapter. Default `beta=0.02` would pull the SFT policy back toward base. `baseline_v2.py` exposes `--beta`; all warm-start GRPO runs use `beta=0`.
2. **GRPO only helps when there is reward variance.** On the 93% SFT policy it was a no-op (0.0 pp). At temperature 1.5 on hard-only data, it found enough variance to add **+1.0 pp**.
3. **Higher LoRA capacity helped:** `q,k,v,o` r=7 (946,176 params) beat `q,v` r=8 (540,672 params) by +0.33 pp SFT, and gave GRPO more to work with.
4. **The remaining ceiling is the trace format.** `make_traces.py` emits `76 * 92 = 6992` directly, so the 0.5B model has to memorize 2-digit products. A digit-wise decomposition (`76*90 + 76*2`, then sum) is the most promising path to 0.99+.
5. **Solver-generated traces are a compliance gray area.** Expressions/answers come only from `train.csv`, but `make_traces.py` uses Python AST arithmetic for intermediate steps. Disclosed in the README. The submitted model does all arithmetic at inference.

## Gotchas

- The project venv has **no pip**. Use `uv pip install --python /storage/pxndey/dl-p2/.venv/bin/python ...`.
- Kaggle CLI 2.2.5 needs `six`, installed manually. Auth is at `~/.kaggle/credentials.json`.
- Don’t overwrite `sft/`, `run_sft_grpo/`, or the sweep run dirs; use new output dirs.
- Global gitignore ignores `*.log`; the repo’s `.gitignore` negates `results/*.log`.
- `baseline_v2.py predict` uses 64 new tokens; the rules allow 128 if a longer trace is needed.
- `homelab` went offline for ~13 h on 2026-12-04/05. It is back now; the sweep log is intact.
- If the sweep needs a rerun: `bash /storage/pxndey/dl-p2/starter/run_sweep.sh` (overwrites `sweeps/runs/*`).

## Next actions

1. **Select the final Kaggle submission** (UI): `submission_sweep.csv` (val 95.33, public 0.91666) or `submission.csv` (val 93.0, public 0.92777). Recommendation: sweep model, because private is 70% of the test set and validation is the stronger estimate.
2. Optional high-upside experiment: `make_traces_v2.py` with digit-wise multiplication decomposition → regenerate traces → SFT → GRPO.
3. Write the report (due 2026-12-15): 95.33% val, +1.0 pp GRPO contribution, trace-format analysis, compliance discussion.
