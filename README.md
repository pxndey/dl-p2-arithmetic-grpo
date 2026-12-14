# Deep Learning Project 2: integer arithmetic with LoRA, SFT and GRPO

We adapt `Qwen/Qwen2.5-0.5B-Instruct` to integer arithmetic with a LoRA adapter (r=8 on `q_proj` and `v_proj`, 540,672 trainable parameters; the limit is 1,000,000). The model is scored by exact match on Kaggle, from one greedy completion of at most 128 new tokens that ends in `FINAL: <int>`.

**Final model:** `artifacts/stage3_self_check/chk2_e5x2-sft-grpo/`: SFT on self-checking step-by-step solutions of the training questions, then GRPO. It scores **1.0 on the Kaggle public leaderboard** (about 30% of the 600 test questions) and 299/300 on validation; the SFT-only model before GRPO scores 300/300 on validation.

## How we got here

| Stage | Main idea | Validation | Kaggle public |
|---|---|---:|---:|
| 1 | Starter prompt, SFT warm start, GRPO, hyperparameter sweeps | 95.3% | 0.928 |
| 2 | One operation per line; SFT on code-generated step-by-step solutions (`tens` format) | 99.0% | 0.988 |
| 3 | Solutions that check the subtraction and redo it when the check fails (`tens_chk`, then `tens_chk2`), then GRPO | 98.7%, then 99.7% | 0.994, then **1.0** |

Almost every error after stage 1 is in one question form, `a * b - c` with two 2-digit factors. Stage 3 selected models on that form, using the 50 validation questions plus 100 held out from training (150 in total):

| Round | Trial | Change | Hard form right (of 150) |
|---|---|---|---:|
| – | `tens_e5x3` | Stage 2 format, 5 epochs, hard form repeated 3 times | 139 |
| 1 | `tens_qvd4` | LoRA also on the MLP `down_proj` | 140 |
| 1 | `hold_grpo` | SFT without half of the hard questions, GRPO on that half | 141 |
| 1 | `rev_e5x3` | Results written right to left first | 6 |
| 1 | `chk_e5x2` | Check the subtraction by adding back; redo it if the check fails | 142 |
| 2 | `chk2a_e5x2` | `chk2` plus a check of the addition in `a + b * c` | 143 |
| 2 | **`chk2_e5x2`** | **The redo subtracts in two steps (tens, then units)** | **144** |
| 3 | `chk3_e5x2`, `chk3m_e5x2` | More varied corrected examples; easier multiplication step | 138, 141 |

Finer step formats (`tens_sub`, `fine`, `low2`), a larger LoRA, other seeds and dropout did not beat `tens_e5x3`. One question is 0.67 points on this scale, so differences of 1–2 questions are noise. The full history of each stage is in its results folder.

## Repository layout

```
reward.py          prompts, answer parser and GRPO rewards (run it for the self-tests)
baseline.py        GRPO training (TRL GRPOTrainer) and prediction
sft.py             LoRA SFT on completions; loss on completion tokens only
make_traces.py     step-by-step solutions for the training questions, one format per prompt
mine.py            training questions the adapter still gets wrong when sampling (input to GRPO)
make_split.py      train_split.csv (1600) + heldout.csv (200), deterministic
eval_forms.py      accuracy per question form
run_trials.py      runs the trials, retrains the best on all of train.csv, runs GRPO on top
run_hpc_trials.sbatch   Slurm job for run_trials.py

results/
  stage1_grpo_sweeps/   logs, sweep results, submissions and the original README of stage 1
  stage2_trace_sft/         logs, submission (0.988) and the original README of stage 2
  stage3_self_check/        scores, predictions with working, loss/reward histories, submissions
artifacts/
  stage1_grpo_sweeps/  stage2_trace_sft/  stage3_self_check/     LoRA adapters of each stage
```

Only the current code is kept at the root. The scripts of stages 1 and 2 (starter kit, sweeps, Mac experiment drivers, HPC notebooks) are in the git history, at commit `e21e71b`.

Inside `results/stage3_self_check/`:

| Folder | Contents |
|---|---|
| `trials/` | Score tables of rounds 1–3 (`summary_round*.json`) |
| `eval/` | Predictions (`.csv`) and full completions (`.jsonl`) of every model on validation and held-out |
| `sft/`, `grpo/` | Loss and reward histories and settings of each training run |
| `trials_final/` | The models retrained on all of `train.csv`: validation predictions and Kaggle submissions (`chk_e5x2`: 0.994; `chk2_e5x2`: `submission_grpo.csv` scored 1.0) |
| `quick/`, `seeds/` | Earlier HPC runs: `tens_e5x3`, `low2`, seeds and dropout |

## Reproducing the final model

The course data is not in the repo. Copy `train.csv`, `validation.csv` and `test.csv` into the repo root.

```bash
pip install -r requirements.txt
python reward.py                                            # parser and reward self-tests
python run_trials.py --trials chk2_e5x2 --best chk2_e5x2    # SFT on the split, scoring, final SFT, GRPO
```

On a CUDA GPU this takes about an hour. Outputs go to `runs/hpc/` (not committed); the submissions are `runs/hpc/trials_final/chk2_e5x2/submission.csv` (SFT only) and `submission_grpo.csv` (SFT + GRPO). Finished steps are skipped when the script is run again. On Slurm, edit the paths at the top of `run_hpc_trials.sbatch` and submit it.

To predict with the committed adapter:

```bash
python baseline.py predict --adapter artifacts/stage3_self_check/chk2_e5x2-sft-grpo \
    --data test.csv --output runs/submission.csv --precision fp32
```

## Rules we follow

- At most 1,000,000 trainable parameters (`CAP` in `baseline.py`).
- Training uses only the provided training questions. `make_traces.py` and `mine.py` refuse validation and test files.
- Inference is one greedy completion of at most 128 new tokens with a fixed prompt and parser; no arithmetic is computed by code.
- GRPO is run after the SFT warm start, and both models are scored separately.
- The step-by-step solutions are generated by code for the training questions and each is checked against the provided label. The TA approved this, and the per-line GRPO reward, on 2026-12-06. The self-check formats also train on solutions with a deliberate wrong line that is then caught and corrected (the wrong line is left out of the loss); this goes beyond that approval and should be confirmed with the TA.

## Things worth knowing

- **TRL `max_prompt_length` truncates from the left**, which drops the question itself. The starter value 128 is too short for every prompt except the original one; `run_trials.py` uses 448.
- **TRL measures the KL term against the base model with the adapter off.** GRPO started from an SFT adapter needs `--beta 0`, or it is pulled back toward the untrained model.
- **Precision changes greedy outputs.** All stage 3 models were trained and scored in FP32 (`--precision fp32`).
- **`batch * accum` must be a multiple of `--num-gen`**; prompts per optimizer step = `batch * accum / num_gen`.
- A prompt name is a contract: a solution format in `make_traces.py` needs a prompt of the same name in `reward.py`, and an adapter is evaluated with the prompt stored in its `run_config.json`.
