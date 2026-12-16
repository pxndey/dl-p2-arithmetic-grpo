# Deep Learning Project 2: integer arithmetic with LoRA, SFT and GRPO

We adapt `Qwen/Qwen2.5-0.5B-Instruct` to integer arithmetic with a LoRA adapter (r=8 on `q_proj` and `v_proj`, 540,672 trainable parameters; the limit is 1,000,000). The model is scored by exact match on Kaggle, from one greedy completion of at most 128 new tokens that ends in `FINAL: <int>`.

**Final model:** `artifacts/stage3_self_check/chk2_e5x2-sft-grpo/`: SFT on self-checking step-by-step solutions of the training questions, then GRPO. It scores **1.00000 on the Kaggle public leaderboard** (180 of the 600 test questions) and 0.99523 on the private leaderboard (the other 420), and 299/300 on validation; the SFT-only model before GRPO scores 300/300 on validation.

## How we got here

We worked in eight rounds (Rounds 0–7, the same numbering as the report). Each round tested one idea against the best model so far, and its result decided the next round. Validation is exact match on the 300 validation questions.

| Round | Idea | Validation | Kaggle public | Results folder |
|---|---|---:|---:|---|
| 0 | Base model and the starter GRPO (150 steps) | 46.7% base, 46.3% after GRPO | – | `stage1_grpo_sweeps` |
| 1 | SFT on one-step traces, then GRPO | 93.0% | 0.92777 | `stage1_grpo_sweeps` |
| 2 | Ray Tune sweep of SFT (10 trials) and GRPO (9 trials) | 95.3% | 0.91666 | `stage1_grpo_sweeps` |
| 3 | `steps` prompt (one operation per line, no prose), then GRPO on it | 69.7% untrained, 93.3% after GRPO | 0.899 | `stage2_trace_sft` |
| 4 | Diagnostic of the hardest form; rejection-sampling SFT and focused GRPO | 94.0% | 0.90 | `stage2_trace_sft` |
| 5 | SFT on step-by-step solutions that split 2-digit products (`tens` format) | 99.0% | 0.98888 | `stage2_trace_sft` |
| 6 | GRPO with a per-step reward on top of the Round 5 model | 98.3–99.3% | not submitted | `stage2_trace_sft` |
| 7 | Self-checking solutions (`tens_chk`, then `tens_chk2`), then GRPO | 98.7% (`tens_chk`), 100% (`tens_chk2`), 99.7% (`tens_chk2` + GRPO) | 0.99444 (`tens_chk`), **1.00000** (`tens_chk2` + GRPO) | `stage3_self_check` |

The details of each round are in the report and in the results folder of each stage.

## Setup

**Requirements**

- Python 3.9 or newer. The pinned packages in `requirements.txt` all require at least 3.9.
- A CUDA GPU for the full pipeline (`run_trials.py`); it was run on an A100 with 16 GB of RAM requested. The individual scripts (`baseline.py`, `sft.py`, `mine.py`) also run on Apple Silicon (MPS) or CPU, in FP32 and more slowly.
- Internet access on the first run, to download `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face (about 1 GB). Set `HF_HOME` to choose where it is cached.

**Install**

```bash
git clone <this repository>
cd dl-p2-arithmetic-grpo
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python reward.py          # self-tests of the parser and rewards; needs no GPU and no data
```

`requirements.txt` pins `torch==2.7.1`, `transformers==4.52.4`, `trl==0.18.1`, `peft==0.15.2`, `accelerate==1.7.0` and `datasets==3.6.0`. Keep these versions: all results were produced with them, and the TRL trainer interface changes between releases. On a Linux GPU machine, install the `torch` build that matches your CUDA version if the default one does not.

## Data

The course data is not redistributed in this repo (it is in `.gitignore`). Copy the three files provided by the course into the repo root:

| File | Rows | Columns | Use |
|---|---:|---|---|
| `train.csv` | 1800 | `id`, `expression`, `difficulty`, `answer` | The only data used for training |
| `validation.csv` | 300 | `id`, `expression`, `difficulty`, `answer` | Scoring and model selection; 50 questions per form |
| `test.csv` | 600 | `id`, `expression`, no answer | Kaggle submission; 180 rows are the public leaderboard and 420 the private one |

Each row is one integer arithmetic question, for example `train_0023, 15 * 66 - 81, hard, 909`. `difficulty` is `easy`, `medium` or `hard`, in equal numbers. We group the questions more finely, into six forms (`eval_forms.py`):

| Difficulty | Form | Example | Validation rows |
|---|---|---|---:|
| easy | `a + b` | `47 + 38` | 50 |
| easy | `a - b` | `83 - 56` | 50 |
| medium | `a * b` | `17 * 6` | 50 |
| medium | `a + b * c` | `36 + 7 * 8` | 50 |
| hard | `(a - b) * c` | `(43 - 17) * 6` | 50 |
| hard | `a * b - c` | `23 * 14 - 37` | 50 |

The last form, with two 2-digit factors, is where almost all errors are.

Two more files are generated from `train.csv` by `make_split.py` (`run_trials.py` calls it when they are missing):

| File | Rows | Use |
|---|---:|---|
| `train_split.csv` | 1600 | Training set when comparing trials |
| `heldout.csv` | 200 | Training questions never trained on during the comparison: 100 of the hard `a * b ± c` form and 20 of each other form |

The split is seeded, so it is the same on every machine. The model chosen on validation + held-out is then retrained on all of `train.csv`.

A submission is a CSV with columns `id`, `answer`. An answer of `-999999` means the completion had no valid `FINAL:` line.

## Repository layout

```
README.md
requirements.txt   pinned package versions
.gitignore         excludes the course data, generated splits and runs/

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
  stage1_grpo_sweeps/   Rounds 0-2: logs, sweep results, submissions and the original README of stage 1
  stage2_trace_sft/         Rounds 3-6: logs, submission (0.98888) and the original README of stage 2
  stage3_self_check/        Round 7: scores, predictions with working, loss/reward histories, submissions
artifacts/              LoRA adapters of each stage (weights, tokenizer, run_config.json)
  stage1_grpo_sweeps/       sft-adapter, sft-grpo-adapter, sweep-sft-adapter, sweep-grpo-adapter
  stage2_trace_sft/         trace-sft-adapter
  stage3_self_check/        chk_e5x2-sft, chk2_e5x2-sft, chk2_e5x2-sft-grpo (the final model)

Not committed (created locally):
train.csv, validation.csv, test.csv     the course data, see Data
train_split.csv, heldout.csv            written by make_split.py
runs/                                   outputs of every script
```

How the scripts depend on each other: `reward.py` is imported by all of them. `make_traces.py` writes the solutions that `sft.py train` learns from. `mine.py` selects the questions that `baseline.py train` (GRPO) then trains on. `run_trials.py` calls all of them as subprocesses. Each module's docstring describes its inputs, outputs and usage.

Only the current code is kept at the root. The scripts of stages 1 and 2 (starter kit, sweeps, Mac experiment drivers, HPC notebooks) are in the git history, at commit `e21e71b`.

Inside `results/stage3_self_check/`:

| Folder | Contents |
|---|---|
| `trials/` | Score tables of the three trial batches of Round 7 (`summary_round1.json` to `summary_round3.json`; "round" in these file names means batch) |
| `eval/` | Predictions (`.csv`) and full completions (`.jsonl`) of every model on validation and held-out |
| `sft/`, `grpo/` | Loss and reward histories and settings of each training run |
| `trials_final/` | The models retrained on all of `train.csv`: validation predictions and Kaggle submissions (`chk_e5x2`: 0.994; `chk2_e5x2`: `submission_grpo.csv` scored 1.0) |
| `quick/`, `seeds/` | Earlier HPC runs: `tens_e5x3`, `low2`, seeds and dropout |

## Reproducing the final model

After the setup above, with the three data files in the repo root:

```bash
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
