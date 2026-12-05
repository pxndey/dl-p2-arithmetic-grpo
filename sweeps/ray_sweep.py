#!/usr/bin/env python3
"""Ray Tune sweep for Deep Learning P2.

Stage 1 sweeps SFT warm-start configs (LoRA rank/targets, lr, epochs).
Stage 2 takes the best SFT adapter and sweeps GRPO hyperparameters.

Each trial runs in a fresh subprocess using the project venv, so the Ray
controller env never imports torch and GPU memory is released between trials.
One GPU, one trial at a time.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from ray import tune
from ray.tune import RunConfig, Tuner, TuneConfig

PROJECT = Path("/storage/pxndey/dl-p2/starter")
PY = "/storage/pxndey/dl-p2/.venv/bin/python"
SWEEPS = Path("/storage/pxndey/dl-p2/sweeps")
RUNS = SWEEPS / "runs"
HF_HOME = "/storage/pxndey/hf"
TRAIN_TRACES = PROJECT / "train_traces.jsonl"
TRAIN_MH = PROJECT / "train_mh.csv"
TRAIN_HARD = SWEEPS / "train_hard.csv"

SFT_CONFIGS = [
    {"name": "sft_qv_r8_lr1e-4_e2", "targets": "q_proj,v_proj", "rank": 8, "lr": 1e-4, "epochs": 2},
    {"name": "sft_qv_r14_lr1e-4_e2", "targets": "q_proj,v_proj", "rank": 14, "lr": 1e-4, "epochs": 2},
    {"name": "sft_qkvo_r7_lr1e-4_e2", "targets": "q_proj,k_proj,v_proj,o_proj", "rank": 7, "lr": 1e-4, "epochs": 2},
    {"name": "sft_qvo_r9_lr1e-4_e2", "targets": "q_proj,v_proj,o_proj", "rank": 9, "lr": 1e-4, "epochs": 2},
    {"name": "sft_qv_r8_lr5e-5_e2", "targets": "q_proj,v_proj", "rank": 8, "lr": 5e-5, "epochs": 2},
    {"name": "sft_qv_r8_lr2e-4_e2", "targets": "q_proj,v_proj", "rank": 8, "lr": 2e-4, "epochs": 2},
    {"name": "sft_qv_r8_lr1e-4_e1", "targets": "q_proj,v_proj", "rank": 8, "lr": 1e-4, "epochs": 1},
    {"name": "sft_qv_r8_lr1e-4_e3", "targets": "q_proj,v_proj", "rank": 8, "lr": 1e-4, "epochs": 3},
    {"name": "sft_qv_r14_lr5e-5_e3", "targets": "q_proj,v_proj", "rank": 14, "lr": 5e-5, "epochs": 3},
    {"name": "sft_qkvo_r7_lr2e-4_e2", "targets": "q_proj,k_proj,v_proj,o_proj", "rank": 7, "lr": 2e-4, "epochs": 2},
]

GRPO_CONFIGS = [
    {"name": "grpo_lr1e-5_t1.2_mh_s150", "lr": 1e-5, "temperature": 1.2, "data": str(TRAIN_MH), "steps": 150},
    {"name": "grpo_lr2e-5_t1.2_mh_s150", "lr": 2e-5, "temperature": 1.2, "data": str(TRAIN_MH), "steps": 150},
    {"name": "grpo_lr5e-6_t1.2_mh_s150", "lr": 5e-6, "temperature": 1.2, "data": str(TRAIN_MH), "steps": 150},
    {"name": "grpo_lr1e-5_t0.9_mh_s150", "lr": 1e-5, "temperature": 0.9, "data": str(TRAIN_MH), "steps": 150},
    {"name": "grpo_lr1e-5_t1.5_mh_s150", "lr": 1e-5, "temperature": 1.5, "data": str(TRAIN_MH), "steps": 150},
    {"name": "grpo_lr1e-5_t1.2_hard_s150", "lr": 1e-5, "temperature": 1.2, "data": str(TRAIN_HARD), "steps": 150},
    {"name": "grpo_lr2e-5_t1.5_hard_s150", "lr": 2e-5, "temperature": 1.5, "data": str(TRAIN_HARD), "steps": 150},
    {"name": "grpo_lr1e-5_t1.2_mh_s100", "lr": 1e-5, "temperature": 1.2, "data": str(TRAIN_MH), "steps": 100},
    {"name": "grpo_lr1e-5_t1.2_hard_s150_g16", "lr": 1e-5, "temperature": 1.2, "data": str(TRAIN_HARD), "steps": 150, "generations": 16, "accum": 8},
]


def run(cmd, log):
    env = os.environ.copy()
    env["HF_HOME"] = HF_HOME
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=3600)
    if p.returncode != 0:
        tail = "\n".join(Path(log).read_text().splitlines()[-40:])
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{tail}")


def score(pred_csv):
    gold = {r["id"]: (int(r["answer"]), r["difficulty"]) for r in csv.DictReader(open(PROJECT / "validation.csv"))}
    rows = list(csv.DictReader(open(pred_csv)))
    out = {}
    for level in ("all", "easy", "medium", "hard"):
        rs = rows if level == "all" else [r for r in rows if gold[r["id"]][1] == level]
        out["overall" if level == "all" else level] = sum(
            int(r["answer"]) == gold[r["id"]][0] for r in rs
        ) / len(rs)
    out["n"] = len(rows)
    return out


def trial_dir(name):
    d = RUNS / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def make_sft_trial(configs):
    def trainable(config):
        cfg = configs[config["config_id"]]
        d = trial_dir(cfg["name"])
        out = d / "sft"
        cmd = [
            PY, "-u", "sft.py",
            "--data", str(TRAIN_TRACES),
            "--epochs", str(cfg["epochs"]),
            "--batch", "8", "--accum", "2",
            "--lr", str(cfg["lr"]),
            "--rank", str(cfg["rank"]),
            "--targets", cfg["targets"],
            "--output", str(out),
        ]
        if cfg.get("steps"):
            cmd += ["--steps", str(cfg["steps"])]
        run(cmd, d / "train.log")
        pred = d / "validation.csv"
        run(
            [PY, "-u", "baseline_v2.py", "predict", "--adapter", str(out / "adapter"),
             "--data", "validation.csv", "--output", str(pred)],
            d / "predict.log",
        )
        metrics = score(pred)
        (d / "result.json").write_text(json.dumps({"config": cfg, "metrics": metrics}, indent=2))
        tune.report(metrics)

    return trainable


def make_grpo_trial(configs):
    def trainable(config):
        cfg = configs[config["config_id"]]
        d = trial_dir(cfg["name"])
        out = d / "grpo"
        gens = cfg.get("generations", 8)
        accum = cfg.get("accum", 4)
        cmd = [
            PY, "-u", "baseline_v2.py", "train",
            "--init-adapter", cfg["init_adapter"],
            "--data", cfg["data"],
            "--steps", str(cfg["steps"]),
            "--generations", str(gens),
            "--batch", "2", "--accum", str(accum),
            "--completion", "96",
            "--lr", str(cfg["lr"]),
            "--temperature", str(cfg["temperature"]),
            "--beta", "0.0",
            "--output", str(out),
        ]
        run(cmd, d / "train.log")
        pred = d / "validation.csv"
        run(
            [PY, "-u", "baseline_v2.py", "predict", "--adapter", str(out / "adapter"),
             "--data", "validation.csv", "--output", str(pred)],
            d / "predict.log",
        )
        metrics = score(pred)
        (d / "result.json").write_text(json.dumps({"config": cfg, "metrics": metrics}, indent=2))
        tune.report(metrics)

    return trainable


def ranked(results, configs):
    rows = []
    for r in results:
        if r.error:
            continue
        cid = r.config["config_id"]
        m = r.metrics or {}
        rows.append({
            "config_id": cid,
            "config": configs[cid],
            "metrics": {k: m.get(k) for k in ("overall", "easy", "medium", "hard")},
            "adapter": str(RUNS / configs[cid]["name"] / ("sft" if "sft" in configs[cid]["name"] else "grpo") / "adapter"),
        })
    rows.sort(key=lambda x: (x["metrics"].get("overall") or 0, x["metrics"].get("hard") or 0), reverse=True)
    return rows


def ensure_hard_csv():
    if TRAIN_HARD.exists():
        return
    rows = [r for r in csv.DictReader(open(PROJECT / "train.csv")) if r["difficulty"] == "hard"]
    with open(TRAIN_HARD, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "expression", "difficulty", "answer"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {TRAIN_HARD}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="run 3-step SFT and GRPO trials")
    p.add_argument("--skip-grpo", action="store_true")
    args = p.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)
    ensure_hard_csv()
    stamp = time.strftime("%Y%m%d_%H%M%S")

    if args.smoke:
        sft_configs = [
            {"name": "smoke_sft", "targets": "q_proj,v_proj", "rank": 8, "lr": 1e-4, "epochs": 1, "steps": 3},
        ]
    else:
        sft_configs = SFT_CONFIGS

    print(f"=== SFT sweep: {len(sft_configs)} trials ===", flush=True)
    sft_tuner = Tuner(
        tune.with_resources(make_sft_trial(sft_configs), {"gpu": 1}),
        param_space={"config_id": tune.grid_search(list(range(len(sft_configs))))},
        tune_config=TuneConfig(num_samples=1, max_concurrent_trials=1),
        run_config=RunConfig(name=f"p2_sft_{stamp}", storage_path=str(SWEEPS), verbose=2),
    )
    sft_results = sft_tuner.fit()
    sft_rows = ranked(sft_results, sft_configs)
    if not sft_rows:
        raise SystemExit("no successful SFT trials")
    sft_best = sft_rows[0]
    (SWEEPS / "sft_best.json").write_text(json.dumps({"best": sft_best, "all": sft_rows}, indent=2))
    print(f"SFT BEST: {sft_best['config']['name']} {sft_best['metrics']}", flush=True)
    if args.skip_grpo or args.smoke:
        print("stopping after SFT (smoke/skip-grpo)", flush=True)
        return

    grpo_configs = [dict(c, init_adapter=sft_best["adapter"]) for c in GRPO_CONFIGS]
    print(f"=== GRPO sweep: {len(grpo_configs)} trials from {sft_best['adapter']} ===", flush=True)
    grpo_tuner = Tuner(
        tune.with_resources(make_grpo_trial(grpo_configs), {"gpu": 1}),
        param_space={"config_id": tune.grid_search(list(range(len(grpo_configs))))},
        tune_config=TuneConfig(num_samples=1, max_concurrent_trials=1),
        run_config=RunConfig(name=f"p2_grpo_{stamp}", storage_path=str(SWEEPS), verbose=2),
    )
    grpo_results = grpo_tuner.fit()
    grpo_rows = ranked(grpo_results, grpo_configs)
    if grpo_rows:
        grpo_best = grpo_rows[0]
        (SWEEPS / "grpo_best.json").write_text(json.dumps({"best": grpo_best, "all": grpo_rows}, indent=2))
        print(f"GRPO BEST: {grpo_best['config']['name']} {grpo_best['metrics']}", flush=True)
    else:
        print("no successful GRPO trials", flush=True)

    (SWEEPS / "sweep_summary.json").write_text(
        json.dumps({"sft": sft_rows, "grpo": grpo_rows}, indent=2)
    )


if __name__ == "__main__":
    main()
