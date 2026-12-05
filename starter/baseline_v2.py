"""P2 experiment driver: same pipeline as baseline.py, but selectable reward,
generation count and advantage scaling. Inference path is identical.

Kept separate from baseline.py so the supplied baseline stays pristine and
reproducible; every run writes the config it used into stats.json.
"""
import argparse
import csv
import json
import time
from pathlib import Path

from reward import messages
from reward_v2 import weighted_reward

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 1_000_000


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime.")
    # V100/T4 do not support native BF16. No FlashAttention or vLLM required.
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")
    return model, tok, bf16


def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(a.seed)
    model, tok, bf16 = load_base()
    if a.init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=a.rank,
                lora_alpha=2 * a.rank,
                target_modules=a.targets.split(","),
                lora_dropout=0.0,
                bias="none",
            ),
        )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n:,}")
    assert 0 < n <= CAP

    with open(a.data, newline="") as f:
        rows = list(csv.DictReader(f))
    ds = Dataset.from_list(
        [
            {
                "prompt": messages(r["expression"]),
                "answer": int(r["answer"]),
                "difficulty": r["difficulty"],
                "expression": r["expression"],
            }
            for r in rows
        ]
    )

    cfg = GRPOConfig(
        output_dir=str(a.output),
        max_steps=a.steps,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,
        num_generations=a.generations,
        max_prompt_length=128,
        max_completion_length=a.completion,
        learning_rate=a.lr,
        temperature=a.temperature,
        top_p=1.0,
        top_k=None,
        beta=a.beta,
        loss_type="grpo",
        num_iterations=1,
        scale_rewards=a.scale_rewards,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=a.seed,
    )
    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        processing_class=tok,
        reward_funcs=weighted_reward,
        train_dataset=ds,
    )
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    a.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(a.output / "adapter"))
    tok.save_pretrained(str(a.output / "adapter"))
    (a.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {
        "trainable_parameters": n,
        "seconds": time.monotonic() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "gpu": torch.cuda.get_device_name(),
        "steps": a.steps,
        "seed": a.seed,
        "data": str(a.data),
        "num_generations": a.generations,
        "per_device_batch": a.batch,
        "grad_accum": a.accum,
        "completion_len": a.completion,
        "lr": a.lr,
        "temperature": a.temperature,
        "beta": a.beta,
        "rank": a.rank,
        "targets": a.targets,
        "scale_rewards": a.scale_rewards,
        "reward": "weighted_reward",
    }
    (a.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


def predict(a):
    import torch
    from peft import PeftModel

    from reward import parse_answer

    model, tok, _ = load_base()
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    model.config.use_cache = True
    with open(a.data, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[: a.limit]
    preds = []
    traces = []
    for i in range(0, len(rows), a.batch):
        batch = rows[i : i + a.batch]
        prompts = [
            tok.apply_chat_template(
                messages(r["expression"]), tokenize=False, add_generation_prompt=True
            )
            for r in batch
        ]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        texts = tok.batch_decode(ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            pred = parse_answer(t)
            preds.append({"id": r["id"], "answer": pred})
            traces.append({"id": r["id"], "completion": t, "prediction": pred})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(preds)
    a.output.with_suffix(".jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    if rows and "answer" in rows[0]:
        for level in ("all", "easy", "medium", "hard"):
            pairs = [
                (r, p) for r, p in zip(rows, preds) if level == "all" or r["difficulty"] == level
            ]
            if pairs:
                print(
                    f"{level}: {sum(int(r['answer']) == p['answer'] for r, p in pairs) / len(pairs):.2%} (n={len(pairs)})"
                )
    print(f"Saved {len(preds)} predictions to {a.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, default=Path("train.csv"))
    t.add_argument("--output", type=Path, default=Path("run_v2"))
    t.add_argument("--steps", type=int, default=150)
    t.add_argument("--rank", type=int, default=8)
    t.add_argument("--targets", default="q_proj,v_proj")
    t.add_argument("--init-adapter", type=Path, default=None)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--generations", type=int, default=8)
    t.add_argument("--batch", type=int, default=2)
    t.add_argument("--accum", type=int, default=2)
    t.add_argument("--completion", type=int, default=96)
    t.add_argument("--temperature", type=float, default=0.9)
    t.add_argument("--beta", type=float, default=0.02)
    t.add_argument("--scale-rewards", action=argparse.BooleanOptionalAction, default=False)
    e = sub.add_parser("predict")
    e.add_argument("--data", type=Path, default=Path("validation.csv"))
    e.add_argument("--adapter", type=Path)
    e.add_argument("--output", type=Path, default=Path("predictions_v2.csv"))
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    (train if a.mode == "train" else predict)(a)
