"""Optional SFT warm start: teach the trace format before GRPO.

Uses only the provided training questions/answers (traces are decompositions
built by make_traces.py). Same LoRA shape as the GRPO runs (r=8, alpha=16,
q_proj+v_proj) so the resulting adapter can be handed straight to
baseline_v2.py --init-adapter and the parameter count stays identical.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def main(a):
    out = Path(a.output)
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")

    rows = [json.loads(line) for line in open(a.data)]
    ds = Dataset.from_list(
        [
            {
                "prompt": tok.apply_chat_template(
                    r["prompt"], tokenize=False, add_generation_prompt=True
                ),
                "completion": r["completion"],
            }
            for r in rows
        ]
    )
    print(f"{len(ds)} examples")

    cfg = SFTConfig(
        output_dir=str(out),
        num_train_epochs=a.epochs,
        max_steps=a.steps,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        max_length=256,
        completion_only_loss=True,
        packing=False,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=a.seed,
    )
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=a.rank,
        lora_alpha=2 * a.rank,
        target_modules=a.targets.split(","),
        lora_dropout=0.0,
        bias="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        processing_class=tok,
        train_dataset=ds,
        peft_config=lora,
    )
    n = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n:,}")

    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    stats = {
        "trainable_parameters": n,
        "seconds": time.monotonic() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "gpu": torch.cuda.get_device_name(),
        "epochs": a.epochs,
        "steps": trainer.state.global_step,
        "lr": a.lr,
        "batch": a.batch,
        "accum": a.accum,
        "rank": a.rank,
        "data": str(a.data),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    (out / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="train_traces.jsonl")
    p.add_argument("--output", default="sft")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=-1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--targets", default="q_proj,v_proj")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
