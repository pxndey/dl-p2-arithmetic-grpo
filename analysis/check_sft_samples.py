import csv
import torch
from peft import PeftModel
from baseline_v2 import load_base
from reward import messages, parse_answer

model, tok, _ = load_base()
model = PeftModel.from_pretrained(model, "sft/adapter")
model.eval()
model.config.use_cache = True

rows = [r for r in csv.DictReader(open("train.csv")) if r["difficulty"] == "hard"][:3]
for r in rows:
    prompt = tok.apply_chat_template(messages(r["expression"]), tokenize=False, add_generation_prompt=True)
    inputs = tok([prompt] * 8, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode():
        ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=True,
            temperature=0.9,
            top_p=1.0,
            top_k=0,
            pad_token_id=tok.pad_token_id,
        )
    texts = tok.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print("EXPR", r["expression"], "ANS", r["answer"])
    for t in texts:
        print(repr(t), "->", parse_answer(t))
    print("---")
