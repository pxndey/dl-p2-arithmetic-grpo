import csv
import random
import statistics
import torch
from peft import PeftModel
from baseline_v2 import load_base
from reward import messages, parse_answer
from reward_v2 import weighted_reward

random.seed(0)
rows = [r for r in csv.DictReader(open("train.csv")) if r["difficulty"] == "hard"]
rows = random.sample(rows, 12)

model, tok, _ = load_base()
model = PeftModel.from_pretrained(model, "sft/adapter")
model.eval()
model.config.use_cache = True

for temp in (0.9, 1.2):
    print(f"=== temperature {temp} ===")
    var_groups = 0
    any_correct = 0
    all_correct = 0
    rewards_all = []
    for r in rows:
        prompt = tok.apply_chat_template(messages(r["expression"]), tokenize=False, add_generation_prompt=True)
        inputs = tok([prompt] * 16, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            ids = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=True,
                temperature=temp,
                top_p=1.0,
                top_k=0,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        rs = weighted_reward(texts, [int(r["answer"])] * 16, [r["difficulty"]] * 16, [r["expression"]] * 16)
        rewards_all.extend(rs)
        n_correct = sum(parse_answer(t) == int(r["answer"]) for t in texts)
        std = statistics.pstdev(rs)
        var_groups += std > 1e-6
        any_correct += n_correct > 0
        all_correct += n_correct == 16
        print(f"{r['expression']:>18} gold={r['answer']:>6} correct={n_correct:>2}/16 reward_std={std:.2f}")
    print(f"groups with reward variance: {var_groups}/{len(rows)}")
    print(f"groups with >=1 correct: {any_correct}/{len(rows)}")
    print(f"groups all correct: {all_correct}/{len(rows)}")
    print(f"mean reward: {statistics.mean(rewards_all):.3f}")
    print()
