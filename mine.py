"""Select the TRAINING questions GRPO can still learn from (data filtering; allowed by the project rules).

GRPO's gradient for a question is zero when every sampled completion gets the same reward. For an adapter that is
already ~93% correct on the hard form, most groups are all-correct. This script samples N completions per training
question and keeps the questions where the adapter was wrong at least once (the same label check as the GRPO reward;
no arithmetic is computed by code). The output is a CSV with the columns of train.csv, for `baseline.py train --data`.

Usage: python mine.py --adapter runs/x/adapter --data train.csv --output runs/x/mined.csv
"""
import argparse, csv, json, random, re, time
from pathlib import Path
from reward import messages, parse_answer


def main(a):
    """Sample completions for the training questions of one form and save the questions worth training on.

    Each question matching --expr-regex gets --samples completions at --temp. Questions are then grouped by the
    number of correct samples: mixed (some right, some wrong), never correct, always correct. The output keeps
    all mixed and never-correct questions plus --keep-easy random always-correct ones.

    Args:
        a: the parsed arguments (see the parser at the bottom of this file).

    Writes:
        a.output                  CSV with the columns of the input, only the kept questions
        a.output with .json       the settings and the number of correct samples for every question sampled

    Raises:
        AssertionError: if --data looks like a validation or test file.
    """
    import torch
    from peft import PeftModel
    from baseline import load_base
    random.seed(a.seed); torch.manual_seed(a.seed)
    assert 'validation' not in a.data.name and 'test' not in a.data.name, 'mine training questions only'
    model, tok, _, device = load_base(a.device, precision=a.precision)
    model = PeftModel.from_pretrained(model, str(a.adapter)); model.eval()
    saved = a.adapter / 'run_config.json'
    prompt = a.prompt or (json.loads(saved.read_text()).get('prompt', 'orig') if saved.exists() else 'orig')
    rows = list(csv.DictReader(open(a.data, newline='')))
    pool = [r for r in rows if re.fullmatch(a.expr_regex, r['expression'])]
    print(f'Sampling {a.samples} completions at temperature {a.temp} for {len(pool)} questions matching {a.expr_regex!r} (prompt: {prompt})')
    right = {}; start = time.monotonic()   # right: question id -> number of correct samples
    for i in range(0, len(pool), a.batch):
        b = pool[i:i + a.batch]
        ps = [tok.apply_chat_template(messages(r['expression'], prompt), tokenize=False, add_generation_prompt=True) for r in b]
        inp = tok(ps, padding=True, add_special_tokens=False, return_tensors='pt').to(device)
        with torch.inference_mode():
            ids = model.generate(**inp, max_new_tokens=a.max_tokens, do_sample=True, temperature=a.temp, top_p=1.0, top_k=0,
                                 num_return_sequences=a.samples, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(ids[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)
        for j, r in enumerate(b):
            right[r['id']] = sum(parse_answer(t) == int(r['answer']) for t in texts[j * a.samples:(j + 1) * a.samples])
        if (i // a.batch) % 10 == 0: print(f'  {i + len(b)}/{len(pool)} questions  {time.monotonic() - start:.0f}s', flush=True)
    mixed = [r for r in pool if 0 < right[r['id']] < a.samples]
    never = [r for r in pool if right[r['id']] == 0]
    always = [r for r in pool if right[r['id']] == a.samples]
    # All-correct questions give no gradient; a few are kept so the selection is not only the model's failures.
    extra = random.sample(always, min(a.keep_easy, len(always)))
    keep = mixed + never + extra
    total = sum(right.values())
    print(f'Sampled accuracy: {total}/{len(pool) * a.samples} = {total / max(1, len(pool) * a.samples):.1%}')
    print(f'Questions: {len(mixed)} mixed, {len(never)} never correct, {len(always)} always correct -> kept {len(keep)} ({len(extra)} always-correct)')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(keep)
    a.output.with_suffix('.json').write_text(json.dumps({'samples': a.samples, 'temp': a.temp, 'correct_per_question': right}, indent=1))
    print(f'Wrote {len(keep)} questions to {a.output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--adapter', type=Path, required=True); p.add_argument('--data', type=Path, default=Path('train.csv'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--prompt', default=None, help='default: the prompt saved with the adapter')
    p.add_argument('--expr-regex', dest='expr_regex', default=r'\d\d \* \d\d [-+] \d+', help='question form to mine (default: 2-digit x 2-digit)')
    p.add_argument('--samples', type=int, default=16); p.add_argument('--temp', type=float, default=1.0)
    p.add_argument('--keep-easy', dest='keep_easy', type=int, default=40, help='always-correct questions to keep as well')
    p.add_argument('--max-tokens', dest='max_tokens', type=int, default=128); p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    p.add_argument('--precision', default='auto', choices=['auto', 'fp32', 'bf16', 'fp16'])
    main(p.parse_args())
