"""Supervised fine-tuning (SFT) warm start of the LoRA adapter, and rejection sampling of training completions.

1. sample: the adapted model samples several completions per TRAINING question; only completions whose
   parsed final answer equals the provided training label are kept (the same check as the GRPO reward;
   no arithmetic is computed by code). Output: JSONL of (id, expression, completion). This is self-distillation,
   used in stages 1 and 2.
2. train:  supervised fine-tuning of a fresh or existing LoRA adapter on a JSONL of completions
   (loss on completion tokens only). The JSONL comes from `sample` or from make_traces.py (step-by-step
   solutions, stages 2 and 3). The result is a normal adapter usable by baseline.py predict/train.

Uses only train.csv questions and labels, as required for an SFT warm start.

Usage:
  python sft.py sample --adapter runs/x/adapter --prompt steps --output runs/x/samples.jsonl
  python sft.py train --samples runs/traces/train.jsonl --prompt tens --epochs 5 --repeat 3 --lr 1e-4 --output runs/sft
"""
import argparse, csv, json, random, re, time
from pathlib import Path
from reward import messages, parse_answer


def has_split(expression, text):
    """Whether a completion uses the tens/units split for the product of an 'a * b ± c' question.

    Format check only (string matching on the question's digits, no arithmetic): the completion must contain
    lines 'a * <tens of b> =' and 'a * <units of b> =' (either factor may be split, either operand order; no
    units line is needed when the units digit is 0).

    Args:
        expression: the question.
        text: the completion.

    Returns:
        True if the split is present, or if the question is not of the form 'a * b ± c'.
    """
    m = re.fullmatch(r'(\d+) \* (\d+) [-+] \d+', expression)
    if not m: return True
    found = {tuple(sorted(p)) for p in re.findall(r'(\d+) \* (\d+) =', text)}
    for x, y in (m.groups(), m.groups()[::-1]):
        need = {tuple(sorted((x, y[0] + '0')))} | ({tuple(sorted((x, y[1])))} if y[1] != '0' else set())
        if need <= found: return True
    return False


def sample(a):
    """Sample completions for training questions and keep the ones with the correct final answer.

    Questions matching --focus-regex (default: 2-digit x 2-digit) all get --focus-samples completions; a random
    --other-questions of the rest get --other-samples each. For each question the correct completions are
    de-duplicated (blank lines removed) and at most --keep-per-question (focus) or --keep-other are kept.
    With --require-split, completions of 'a * b ± c' questions must also use the tens/units split (has_split).

    Args:
        a: the parsed 'sample' arguments (see the parser at the bottom of this file).

    Writes:
        a.output    JSONL, one kept completion per line: id, expression, completion.
    """
    import torch
    from peft import PeftModel
    from baseline import load_base
    random.seed(a.seed); torch.manual_seed(a.seed)
    model, tok, _, device = load_base(a.device)
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    rows = list(csv.DictReader(open(a.data, newline='')))
    focus = [r for r in rows if re.fullmatch(a.focus_regex, r['expression'])]
    other = [r for r in rows if not re.fullmatch(a.focus_regex, r['expression'])]
    other = random.sample(other, min(a.other_questions, len(other)))
    jobs = [(r, a.focus_samples) for r in focus] + [(r, a.other_samples) for r in other]
    kept, stats = [], {'focus': [0, 0], 'other': [0, 0]}  # [questions with >=1 correct, questions]
    start = time.monotonic()
    for n in sorted({n for _, n in jobs}):
        group = [r for r, k in jobs if k == n]
        for i in range(0, len(group), a.batch):
            b = group[i:i + a.batch]
            ps = [tok.apply_chat_template(messages(r['expression'], a.prompt), tokenize=False, add_generation_prompt=True) for r in b]
            inp = tok(ps, padding=True, add_special_tokens=False, return_tensors='pt').to(device)
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=a.max_tokens, do_sample=True, temperature=a.temp, top_p=1.0, top_k=0,
                                     num_return_sequences=n, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(ids[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)
            for j, r in enumerate(b):
                good = list(dict.fromkeys(re.sub(r'\n\s*\n', '\n', t.strip()) for t in texts[j * n:(j + 1) * n] if parse_answer(t) == int(r['answer'])))
                if a.require_split: good = [t for t in good if has_split(r['expression'], t)]
                key = 'focus' if re.fullmatch(a.focus_regex, r['expression']) else 'other'
                stats[key][0] += bool(good); stats[key][1] += 1
                cap = a.keep_per_question if key == 'focus' else a.keep_other
                kept += [{'id': r['id'], 'expression': r['expression'], 'completion': t} for t in good[:cap]]
            print(f'  sampled {i + len(b)}/{len(group)} questions (n={n})  kept so far {len(kept)}  {time.monotonic() - start:.0f}s', flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(''.join(json.dumps(k) + '\n' for k in kept))
    print(f"Kept {len(kept)} correct completions. Questions with >=1 correct: focus {stats['focus'][0]}/{stats['focus'][1]}, other {stats['other'][0]}/{stats['other'][1]}")


def completion_ids(tok, completion, mask_lines=()):
    """Token ids and loss labels for a completion followed by the end-of-turn token.

    Lines listed in mask_lines get label -100: the model reads them as context but is not trained to write them.
    Used for the deliberately wrong line of a check-and-correct trace (make_traces.py --format tens_chk), so the
    model learns to correct an error, not to make it. A token is masked when it starts inside a masked line; the
    newline that ends the line is not masked.

    Args:
        tok: the tokenizer (a fast tokenizer, for the character offsets).
        completion: the completion text.
        mask_lines: 0-based indices of the lines of the completion to leave out of the loss.

    Returns:
        (ids, labels): two lists of the same length; labels equals ids except for -100 at the masked tokens.

    Raises:
        AssertionError: if mask_lines is given but no token was masked.
    """
    text = completion + '<|im_end|>'
    if not mask_lines:
        ids = tok(text, add_special_tokens=False)['input_ids']; return ids, list(ids)
    spans, pos = [], 0
    for i, line in enumerate(completion.split('\n')):
        if i in mask_lines: spans.append((pos, pos + len(line)))
        pos += len(line) + 1
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc['input_ids']
    labels = [-100 if any(s <= a < e for s, e in spans) else t for t, (a, b) in zip(ids, enc['offset_mapping'])]
    assert any(l == -100 for l in labels), 'mask_lines matched no token'
    return ids, labels


def train(a):
    """Fine-tune a LoRA adapter on (question, completion) examples with the usual next-token loss.

    The loss covers the completion tokens only: the prompt, and any line listed in an example's 'mask_lines', are
    context. The adapter is a fresh LoRA (--rank, --targets, alpha = 2 * rank) or the one given by --adapter.

    Preparation of the examples:
      - unless --no-clean, examples whose working lines contain anything but digits, operators, parentheses and
        '=' or '>', or whose last line is not a FINAL line, are dropped (format check only);
      - with --repeat N, examples matching --repeat-regex appear N times per epoch (reweights one question form).

    Optimisation: AdamW without weight decay; learning rate with linear warm-up over the first 10% of the steps,
    then linear decay to zero; gradients accumulated over --batch examples (one forward pass each, no padding)
    and clipped to norm 1. An update whose loss is NaN or whose gradient norm before clipping is at least
    --skip-grad-above is skipped and not counted as a step.

    Args:
        a: the parsed 'train' arguments (see the parser at the bottom of this file).

    Writes to a.output:
        adapter/        the LoRA weights, the tokenizer and run_config.json (the arguments of this run)
        history.json    step, epoch, loss, gradient norm and learning rate of every update
        stats.json      trainable parameters, seconds, device, precision, memory, examples and skipped updates

    Raises:
        AssertionError: if the adapter has more than baseline.CAP trainable parameters.
    """
    import torch
    from peft import PeftModel, LoraConfig, get_peft_model
    from transformers import set_seed
    from baseline import load_base, device_stats, CAP, TARGETS
    set_seed(a.seed)
    # eager attention: on Apple MPS the sdpa backward pass sometimes returns gradients ~1000x too large (NaN in SFT).
    # The base model is loaded in FP32 on every device: this loop has no autocast, and FP32 matches the Mac runs.
    model, tok, precision, device = load_base(a.device, attn=a.attn, precision='fp32')
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter), is_trainable=True)
    else:  # fresh LoRA (same construction as baseline.py train), so SFT can be the first stage and rank/targets can vary
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=a.rank, lora_alpha=2 * a.rank, target_modules=TARGETS[a.targets], lora_dropout=a.dropout, bias='none'))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0 < n <= CAP
    examples = [json.loads(l) for l in open(a.samples)]
    if a.clean:  # keep only plain working lines (digits, operators, '=') followed by the FINAL line; format check only
        ok = lambda t: all(re.fullmatch(r'[\d\s()+\-*=>]+', l) for l in t.strip().splitlines()[:-1]) and t.strip().splitlines()[-1].startswith('FINAL:')
        n0 = len(examples); examples = [e for e in examples if ok(e['completion'])]; print(f'Clean-format filter kept {len(examples)}/{n0}')
    if a.repeat > 1:  # reweighting: repeat the training examples of one question form (default: 2-digit x 2-digit)
        hit = [e for e in examples if re.fullmatch(a.repeat_regex, e['expression'])]
        examples += hit * (a.repeat - 1); print(f'Repeated {len(hit)} examples matching {a.repeat_regex!r} x{a.repeat}')
    seqs = []; masked = 0   # seqs: (input ids, labels) per example, labels -100 on the prompt and on masked lines
    for e in examples:
        prompt = tok.apply_chat_template(messages(e['expression'], a.prompt), tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)['input_ids']
        c_ids, c_lab = completion_ids(tok, e['completion'], e.get('mask_lines', ()))
        seqs.append((p_ids + c_ids, [-100] * len(p_ids) + c_lab)); masked += sum(x != y for x, y in zip(c_ids, c_lab))
    print(f'SFT examples: {len(seqs)}  epochs: {a.epochs}  batch: {a.batch}  lr: {a.lr}' + (f'  completion tokens excluded from the loss: {masked}' if masked else ''))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = a.epochs * ((len(seqs) + a.batch - 1) // a.batch)
    model.train(); step = 0; log = []; start = time.monotonic(); warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / (total - warm))))
    params = [p for p in model.parameters() if p.requires_grad]; skipped = 0
    for ep in range(a.epochs):
        random.Random(a.seed + ep).shuffle(seqs)
        for i in range(0, len(seqs), a.batch):
            b = seqs[i:i + a.batch]; tot = 0.0
            # One example per forward pass (no padding), gradients accumulated over the batch.
            for x, y in b:
                loss = model(input_ids=torch.tensor([x], device=device), labels=torch.tensor([y], device=device)).loss / len(b)
                loss.backward(); tot += loss.item()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            # Apple MPS occasionally returns corrupted gradients (norm ~1e4 vs ~0.5 typical); skip those updates.
            if not (tot == tot and gn == gn and gn < a.skip_grad_above):
                skipped += 1; print(f'  step {step + 1}: loss {tot:.4f} grad_norm {gn:.1f} -> skipped (total skipped {skipped})', flush=True); opt.zero_grad(); continue
            opt.step(); sched.step(); opt.zero_grad(); step += 1
            log.append({'step': step, 'epoch': ep, 'loss': tot, 'grad_norm': gn, 'lr': sched.get_last_lr()[0]})
            if step % 10 == 0 or step == total or step <= 5: print(f'  step {step}/{total}  loss {tot:.4f}  grad_norm {gn:.3f}', flush=True)
            if a.max_steps and step >= a.max_steps: break
        if a.max_steps and step >= a.max_steps: break
    out = a.output / 'adapter'
    model.save_pretrained(str(out)); tok.save_pretrained(str(out))
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    (out / 'run_config.json').write_text(json.dumps(cfg, indent=2))
    (a.output / 'history.json').write_text(json.dumps(log, indent=2))
    stats = {'trainable_parameters': n, 'seconds': time.monotonic() - start, 'device': device, 'precision': precision,
             **device_stats(device), 'examples': len(seqs), 'epochs': a.epochs, 'skipped_updates': skipped, 'seed': a.seed}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)


if __name__ == '__main__':
    # s = arguments of 'sample', t = arguments of 'train'.
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--adapter', type=Path, default=None, help='omit to sample from the untrained base model'); s.add_argument('--data', type=Path, default=Path('train.csv'))
    s.add_argument('--output', type=Path, required=True); s.add_argument('--prompt', default='steps')
    s.add_argument('--focus-regex', dest='focus_regex', default=r'\d\d \* \d\d [-+] \d+')
    s.add_argument('--focus-samples', dest='focus_samples', type=int, default=16)
    s.add_argument('--other-questions', dest='other_questions', type=int, default=300)
    s.add_argument('--other-samples', dest='other_samples', type=int, default=4)
    s.add_argument('--keep-per-question', dest='keep_per_question', type=int, default=4)
    s.add_argument('--require-split', dest='require_split', action='store_true', help='keep only focus-form completions that use the tens/units split')
    s.add_argument('--keep-other', dest='keep_other', type=int, default=1)
    s.add_argument('--temp', type=float, default=0.9); s.add_argument('--max-tokens', dest='max_tokens', type=int, default=128)
    s.add_argument('--batch', type=int, default=2, help='prompts per generate call (x samples each); keep small on MPS'); s.add_argument('--seed', type=int, default=42)
    s.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    t = sub.add_parser('train')
    t.add_argument('--adapter', type=Path, default=None, help='adapter to continue from; omit to start from a fresh LoRA (--rank, --targets)'); t.add_argument('--samples', type=Path, required=True)
    t.add_argument('--rank', type=int, default=8); t.add_argument('--targets', default='qv', choices=['qv', 'attn', 'qvd', 'mlp'], help='fresh LoRA only')
    t.add_argument('--repeat', type=int, default=1, help='repeat examples matching --repeat-regex this many times per epoch'); t.add_argument('--repeat-regex', dest='repeat_regex', default=r'\d\d \* \d\d [-+] \d+')
    t.add_argument('--output', type=Path, required=True); t.add_argument('--prompt', default='steps')
    t.add_argument('--epochs', type=int, default=2); t.add_argument('--attn', default='eager', choices=['eager', 'sdpa']); t.add_argument('--no-clean', dest='clean', action='store_false'); t.add_argument('--skip-grad-above', dest='skip_grad_above', type=float, default=100.0); t.add_argument('--batch', type=int, default=8)
    t.add_argument('--lr', type=float, default=1e-5); t.add_argument('--max-steps', dest='max_steps', type=int, default=0, help='stop early (for testing)'); t.add_argument('--seed', type=int, default=42)
    t.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    t.add_argument('--dropout', type=float, default=0.0, help='LoRA dropout, fresh LoRA only (active in training, off at inference); 0 = the earlier runs')
    a = p.parse_args(); (sample if a.mode == 'sample' else train)(a)
