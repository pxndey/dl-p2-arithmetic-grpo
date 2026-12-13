"""Four trials against the remaining 2-digit x 2-digit errors, run as one job (see run_hpc_trials.sbatch).

Seeds, dropout, more epochs, a larger attention LoRA and three finer formats all ended at or below tens_e5x3
(298/300 validation). Its errors are the same in every seed, and every wrong line has a correct last digit and a wrong
leading digit (57 * 70 = 4090, 7566 - 68 = 7508). Trials:

  tens_qvd4   LoRA on q_proj, v_proj and the MLP down_proj at r=4 (every earlier run adapted attention only)
  chk_e5x2    format tens_chk: the subtraction is checked by adding back and redone if the check fails; training
              includes solutions with a deliberate wrong line (left out of the loss) that is caught and corrected
  rev_e5x3    format tens_rev: every result of a 2x2 question is written right to left first, then normally
  hold_grpo   SFT sees only half of the hard-form questions; GRPO trains on the other half

Protocol: every trial trains on train_split.csv (1600 questions) and is scored on validation + held-out (150 hard-form
questions; tens_e5x3 scored 139/150, reused from runs/hpc if present). The best trial is retrained on all of train.csv
and its submission is written to runs/hpc/trials_final/<trial>/submission.csv. Only training questions are trained on.
Finished steps are skipped, so the script can be run again after a timeout.

Usage (from thiago_mac/, on a GPU):  python run_trials.py [--trials a,b] [--best NAME] [--no-final]
"""
import argparse, csv, json, random, re, subprocess, sys, time
from pathlib import Path
from eval_forms import form

PY = sys.executable
RUNS = Path('runs/hpc')
PRECISION = 'fp32'
SEED = 42
FORM = r'\d\d \* \d\d [-+] \d+'      # the 2-digit x 2-digit form
HARD = 'HARD a*b±c (2x2)'
MAX_PROMPT = 320                      # TRL truncates prompts from the LEFT (GRPO only)
SFT_LR = 1e-4
GRPO = dict(lr=5e-5, temp=1.0, steps=300, num_gen=8, beta=0.0)   # for hold_grpo: lower temperature, higher lr than the GRPO-on-top runs

# 'hold' = fraction of the hard-form questions kept away from SFT and given to GRPO.
TRIALS = {
    'tens_e5x3': dict(fmt='tens',     epochs=5, repeat=3, rank=8, targets='qv'),     # baseline, reused if already trained
    'tens_qvd4': dict(fmt='tens',     epochs=5, repeat=3, rank=4, targets='qvd'),
    'chk_e5x2':  dict(fmt='tens_chk', epochs=5, repeat=2, rank=8, targets='qv'),     # each hard question: 2 clean + 2 corrected solutions per epoch
    'rev_e5x3':  dict(fmt='tens_rev', epochs=5, repeat=3, rank=8, targets='qv'),
    'hold_grpo': dict(fmt='tens',     epochs=5, repeat=3, rank=8, targets='qv', hold=0.5),
}


def say(*a): print(*a, flush=True)


def sh(args, log):
    """Run a command; its full output goes to a log file, and lines that are not progress bars are echoed."""
    args = [str(x) for x in args]; log = Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    say('$', ' '.join(args)); t0 = time.time()
    with open(log, 'w') as fh:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            fh.write(line); fh.flush()
            quiet = '%|' in line or 'it/s]' in line or 's/it]' in line or 'generation flags' in line
            step = re.match(r'\s*step (\d+)/', line)          # SFT prints every 10 steps; echo every 100
            if not quiet and not (step and int(step[1]) % 100): print(line, end='', flush=True)
        p.wait()
    say(f'[{time.time() - t0:.0f}s, exit {p.returncode}, log: {log}]')
    if p.returncode: raise RuntimeError(f'Command failed, see {log}')


def predict(adapter, data, out, prompt):
    out = Path(out)
    if not out.exists():
        sh([PY, 'baseline.py', 'predict', '--adapter', adapter, '--data', data, '--output', out, '--batch', 32, '--precision', PRECISION, '--prompt', prompt], out.with_suffix('.log'))
    return out


def score(name, adapter, fmt, sets=('validation', 'heldout'), where=None):
    """Accuracy on validation.csv and heldout.csv: overall and on the hard 2x2 form. Predictions are cached."""
    row = {}; n_ok = n_all = h_ok = h_all = 0
    for s in sets:
        g = {r['id']: r for r in csv.DictReader(open(f'{s}.csv', newline=''))}
        preds = list(csv.DictReader(open(predict(adapter, f'{s}.csv', Path(where or RUNS / 'eval') / f'{name}.{s}.csv', fmt))))
        ok = lambda p: int(p['answer']) == int(g[p['id']]['answer'])
        h = [p for p in preds if form(g[p['id']]['expression']) == HARD]
        row[s] = f'{sum(map(ok, preds))}/{len(preds)}'; row[f'{s} 2x2'] = f'{sum(map(ok, h))}/{len(h)}'
        n_ok += sum(map(ok, preds)); n_all += len(preds); h_ok += sum(map(ok, h)); h_all += len(h)
    row.update({'2x2 correct': h_ok, '2x2 total': h_all, 'all correct': n_ok, 'all': n_all})
    return row


def traces(data, fmt):
    out = RUNS / 'traces' / f'{data}.{fmt}.jsonl'
    if not out.exists(): sh([PY, 'make_traces.py', '--data', f'{data}.csv', '--format', fmt, '--output', out], out.with_suffix('.log'))
    return out


def sft(out, samples, c):
    """SFT from a fresh LoRA with trial settings c; returns the adapter. A folder that exists must hold the same settings."""
    out = Path(out); want = dict(prompt=c['fmt'], epochs=c['epochs'], repeat=c['repeat'], rank=c['rank'], targets=c['targets'], seed=SEED)
    if not (out / 'stats.json').exists():
        sh([PY, 'sft.py', 'train', '--device', 'cuda', '--attn', 'sdpa', '--samples', samples, '--prompt', c['fmt'], '--epochs', c['epochs'],
            '--repeat', c['repeat'], '--repeat-regex', FORM, '--rank', c['rank'], '--targets', c['targets'], '--lr', SFT_LR, '--seed', SEED,
            '--output', out], out.parent / f'{out.name}.train.log')
    rc = json.loads((out / 'adapter' / 'run_config.json').read_text()); got = {k: rc.get(k) for k in want}
    assert got == want, f'{out} holds a different run: {got} != {want}. Delete the folder or rename the trial.'
    return out / 'adapter'


def hold_split(data, frac):
    """Reserve a fraction of the hard-form questions of `data` for GRPO: returns (traces without them, csv with only them)."""
    rows = list(csv.DictReader(open(f'{data}.csv', newline='')))
    hard = sorted(r['id'] for r in rows if re.fullmatch(FORM, r['expression']))
    keep = set(random.Random(SEED).sample(hard, round(len(hard) * frac)))
    part = RUNS / 'trials' / f'{data}.tens.sft_part.jsonl'; unseen = RUNS / 'trials' / f'{data}.grpo_part.csv'; part.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(''.join(l for l in open(traces(data, 'tens')) if json.loads(l)['id'] not in keep))
    with open(unseen, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(r for r in rows if r['id'] in keep)
    say(f'{data}: {len(hard)} hard-form questions, {len(keep)} reserved for GRPO, {len(hard) - len(keep)} left for SFT')
    return part, unseen


def grpo(out, init, data_csv, fmt):
    out = Path(out)
    if not (out / 'stats.json').exists():
        sh([PY, 'baseline.py', 'train', '--data', data_csv, '--init-adapter', init, '--prompt', fmt, '--reward', 'step', '--beta', GRPO['beta'],
            '--lr', GRPO['lr'], '--temp', GRPO['temp'], '--difficulties', 'hard', '--expr-regex', FORM, '--num-gen', GRPO['num_gen'], '--batch', 8, '--accum', 4,
            '--max-prompt-len', MAX_PROMPT, '--steps', GRPO['steps'], '--seed', SEED, '--precision', PRECISION, '--output', out], out.parent / f'{out.name}.train.log')
    return out / 'adapter'


def run_trial(name, c, data, root, eval_dir=None, sets=('validation', 'heldout')):
    """Train one trial on `data` ('train_split' or 'train'); returns {row label: (adapter, scores)}."""
    res = {}
    if 'hold' in c:
        part, unseen = hold_split(data, c['hold'])
        a0 = sft(root / 'sft' / f'{name}_sftpart', part, c); res[f'{name} (SFT part only)'] = (a0, score(f'{name}_sftpart', a0, c['fmt'], sets, eval_dir))
        a1 = grpo(root / 'grpo' / name, a0, unseen, c['fmt']); res[name] = (a1, score(name, a1, c['fmt'], sets, eval_dir))
    else:
        a0 = sft(root / 'sft' / name, traces(data, c['fmt']), c); res[name] = (a0, score(name, a0, c['fmt'], sets, eval_dir))
    return res


def check_tokens(trials):
    """Every training solution must fit in 128 new tokens, and every prompt in MAX_PROMPT (GRPO)."""
    from transformers import AutoTokenizer
    from reward import messages
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')
    n = lambda s: len(tok(s, add_special_tokens=False)['input_ids'])
    say('Tokens for the digits "0426":', n('0426'), '(4 = one token per digit)')
    for fmt in sorted({c['fmt'] for c in trials.values()}):
        ex = [json.loads(l) for l in open(traces('train', fmt))]; traces('train_split', fmt)
        c = max(n(e['completion'] + '<|im_end|>') for e in ex)
        p = max(n(tok.apply_chat_template(messages(e['expression'], fmt), tokenize=False, add_generation_prompt=True)) for e in ex)
        say(f'{fmt:9s} {len(ex)} solutions | longest completion {c:3d} tokens (limit 128) | longest prompt {p:3d} tokens (MAX_PROMPT {MAX_PROMPT})')
        assert c <= 128 and p <= MAX_PROMPT, f'{fmt}: over the token limit'


def ranked(results): return sorted(results, key=lambda k: (-results[k]['2x2 correct'], -results[k]['all correct']))


def show(results, title):
    cols = [c for c in next(iter(results.values())) if c not in ('2x2 total', 'all')]
    w = max(map(len, results)) + 2
    say(f'\n{title}\n' + ' ' * w + ''.join(f'{c:>16s}' for c in cols))
    for k in ranked(results): say(f'{k:{w}s}' + ''.join(f'{str(results[k][c]):>16s}' for c in cols))


def failures(name, sets, where):
    for s in sets:
        g = {r['id']: r for r in csv.DictReader(open(f'{s}.csv', newline=''))}
        bad = [r for r in map(json.loads, open(Path(where) / f'{name}.{s}.jsonl')) if r['prediction'] != int(g[r['id']]['answer'])]
        say(f'\n===== {name} on {s}: {len(bad)} failures')
        for r in bad: say(f"--- {g[r['id']]['expression']}  (answer {g[r['id']]['answer']})\n{r['completion'].strip()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trials', default=','.join(TRIALS), help='comma-separated trial names (default: all)')
    ap.add_argument('--best', default=None, help='trial to retrain on all of train.csv (default: the best on validation + held-out)')
    ap.add_argument('--no-final', dest='final', action='store_false', help='stop after the comparison')
    a = ap.parse_args()
    trials = {n: TRIALS[n] for n in a.trials.split(',')}
    for f in ('train.csv', 'validation.csv', 'test.csv', 'baseline.py', 'sft.py'): assert Path(f).exists(), f'{f} not found: run from the thiago_mac/ folder'
    (RUNS / 'trials').mkdir(parents=True, exist_ok=True); t0 = time.time()
    if not Path('heldout.csv').exists(): sh([PY, 'make_split.py'], RUNS / 'make_split.log')
    sh([PY, 'reward.py'], RUNS / 'trials' / 'reward_selftest.log')
    say(len(trials), 'trials:', ', '.join(trials))
    check_tokens(trials)

    # 1. The trials: trained on train_split.csv, scored on validation + held-out.
    results = {}
    for name, c in trials.items():
        say(f'\n===== {name}: {c}   [{(time.time() - t0) / 60:.0f} min elapsed]')
        results.update({label: row for label, (_, row) in run_trial(name, c, 'train_split', RUNS).items()})
        show(results, 'Results so far (trained on train_split.csv; sorted by hard-form questions right)')
        (RUNS / 'trials' / 'summary.json').write_text(json.dumps(results, indent=2))
    say('\nOne question is 0.67 points on the 150 hard-form questions; differences of 1-2 questions are noise.')

    # 2. Retrain the best trial on all of train.csv and write its submission.
    best = a.best or next(n for n in ranked(results) if n in trials)
    c = TRIALS[best]; base = results.get('tens_e5x3')
    say(f"\nBest trial: {best}  hard form {results[best]['2x2 correct']}/{results[best]['2x2 total']}  all {results[best]['all correct']}/{results[best]['all']}"
        + (f"   | baseline tens_e5x3: {base['2x2 correct']}/{base['2x2 total']}, {base['all correct']}/{base['all']}" if base else ''))
    failures(best, ('validation', 'heldout'), RUNS / 'eval')
    if best == 'tens_e5x3': say('\nThe baseline is still the best: keep the current submission.')
    elif not a.final: say('\n--no-final: not retraining.')
    else:
        final = RUNS / 'trials_final' / best
        res = run_trial(best, c, 'train', final, eval_dir=final, sets=('validation',))
        show({k: v[1] for k, v in res.items()}, f'{best} retrained on all of train.csv (validation only)')
        say('Reference on validation: tens_e5x3 trained on all of train.csv scored 298/300 (48/50 on the hard form).')
        failures(best, ('validation',), final)
        sub = predict(res[best][0], 'test.csv', final / 'submission.csv', c['fmt'])
        new = list(csv.DictReader(open(sub)))
        cur = next((p for p in (RUNS / 'quick/tens_e5x3/submission_SFT_only.csv', Path('submission.csv')) if p.exists()), None)
        old = list(csv.DictReader(open(cur))) if cur else []
        say(f'\nSubmission: {sub} | {len(new)} rows | invalid answers: {sum(r["answer"] == "-999999" for r in new)}'
            + (f' | answers that differ from {cur}: {sum(x["answer"] != y["answer"] for x, y in zip(new, old))}' if old else ''))
    say(f'\nDone in {(time.time() - t0) / 60:.0f} min.')


if __name__ == '__main__':
    main()
