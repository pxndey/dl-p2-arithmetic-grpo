"""Trials against the remaining 2-digit x 2-digit errors, run as one job (see run_hpc_trials.sbatch).

Round 1 (2026-12-13), hard form right of 150 on validation + held-out: chk_e5x2 142, hold_grpo 141, tens_qvd4 140,
tens_e5x3 (previous best) 139, rev_e5x3 6. chk_e5x2 retrained on all of train.csv scored 0.99444 on Kaggle (598/600).
On the test questions its check caught 4 of 4 wrong subtractions and the redo fixed 3; the fourth was redone wrongly
(2950 - 51 = 2909, then 2999), and the other error was an unchecked addition (24 + 27 = 41).

Round 2 (default trials):
  chk_e5x2    reference: format tens_chk, the subtraction is checked by adding back and redone if the check fails
  chk2_e5x2   format tens_chk2: the redo is done in two steps (tens, then units), not by repeating the same line
  chk2a_e5x2  format tens_chk2a: tens_chk2 plus a check of the addition in 'a + b * c'
Round 2 result: chk2_e5x2 144, chk2a_e5x2 143, chk_e5x2 142. chk2_e5x2 + GRPO scored 1.0 on the public leaderboard
(598/600 on all test questions). Its two errors: a redo that restarted from the check result instead of the product
after an unusual wrong answer, and an unchecked product by the tens (29 * 70 = 1930).

Earlier trials can still be named with --trials.

Protocol: every trial trains on train_split.csv (1600 questions) and is scored on validation + held-out (150 hard-form
questions). The best trial is retrained on all of train.csv, then GRPO is run on top of it (beta=0, mined questions),
as the rules require a GRPO stage. Submissions: runs/hpc/trials_final/<trial>/submission.csv (SFT only) and
submission_grpo.csv (SFT + GRPO). Only training questions are trained on. Finished steps are skipped.

Usage (from the repo root, on a GPU):  python run_trials.py [--trials a,b] [--best NAME] [--no-final] [--no-grpo]
"""
import argparse, csv, json, random, re, subprocess, sys, time
from pathlib import Path
from eval_forms import form

PY = sys.executable                   # every step is run as a subprocess with the same interpreter
RUNS = Path('runs/hpc')               # all outputs go here (not committed)
PRECISION = 'fp32'                    # for GRPO, mining and prediction; sft.py always trains in FP32
SEED = 42
FORM = r'\d\d \* \d\d [-+] \d+'      # the 2-digit x 2-digit form
HARD = 'HARD a*b±c (2x2)'
MAX_PROMPT = 448                      # TRL truncates prompts from the LEFT (GRPO only); the tens_chk2a prompt is the longest
SFT_LR = 1e-4
# GRPO settings: learning rate, sampling temperature, optimizer steps, completions per question, KL weight
# (0 because TRL measures the KL against the base model, not against the SFT adapter).
GRPO = dict(lr=5e-5, temp=1.0, steps=300, num_gen=8, beta=0.0)       # for hold_grpo: GRPO on questions SFT has not seen
GRPO_TOP = dict(lr=2e-5, temp=1.2, steps=300, num_gen=8, beta=0.0)   # GRPO on top of the final SFT model, on mined questions

# One entry per trial. fmt = solution format and prompt name (make_traces.FORMATS); epochs = SFT epochs;
# repeat = times each hard-form example appears per epoch; rank, targets = LoRA shape (baseline.TARGETS).
# 'hold' = fraction of the hard-form questions kept away from SFT and given to GRPO.
TRIALS = {
    'tens_e5x3': dict(fmt='tens',     epochs=5, repeat=3, rank=8, targets='qv'),     # baseline, reused if already trained
    'tens_qvd4': dict(fmt='tens',     epochs=5, repeat=3, rank=4, targets='qvd'),
    'chk_e5x2':  dict(fmt='tens_chk', epochs=5, repeat=2, rank=8, targets='qv'),     # each hard question: 2 clean + 2 corrected solutions per epoch
    'rev_e5x3':  dict(fmt='tens_rev', epochs=5, repeat=3, rank=8, targets='qv'),
    'hold_grpo': dict(fmt='tens',     epochs=5, repeat=3, rank=8, targets='qv', hold=0.5),
    'chk2_e5x2':  dict(fmt='tens_chk2',  epochs=5, repeat=2, rank=8, targets='qv'),
    'chk2a_e5x2': dict(fmt='tens_chk2a', epochs=5, repeat=2, rank=8, targets='qv'),
}
DEFAULT = 'chk_e5x2,chk2_e5x2,chk2a_e5x2'   # the first one is the reference


def say(*a):
    """print, flushed at once so the Slurm log stays in order with the subprocess output."""
    print(*a, flush=True)


def sh(args, log):
    """Run a command; its full output goes to a log file, and lines that are not progress bars are echoed.

    Args:
        args: the command and its arguments (converted to strings).
        log: path of the log file; its folder is created.

    Raises:
        RuntimeError: if the command exits with a non-zero code.
    """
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
    """Greedy predictions of an adapter on a CSV (`baseline.py predict`); skipped if the output exists.

    Args:
        adapter: path of the adapter folder.
        data: CSV of questions.
        out: path of the predictions CSV; the completions go to the same name with .jsonl, the log with .log.
        prompt: prompt name.

    Returns:
        The path of the predictions CSV.
    """
    out = Path(out)
    if not out.exists():
        sh([PY, 'baseline.py', 'predict', '--adapter', adapter, '--data', data, '--output', out, '--batch', 32, '--precision', PRECISION, '--prompt', prompt], out.with_suffix('.log'))
    return out


def score(name, adapter, fmt, sets=('validation', 'heldout'), where=None):
    """Accuracy on validation.csv and heldout.csv: overall and on the hard 2x2 form. Predictions are cached.

    Args:
        name: label of the model; the predictions are saved as <where>/<name>.<set>.csv.
        adapter: path of the adapter folder.
        fmt: prompt name.
        sets: names of the CSV files (without .csv) to score on.
        where: folder for the predictions (default: RUNS/eval).

    Returns:
        A dict with, for each set, '<set>' and '<set> 2x2' as 'right/total' strings, and the totals over the
        sets as ints: '2x2 correct', '2x2 total', 'all correct', 'all'.
    """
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
    """Step-by-step solutions of <data>.csv in format fmt (`make_traces.py`); skipped if the file exists.

    Returns:
        The path of the JSONL file, RUNS/traces/<data>.<fmt>.jsonl.
    """
    out = RUNS / 'traces' / f'{data}.{fmt}.jsonl'
    if not out.exists(): sh([PY, 'make_traces.py', '--data', f'{data}.csv', '--format', fmt, '--output', out], out.with_suffix('.log'))
    return out


def sft(out, samples, c):
    """SFT from a fresh LoRA with trial settings c (`sft.py train`); skipped if the run is finished.

    Args:
        out: folder of the run.
        samples: JSONL of solutions to train on.
        c: the trial settings (an entry of TRIALS).

    Returns:
        The path of the adapter, <out>/adapter.

    Raises:
        AssertionError: if the folder holds a run with different settings (a trial was edited after it was trained).
    """
    out = Path(out); want = dict(prompt=c['fmt'], epochs=c['epochs'], repeat=c['repeat'], rank=c['rank'], targets=c['targets'], seed=SEED)
    if not (out / 'stats.json').exists():
        sh([PY, 'sft.py', 'train', '--device', 'cuda', '--attn', 'sdpa', '--samples', samples, '--prompt', c['fmt'], '--epochs', c['epochs'],
            '--repeat', c['repeat'], '--repeat-regex', FORM, '--rank', c['rank'], '--targets', c['targets'], '--lr', SFT_LR, '--seed', SEED,
            '--output', out], out.parent / f'{out.name}.train.log')
    rc = json.loads((out / 'adapter' / 'run_config.json').read_text()); got = {k: rc.get(k) for k in want}
    assert got == want, f'{out} holds a different run: {got} != {want}. Delete the folder or rename the trial.'
    return out / 'adapter'


def hold_split(data, frac):
    """Reserve a fraction of the hard-form questions of `data` for GRPO, so GRPO trains on questions SFT has not seen.

    Args:
        data: 'train_split' or 'train' (name of the CSV without .csv).
        frac: fraction of the hard-form questions to reserve.

    Returns:
        (path of the 'tens' traces without the reserved questions, path of a CSV with only the reserved questions).
    """
    rows = list(csv.DictReader(open(f'{data}.csv', newline='')))
    hard = sorted(r['id'] for r in rows if re.fullmatch(FORM, r['expression']))
    keep = set(random.Random(SEED).sample(hard, round(len(hard) * frac)))
    part = RUNS / 'trials' / f'{data}.tens.sft_part.jsonl'; unseen = RUNS / 'trials' / f'{data}.grpo_part.csv'; part.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(''.join(l for l in open(traces(data, 'tens')) if json.loads(l)['id'] not in keep))
    with open(unseen, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(r for r in rows if r['id'] in keep)
    say(f'{data}: {len(hard)} hard-form questions, {len(keep)} reserved for GRPO, {len(hard) - len(keep)} left for SFT')
    return part, unseen


def mine(adapter, out, temp):
    """Hard-form training questions the adapter gets wrong at least once in 16 samples (plus 40 it always gets right).

    Runs `mine.py` on train.csv; skipped if the output exists.

    Args:
        adapter: path of the adapter folder.
        out: path of the CSV to write.
        temp: sampling temperature (the same as the GRPO stage that will use the questions).

    Returns:
        The path of the CSV.
    """
    out = Path(out)
    if not out.exists():
        sh([PY, 'mine.py', '--adapter', adapter, '--data', 'train.csv', '--expr-regex', FORM, '--samples', 16, '--temp', temp,
            '--batch', 16, '--seed', SEED, '--precision', PRECISION, '--output', out], out.with_suffix('.log'))
    return out


def grpo(out, init, data_csv, fmt, g=GRPO):
    """GRPO with the per-line reward on top of an existing adapter (`baseline.py train`); skipped if finished.

    Trains on the hard-form questions of data_csv, with 32 completions per optimizer step (4 questions at
    8 completions each).

    Args:
        out: folder of the run.
        init: adapter to start from.
        data_csv: CSV of training questions.
        fmt: prompt name.
        g: GRPO settings (GRPO or GRPO_TOP).

    Returns:
        The path of the adapter, <out>/adapter.
    """
    out = Path(out)
    if not (out / 'stats.json').exists():
        sh([PY, 'baseline.py', 'train', '--data', data_csv, '--init-adapter', init, '--prompt', fmt, '--reward', 'step', '--beta', g['beta'],
            '--lr', g['lr'], '--temp', g['temp'], '--difficulties', 'hard', '--expr-regex', FORM, '--num-gen', g['num_gen'], '--batch', 8, '--accum', 4,
            '--max-prompt-len', MAX_PROMPT, '--steps', g['steps'], '--seed', SEED, '--precision', PRECISION, '--output', out], out.parent / f'{out.name}.train.log')
    return out / 'adapter'


def run_trial(name, c, data, root, eval_dir=None, sets=('validation', 'heldout')):
    """Train and score one trial.

    A normal trial is one SFT run. A trial with 'hold' is SFT without the reserved hard-form questions, then
    GRPO on those questions; both models are scored.

    Args:
        name: trial name (a key of TRIALS).
        c: the trial settings.
        data: 'train_split' or 'train'.
        root: folder for the runs (sft/ and grpo/ inside it).
        eval_dir: folder for the predictions (default: RUNS/eval).
        sets: the sets to score on.

    Returns:
        {row label: (adapter path, scores as returned by score())}.
    """
    res = {}
    if 'hold' in c:
        part, unseen = hold_split(data, c['hold'])
        a0 = sft(root / 'sft' / f'{name}_sftpart', part, c); res[f'{name} (SFT part only)'] = (a0, score(f'{name}_sftpart', a0, c['fmt'], sets, eval_dir))
        a1 = grpo(root / 'grpo' / name, a0, unseen, c['fmt']); res[name] = (a1, score(name, a1, c['fmt'], sets, eval_dir))
    else:
        a0 = sft(root / 'sft' / name, traces(data, c['fmt']), c); res[name] = (a0, score(name, a0, c['fmt'], sets, eval_dir))
    return res


def check_tokens(trials):
    """Every training solution must fit in 128 new tokens, and every prompt in MAX_PROMPT (GRPO).

    Checked before any training, on the solutions of train.csv in every format the trials use (the traces of
    train.csv and train_split.csv are generated here if missing).

    Args:
        trials: {name: settings} of the trials to run.

    Raises:
        AssertionError: if a completion or a prompt is over its limit.
    """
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


def ranked(results):
    """Row labels of `results`, best first: by hard-form questions right, then by all questions right."""
    return sorted(results, key=lambda k: (-results[k]['2x2 correct'], -results[k]['all correct']))


def show(results, title):
    """Print a table of scores, one row per model, best first.

    Args:
        results: {row label: scores as returned by score()}.
        title: line printed above the table.
    """
    cols = [c for c in next(iter(results.values())) if c not in ('2x2 total', 'all')]
    w = max(map(len, results)) + 2
    say(f'\n{title}\n' + ' ' * w + ''.join(f'{c:>16s}' for c in cols))
    for k in ranked(results): say(f'{k:{w}s}' + ''.join(f'{str(results[k][c]):>16s}' for c in cols))


def failures(name, sets, where):
    """Print the questions a model got wrong, with its full working, from the .jsonl files saved by predict.

    Args:
        name: label of the model, as given to score().
        sets: the sets to list.
        where: folder of the predictions.
    """
    for s in sets:
        g = {r['id']: r for r in csv.DictReader(open(f'{s}.csv', newline=''))}
        bad = [r for r in map(json.loads, open(Path(where) / f'{name}.{s}.jsonl')) if r['prediction'] != int(g[r['id']]['answer'])]
        say(f'\n===== {name} on {s}: {len(bad)} failures')
        for r in bad: say(f"--- {g[r['id']]['expression']}  (answer {g[r['id']]['answer']})\n{r['completion'].strip()}")


def main():
    """Run the whole protocol (see the module docstring).

    1. Checks: input files, the held-out split (made if missing), the reward self-tests, the token limits.
    2. Each trial is trained on train_split.csv and scored on validation + held-out; the table is printed after
       every trial and saved to RUNS/trials/summary.json.
    3. Unless --no-final, the best trial (or --best) is retrained on all of train.csv and predicts test.csv;
       unless --no-grpo, GRPO is then run on mined questions on top of it and predicts test.csv too.
       Outputs: RUNS/trials_final/<trial>/.
    """
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trials', default=DEFAULT, help=f'comma-separated trial names (default: {DEFAULT}); all: ' + ','.join(TRIALS))
    ap.add_argument('--best', default=None, help='trial to retrain on all of train.csv (default: the best on validation + held-out)')
    ap.add_argument('--no-final', dest='final', action='store_false', help='stop after the comparison')
    ap.add_argument('--no-grpo', dest='grpo', action='store_false', help='skip GRPO on top of the final model')
    a = ap.parse_args()
    trials = {n: TRIALS[n] for n in a.trials.split(',')}
    for f in ('train.csv', 'validation.csv', 'test.csv', 'baseline.py', 'sft.py'): assert Path(f).exists(), f'{f} not found: run from the repo root, with the course CSV files copied there'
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

    # 2. Retrain the best trial on all of train.csv, write its submission, then GRPO on top.
    best = a.best or next(n for n in ranked(results) if n in trials)
    c = TRIALS[best]; ref = next(iter(trials)); base = results.get(ref)
    say(f"\nBest trial: {best}  hard form {results[best]['2x2 correct']}/{results[best]['2x2 total']}  all {results[best]['all correct']}/{results[best]['all']}"
        + (f"   | reference {ref}: {base['2x2 correct']}/{base['2x2 total']}, {base['all correct']}/{base['all']}" if base and ref != best else ''))
    failures(best, ('validation', 'heldout'), RUNS / 'eval')
    if not a.final: say('\n--no-final: not retraining.')
    else:
        final = RUNS / 'trials_final' / best
        res = run_trial(best, c, 'train', final, eval_dir=final, sets=('validation',))
        rows = {f'{k}, SFT on all of train.csv': v[1] for k, v in res.items()}
        subs = {'SFT only': predict(res[best][0], 'test.csv', final / 'submission.csv', c['fmt'])}
        if a.grpo and 'hold' not in c:      # the rules require a GRPO stage; hold_grpo already has one
            mined = mine(res[best][0], final / 'mined_train.csv', GRPO_TOP['temp'])
            g_adapter = grpo(final / 'grpo_top', res[best][0], mined, c['fmt'], GRPO_TOP)
            rows[f'{best}, SFT + GRPO'] = score(f'{best}_grpo', g_adapter, c['fmt'], ('validation',), final)
            subs['SFT + GRPO'] = predict(g_adapter, 'test.csv', final / 'submission_grpo.csv', c['fmt'])
        show(rows, f'{best}: final models (validation only)')
        say('Earlier models: tens_e5x3 298/300 on validation; chk_e5x2 scored 0.99444 and chk2_e5x2 + GRPO 1.0 on the public leaderboard.')
        failures(best, ('validation',), final)
        first = None
        for label, sub in subs.items():
            new = [r['answer'] for r in csv.DictReader(open(sub))]
            say(f'\nSubmission ({label}): {sub} | {len(new)} rows | invalid answers: {new.count("-999999")}'
                + (f' | answers that differ from the SFT-only file: {sum(x != y for x, y in zip(new, first))}' if first else ''))
            first = first or new
    say(f'\nDone in {(time.time() - t0) / 60:.0f} min.')


if __name__ == '__main__':
    main()
