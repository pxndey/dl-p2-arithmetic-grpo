"""Validation accuracy broken down by question form (evaluation only: compares predictions to provided labels).

The difficulty column of the data mixes question forms; almost all remaining errors are in one form
('a * b ± c' with two 2-digit factors), so accuracy is reported per form. Each prediction file is a CSV with
columns id, answer, as written by `baseline.py predict`. Labels are read from validation.csv and, if present,
heldout.csv in the current directory (so the module must be imported or run from the repo root).

Usage: python eval_forms.py runs/<run>/val.csv [more.csv ...] [--combine]
  --combine   also print one line for all the files together (e.g. validation + held-out)

form() is also imported by make_split.py and run_trials.py."""
import csv, re, sys

def form(e):
    """Name of the question form of an expression, one of FORMS.

    Decided from the shape of the expression only: parentheses, then the number of operators, then whether the
    multiplication comes first. 'HARD a*b±c (2x2)' is every 'a * b ± c' question; the size of the factors is
    not checked.

    Args:
        e: the expression, e.g. '47 * 36 - 15'.

    Returns:
        The form name, e.g. 'HARD a*b±c (2x2)'.
    """
    if '(' in e: return 'hard (x-y)*d'
    ops = re.findall(r'[-+*]', e)
    if len(ops) == 1: return {'+': 'easy a+b', '-': 'easy a-b', '*': 'medium a*b'}[ops[0]]
    return 'HARD a*b±c (2x2)' if ops[0] == '*' else 'medium a±b*c'

import os
# Labels from validation.csv, plus heldout.csv (held-out TRAINING questions) when it exists.
gold = {r['id']: r for f in ('validation.csv', 'heldout.csv') if os.path.exists(f) for r in csv.DictReader(open(f))}
# The forms in the order they are printed.
FORMS = ['easy a+b', 'easy a-b', 'medium a*b', 'medium a±b*c', 'hard (x-y)*d', 'HARD a*b±c (2x2)']
def report(label, preds):
    """Print one line with the accuracy of a set of predictions: overall, then right/total for each form.

    Args:
        label: text printed at the start of the line (the file name).
        preds: rows with 'id' and 'answer'; every id must be in validation.csv or heldout.csv.
    """
    right = {f: [0, 0] for f in FORMS}
    for p in preds:
        g = gold[p['id']]; f = form(g['expression'])
        right[f][0] += int(p['answer']) == int(g['answer']); right[f][1] += 1
    tot = sum(v[0] for v in right.values()), sum(v[1] for v in right.values())
    print(f"{label}: all {tot[0]}/{tot[1]} = {tot[0]/tot[1]:.1%} | " + ' | '.join(f"{f} {v[0]}/{v[1]}" for f, v in right.items()))

if __name__ == '__main__':
    paths = [p for p in sys.argv[1:] if p != '--combine']
    allp = []
    for path in paths:
        preds = list(csv.DictReader(open(path))); allp += preds; report(path, preds)
    if '--combine' in sys.argv and len(paths) > 1: report('  COMBINED', allp)
