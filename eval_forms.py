"""Validation accuracy broken down by question form (evaluation only: compares predictions to provided labels).
Usage: python eval_forms.py runs/<run>/val.csv [more.csv ...]"""
import csv, re, sys

def form(e):
    if '(' in e: return 'hard (x-y)*d'
    ops = re.findall(r'[-+*]', e)
    if len(ops) == 1: return {'+': 'easy a+b', '-': 'easy a-b', '*': 'medium a*b'}[ops[0]]
    return 'HARD a*b±c (2x2)' if ops[0] == '*' else 'medium a±b*c'

import os
# Labels from validation.csv, plus heldout.csv (held-out TRAINING questions) when it exists.
gold = {r['id']: r for f in ('validation.csv', 'heldout.csv') if os.path.exists(f) for r in csv.DictReader(open(f))}
FORMS = ['easy a+b', 'easy a-b', 'medium a*b', 'medium a±b*c', 'hard (x-y)*d', 'HARD a*b±c (2x2)']
def report(label, preds):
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
