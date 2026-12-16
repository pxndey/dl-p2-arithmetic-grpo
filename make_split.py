"""Deterministic split of train.csv into train_split.csv (used for training) and heldout.csv
(training questions never trained on, used as a second validation set). Seeded; rerunning gives the same split.

The held-out questions are drawn per question form (eval_forms.form): 100 of the hard 'a * b ± c' form, where
the remaining errors are, and 20 of every other form. Trials are trained on train_split.csv and compared on
validation.csv + heldout.csv; the chosen model is then retrained on all of train.csv (see run_trials.py).

Usage (from the repo root, with train.csv there): python make_split.py
This is a script: it runs when executed or imported, and overwrites train_split.csv and heldout.csv."""
import csv, random
from eval_forms import form

HOLD = {'HARD a*b±c (2x2)': 100}   # per-form held-out counts; other forms get DEFAULT
DEFAULT = 20
rows = list(csv.DictReader(open('train.csv', newline='')))
rng = random.Random(0)
held = set()   # ids of the held-out questions
# Forms and ids are sorted before sampling so that the split does not depend on the row order of train.csv.
for f in sorted({form(r['expression']) for r in rows}):
    ids = sorted(r['id'] for r in rows if form(r['expression']) == f)
    held |= set(rng.sample(ids, HOLD.get(f, DEFAULT)))
for name, keep in [('train_split.csv', lambda r: r['id'] not in held), ('heldout.csv', lambda r: r['id'] in held)]:
    with open(name, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(r for r in rows if keep(r))
print(f'train_split.csv: {len(rows) - len(held)} rows | heldout.csv: {len(held)} rows')
