"""Deterministic split of train.csv into train_split.csv (used for training) and heldout.csv
(training questions never trained on, used as a second validation set). Seeded; rerunning gives the same split."""
import csv, random
from eval_forms import form

HOLD = {'HARD a*b±c (2x2)': 100}   # per-form held-out counts; other forms get DEFAULT
DEFAULT = 20
rows = list(csv.DictReader(open('train.csv', newline='')))
rng = random.Random(0)
held = set()
for f in sorted({form(r['expression']) for r in rows}):
    ids = sorted(r['id'] for r in rows if form(r['expression']) == f)
    held |= set(rng.sample(ids, HOLD.get(f, DEFAULT)))
for name, keep in [('train_split.csv', lambda r: r['id'] not in held), ('heldout.csv', lambda r: r['id'] in held)]:
    with open(name, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(r for r in rows if keep(r))
print(f'train_split.csv: {len(rows) - len(held)} rows | heldout.csv: {len(held)} rows')
