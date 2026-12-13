"""Step-by-step solution traces for the PROVIDED TRAINING questions (SFT warm start; approved by the course TA).

Intermediate values are computed by code; the final answer is checked against the training label. No new problems
are created and no validation/test data is touched. 2-digit x 2-digit products are split into tens and units of the
second factor (the format of the 'tens' prompt), so each piece is a 2-digit x 1-digit product the model does reliably.
--format tens_sub also splits the final subtraction (tens, then units); --format fine also writes the product by the
tens digit before the product by the tens. Use the prompt with the same name as the format.
Usage: python make_traces.py --data train.csv --format tens --output runs/traces/train.jsonl
"""
import argparse, csv, json, re
from pathlib import Path
from reward import parse_answer


FORMATS = ('tens', 'tens_sub', 'fine')   # each has a prompt of the same name in reward.PROMPTS


def mul_lines(a, b, fmt='tens'):
    """Lines computing a * b; splits b into tens and units when both factors have 2+ digits. Returns (lines, product).
    'fine' also writes a * <tens digit> before a * <tens>, so the x tens step is just "append a zero"."""
    if a < 10 or b < 10:
        return [f'{a} * {b} = {a * b}'], a * b
    t, u, d = b // 10 * 10, b % 10, b // 10
    lines = [f'{a} * {d} = {a * d}'] if fmt == 'fine' and d > 1 else []
    lines.append(f'{a} * {t} = {a * t}')
    if u == 0:
        return lines, a * t
    return lines + [f'{a} * {u} = {a * u}', f'{a * t} + {a * u} = {a * b}'], a * b


def sub_lines(p, c, split):
    """Lines computing p - c; with split, a 2-digit c is subtracted tens first, then units. Returns (lines, result)."""
    t, u = c // 10 * 10, c % 10
    if not split or c < 10 or u == 0:
        return [f'{p} - {c} = {p - c}'], p - c
    return [f'{p} - {t} = {p - t}', f'{p - t} - {u} = {p - c}'], p - c


def trace(e, fmt='tens'):
    assert fmt in FORMATS, fmt
    if m := re.fullmatch(r'\((\d+) - (\d+)\) \* (\d+)', e):          # (x - y) * d
        x, y, d = map(int, m.groups()); z = x - y
        lines = [f'{x} - {y} = {z}', f'{z} * {d} = {z * d}']; r = z * d
    elif m := re.fullmatch(r'(\d+) \* (\d+) - (\d+)', e):             # a * b - c
        a, b, c = map(int, m.groups()); lines, p = mul_lines(a, b, fmt)
        # the subtraction is split only after a split (2-digit x 2-digit) product, as the prompt says
        more, r = sub_lines(p, c, split=fmt != 'tens' and a >= 10 and b >= 10); lines += more
    elif m := re.fullmatch(r'(\d+) \+ (\d+) \* (\d+)', e):            # a + b * c
        a, b, c = map(int, m.groups()); lines, p = mul_lines(b, c, fmt)
        lines.append(f'{a} + {p} = {a + p}'); r = a + p
    elif m := re.fullmatch(r'(\d+) ([-+*]) (\d+)', e):                # a op b
        a, op, b = m.groups(); a, b = int(a), int(b)
        if op == '*': lines, r = mul_lines(a, b, fmt)
        else: r = a + b if op == '+' else a - b; lines = [f'{a} {op} {b} = {r}']
    else:
        raise ValueError(f'unknown form: {e}')
    return '\n'.join(lines + [f'FINAL: {r}'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('train.csv')); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--format', default='tens', choices=FORMATS, help="trace format; train and predict with the prompt of the same name")
    a = p.parse_args()
    assert 'validation' not in a.data.name and 'test' not in a.data.name, 'traces are for training data only'
    rows = list(csv.DictReader(open(a.data, newline='')))
    out = []
    for r in rows:
        t = trace(r['expression'], a.format)
        assert parse_answer(t) == int(r['answer']), (r, t)   # every trace must end in the provided label
        out.append({'id': r['id'], 'expression': r['expression'], 'completion': t})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(''.join(json.dumps(o) + '\n' for o in out))
    print(f'Wrote {len(out)} traces ({a.format} format) to {a.output}; all match the training labels.')
    for o in out[:3]: print('---', o['expression']); print(o['completion'])
