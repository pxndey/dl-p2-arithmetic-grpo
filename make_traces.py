"""Step-by-step solution traces for the PROVIDED TRAINING questions (SFT warm start; approved by the course TA).

Intermediate values are computed by code; the final answer is checked against the training label. No new problems
are created and no validation/test data is touched. 2-digit x 2-digit products are split into tens and units of the
second factor (the format of the 'tens' prompt), so each piece is a 2-digit x 1-digit product the model does reliably.
--format tens_sub also splits the final subtraction (tens, then units); --format fine also writes the product by the
tens digit before the product by the tens. --format low2 is 'tens' with the final subtraction done on the last two
digits of the product, so no borrow crosses the hundreds. --format tens_chk is 'tens' plus a check line that adds the
subtracted number back; for every 2-digit x 2-digit question it also writes a second solution whose first subtraction is
deliberately wrong, is caught by the check and is redone (that wrong line is listed in 'mask_lines' and sft.py leaves
it out of the loss). tens_chk2 is tens_chk whose redo subtracts in two steps (tens, then units), so the second attempt
is not a repeat of the first; tens_chk2a also checks the addition of 'a + b * c' by subtracting.
--format tens_rev is 'tens' with every result of a 2-digit x 2-digit question written twice,
digits right to left and then normally. Use the prompt with the same name as the format.
Usage: python make_traces.py --data train.csv --format tens --output runs/traces/train.jsonl
"""
import argparse, csv, json, random, re
from pathlib import Path
from reward import parse_answer


FORMATS = ('tens', 'tens_sub', 'fine', 'low2', 'tens_chk', 'tens_rev', 'tens_chk2', 'tens_chk2a')   # each has a prompt of the same name in reward.PROMPTS
CHK = ('tens_chk', 'tens_chk2', 'tens_chk2a')   # formats with a check line; they also get corrected solutions (corrupted_trace)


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


def sub_lines(p, c, mode=None):
    """Lines computing p - c. Returns (lines, result).
    mode 'tens': a 2-digit c is subtracted tens first, then units.
    mode 'low2': c is subtracted from the last two digits of p (plus one hundred when they are smaller than c), and the
    result is added to the remaining hundreds: 6786 - 47 -> 86 - 47 = 39, 6700 + 39 = 6739;
    1836 - 66 -> 136 - 66 = 70, 1700 + 70 = 1770. The borrow never crosses the hundreds."""
    one = [f'{p} - {c} = {p - c}'], p - c
    if mode == 'low2':
        low = p % 100 if p % 100 >= c else p % 100 + 100
        high = p - low
        if high <= 0 or c >= 100: return one        # p - c is already a small subtraction (or c is not 2-digit)
        return [f'{low} - {c} = {low - c}', f'{high} + {low - c} = {p - c}'], p - c
    t, u = c // 10 * 10, c % 10
    if mode != 'tens' or c < 10 or u == 0: return one
    return [f'{p} - {t} = {p - t}', f'{p - t} - {u} = {p - c}'], p - c


def reversed_first(line):
    """'1692 - 15 = 1677' -> '1692 - 15 = 7761 -> 1677': the digits of the result right to left, then the result.
    Written right to left, each digit depends only on digits already written (carries and borrows move leftwards)."""
    lhs, res = line.rsplit(' = ', 1)
    return f'{lhs} = {res[::-1]} -> {res}'


def corrupted_trace(e, key, fmt='tens_chk'):
    """A solution whose checked step is first written wrong (off by 10 or 100, the errors the model makes), followed by
    the check that exposes it, the corrected step and its check. Returns (text, index of the wrong line), or None when
    the format has no check for this question. The wrong line is context only: sft.py leaves it out of the loss.
    'a * b - c' with two 2-digit factors (all CHK formats): the redo repeats the subtraction (tens_chk) or does it in
    two steps, tens then units (tens_chk2, tens_chk2a). 'a + b * c' (tens_chk2a): the addition is redone."""
    rng = random.Random(key)
    if m := re.fullmatch(r'(\d+) \* (\d+) - (\d+)', e):
        a, b, c = map(int, m.groups())
        if a < 10 or b < 10: return None
        lines, p = mul_lines(a, b, fmt); r = p - c
        d = rng.choice([d for d in (10, -10, 100, -100) if r + d > 0])
        redo = [f'{p} - {c} = {r}'] if fmt == 'tens_chk' else sub_lines(p, c, 'tens')[0]
        wrong = len(lines)
        lines += [f'{p} - {c} = {r + d}', f'{r + d} + {c} = {p + d}'] + redo + [f'{r} + {c} = {p}']
    elif fmt == 'tens_chk2a' and (m := re.fullmatch(r'(\d+) \+ (\d+) \* (\d+)', e)):
        a, b, c = map(int, m.groups()); lines, p = mul_lines(b, c, fmt); r = a + p
        d = rng.choice([d for d in (10, -10) if a + d > 0])
        wrong = len(lines)
        lines += [f'{a} + {p} = {r + d}', f'{r + d} - {p} = {a + d}', f'{a} + {p} = {r}', f'{r} - {p} = {a}']
    else:
        return None
    return '\n'.join(lines + [f'FINAL: {r}']), wrong


def trace(e, fmt='tens'):
    assert fmt in FORMATS, fmt
    if m := re.fullmatch(r'\((\d+) - (\d+)\) \* (\d+)', e):          # (x - y) * d
        x, y, d = map(int, m.groups()); z = x - y
        lines = [f'{x} - {y} = {z}', f'{z} * {d} = {z * d}']; r = z * d
    elif m := re.fullmatch(r'(\d+) \* (\d+) - (\d+)', e):             # a * b - c
        a, b, c = map(int, m.groups()); lines, p = mul_lines(a, b, fmt)
        # the subtraction is split only after a split (2-digit x 2-digit) product, as the prompt says
        two = a >= 10 and b >= 10
        mode = None if fmt in ('tens', 'tens_rev') + CHK or not two else 'low2' if fmt == 'low2' else 'tens'
        more, r = sub_lines(p, c, mode); lines += more
        if fmt in CHK and two: lines.append(f'{r} + {c} = {p}')             # check: adding c back must give the product
        if fmt == 'tens_rev' and two: lines = [reversed_first(l) for l in lines]
    elif m := re.fullmatch(r'(\d+) \+ (\d+) \* (\d+)', e):            # a + b * c
        a, b, c = map(int, m.groups()); lines, p = mul_lines(b, c, fmt)
        lines.append(f'{a} + {p} = {a + p}'); r = a + p
        if fmt == 'tens_chk2a': lines.append(f'{r} - {p} = {a}')            # check: subtracting the product must give a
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
        if a.format in CHK and (bad := corrupted_trace(r['expression'], r['id'], a.format)):   # corrected solution
            assert parse_answer(bad[0]) == int(r['answer']), (r, bad)
            out.append({'id': r['id'], 'expression': r['expression'], 'completion': bad[0], 'mask_lines': [bad[1]]})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(''.join(json.dumps(o) + '\n' for o in out))
    print(f'Wrote {len(out)} traces ({a.format} format) to {a.output}; all match the training labels.')
    for o in out[:3] + [o for o in out if 'mask_lines' in o][:1]: print('---', o['expression'], '(line(s) left out of the loss: %s)' % o['mask_lines'] if 'mask_lines' in o else ''); print(o['completion'])
