"""Shared answer parser and GRPO reward; no GPU dependencies."""
import re
INVALID = -999999

def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

def arithmetic_reward(completions, answer, **kwargs):
    # Conversational TRL datasets yield list-of-message completions.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    return [1.0 if parse_answer(t) == int(a) else
            0.1 if parse_answer(t) != INVALID else 0.0
            for t,a in zip(texts,answer)]

PROMPTS = {
    # Starter prompt (default).
    'orig': 'Calculate {e}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42',
    # Asks for one operation per line before the answer, so the model uses its token budget to reason.
    'steps': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c", then a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for (43 - 17) * 6:\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156',
    # Like 'steps', but asks to split 2-digit x 2-digit multiplications by tens and units. Needs an adapter
    # that already follows the step format (the untrained model copies the example instead).
    'split': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line. Split any multiplication of two 2-digit numbers by tens and units. Then a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 23 * 14 - 37:\n23 * 14 = 23 * 10 + 23 * 4\n23 * 10 = 230\n23 * 4 = 92\n230 + 92 = 322\n322 - 37 = 285\nFINAL: 285',
    # Breaks 2-digit x 2-digit products into tens and units (each piece is a 2-digit x 1-digit product the model does
    # reliably). The adapter must be trained on this format (see sft.py --require-split); prompting alone is not enough.
    'tens': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c". To multiply two 2-digit numbers, multiply by the tens and by the units of the second number separately, then add. End with a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 47 * 36 - 15:\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 15 = 1677\nFINAL: 1677',
    # 'tens' plus: when subtracting a 2-digit number from the product, subtract its tens first, then its units
    # (the final subtraction with a borrow across the hundreds was the weakest step of the 'tens' model).
    'tens_sub': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c". To multiply two 2-digit numbers, multiply by the tens and by the units of the second number separately, then add. To subtract a 2-digit number from that product, subtract its tens first, then its units. End with a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 47 * 36 - 15:\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 10 = 1682\n1682 - 5 = 1677\nFINAL: 1677',
    # 'tens' plus: the final subtraction is done on the last two digits of the product (plus one hundred when they are
    # smaller than the number subtracted) and the result is added back to the remaining hundreds, so the borrow never
    # crosses the hundreds. 4 of the 5 test errors of the 'tens' model were that borrow (e.g. 6786 - 47 = 6749).
    'low2': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c". To multiply two 2-digit numbers, multiply by the tens and by the units of the second number separately, then add. To subtract a number from that product, subtract it from the last two digits of the product (with one more hundred if they are too small), then add the result to the remaining hundreds. End with a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 47 * 36 - 15:\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n92 - 15 = 77\n1600 + 77 = 1677\nFINAL: 1677',
    # 'tens' plus a check of the final subtraction by adding back. Training solutions include ones whose first
    # subtraction is deliberately wrong, caught by the check and redone (make_traces.corrupted_trace).
    'tens_chk': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c". To multiply two 2-digit numbers, multiply by the tens and by the units of the second number separately, then add. After subtracting from that product, check the result by adding the subtracted number back: it must give the product again. If it does not, redo the subtraction and the check. End with a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 47 * 36 - 15:\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 15 = 1677\n1677 + 15 = 1692\nFINAL: 1677',
    # 'tens_chk' whose redo is done in two steps (tens, then units of the subtracted number), so the second attempt is a
    # different computation from the first. The tens_chk model caught 4 of 4 wrong subtractions on the test questions
    # but repeated one of them wrongly (2950 - 51 = 2909, then 2999).
    'tens_chk2': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c". To multiply two 2-digit numbers, multiply by the tens and by the units of the second number separately, then add. After subtracting from that product, check the result by adding the subtracted number back: it must give the product again. If it does not, subtract again in two steps, first the tens and then the units of that number, and check again. End with a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 47 * 36 - 15:\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 15 = 1677\n1677 + 15 = 1692\nFINAL: 1677',
    # 'tens_chk2' plus a check of the addition in 'a + b * c' (the other error of the tens_chk model: 24 + 27 = 41).
    'tens_chk2a': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c". To multiply two 2-digit numbers, multiply by the tens and by the units of the second number separately, then add. After subtracting from that product, check the result by adding the subtracted number back: it must give the product again. If it does not, subtract again in two steps, first the tens and then the units of that number, and check again. If the calculation is a multiplication followed by an addition, check the addition by subtracting the product from the result: it must give the first number again. If it does not, redo the addition and the check. End with a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 47 * 36 - 15:\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 15 = 1677\n1677 + 15 = 1692\nFINAL: 1677',
    # 'tens' with every result of a 2-digit x 2-digit question written right to left first. All errors of the 'tens'
    # models have a correct last digit and a wrong leading digit (57 * 70 = 4090, 7566 - 68 = 7508): written left to
    # right, the leading digit must anticipate a carry or borrow that is only determined by the digits after it.
    'tens_rev': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c". To multiply two 2-digit numbers, multiply by the tens and by the units of the second number separately, then add. In such a calculation write every result twice: first its digits from right to left, then "->" and the result. End with a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 47 * 36 - 15:\n47 * 30 = 0141 -> 1410\n47 * 6 = 282 -> 282\n1410 + 282 = 2961 -> 1692\n1692 - 15 = 7761 -> 1677\nFINAL: 1677',
    # 'tens_sub' plus: the product by the tens is written as (times the tens digit) then (append a zero), so every
    # multiplication line is a 2-digit x 1-digit product or a x10 shift.
    'fine': 'Calculate {e}. Reply with only the working lines and the final line, nothing else. Write each operation on its own line as "a op b = c". To multiply two 2-digit numbers, multiply by the tens digit of the second number, then write that result times ten, then multiply by the units digit, then add. To subtract a 2-digit number from that product, subtract its tens first, then its units. End with a last line FINAL: followed by the integer answer. No explanations, no LaTeX.\nExample for 47 * 36 - 15:\n47 * 3 = 141\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 10 = 1682\n1682 - 5 = 1677\nFINAL: 1677',
}

def messages(expression, prompt='orig'):
    return [{'role':'user','content':PROMPTS[prompt].format(e=expression)}]

def partial_reward(completions, answer, **kwargs):
    # Like arithmetic_reward, but a valid wrong answer earns up to 0.4 extra the closer it is (relative error).
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a in zip(texts, answer):
        p, a = parse_answer(t), int(a)
        if p == INVALID: out.append(0.0)
        elif p == a: out.append(1.0)
        else: out.append(0.1 + 0.4 * max(0.0, 1 - abs(p - a) / max(abs(a), 1)))
    return out

# a op b = c, or (tens_rev) a op b = <digits of c right to left> -> c
LINE = re.compile(r'\s*(-?\d+)\s*([-+*])\s*(-?\d+)\s*=\s*(?:(\d+)\s*->\s*)?(-?\d+)\s*')

def step_score(expression, text):
    """Fraction of working lines that are arithmetically correct AND use numbers from the question (or their tens/units
    parts) or results of earlier lines (or the low/high parts of such a result, as the 'low2' format uses: for 1836 these
    are 36, 136, 1800 and 1700). Repeated lines are ignored (the 'fine' format repeats a line when the
    second factor has equal digits, e.g. 27 * 22). Used as a training reward only (TA-approved)."""
    lines = [l for l in text.strip().splitlines() if l.strip() and not re.match(r'(?i)\s*FINAL\s*:', l)]
    if not lines: return 0.0
    nums = [int(n) for n in re.findall(r'\d+', expression)]
    known = set(nums) | {n // 10 * 10 for n in nums} | {n % 10 for n in nums} | {n // 10 for n in nums if n >= 10}  # tens, units, tens digit
    good, seen, repeats = 0, set(), 0
    for l in lines:
        m = LINE.fullmatch(l)
        if not m: continue
        x, op, y, z = int(m[1]), m[2], int(m[3]), int(m[5])
        if (x, op, y) in seen: repeats += 1; known.add(z); continue   # a repeated line neither earns nor costs (tens_chk redoes a line)
        if x not in known or y not in known: continue
        seen.add((x, op, y))
        known.add(z)
        if z >= 100: known |= {z % 100, z % 100 + 100, z // 100 * 100, z // 100 * 100 - 100}   # low2 operands
        good += {"+": x + y, "-": x - y, "*": x * y}[op] == z and m[4] in (None, str(z)[::-1])
    return good / max(1, len(lines) - repeats)

def step_reward(completions, answer, expression, **kwargs):
    # Correct final: 0.8 + 0.2 * step score. Valid but wrong: 0.1 + 0.4 * step score. Invalid: 0.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a, e in zip(texts, answer, expression):
        p, s = parse_answer(t), step_score(e, t)
        out.append(0.0 if p == INVALID else (0.8 + 0.2 * s) if p == int(a) else (0.1 + 0.4 * s))
    return out

if __name__=='__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7','FINAL: 7\nFINAL: 8','FINAL: 7.0','FINAL: 7\nextra',''):
        assert parse_answer(text)==INVALID
    assert arithmetic_reward(['FINAL: 7','FINAL: 8','7'],[7,7,7])==[1.0,0.1,0.0]
    assert partial_reward(['FINAL: 7','FINAL: 100','x'],[7,7,7])==[1.0,0.1,0.0]
    good = '47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 15 = 1677\nFINAL: 1677'
    assert step_score('47 * 36 - 15', good) == 1.0
    assert step_score('47 * 36 - 15', '47 * 36 = 1700\n1700 - 15 = 1685\nFINAL: 1685') == 0.5
    assert step_score('47 * 36 - 15', '47 * 3 = 141\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 10 = 1682\n1682 - 5 = 1677\nFINAL: 1677') == 1.0
    assert step_score('47 * 36 - 15', '47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n92 - 15 = 77\n1600 + 77 = 1677\nFINAL: 1677') == 1.0   # low2, no extra hundred
    assert step_score('36 * 51 - 66', '36 * 50 = 1800\n36 * 1 = 36\n1800 + 36 = 1836\n136 - 66 = 70\n1700 + 70 = 1770\nFINAL: 1770') == 1.0   # low2, one more hundred
    assert step_score('36 * 51 - 66', '36 * 50 = 1800\n36 * 1 = 36\n1800 + 36 = 1836\n136 - 66 = 60\n1700 + 60 = 1760\nFINAL: 1760') == 4 / 5
    assert step_score('47 * 36 - 15', '47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 15 = 1677\n1677 + 15 = 1692\nFINAL: 1677') == 1.0   # tens_chk
    assert step_score('47 * 36 - 15', '47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 15 = 1687\n1687 + 15 = 1702\n1692 - 15 = 1677\n1677 + 15 = 1692\nFINAL: 1677') == 5 / 6   # caught and redone
    assert step_score('47 * 36 - 15', '47 * 30 = 0141 -> 1410\n47 * 6 = 282 -> 282\n1410 + 282 = 2961 -> 1692\n1692 - 15 = 7761 -> 1677\nFINAL: 1677') == 1.0   # tens_rev
    assert step_score('47 * 36 - 15', '47 * 30 = 0141 -> 1410\n47 * 6 = 282 -> 282\n1410 + 282 = 2691 -> 1692\n1692 - 15 = 7761 -> 1677\nFINAL: 1677') == 3 / 4   # digits not reversed
    assert step_score('47 * 36 - 15', '2 + 2 = 4\n47 * 6 = 282\n47 * 6 = 282\nFINAL: 5') == 1 / 2  # an unrelated line counts as wrong; a repeated line is ignored
    assert step_reward([good, 'FINAL: 1677', '47 * 36 = 1700\n1700 - 15 = 1685\nFINAL: 1685', 'x'], [1677] * 4, ['47 * 36 - 15'] * 4) == [1.0, 0.8, 0.30000000000000004, 0.0]
    print('Parser and reward tests passed.')
