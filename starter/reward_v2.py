"""Weighted + dense reward variant for Deep Learning P2.

Design:
  * Correct final answer pays a difficulty weight (easy 1, medium 3, hard 5).
    NOTE: with GRPO's default group-normalised advantage a per-question
    constant cancels, so this only bites when scale_rewards=False.
  * Correct intermediate equations pay a small bonus (dense signal on hard
    questions, which are almost never correct end-to-end).
  * Step credit is anti-hacking: an equation only counts if its operands are
    numbers that appear in the problem or results of an earlier credited step,
    evaluated in order. So "2+2=4" repeated earns nothing.

Inference/parsing is unchanged: this module only affects training rewards.
"""
import re

from reward import INVALID, parse_answer

DIFF_WEIGHTS = {"easy": 1.0, "medium": 3.0, "hard": 5.0}
FORMAT_BONUS = 0.1     # valid FINAL: but wrong (same as starter)
STEP_BONUS = 0.2       # per correct intermediate equation
STEP_CAP = 0.6         # max step credit per completion

_EQ = re.compile(r"(-?\d+)\s*([+\-*])\s*(-?\d+)\s*=\s*(-?\d+)")
_NUM = re.compile(r"-?\d+")


def _eval(a, op, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    return a * b


def step_credit(text, expression):
    """Credit correct, chained equations built from the problem's numbers."""
    allowed = {int(n) for n in _NUM.findall(expression)}
    allowed |= {abs(n) for n in list(allowed)}
    credit = 0.0
    for a, op, b, c in _EQ.findall(text):
        a, b, c = int(a), int(b), int(c)
        if a in allowed and b in allowed and _eval(a, op, b) == c:
            credit = min(STEP_CAP, credit + STEP_BONUS)
            allowed.add(c)
    return credit


def weighted_reward(completions, answer, difficulty=None, expression=None, **kwargs):
    texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
    n = len(texts)
    difficulty = difficulty or ["easy"] * n
    expression = expression or [""] * n
    rewards = []
    for text, gold, diff, expr in zip(texts, answer, difficulty, expression):
        pred = parse_answer(text)
        if pred == int(gold):
            r = DIFF_WEIGHTS.get(diff, 1.0)
        elif pred != INVALID:
            r = FORMAT_BONUS
        else:
            r = 0.0
        rewards.append(r + step_credit(text, expr))
    return rewards


if __name__ == "__main__":
    # correctness of the reward itself
    assert weighted_reward(["FINAL: 7"], [7], ["easy"], ["5 + 2"]) == [1.0]
    assert weighted_reward(["FINAL: 7"], [7], ["hard"], ["5 + 2"]) == [5.0]
    assert weighted_reward(["FINAL: 8"], [7], ["medium"], ["5 + 2"]) == [0.1]
    assert weighted_reward(["junk"], [7], ["hard"], ["5 + 2"]) == [0.0]
    # chained step credit: (43-17)*6 = 156
    assert abs(weighted_reward(["43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"], [156], ["hard"], ["(43 - 17) * 6"])[0] - 5.4) < 1e-9
    # hacking attempt earns no step credit
    assert weighted_reward(["2 + 2 = 4\nFINAL: 999"], [156], ["hard"], ["(43 - 17) * 6"]) == [0.1]
    print("reward_v2 tests passed.")
