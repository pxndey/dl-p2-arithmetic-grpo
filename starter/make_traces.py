"""Build step-by-step SFT traces from the *provided* training expressions.

No new problems are created: every trace is a decomposition of an expression in
train.csv. Each binary operation becomes one line, evaluated in AST post-order,
so the steps follow standard order of operations and chain correctly
(each result feeds the next step). The final line is the required FINAL: n.
"""
import argparse
import ast
import csv
import json
from pathlib import Path

from reward import messages

OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}


def _eval(a, op, b):
    return a + b if op == "+" else a - b if op == "-" else a * b


def _emit(node, lines):
    if isinstance(node, ast.Constant):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_emit(node.operand, lines)
    if isinstance(node, ast.BinOp):
        left = _emit(node.left, lines)
        right = _emit(node.right, lines)
        op = OPS[type(node.op)]
        val = _eval(left, op, right)
        lines.append(f"{left} {op} {right} = {val}")
        return val
    raise ValueError(f"unsupported node {ast.dump(node)}")


def trace(expression):
    lines = []
    val = _emit(ast.parse(expression, mode="eval").body, lines)
    lines.append(f"FINAL: {val}")
    return "\n".join(lines)


def main(a):
    rows = list(csv.DictReader(open(a.data, newline="")))
    out = []
    for r in rows:
        completion = trace(r["expression"])
        # sanity: the printed steps must reproduce the label
        assert completion.splitlines()[-1] == "FINAL: " + str(int(r["answer"])), r
        out.append(
            {
                "prompt": messages(r["expression"]),
                "completion": completion,
                "difficulty": r["difficulty"],
                "answer": int(r["answer"]),
            }
        )
    Path(a.output).write_text("".join(json.dumps(o) + "\n" for o in out))
    print(f"wrote {len(out)} traces to {a.output}")
    print("example:")
    print(out[0]["completion"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="train.csv")
    p.add_argument("--output", default="train_traces.jsonl")
    main(p.parse_args())
