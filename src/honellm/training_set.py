"""Choose training examples from verified samples. The rules are in EVAL_PLAN.md under Training.

python -m honellm.training_set --problems pool.jsonl --samples s1.jsonl s2.jsonl \
    --verified v1.jsonl v2.jsonl --out train.jsonl
"""

import argparse
import ast
import io
import json
import tokenize
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from honellm.problems import load, read_jsonl, write_jsonl
from honellm.prompts import extract_code, solve_message

STAGE_1 = 8  # samples for every problem
STAGE_2 = 32  # more samples for problems that at most RETRY_UP_TO of the first ones solve
RETRY_UP_TO = 4
PER_PROBLEM = 4  # examples from a problem that some first samples fail, else 1
SIMILAR = 0.9  # share of code tokens in common that makes two answers near-duplicates
ANSWER_TOKENS = 400
TOTAL = 6000


def shape(code):
    """The syntax tree without docstrings, so layout, comments and docstrings make no difference."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module))
            and ast.get_docstring(node) is not None
        ):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def code_tokens(code):
    return [t.string for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.string.strip()]


def distinct(codes, limit):
    """The first codes, in order, that are not near-duplicates of one already taken."""
    taken = []
    for code in codes:
        tokens = code_tokens(shape(code))
        if all(SequenceMatcher(None, tokens, t, autojunk=False).ratio() < SIMILAR for _, t in taken):
            taken.append((code, tokens))
        if len(taken) == limit:
            break
    return [code for code, _ in taken]


def needs_more(problems, verified):
    """The problems that get the second round of samples."""
    good = Counter(r["id"] for r in verified if r["sample"] < STAGE_1 and r["passed"])
    return [p for p in problems if good[p.id] <= RETRY_UP_TO]


def choose(problems, samples, verified, total=TOTAL):
    """Training rows in a fixed order, and counts. Problems that every first sample solves come last."""
    passed = {(r["id"], r["sample"]) for r in verified if r["passed"]}
    texts = defaultdict(list)
    for s in sorted(samples, key=lambda s: s["sample"]):
        if (s["id"], s["sample"]) in passed and s["finish"] == "stop" and s["tokens"] <= ANSWER_TOKENS:
            texts[s["id"]].append(extract_code(s["text"]))
    hard, easy = [], []  # (rank within the problem, place in the file, row)
    solved = Counter(i for i, _ in passed)
    for place, p in enumerate(problems):
        always = all((p.id, k) in passed for k in range(STAGE_1))
        for rank, code in enumerate(distinct(texts[p.id], 1 if always else PER_PROBLEM)):
            row = {"id": p.id, "prompt": solve_message(p), "answer": f"```python\n{code}\n```",
                   "always solved": always}  # fmt: skip
            (easy if always else hard).append((rank, place, row))
    # one example of every problem before the second of any
    rows = [r for _, _, r in sorted(hard, key=lambda x: x[:2]) + easy][:total]
    counts = {
        "problems": len(problems), "samples": len(samples), "passing samples": len(passed),
        "problems with a verified answer": len(solved),
        "problems that every first sample solves": sum(
            all((p.id, k) in passed for k in range(STAGE_1)) for p in problems),
        "available": {"not always solved": len(hard), "always solved": len(easy)},
        "examples": len(rows), "examples from not always solved": sum(not r["always solved"] for r in rows),
        "problems used": len({r["id"] for r in rows}),
        "examples per problem": dict(sorted(Counter(Counter(r["id"] for r in rows).values()).items())),
    }  # fmt: skip
    return rows, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--verified", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary")
    ap.add_argument("--total", type=int, default=TOTAL)
    args = ap.parse_args()
    samples, verified = ([r for f in files for r in read_jsonl(f)] for files in (args.samples, args.verified))
    rows, counts = choose(load(args.problems), samples, verified, args.total)
    write_jsonl(args.out, rows)
    print(json.dumps(counts, indent=2))
    if args.summary:
        Path(args.summary).write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
