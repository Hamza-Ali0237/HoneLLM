"""Run sampled answers against their problem's asserts. Resumable, no GPU needed.

python -m honellm.verify --problems pool.jsonl --samples samples.jsonl --out verified.jsonl
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from honellm import sandbox
from honellm.metrics import wilson
from honellm.problems import load, read_jsonl
from honellm.prompts import extract_code


def check(problem, sample):
    r = sandbox.run(problem.program(extract_code(sample["text"])), problem.tests)
    return {"id": sample["id"], "sample": sample["sample"], "passed": r.passed, "status": r.status,
            "tests passed": r.n_passed, "tests": r.n_tests, "error": (r.error or "")[:200],
            "tokens": sample["tokens"], "finish": sample["finish"], "seconds": r.seconds,
            "layer": r.layer}  # fmt: skip


def verify(problems, samples, out, workers=4):
    problems, out = {p.id: p for p in problems}, Path(out)
    done = {(r["id"], r["sample"]) for r in read_jsonl(out)} if out.exists() else set()
    todo = [s for s in samples if (s["id"], s["sample"]) not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, open(out, "a") as f:
        for row in pool.map(lambda s: check(problems[s["id"]], s), todo):
            f.write(json.dumps(row) + "\n")
            f.flush()
    return summary(read_jsonl(out))


def summary(rows):
    per = Counter()
    for r in rows:
        per[r["id"]] += r["passed"]
    passed, solved = sum(r["passed"] for r in rows), sum(v > 0 for v in per.values())
    return {
        "samples": len(rows), "passed": passed, "pass rate ci95": wilson(passed, len(rows)),
        "problems": len(per), "problems with a verified answer": solved,
        "solved ci95": wilson(solved, len(per)),
        "solved by every sample": sum(per[i] == n for i, n in Counter(r["id"] for r in rows).items()),
        "status": dict(Counter(r["status"] for r in rows)), "layers": dict(Counter(r["layer"] for r in rows)),
        "hit the token cap": sum(r["finish"] == "length" for r in rows),
        "mean tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows)), 1),
        "verified answers, at most 2 per problem": sum(min(v, 2) for v in per.values()),
    }  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary")
    ap.add_argument("--workers", type=int, default=4)
    sandbox.add_override(ap)
    args = ap.parse_args()
    result = verify(load(args.problems), read_jsonl(args.samples), args.out, args.workers)
    print(json.dumps(result, indent=2))
    if args.summary:
        Path(args.summary).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
