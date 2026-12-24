"""Run every answer of an evaluation again on this machine and compare the verdicts. Resumable.

python -m honellm.rescore --problems primary.jsonl --runs out/base out/finetune --out again.jsonl

The visible examples are run for every attempt, because they steer the repair loop. The full tests are
run for every final answer. Nothing is changed in the results: differences are only listed.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from honellm import sandbox
from honellm.evaluate import LOOPS, MEMORY_MB, PACKAGES, VISIBLE_SECONDS, final
from honellm.problems import load, read_cache, read_jsonl, time_limit
from honellm.prompts import extract_code


def histories(run):
    """{condition: {problem id: rows of its attempts}} of one evaluated model."""
    run, first = Path(run), {}
    for r in read_jsonl(run / "first.jsonl"):
        first[r["id"]] = [r]
    out = {"first": first}
    for kind in LOOPS:
        if (run / f"{kind}.jsonl").exists():
            out[kind] = {i: list(rows) for i, rows in first.items()}
            for r in read_jsonl(run / f"{kind}.jsonl"):
                out[kind][r["id"]].append(r)
    return out


def digest(text):
    return hashlib.sha256(extract_code(text).encode()).hexdigest()


def jobs(problems, runs):
    """{(kind of test, problem id, code hash): (answer, verdicts of the first machine)}"""
    out = {}

    def add(key, text, verdict):
        out.setdefault(key, (text, set()))[1].add(verdict)

    for run in runs:
        full = {(r["id"], r["code"]): r["passed"] for r in read_jsonl(Path(run) / "scores.jsonl")}
        for history in histories(run).values():
            for p in problems:
                rows = history[p.id]
                for r in rows:
                    if p.visible:
                        add(("visible", p.id, digest(r["text"])), r["text"], r["ok"])
                text = final(rows)["text"]
                add(("full", p.id, digest(text)), text, full[p.id, digest(text)])
    return out


def rescore(problems, runs, path, workers=4):
    by_id, todo = {p.id: p for p in problems}, jobs(problems, runs)
    done = {(r["tests"], r["id"], r["code"]): r for r in read_cache(path)}

    def check(key):
        kind, id, code = key
        p, text = by_id[id], todo[key][0]
        tests, seconds = (p.visible, VISIBLE_SECONDS) if kind == "visible" else (p.tests, time_limit(p))
        r = sandbox.run(p.program(extract_code(text)), tests, seconds, MEMORY_MB, PACKAGES)
        return {"tests": kind, "id": id, "code": code, "passed": r.passed, "status": r.status,
                "seconds": r.seconds, "layer": r.layer}  # fmt: skip

    with ThreadPoolExecutor(workers) as pool, open(path, "a") as f:
        for row in pool.map(check, [k for k in todo if k not in done]):
            done[row["tests"], row["id"], row["code"]] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
    differ = [
        {**done[k], "first machine": sorted(v)} for k, (_, v) in todo.items() if v != {done[k]["passed"]}
    ]
    return {
        "different answers run again": dict(Counter(k[0] for k in todo)),
        "layers": dict(Counter(done[k]["layer"] for k in todo)),
        "verdicts that differ": differ,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", help="write the counts and differences to this file")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    found = rescore(load(args.problems), args.runs, args.out, args.workers)
    print(json.dumps(found, indent=2))
    if args.summary:
        Path(args.summary).write_text(json.dumps(found, indent=2) + "\n")
    sys.exit(bool(found["verdicts that differ"]))


if __name__ == "__main__":
    main()
