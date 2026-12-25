"""Second check of the chosen training examples, on another machine than the first. Resumable.

python -m honellm.recheck --train chosen.jsonl --data <data> --raw <raw> --out train.jsonl

Runs every answer again and repeats the overlap rules against the benchmarks, the invented problems and
the validation set, with the kept answers themselves for the behaviour rule. Whatever fails is removed.
Counts and checksums go to data/training_manifest.json.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy

from honellm import overlap, sandbox
from honellm.data import INVENTED_GRAM, as_items, benchmark_items, sha256
from honellm.problems import ROOT, load, load_invented, read_cache, read_jsonl, write_jsonl
from honellm.prompts import extract_code
from honellm.results import provenance

MANIFEST = ROOT / "data" / "training_manifest.json"
PACKAGES = [Path(numpy.__file__).parent.parent]


def items_of(problems, group):
    return as_items(
        [{"id": p.id, "text": p.text, "entry": p.entry, "tests": p.tests} for p in problems], group
    )


def solves(code, entry, near):
    """The groups of those problems in `near` that this code also solves."""
    tests = [overlap.behaves_like(x, entry) for x in near]
    r = sandbox.run(code, tests, 5, 1024, PACKAGES)
    if r.status in ("passed", "failed"):
        bad = {f.test for f in r.failures}
        return [x.group for x, t in zip(near, tests, strict=True) if t not in bad]
    # one of them hangs or ends the program, which must not hide the others
    return [
        x.group for x, t in zip(near, tests, strict=True) if sandbox.run(code, [t], 3, 1024, PACKAGES).passed
    ]


def recheck(rows, problems, groups, cache, workers=5):
    """Rows that pass everything, and counts. groups: (items, words in a row) for every other set."""
    problems = {p.id: p for p in problems}
    indexes = [overlap.Index(items, gram) for items, gram in groups]
    ids = list(dict.fromkeys(r["id"] for r in rows))
    text_hits = {i: set().union(*(x.hits(problems[i].text, problems[i].entry) for x in indexes)) for i in ids}
    near = {i: [] for i in ids}
    texts = [f"{problems[i].text} {problems[i].entry.replace('_', ' ')}" for i in ids]
    for items, _ in groups:
        for i, found in zip(ids, overlap.nearest(texts, items), strict=True):
            near[i] += found
    cache = Path(cache)
    done = {(r["id"], r["answer"]): r for r in read_cache(cache)}

    def check(row):
        p, code = problems[row["id"]], extract_code(row["answer"])
        r = sandbox.run(p.program(code), p.tests)
        same = solves(code, p.entry, near[p.id]) if r.passed else []
        return {"id": p.id, "answer": row["answer"], "passed": r.passed, "status": r.status, "layer": r.layer,
                "behaves like": same}  # fmt: skip

    todo = [r for r in rows if (r["id"], r["answer"]) not in done]
    with ThreadPoolExecutor(workers) as pool, open(cache, "a") as f:
        for n, res in enumerate(pool.map(check, todo), 1):
            done[res["id"], res["answer"]] = res
            f.write(json.dumps(res) + "\n")
            f.flush()
            if n % 1000 == 0:
                print(f"checked {n}/{len(todo)}", flush=True)
    results = [done[r["id"], r["answer"]] for r in rows]
    # one answer that solves another set's problem removes all answers to that problem
    solved = {r["id"] for r in results if r["behaves like"]}
    kept = [r for r, x in zip(rows, results, strict=True)
            if x["passed"] and not text_hits[r["id"]] and r["id"] not in solved]  # fmt: skip
    counts = {
        "examples checked": len(rows),
        "layers": dict(Counter(x["layer"] for x in results)),
        "fail on the second machine": sum(not x["passed"] for x in results),
        "status of these": dict(Counter(x["status"] for x in results if not x["passed"])),
        "flagged by text rules": sum(bool(text_hits[r["id"]]) for r in rows),
        "flagged by the behaviour rule": sum(r["id"] in solved for r in rows),
        "behaves like": dict(Counter(g for x in results for g in set(x["behaves like"]))),
        "examples kept": len(kept),
    }
    return kept, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--summary", nargs="*", default=[], metavar="NAME=FILE",
                    help="counts of earlier steps, copied into the manifest")  # fmt: skip
    ap.add_argument("--data", required=True, help="folder with pool.jsonl and validation.jsonl")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=5)
    sandbox.add_override(ap)
    args = ap.parse_args()
    data = Path(args.data)
    groups = [
        (benchmark_items(args.raw), overlap.GRAM),
        (items_of(load_invented(), "invented"), INVENTED_GRAM),
        (items_of(load(data / "validation.jsonl"), "validation"), overlap.GRAM),
    ]
    rows = read_jsonl(args.train)
    kept, counts = recheck(rows, load(data / "pool.jsonl"), groups, f"{args.out}.checks", args.workers)
    write_jsonl(args.out, kept)
    per = Counter(r["id"] for r in kept)
    learn = sum(not r["always solved"] for r in kept)
    manifest = {
        **{name: json.loads(Path(f).read_text()) for name, f in (s.split("=", 1) for s in args.summary)},
        "second check": counts,
        "final": {
            "examples": len(kept), "problems": len(per),
            "examples per problem": dict(sorted(Counter(per.values()).items())),
            "examples from problems not always solved": learn,
            "share from problems not always solved": round(learn / max(1, len(kept)), 4),
        },
        "sha256": {"train.jsonl": sha256(args.out), "pool.jsonl": sha256(data / "pool.jsonl")},
        "provenance": provenance(),
    }  # fmt: skip
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
