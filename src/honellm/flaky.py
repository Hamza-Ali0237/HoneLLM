"""Find problems whose asserts pass or fail by chance. No model is involved.

python -m honellm.flaky --raw <raw> --data <data> --out flaky.json [--apply]    resumable

Every problem's stored solution is run against its own asserts RUNS times, always in a new process with
a new hash seed, a new random state and new addresses. If the solution or the asserts contain "time" or
"date" anywhere, it is also run once at each of CLOCKS. Without these words a program cannot read the clock.
A problem is flagged if any of these holds, and nothing else counts, least of all how a model did on it:

1. the outcome of any assert differs between the runs with the real clock, or a pool or validation problem
   fails in all of them although it passed when the pool was built
2. the outcome of any assert differs between the shifted clocks
3. its asserts read the clock, use random values, print or index a set, or use `id` or `hash`

--apply takes flagged problems out of the training pool and the validation set. Benchmark and invented
problems are only listed.
"""

import argparse
import ast
import json
import shutil
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy

from honellm import sandbox
from honellm.data import MANIFEST, candidates, sha256
from honellm.problems import dump, load, load_invented, load_primary, read_jsonl, time_limit

RUNS = 5
CLOCKS = "2019-02-28 23:59:58", "2024-02-29 12:00:00", "2031-12-31 08:30:00"
PACKAGES = [Path(numpy.__file__).parent.parent]
SETS = ("pool", "validation")

CLOCK = {"now", "today", "utcnow", "sleep", "perf_counter", "monotonic", "time_ns", "localtime", "gmtime"}
RANDOM = {"random", "secrets", "urandom", "uuid1", "uuid4", "shuffle", "randint"}
ORDERED = {"list", "tuple", "str", "repr", "next", "iter", "enumerate"}


def _is_set(node):
    named = isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("set", "frozenset")
    return named or isinstance(node, (ast.Set, ast.SetComp))


def chance_in(tests):
    """What in the asserts themselves depends on the clock, on chance, on set order or on an address."""
    warnings.simplefilter("ignore", SyntaxWarning)
    found = set()
    for node in (n for t in tests for n in ast.walk(ast.parse(t))):
        if isinstance(node, ast.Attribute):
            owner = getattr(node.value, "id", "")
            if node.attr in CLOCK or (owner, node.attr) == ("time", "time"):
                found.add("clock")
            if owner in RANDOM or node.attr in RANDOM:
                found.add("random")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name in ("id", "hash"):
                found.add("address or hash")
            elif name in RANDOM:
                found.add("random")
            elif name in ("sleep", "perf_counter"):
                found.add("clock")
            elif name in ORDERED and node.args and _is_set(node.args[0]):
                found.add("set order")
    return sorted(found)


def at(code, when):
    """The same program with the clock set to another time. It keeps ticking."""
    start = f"import freezegun as _f\n_f.freeze_time({when!r}, tick=True).start()\n"
    return start + f"exec(compile({code!r}, '<answer>', 'exec'), globals())"


def outcome(code, tests, seconds, memory):
    r = sandbox.run(code, tests, seconds, memory, PACKAGES)
    failed = {f.test for f in r.failures}
    return [r.status, [i for i, t in enumerate(tests) if t in failed]]


def check(job):
    """job: id, group, code, tests, seconds, memory"""
    real = [outcome(job["code"], job["tests"], job["seconds"], job["memory"]) for _ in range(RUNS)]
    clocks = CLOCKS if any(w in x for x in (job["code"], *job["tests"]) for w in ("time", "date")) else ()
    moved = [outcome(at(job["code"], c), job["tests"], job["seconds"], job["memory"]) for c in clocks]
    return {"id": job["id"], "group": job["group"], "real clock": real, "shifted clock": moved}


def reasons(job, runs):
    real, moved = runs["real clock"], runs["shifted clock"]
    found = [f"asserts use: {x}" for x in chance_in(job["tests"])]
    if any(o != real[0] for o in real):
        found.append("differs between runs")
    elif job["group"] in SETS and real[0][0] != "passed":
        found.append("passed before, fails now")
    if any(o != moved[0] for o in moved):
        found.append("differs between clocks")
    return found


def jobs(raw, data):
    group = {p.id: s for s in SETS for p in load(Path(data) / f"{s}.jsonl")}
    out = [
        {"id": r["id"], "group": group[r["id"]], "code": r["solution"], "tests": r["tests"], "seconds": 10,
         "memory": 1024} for r in candidates(raw)[0] if r["id"] in group
    ]  # fmt: skip
    for name, problems in (("test", load_primary(raw)), ("invented", load_invented())):
        out += [{"id": p.id, "group": name, "code": p.program(p.solution), "tests": p.tests,
                 "seconds": time_limit(p), "memory": 4096} for p in problems]  # fmt: skip
    return out


def find(todo, cache, workers):
    cache = Path(cache)
    done = {r["id"]: r for r in read_jsonl(cache)} if cache.exists() else {}
    left = [j for j in todo if j["id"] not in done]
    with ThreadPoolExecutor(workers) as pool, open(cache, "a") as f:
        for n, r in enumerate(pool.map(check, left), 1):
            done[r["id"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 500 == 0:
                print(f"checked {n}/{len(left)}", flush=True)
    return [done[j["id"]] | {"reasons": reasons(j, done[j["id"]])} for j in todo]


def summary(results):
    flagged = [r for r in results if r["reasons"]]
    count = Counter(r["group"] for r in results)
    return {
        "checked": dict(count),
        "flagged": {g: sum(r["group"] == g for r in flagged) for g in count},
        "reasons": {g: dict(Counter(x for r in flagged if r["group"] == g for x in r["reasons"]))
                    for g in count},
        "ids": {g: sorted(r["id"] for r in flagged if r["group"] == g) for g in count},
    }  # fmt: skip


def apply(found, data):
    """Write the pool and the validation set without the flagged problems. The old files stay."""
    data = Path(data)
    manifest = json.loads(MANIFEST.read_text())
    if "flaky check" in manifest:
        raise SystemExit("already applied")
    sizes = {}
    for name in SETS:
        path, bad = data / f"{name}.jsonl", set(found["ids"][name])
        shutil.copy(path, data / f"{name}_before_flaky_check.jsonl")
        problems = load(path)
        kept = [p for p in problems if p.id not in bad]
        dump(path, kept)
        sizes[name] = {"before": len(problems), "flagged and removed": len(bad), "kept": len(kept)}
    manifest["outputs before the flaky check"] = manifest["outputs"]
    manifest["outputs"] = {f"{n}.jsonl": sha256(data / f"{n}.jsonl") for n in SETS}
    manifest["training pool"], manifest["validation"] = (sizes[n]["kept"] for n in SETS)
    manifest["flaky check"] = {"runs with the real clock": RUNS, "shifted clocks": list(CLOCKS), **sizes,
                               "reasons": {n: found["reasons"][n] for n in SETS}}  # fmt: skip
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", nargs="+", default=["pool", "validation", "test", "invented"])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--apply", action="store_true")
    sandbox.add_override(ap)
    args = ap.parse_args()
    todo = [j for j in jobs(args.raw, args.data) if j["group"] in args.groups]
    found = summary(find(todo, f"{args.out}.runs", args.workers))
    Path(args.out).write_text(json.dumps(found, indent=2) + "\n")
    print(json.dumps({k: v for k, v in found.items() if k != "ids"}, indent=2))
    if args.apply:
        print(apply(found, args.data))


if __name__ == "__main__":
    main()
