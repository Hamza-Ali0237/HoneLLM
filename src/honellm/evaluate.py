"""Answer a file of problems with one model and score the answers. Resumable.

python -m honellm.evaluate --problems validation.jsonl --model base --loops feedback retry --out out/base

first: one greedy answer. feedback: up to 3 repairs that see what failed on the visible examples.
retry: the control, up to 3 new samples that see nothing. Both loops start from the first answer.
The rules are in EVAL_PLAN.md.
"""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy

from honellm import sandbox
from honellm.data import sha256
from honellm.generate import BACKENDS, GREEDY, MODELS, SAMPLING, SEED, ask
from honellm.metrics import wilson
from honellm.problems import load, read_cache, time_limit
from honellm.prompts import MAX_REPAIRS, extract_code, feedback, repair_messages
from honellm.results import save_json

VISIBLE_SECONDS, MEMORY_MB = 10, 4096
PACKAGES = [Path(numpy.__file__).parent.parent]
LOOPS = ("feedback", "retry")


def try_visible(problem, text):
    """Run an answer on the visible examples. The app's repair loop uses this too."""
    code = problem.program(extract_code(text))
    return sandbox.run(code, problem.visible, VISIBLE_SECONDS, MEMORY_MB, PACKAGES)


def answer(problems, backend, path, kind="first", before=(), workers=4):
    """Rows of all attempts of one kind, appended to `path` round by round. before: first answers."""
    history = defaultdict(list)
    for r in [*before, *read_cache(path)]:
        history[r["id"]].append(r)
    place = {p.id: i for i, p in enumerate(problems)}

    def judge(job):
        p, attempt, (text, tokens, finish) = job
        row = {"id": p.id, "attempt": attempt, "text": text, "tokens": tokens, "finish": finish}
        if p.visible:
            r = try_visible(p, text)
            row |= {"ok": r.passed, "visible passed": r.n_passed, "status": r.status, "layer": r.layer}
            row["feedback"] = "" if r.passed else feedback(r)
        return row

    for attempt in [0] if kind == "first" else range(1, MAX_REPAIRS + 1):
        # a problem without visible examples is never repaired
        todo = [p for p in problems if len(history[p.id]) == attempt
                and (attempt == 0 or (p.visible and not history[p.id][-1]["ok"]))]  # fmt: skip
        if not todo:
            continue
        if kind == "feedback":
            last = [history[p.id][-1] for p in todo]
            chats = [repair_messages(p, r["text"], r["feedback"]) for p, r in zip(todo, last, strict=True)]
        else:
            chats = [ask(p) for p in todo]
        seeds = [SEED * 1_000_000 + 100 * place[p.id] + attempt for p in todo] if kind == "retry" else None
        start = time.monotonic()
        outs = [o[0] for o in backend(chats, 1, seeds)]
        seconds = round(time.monotonic() - start, 1)
        jobs = [(p, attempt, o) for p, o in zip(todo, outs, strict=True)]
        with ThreadPoolExecutor(workers) as pool, open(path, "a") as f:
            for row in pool.map(judge, jobs):
                history[row["id"]].append(row)
                f.write(json.dumps(row) + "\n")
        with open(Path(path).with_name("rounds.jsonl"), "a") as f:
            f.write(json.dumps({"kind": kind, "attempt": attempt, "answers": len(todo),
                                "tokens": sum(o[1] for o in outs), "seconds": seconds}) + "\n")  # fmt: skip
        print(f"{kind}: attempt {attempt}, {len(todo)} answers in {seconds} s", flush=True)
    return history


def final(rows):
    """The first answer that passes all visible examples, else the first of those that pass the most."""
    return max(rows, key=lambda r: (r.get("ok", False), r.get("visible passed", 0)))


def score(problems, texts, path, workers=4):
    """Full tests. The same code for the same problem is run once, whatever loop it came from."""

    def key(p):
        return p.id, hashlib.sha256(extract_code(texts[p.id]).encode()).hexdigest()

    done = {(r["id"], r["code"]): r for r in read_cache(path)}

    def check(p):
        code = p.program(extract_code(texts[p.id]))
        r = sandbox.run(code, p.tests, time_limit(p), MEMORY_MB, PACKAGES)
        return {"id": p.id, "code": key(p)[1], "passed": r.passed, "status": r.status,
                "error": (r.error or next((f.error for f in r.failures), ""))[:200], "seconds": r.seconds,
                "layer": r.layer}  # fmt: skip

    with ThreadPoolExecutor(workers) as pool, open(path, "a") as f:
        for row in pool.map(check, [p for p in problems if key(p) not in done]):
            done[row["id"], row["code"]] = row
            f.write(json.dumps(row) + "\n")
    return {p.id: done[key(p)] for p in problems}


def summary(problems, history, scores):
    n, good = len(problems), {i: s["passed"] for i, s in scores.items()}
    k = sum(good.values())
    rows = [r for p in problems for r in history[p.id]]
    return {
        "passed": k, "n": n, "pass@1": k / n, "ci95": wilson(k, n),
        "answers": len(rows), "tokens": sum(r["tokens"] for r in rows),
        "hit the token cap": sum(r["finish"] == "length" for r in rows),
        "all visible examples passed": sum(bool(final(history[p.id]).get("ok")) for p in problems),
        "passes by attempt": dict(sorted(Counter(final(history[p.id])["attempt"] for p in problems
                                                 if good[p.id]).items())),
        "status": dict(Counter(s["status"] for s in scores.values())),
        "layers": dict(Counter([r["layer"] for r in rows if "layer" in r]
                               + [s["layer"] for s in scores.values()])),
        "verdicts": good,
    }  # fmt: skip


def evaluate(problems, backend, out, loops=LOOPS, workers=4):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    first = answer(problems, backend, out / "first.jsonl", workers=workers)
    runs = {"first": first}
    before = [first[p.id][0] for p in problems]
    for kind in loops:
        runs[kind] = answer(problems, backend, out / f"{kind}.jsonl", kind, before, workers)
    found = {}
    for kind, history in runs.items():
        texts = {p.id: final(history[p.id])["text"] for p in problems}
        found[kind] = summary(problems, history, score(problems, texts, out / "scores.jsonl", workers))
        print(kind, {k: v for k, v in found[kind].items() if k != "verdicts"}, flush=True)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--weights", help="local folder: the pinned model, or a fine-tuned base")
    ap.add_argument("--label", help="name in the results file, for example of an adapter")
    ap.add_argument("--loops", nargs="*", choices=LOOPS, default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=BACKENDS, default="vllm")
    ap.add_argument("--workers", type=int, default=4)
    sandbox.add_override(ap)
    args = ap.parse_args()
    sandbox.best_layer()  # stop here, not after the model has been loaded
    problems = load(args.problems)
    start = time.monotonic()
    backend = BACKENDS[args.backend](args.model, args.weights)
    loaded = time.monotonic()
    found = evaluate(problems, backend, args.out, args.loops, args.workers)
    save_json(Path(args.out) / "results.json", {
        "label": args.label or args.model, "model": MODELS[args.model], "backend": args.backend,
        "problems": {"file": Path(args.problems).name, "sha256": sha256(args.problems), "n": len(problems)},
        "greedy": GREEDY, "retry sampling": SAMPLING | {"seed": SEED},
        "seconds": {"loading": round(loaded - start), "running": round(time.monotonic() - loaded)},
        "conditions": found,
    })  # fmt: skip


if __name__ == "__main__":
    main()
