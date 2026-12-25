"""Turn the raw output of an evaluation into the small files under results/.

python -m honellm.report --problems primary.jsonl --base out/base --finetune out/finetune \\
    --reference out/reference --second again.json --frozen results/frozen_inputs.json --out results/test

Metrics and verdicts for each condition, the paired comparisons of EVAL_PLAN.md, and exploratory
breakdowns that decide nothing.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from honellm.data import sha256
from honellm.evaluate import final
from honellm.metrics import MARGIN, bootstrap_means, compare, holm, wilson
from honellm.problems import load, read_jsonl, write_jsonl
from honellm.rescore import digest, histories
from honellm.results import save_json

CONDITIONS = {
    "A": ("base", "first"), "B": ("base", "feedback"), "B0": ("base", "retry"),
    "C": ("finetune", "first"), "D": ("finetune", "feedback"), "D0": ("finetune", "retry"),
    "E": ("reference", "first"), "F": ("reference", "feedback"),
}  # fmt: skip
PRIMARY = [("C", "A"), ("B", "A"), ("D", "C")]
SECONDARY = [("F", "E"), ("D", "B"), ("C", "E"), ("D", "E"), ("D", "D0"), ("B", "B0"), ("E", "A"),
             ("B0", "A"), ("D0", "C")]  # fmt: skip
GAP = 0.05  # E must be this far above A before a closed share of the gap is reported


def rate(k, n):
    return {"passed": k, "n": n, "pass@1": k / n if n else None, "ci95": wilson(k, n)}


def verdict_rows(problems, history, run):
    scores = {(r["id"], r["code"]): r for r in read_jsonl(Path(run) / "scores.jsonl")}
    out = []
    for p in problems:
        best = final(history[p.id])
        s = scores[p.id, digest(best["text"])]
        out.append({"id": p.id, "set": p.extra.get("set", ""), "visible": len(p.visible),
                    "passed": s["passed"], "status": s["status"], "attempt": best["attempt"],
                    "attempts": len(history[p.id]), "visible ok": best.get("ok"),
                    "tokens": sum(r["tokens"] for r in history[p.id]),
                    "hit the token cap": best["finish"] == "length"})  # fmt: skip
    return out


def seconds_per_problem(run, kind, n):
    """Generation time of whole batches divided by the problems, not the time one user would wait."""
    path = Path(run) / "rounds.jsonl"
    rounds = [r for r in read_jsonl(path) if r["kind"] in ("first", kind)] if path.exists() else []
    return round(sum(r["seconds"] for r in rounds) / n, 3) if rounds else None


def gap_closed(a, c, e, groups):
    """(C - A) / (E - A), only if the reference is clearly ahead of the base."""
    gap = compare(e, a, groups)
    if gap["difference"] < GAP or gap["ci95"][0] <= 0:
        return {"kind": "exploratory", "reported": False, "statement": "there was no clear gap to close"}
    means = bootstrap_means([a, c, e], groups)
    share = (means[:, 1] - means[:, 0]) / (means[:, 2] - means[:, 0])
    return {"kind": "exploratory", "reported": True, "share": (sum(c) - sum(a)) / (sum(e) - sum(a)),
            "ci95": [float(x) for x in np.percentile(share, [2.5, 97.5])]}  # fmt: skip


def reading(r):
    """What the interval shows, in words. The verdict comes from the plan's rule alone."""
    (low, high), points = r["ci95"], abs(100 * r["difference"])
    if low <= 0 <= high:
        return "no measurable difference, the interval includes 0"
    side = "gain" if low > 0 else "loss"
    if side == "gain" and r["difference"] < MARGIN:
        return f"a measurable gain of {points:.1f} points, below the pre-registered bar of 3"
    return f"a measurable {side} of {points:.1f} points"


def kind_of(told):
    """What the first failure in a feedback text was about."""
    if told.startswith("The code stops with an error"):
        return "error before any example"
    if "did not finish in time" in told or "timeout" in told:
        return "timeout"
    if "\nError: " in told and "Your function returned" not in told:
        return "exception in an example"
    return "wrong value" if "Your function returned" in told else "failed example without a value shown"


def loop_details(problems, history, first, last):
    """What the repair loop did: fixes by round, and the feedback in front of each repair."""
    fixed, rounds = Counter(), Counter()
    broken = [p.id for p in problems if first[p.id] and not last[p.id]]
    for p in problems:
        rows = history[p.id]
        if last[p.id] and not first[p.id]:
            fixed[final(rows)["attempt"]] += 1
        for before, after in zip(rows, rows[1:], strict=False):
            same = digest(before["text"]) == digest(after["text"])
            what = "all examples pass" if after["ok"] else "same code again" if same else "still fails"
            rounds[kind_of(before["feedback"]), what] += 1
    table = {}
    for (told, what), n in sorted(rounds.items()):
        table.setdefault(told, {})[what] = n
    entered = [p.id for p in problems if len(history[p.id]) > 1]
    return {
        "problems that entered the loop": len(entered),
        "of those, final answer passes all visible examples": sum(final(history[i])["ok"] for i in entered),
        "of those, final answer passes the full tests": sum(last[i] for i in entered),
        "fixed on repair": {str(k): fixed[k] for k in (1, 2, 3)},
        "passed before and failed after": broken,
        "repairs by the feedback they saw": table,
    }  # fmt: skip


def breakdowns(problems, runs, passed):
    parts = {"visible examples": [p.id for p in problems if p.visible],
             "no visible examples": [p.id for p in problems if not p.visible]}  # fmt: skip
    for s in sorted({p.extra.get("set", "") for p in problems} - {""}):
        parts[s] = [p.id for p in problems if p.extra["set"] == s]
    a, c = (runs[m]["first"] for m in ("base", "finetune"))
    texts = [(a[p.id][0]["text"], c[p.id][0]["text"]) for p in problems]
    ids = [p.id for p in problems]
    return {
        "note": "Exploratory. Not planned as tests of anything, no verdicts, no correction.",
        "by part": {k: {c: rate(sum(v[i] for i in part), len(part)) for c, v in passed.items()}
                    for k, part in parts.items() if part},
        "first answers that fail a visible example and pass the full tests": {
            c: [i for i in ids if passed[c][i] and runs[CONDITIONS[c][0]]["first"][i][0].get("ok") is False]
            for c in ("A", "C", "E")},
        "loop": {c: loop_details(problems, runs[CONDITIONS[c][0]][CONDITIONS[c][1]],
                                 passed[CONDITIONS_FIRST[c]], passed[c])
                 for c in ("B", "D", "F")},
        "retries": {c: {"fixed on retry": dict(sorted(Counter(
            str(final(runs[CONDITIONS[c][0]]["retry"][i])["attempt"]) for i in ids
            if passed[c][i] and not passed[CONDITIONS_FIRST[c]][i]).items()))} for c in ("B0", "D0")},
        "first answers of base and fine-tune": {
            "same text": sum(x == y for x, y in texts),
            "same code": sum(digest(x) == digest(y) for x, y in texts), "n": len(texts)},
        "only one of two conditions passes": {
            f"{x} and {y}": {f"only {x}": [i for i in ids if passed[x][i] and not passed[y][i]],
                             f"only {y}": [i for i in ids if passed[y][i] and not passed[x][i]]}
            for x, y in [*PRIMARY, ("D", "B")]},
    }  # fmt: skip


CONDITIONS_FIRST = {"B": "A", "B0": "A", "D": "C", "D0": "C", "F": "E"}


def report(problems, dirs, out, about):
    out, groups = Path(out), [p.extra.get("set", "") for p in problems]
    runs = {m: histories(d) for m, d in dirs.items()}
    passed = {}
    for c, (m, kind) in CONDITIONS.items():
        rows = verdict_rows(problems, runs[m][kind], dirs[m])
        passed[c] = {r["id"]: r["passed"] for r in rows}
        raw = json.loads((Path(dirs[m]) / "results.json").read_text())
        reported = raw["conditions"][kind]
        if reported["verdicts"] != passed[c]:
            raise ValueError(f"{c}: the saved answers and the reported verdicts do not agree")
        write_jsonl(out / c / "verdicts.jsonl", rows)
        save_json(out / c / "metrics.json", {
            "condition": c, "model": m, "answers from": kind, "weights": raw["model"],
            **rate(sum(passed[c].values()), len(problems)),
            **{k: reported[k] for k in ("answers", "tokens", "hit the token cap",
                                        "all visible examples passed", "passes by attempt", "status")},
            "tokens per problem": round(reported["tokens"] / len(problems), 1),
            "seconds per problem in batches": seconds_per_problem(dirs[m], kind, len(problems)),
            "isolation while scoring": reported["layers"],
            "evaluated with": raw["provenance"], "problems": raw["problems"], **about,
        })  # fmt: skip
    values = {c: [v[p.id] for p in problems] for c, v in passed.items()}
    found = {(x, y): compare(values[x], values[y], groups) for x, y in PRIMARY + SECONDARY}
    adjusted = dict(zip(PRIMARY, holm([found[k]["mcnemar_p"] for k in PRIMARY]), strict=True))
    for (x, y), r in found.items():
        r = {"a_condition": x, "b_condition": y, "kind": "secondary", **r}
        if (x, y) in adjusted:
            r |= {"kind": "primary", "mcnemar_p_holm": adjusted[x, y]}
        save_json(
            out / f"{x}_vs_{y}.json",
            {**r, "smallest win": MARGIN, "what the interval shows": reading(r), **about},
        )
    save_json(out / "gap_closed.json", gap_closed(values["A"], values["C"], values["E"], groups))
    save_json(out / "breakdowns.json", breakdowns(problems, runs, passed))
    return passed, found, adjusted


def show(problems, passed, found, adjusted):
    n = len(problems)
    for c, v in passed.items():
        r = rate(sum(v.values()), n)
        low, high = r["ci95"]
        print(f"| {c} | {r['passed']} of {n} | {r['pass@1']:.1%} | {100 * low:.1f} to {100 * high:.1f} |")
    for (x, y), r in found.items():
        low, high = r["ci95"]
        more = f", Holm {adjusted[x, y]:.3g}" if (x, y) in adjusted else ""
        print(
            f"{x} - {y}: {100 * r['difference']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}], "
            f"only {x} {r['only_a']}, only {y} {r['only_b']}, p {r['mcnemar_p']:.3g}{more}: "
            f"{r['verdict_for_a']}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", required=True)
    for m in ("base", "finetune", "reference"):
        ap.add_argument(f"--{m}", required=True)
    ap.add_argument("--second", help="summary written by honellm.rescore")
    ap.add_argument("--frozen", help="record of the frozen inputs, for the adapter's checksum")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    problems = load(args.problems)
    about = {}
    if args.second:
        about["second scoring"] = json.loads(Path(args.second).read_text())
    if args.frozen:
        adapter = json.loads(Path(args.frozen).read_text())["adapter"]
        about["frozen inputs"] = {"sha256": sha256(args.frozen), "adapter": adapter}
    dirs = {m: getattr(args, m) for m in ("base", "finetune", "reference")}
    show(problems, *report(problems, dirs, args.out, about))


if __name__ == "__main__":
    main()
