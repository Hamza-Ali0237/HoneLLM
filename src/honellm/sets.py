"""Exploratory: why the validation set and the test set disagree about the reference model.

python -m honellm.sets --results results --validation validation.jsonl --primary primary.jsonl

Reads the verdict tables that honellm.report wrote, and the problem texts for their length and topic.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from honellm.metrics import RESAMPLES, SEED, compare
from honellm.problems import load, load_invented, read_jsonl
from honellm.report import CONDITIONS, rate
from honellm.results import save_json

LENGTHS = {
    "up to 20 words": (0, 20),
    "21 to 60 words": (21, 60),
    "61 to 110 words": (61, 110),
    "over 110 words": (111, 10**9),
}
TOPICS = {  # words in the prompt, a problem can count in several
    "numbers": r"\b(prime|sum|number|integer|factorial|fibonacci|digit|divis|product|area|volume|gcd)",
    "strings": r"\b(string|word|character|text|sentence|palindrome|vowel)",
    "lists": r"\b(list|array|tuple|sublist|matrix|element)",
    "dictionaries and records": r"\b(dictionar|dict|key|record|json|csv|database|log|inventory)",
}


CAVEAT = (
    "The validation problems come from the same source as the training pool, and the adapter was chosen "
    "on them."
)
SHOWN = [
    "The two leads differ by more than chance: the interval of their difference is above 0.",
    "The reference leads on both test sources, so neither HumanEval+ nor MBPP+ alone causes it.",
    "Prompt length and topic do not explain it. The reference is not ahead in any validation group, "
    "and it is ahead in every test group of more than one problem.",
    "The sets are different kinds of problem. Validation prompts are long specifications written by a model, "
    "and everything close to a benchmark was removed from them by design. MBPP+ prompts are mostly one short "
    "sentence.",
    "On validation the reference passes the visible examples as often as the base and then fails more of the "
    "remaining asserts. On the test set it is already ahead on the visible examples.",
]
OPEN = [
    "Whether the reference knows these public benchmarks from pretraining. It would fit, and so would more "
    "practice with short classic tasks. Nothing here can tell the two apart.",
    "Whether difficulty plays a part. Validation is easier for both models, but on the invented set, the "
    "hardest one, neither model leads. 60 problems are too few to settle it.",
]


def lead(problems, base, reference):
    """Reference minus base on some problems."""
    if not problems:
        return None
    a, e = ([x[p.id]["passed"] for p in problems] for x in (base, reference))
    r = compare(e, a, [p.extra.get("set", "") for p in problems])
    return {
        "n": len(a),
        "A": sum(a),
        "E": sum(e),
        "E minus A": r["difference"],
        "ci95": r["ci95"],
        "only E": r["only_a"],
        "only A": r["only_b"],
    }


def gap_difference(test, validation):
    """Bootstrap interval of the test lead minus the validation lead, two separate sets of problems."""
    rng = np.random.default_rng(SEED)
    draws = [
        np.concatenate([rng.choice(x, len(x)) for x in test]).mean()
        - rng.choice(validation, len(validation)).mean()
        for _ in range(RESAMPLES)
    ]
    return {
        "points": np.concatenate(test).mean() - validation.mean(),
        "ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
    }


def visible_first(rows):
    """How the first answers do on the visible examples, and on the full tests once those pass."""
    seen = [r for r in rows.values() if r["visible"]]
    good = [r for r in seen if r["visible ok"]]
    return {
        "visible examples pass": rate(len(good), len(seen)),
        "full tests pass if the visible examples do": rate(sum(r["passed"] for r in good), len(good)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--primary", required=True)
    args = ap.parse_args()
    root, primary = Path(args.results), load(args.primary)
    problems = {"validation": load(args.validation), "test": primary, "invented": load_invented()}
    rows = {
        s: {c: {r["id"]: r for r in read_jsonl(root / s / c / "verdicts.jsonl")} for c in CONDITIONS}
        for s in problems
    }
    sets = {
        "validation": ("validation", problems["validation"]),
        "test": ("test", primary),
        **{
            name: ("test", [p for p in primary if p.extra["set"] == name]) for name in ("humaneval+", "mbpp+")
        },
        "invented": ("invented", problems["invented"]),
    }

    def part(s, choose):
        source, listed = sets[s]
        return lead([p for p in listed if choose(p)], rows[source]["A"], rows[source]["E"])

    def leads(s):
        source, listed = sets[s]
        return np.array(
            [rows[source]["E"][p.id]["passed"] * 1.0 - rows[source]["A"][p.id]["passed"] for p in listed]
        )

    words = {s: [len(p.text.split()) for p in listed] for s, (_, listed) in sets.items()}
    found = {
        "note": "Exploratory, written after the test results were known. It decides nothing.",
        "all conditions, validation next to test": {
            c: {s: rate(sum(r["passed"] for r in rows[s][c].values()), len(rows[s][c])) for s in rows}
            for c in CONDITIONS
        },
        "validation caveat": CAVEAT,
        "what this shows": SHOWN,
        "what it cannot show": OPEN,
        "reference minus base": {s: part(s, lambda p: True) for s in sets},
        "test lead minus validation lead": gap_difference(
            [leads("humaneval+"), leads("mbpp+")], leads("validation")
        ),
        "by prompt length": {
            s: {
                k: part(s, lambda p, lo=lo, hi=hi: lo <= len(p.text.split()) <= hi)
                for k, (lo, hi) in LENGTHS.items()
            }
            for s in ("validation", "humaneval+", "mbpp+")
        },
        "by topic": {
            s: {k: part(s, lambda p, x=x: re.search(x, p.text, re.I)) for k, x in TOPICS.items()}
            for s in ("validation", "test")
        },
        "median words in the prompt": {s: float(np.median(w)) for s, w in words.items()},
        "first answers": {
            s: {c: visible_first({p.id: rows[source][c][p.id] for p in listed}) for c in ("A", "E")}
            for s, (source, listed) in sets.items()
        },
    }
    save_json(root / "validation_vs_test.json", found)
    print(json.dumps({k: v for k, v in found.items() if not k.startswith("all")}, indent=1))


if __name__ == "__main__":
    main()
