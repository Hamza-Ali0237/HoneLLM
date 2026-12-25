"""Build the training pool and the validation set from OpenCodeInstruct.

python -m honellm.data --raw <raw> --out <data>    resumable

Only problem texts and asserts are written to the pool. The stored solutions, which another model
wrote, are run for the checks in check_row and are never written anywhere.
"""

import argparse
import ast
import hashlib
import json
import random
import re
import urllib.request
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from honellm import overlap, sandbox
from honellm.problems import (
    ROOT,
    Problem,
    dump,
    load_benchmarks,
    load_invented,
    mbpp_entry,
    parquet,
    read_jsonl,
)

SEED = 13
N_VAL = 200
N_VISIBLE = 3
MIN_TESTS = 6
DUPLICATE = 0.5  # Jaccard similarity of 5-word runs between two pool problems
INVENTED_GRAM = 8  # stricter than overlap.GRAM, so no pool problem echoes an invented prompt
MANIFEST = ROOT / "data" / "manifest.json"

HUB = "https://huggingface.co/datasets/{}/resolve/{}/{}"
MBPP = ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c")
OCI = ("nvidia/OpenCodeInstruct", "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d")
SHARDS = {
    "00000": "342757e0c6b706c8f68cf0a867ead5c417d0273726453dbcfc934f5c3c6ca891",
    "00001": "2e822b1c8503683ab58aafe9eccbc546925f87bec45ced9b6040a43275e1d1d0",
    "00002": "3fe342d7fb8616f4619a1f9183b71b42d9da3f5e68b9d1ca6d3afd6dbaee5037",
}
SOURCES = {f"oci_{n}.parquet": (*OCI, f"data/train-{n}-of-00050.parquet", h) for n, h in SHARDS.items()} | {
    "humaneval.parquet": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                          "openai_humaneval/test-00000-of-00001.parquet",
                          "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"),
    "heplus.parquet": ("evalplus/humanevalplus", "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
                       "data/test-00000-of-00001-5973903632b82d40.parquet",
                       "4436f5c03d77c17e0cbc57543b90665b5c1266f55a43992a5ed7922cd34a7558"),
    "mbppplus.parquet": ("evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
                         "data/test-00000-of-00001-d5781c9c51e02795.parquet",
                         "dc20030b3788fccf617444edcb34138ef13d7e4fafd17bfcb8c1279dbb12399b"),
    "mbpp_full_train.parquet": (*MBPP, "full/train-00000-of-00001.parquet",
                                "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae"),
    "mbpp_full_test.parquet": (*MBPP, "full/test-00000-of-00001.parquet",
                               "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77"),
    "mbpp_full_validation.parquet": (*MBPP, "full/validation-00000-of-00001.parquet",
                                     "3f0ec060987432d99fe8fb409d31e6c67445b208a01741c5583517c80a10fe80"),
    "mbpp_full_prompt.parquet": (*MBPP, "full/prompt-00000-of-00001.parquet",
                                 "a053e4bb85ceb77430ae80592addb4ca4dc6ba087592f9e04537800ee88b7431"),
}  # fmt: skip


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(raw, names=tuple(SOURCES)):
    """Download what is missing, and stop if any file is not the pinned one."""
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    for name in names:
        repo, revision, path, want = SOURCES[name]
        if not (raw / name).exists():
            print("downloading", name, flush=True)
            part = raw / f"{name}.part"
            urllib.request.urlretrieve(HUB.format(repo, revision, path), part)
            part.rename(raw / name)
        if sha256(raw / name) != want:
            raise SystemExit(f"{name} is not the pinned file")


def benchmark_items(raw):
    """Every HumanEval, HumanEval+, MBPP and MBPP+ problem, for the overlap checks."""
    raw = Path(raw)
    primary = load_benchmarks(raw)
    items = [
        overlap.Item(p.id, p.extra["set"], p.extra["about"], p.entry,
                     (overlap.shorten(p.tests[0]) or "") if p.id.startswith("HumanEval") else "")
        for p in primary
    ]  # fmt: skip
    for r in parquet(raw / "humaneval.parquet"):
        items.append(overlap.Item(r["task_id"], "humaneval", r["prompt"], r["entry_point"]))
    for split in ("train", "test", "validation", "prompt"):
        for r in parquet(raw / f"mbpp_full_{split}.parquet"):
            tests = "\n".join([r["test_setup_code"], *r["test_list"]])
            entry = mbpp_entry(r["code"], r["test_list"])
            items.append(overlap.Item(f"MBPP/{r['task_id']}", "mbpp", r["text"], entry, tests))
    return items


def entry_of(solution, tests):
    """The one top-level function that every assert calls, or None."""
    warnings.simplefilter("ignore", SyntaxWarning)  # odd escapes in other people's strings
    try:
        names = [n.name for n in ast.parse(solution).body if isinstance(n, ast.FunctionDef)]
        for t in tests:
            ast.parse(t)
    except (SyntaxError, ValueError):
        return None
    used = [n for n in names if all(re.search(rf"\b{n}\s*\(", t) for t in tests)]
    return used[0] if len(used) == 1 else None


def candidates(raw):
    """Generic problems whose stored solution is said to pass every assert. Returns (rows, counts)."""
    columns = "id, input, output, unit_tests, average_test_score"
    rows = [r for n in SHARDS for r in parquet(Path(raw) / f"oci_{n}.parquet", columns, "domain = 'generic'")]
    counts = {"generic rows in 3 of 50 shards": len(rows)}
    rows = [r for r in rows if float(r["average_test_score"]) == 1]
    counts["asserts marked as passing by the source"] = len(rows)
    out = []
    for r in rows:
        tests = list(dict.fromkeys(t.strip() for t in json.loads(r["unit_tests"])))
        blocks = re.findall(r"```(?:python)?\n(.*?)```", r["output"], re.S)
        solution = max(blocks, key=len) if blocks else r["output"]
        entry = entry_of(solution, tests)
        if entry and len(tests) >= MIN_TESTS:
            out.append({"id": r["id"], "text": r["input"].strip(), "entry": entry, "tests": tests,
                        "solution": solution})  # fmt: skip
    counts[f"one function, at least {MIN_TESTS} distinct asserts"] = len(out)
    return out, counts


def order(rows):
    """A fixed random order that does not depend on the order of the source."""
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(SEED).shuffle(rows)
    return rows


def deduplicate(rows, chunk=1000):
    """Keep the first of every group of near-duplicates."""
    from sklearn.feature_extraction.text import CountVectorizer

    def runs(row):
        w = overlap.words(row["text"])
        return overlap.grams(w, min(overlap.SMALL_GRAM, len(w)) or 1)

    x = CountVectorizer(analyzer=runs, binary=True).fit_transform(rows).tocsr().astype("int32")
    size = x.sum(axis=1).A1
    dropped = set()
    for start in range(0, len(rows), chunk):
        # only rows that come earlier can make a row a duplicate
        shared = (x[start : start + chunk] @ x[: start + chunk].T).tocoo()
        i, j, n = shared.row + start, shared.col, shared.data
        close = (j < i) & (n >= DUPLICATE * (size[i] + size[j] - n))
        pairs = {}
        for a, b in zip(i[close].tolist(), j[close].tolist(), strict=True):
            pairs.setdefault(a, []).append(b)
        for a in sorted(pairs):
            if any(b not in dropped for b in pairs[a]):
                dropped.add(a)
    return [r for k, r in enumerate(rows) if k not in dropped]


def split_by_text(rows, items, gram=overlap.GRAM):
    """Rows without a text hit against `items`, and a count of hits by rule and by group."""
    index = overlap.Index(items, gram)
    clean, counts = [], Counter()
    for r in rows:
        hits = index.hits(r["text"], r["entry"])
        counts["any"] += bool(hits)
        counts.update({rule for rule, _ in hits})
        counts.update({f"against {group}" for _, group in hits})
        if not hits:
            clean.append(r)
    return clean, dict(sorted(counts.items()))


# an answer that ignores its input must not pass
STUBS = "None", "True", "False", "0", "''", "[]", "{}"


def stub_test(entry, tests):
    """A test that fails when some constant answer passes every assert."""
    return (
        f"def _try(value):\n    space = {{**globals(), {entry!r}: lambda *a, **k: value}}\n"
        f"    try:\n        exec({chr(10).join(tests)!r}, space)\n"
        f"    except Exception:\n        return False\n"
        f"    return True\nassert not any(_try(v) for v in ({', '.join(STUBS)}))"
    )


def check_row(row, near, packages):
    """Run the stored solution: its own asserts, the constant answers, the closest other problems."""
    tests = row["tests"] + [stub_test(row["entry"], row["tests"])]
    tests += [overlap.behaves_like(x, row["entry"]) for x in near]
    r = sandbox.run(row["solution"], tests, timeout=10, memory_mb=1024, packages=packages)
    n, bad = len(row["tests"]), {f.test for f in r.failures}
    ran = r.status in ("passed", "failed")
    return {
        "id": row["id"],
        "runnable": ran and not bad & set(tests[:n]),
        "constant answer passes": tests[n] in bad,
        "behaves like": [x.group for x, t in zip(near, tests[n + 1 :], strict=True) if ran and t not in bad],
        "status": r.status,
    }


def check_all(rows, groups, cache, workers):
    """check_row for every row, appended to a cache file as they finish. Finished rows are skipped.

    groups: lists of items. The closest few of each list are tried.
    """
    import numpy

    packages = [Path(numpy.__file__).parent.parent]
    key = hashlib.sha256("".join(x.id + x.tests for g in groups for x in g).encode()).hexdigest()[:12]
    cache = Path(cache) / f"checks-{key}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in read_jsonl(cache)} if cache.exists() else {}
    todo = [r for r in rows if r["id"] not in done]
    near = [[] for _ in todo]
    for items in groups if todo else ():
        texts = [f"{r['text']} {r['entry'].replace('_', ' ')}" for r in todo]
        near = [a + b for a, b in zip(near, overlap.nearest(texts, items), strict=True)]
    jobs = zip(todo, near, strict=True)
    with ThreadPoolExecutor(workers) as pool, open(cache, "a") as f:
        for i, res in enumerate(pool.map(lambda job: check_row(*job, packages), jobs)):
            f.write(json.dumps(res) + "\n")
            f.flush()
            done[res["id"]] = res
            if (i + 1) % 500 == 0:
                print(f"checked {i + 1}/{len(todo)}", flush=True)
    return {r["id"]: done[r["id"]] for r in rows}


def keep_good(rows, results):
    """Drop what does not run, what a constant answer passes, and what behaves like another problem."""
    counts, kept = Counter(), []
    for r in rows:
        res = results[r["id"]]
        if not res["runnable"]:
            counts["asserts fail in our sandbox"] += 1
        elif res["constant answer passes"]:
            counts["asserts a constant answer passes"] += 1
        elif res["behaves like"]:
            counts["flagged by the behaviour check"] += 1
            counts.update({f"behaves like {g}" for g in res["behaves like"]})
        else:
            kept.append(r)
    return kept, dict(sorted(counts.items()))


def to_problem(row):
    return Problem(id=row["id"], text=row["text"], entry=row["entry"], visible=row["tests"][:N_VISIBLE],
                   tests=row["tests"])  # fmt: skip


def as_items(rows, group):
    return [overlap.Item(r["id"], group, r["text"], r["entry"], "\n".join(r["tests"])) for r in rows]


def build(raw, out, workers=6):
    fetch(raw)
    out = Path(out)
    rows, counts = candidates(raw)
    steps = [*counts.items()]

    def step(name, kept, flagged=None):
        steps.append((name, {"kept": len(kept), "flagged and removed": flagged} if flagged else len(kept)))
        print(name, len(kept), flush=True)
        return kept

    rows = step("near-duplicates of each other removed", deduplicate(order(rows)))
    benchmarks = benchmark_items(raw)
    rows = step("text rules against the benchmarks", *split_by_text(rows, benchmarks))
    own = [{"id": p.id, "text": p.text, "entry": p.entry, "tests": p.tests} for p in load_invented()]
    own = as_items(own, "invented")
    rows = step("text rules against the invented set", *split_by_text(rows, own, INVENTED_GRAM))

    # the validation set is the first part of the order that passes every check
    head = rows[: 2 * N_VAL]
    good, _ = keep_good(head, check_all(head, [benchmarks, own], out / "cache", workers))
    val = good[:N_VAL]
    if len(val) < N_VAL:
        raise SystemExit("not enough problems for the validation set")
    taken = rows.index(val[-1]) + 1
    step("validation set taken from the front", rows[taken:])

    val_items = as_items(val, "validation")
    rows = step("text rules against the validation set", *split_by_text(rows[taken:], val_items))
    results = check_all(rows, [benchmarks, own + val_items], out / "cache", workers)
    rows = step("sandbox and behaviour checks", *keep_good(rows, results))

    dump(out / "pool.jsonl", [to_problem(r) for r in rows])
    dump(out / "validation.jsonl", [to_problem(r) for r in val])
    names = ("repo", "revision", "path", "sha256")
    manifest = {
        "source": "https://huggingface.co/datasets/nvidia/OpenCodeInstruct",
        "licence": "CC BY 4.0",
        "seed": SEED,
        "rules": {
            "shared run of words": overlap.GRAM,
            "shared run of words against the invented set": INVENTED_GRAM,
            "containment of 5-word runs": overlap.CONTAINMENT,
            "closest problems tried per group": overlap.NEAREST,
            "similarity of duplicates": DUPLICATE,
        },
        "steps": dict(steps),
        "training pool": len(rows),
        "validation": len(val),
        "inputs": {k: dict(zip(names, v, strict=True)) for k, v in SOURCES.items()},
        "outputs": {f: sha256(out / f) for f in ("pool.jsonl", "validation.jsonl")},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("steps", "training pool", "validation")}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, help="folder for the downloaded files")
    ap.add_argument("--out", required=True, help="folder for the pool, outside the repository")
    ap.add_argument("--workers", type=int, default=6)
    sandbox.add_override(ap)
    args = ap.parse_args()
    build(args.raw, args.out, args.workers)


if __name__ == "__main__":
    main()
