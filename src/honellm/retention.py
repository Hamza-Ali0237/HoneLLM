"""General ability before and after training: IFEval, scored by its own published rules.

python -m honellm.retention fetch --raw raw/ifeval
python -m honellm.retention answer --raw raw/ifeval --out base.jsonl [--weights <local model>]
python -m honellm.retention score --raw raw/ifeval --base base.jsonl --finetune finetune.jsonl --out <folder>

Greedy, thinking off, at most 1,280 new tokens. No judge model and no model-written code is run.
The rule is in EVAL_PLAN.md. Scoring needs the packages of the extra "retention".
"""

import argparse
import json
import random
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from honellm.data import sha256
from honellm.generate import GREEDY, MODELS, VLLM
from honellm.metrics import compare, wilson
from honellm.problems import read_cache, read_jsonl, write_jsonl
from honellm.results import save_json

MAX_TOKENS = 1280
LOWEST = -0.05  # retained if the whole interval of C minus A is above this
PROMPTS = "ifeval_input_data.jsonl"
CHECKER = ("https://raw.githubusercontent.com/google-research/google-research/"
           "e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/")  # fmt: skip
SOURCES = {
    PROMPTS: ("https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/",
              "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),
    "evaluation_lib.py": (CHECKER, "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c"),
    "instructions.py": (CHECKER, "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf"),
    "instructions_registry.py": (CHECKER, "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc"),
    "instructions_util.py": (CHECKER, "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b"),
    "punkt_tab.zip": ("https://raw.githubusercontent.com/nltk/nltk_data/"
                      "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/",
                      "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"),
}  # fmt: skip


def fetch(raw, names=tuple(SOURCES)):
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    for name in names:
        url, want = SOURCES[name]
        if not (raw / name).exists():
            urllib.request.urlretrieve(url + name, raw / name)
        if sha256(raw / name) != want:
            raise ValueError(f"{name} is not the pinned file")


def answer(raw, out, weights=None, backend=None, chunk=300):
    fetch(raw, [PROMPTS])
    done = {r["key"] for r in read_cache(out)}
    todo = [r for r in read_jsonl(Path(raw) / PROMPTS) if r["key"] not in done]
    backend = backend or VLLM("base", weights, MAX_TOKENS)
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        answers = backend([[{"role": "user", "content": r["prompt"]}] for r in part], 1, None)
        with open(out, "a") as f:
            for r, [(text, tokens, finish)] in zip(part, answers, strict=True):
                f.write(
                    json.dumps({"key": r["key"], "text": text, "tokens": tokens, "finish": finish}) + "\n"
                )
        print(f"{i + len(part)} of {len(todo)} answers", flush=True)


def checker(raw):
    """The published checker, with fixed random state: language detection draws at random."""
    fetch(raw)
    home = Path(tempfile.mkdtemp(prefix="hone_ifeval_"))
    package = home / "instruction_following_eval"
    package.mkdir()
    for name in SOURCES:
        if name.endswith(".py"):
            shutil.copy(Path(raw) / name, package)
    (package / "__init__.py").touch()
    shutil.unpack_archive(Path(raw) / "punkt_tab.zip", home / "nltk_data" / "tokenizers")
    sys.path.insert(0, str(home))
    import langdetect
    import nltk

    langdetect.DetectorFactory.seed = 0
    nltk.data.path.insert(0, str(home / "nltk_data"))
    from instruction_following_eval import evaluation_lib

    return evaluation_lib


def follow(lib, raw, answers):
    """Strict result for every prompt: one row with whether each of its instructions was followed."""
    prompts = lib.read_prompt_list(str(Path(raw) / PROMPTS))
    if {p.key for p in prompts} != set(answers):
        raise ValueError("there is not exactly one answer for every prompt")
    random.seed(0)
    rows = []
    for p in prompts:
        kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in p.kwargs]
        p = lib.InputExample(p.key, p.instruction_id_list, p.prompt, kwargs)
        r = lib.test_instruction_following_strict(p, {p.prompt: answers[p.key]["text"]})
        rows.append({"key": p.key, "passed": r.follow_all_instructions, "followed": r.follow_instruction_list,
                     "tokens": answers[p.key]["tokens"],
                     "hit the token cap": answers[p.key]["finish"] == "length"})  # fmt: skip
    return rows


def score(raw, files, out, about):
    lib, found, out = checker(raw), {}, Path(out)
    for c, path in files.items():
        rows = found[c] = follow(lib, raw, {r["key"]: r for r in read_jsonl(path)})
        k, n = sum(r["passed"] for r in rows), len(rows)
        parts = [x for r in rows for x in r["followed"]]
        write_jsonl(out / c / "verdicts.jsonl", rows)
        save_json(out / c / "metrics.json", {
            "condition": c, "passed": k, "n": n, "rate": k / n, "ci95": wilson(k, n),
            "single instructions": {"followed": sum(parts), "n": len(parts)},
            "tokens": sum(r["tokens"] for r in rows),
            "hit the token cap": sum(r["hit the token cap"] for r in rows),
            "decoding": GREEDY | {"max new tokens": MAX_TOKENS}, "answers sha256": sha256(path), **about,
        })  # fmt: skip
    a, c = ([r["passed"] for r in found[x]] for x in ("A", "C"))
    r = compare(c, a, ["ifeval"] * len(a))
    r.pop("verdict_for_a")  # this check has its own rule
    result = {"a_condition": "C", "b_condition": "A", **r,
              "rule": f"retained if the lower end of the interval is above {LOWEST}",
              "retained": r["ci95"][0] > LOWEST}  # fmt: skip
    sources = {name: {"from": url, "sha256": h} for name, (url, h) in SOURCES.items()}
    save_json(out / "C_vs_A.json", {**result, "sources": sources, **about})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("fetch", "answer", "score"))
    ap.add_argument("--raw", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--base")
    ap.add_argument("--finetune")
    ap.add_argument("--frozen", help="record of the frozen inputs, for the adapter's checksum")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.step == "fetch":
        fetch(args.raw)
    elif args.step == "answer":
        answer(args.raw, args.out, args.weights)
    else:
        about = {"model": MODELS["base"]}
        if args.frozen:
            about["adapter"] = json.loads(Path(args.frozen).read_text())["adapter"]
        print(json.dumps(score(args.raw, {"A": args.base, "C": args.finetune}, args.out, about), indent=2))


if __name__ == "__main__":
    main()
