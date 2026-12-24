"""Run the benchmarks' own solutions through the sandbox. No model is involved.

python -m honellm.references --raw <raw> [--only MBPP/599 ...]    exits with 1 if any of them fails
python -m honellm.references --raw <raw> --out primary.jsonl      also writes the primary test set,
without the visible examples that the benchmark's own solution does not satisfy
python -m honellm.references --problems primary.jsonl             the same check from that file
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy

from honellm import sandbox
from honellm.data import fetch
from honellm.problems import dump, keep_correct_examples, load, load_primary, time_limit

PACKAGES = [Path(numpy.__file__).parent.parent]  # the published scripts import numpy
BENCHMARKS = ("heplus.parquet", "mbppplus.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw")
    source.add_argument("--problems")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", help="write the problems to this file if every solution passes")
    ap.add_argument("--workers", type=int, default=2)
    sandbox.add_override(ap)
    args = ap.parse_args()
    if args.raw:
        fetch(args.raw, BENCHMARKS)
    problems = load_primary(args.raw) if args.raw else load(args.problems)
    problems = [p for p in problems if not args.only or p.id in args.only]

    def check(p):
        return sandbox.run(p.program(p.solution), p.tests, time_limit(p), 4096, PACKAGES)

    def visible(code, tests):
        return sandbox.run(code, tests, 10, 4096, PACKAGES)

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(zip(problems, pool.map(check, problems), strict=True))
        if args.out:
            dropped = sum(pool.map(lambda p: keep_correct_examples([p], visible), problems))
    failed = [(p, r) for p, r in results if not r.passed]
    for p, r in failed:
        print("FAILED", p.id, r.status, r.error or [f.error for f in r.failures][:1])
    slowest = sorted(((r.seconds, p.id) for p, r in results), reverse=True)[:5]
    print(f"{len(results) - len(failed)} of {len(results)} passed, layer {results[0][1].layer}, {slowest=}")
    if args.out and not failed:
        dump(args.out, problems)
        print(
            f"{dropped} visible examples dropped, {sum(bool(p.visible) for p in problems)} problems have some"
        )
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
