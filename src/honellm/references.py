"""Run the benchmarks' own solutions through the sandbox. No model is involved.

python -m honellm.references --raw <raw> [--only MBPP/599 ...]    exits with 1 if any of them fails
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy

from honellm import sandbox
from honellm.data import fetch
from honellm.problems import load_primary

PACKAGES = [Path(numpy.__file__).parent.parent]  # the published scripts import numpy
BENCHMARKS = ("heplus.parquet", "mbppplus.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--workers", type=int, default=2)
    sandbox.add_override(ap)
    args = ap.parse_args()
    fetch(args.raw, BENCHMARKS)
    problems = [p for p in load_primary(args.raw) if not args.only or p.id in args.only]

    def check(p):
        return sandbox.run(p.program(p.solution), p.tests, args.timeout, 4096, PACKAGES)

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(zip(problems, pool.map(check, problems), strict=True))
    failed = [(p, r) for p, r in results if not r.passed]
    for p, r in failed:
        print("FAILED", p.id, r.status, r.error or [f.error for f in r.failures][:1])
    slowest = sorted(((r.seconds, p.id) for p, r in results), reverse=True)[:5]
    print(f"{len(results) - len(failed)} of {len(results)} passed, layer {results[0][1].layer}, {slowest=}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
