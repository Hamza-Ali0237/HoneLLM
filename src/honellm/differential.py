"""Second filter for training answers: compare each one with the dataset's own solution on extra inputs.

python -m honellm.differential --train train.jsonl --data <data> --raw <raw> --out filtered.jsonl    resumable

The asserts of a problem are often too weak to notice a wrong answer. The rule, the same for every answer:

1. Inputs. From every test that is a single assert, the part that the assert looks at: the side of `==`
   or `is` with the call, the value inside `abs(value - x) < y` or `isclose`, else whether the condition is
   true.
   Used as it is, and with one literal in the arguments of the call changed at a time:
     integer        one more, one less, negated
     other number   one more, one less, half more, negated
     truth value    the opposite
     string         empty, upper case, lower case, first letter capital, doubled, reversed, and with a
                    digit, a space or a punctuation mark put in at a random place
     list, tuple,   empty, doubled, reversed, shuffled, first item repeated, last item left out
     set, dict
   At most INPUTS changed inputs per problem, drawn at random. All randomness comes from SEED and the id.
2. Both programs run on every input in the sandbox, in RUNS separate processes. Compared are the returned
   value (numbers within 1e-6), the type of an exception and the printed output.
3. An input is skipped if the dataset's solution crashes (an exception that is not from a `raise` of its
   own), does not finish in SECONDS of processor time, returns something that cannot be compared, such as
   an object, or does not do the same in all runs.
4. The answer is dropped if it differs on any other input in any run. Taking more than four times SECONDS
   counts as different.
5. Not checked, and kept: problems where the dataset's solution, the asserts or the answer use the clock,
   random values, files, the network, the system or typed input, and answers left without a usable input.

The dataset's solution only judges. Its text is never used for training. How a model did plays no role.
"""

import argparse
import ast
import copy
import json
import random
import string
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy

from honellm import sandbox
from honellm.data import candidates
from honellm.problems import load, read_cache, read_jsonl, write_jsonl
from honellm.prompts import extract_code

SEED = 13
INPUTS = 100
RUNS = 3
SECONDS = 0.5
PACKAGES = [Path(numpy.__file__).parent.parent]
COMPARE = Path(__file__).with_name("_compare.py").read_text()

MODULES = {"random", "secrets", "uuid", "time", "os", "subprocess", "socket", "threading", "asyncio",
           "multiprocessing", "concurrent", "requests", "urllib", "http", "tempfile", "shutil", "glob",
           "pathlib", "sqlite3", "getpass", "platform"}  # fmt: skip
NAMES = {"open", "input", "now", "today", "utcnow", "random", "urandom", "stdin", "argv", "sleep"}
DISPLAYS = (ast.List, ast.Tuple, ast.Set)


def outside(code):
    """Whether a program uses anything besides its arguments."""
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] in MODULES for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in MODULES:
            return True
        if (isinstance(n, ast.Name) and n.id in NAMES) or (isinstance(n, ast.Attribute) and n.attr in NAMES):
            return True
    return False


def calls(node, entry):
    return [n for n in ast.walk(node)
            if isinstance(n, ast.Call) and any(getattr(x, "id", "") == entry for x in _roots(n))]  # fmt: skip


def _roots(call):
    """The called name, also for f(x)(y) and f(x).method(y)."""
    f = call.func
    while isinstance(f, (ast.Call, ast.Attribute, ast.Subscript)):
        f = f.func if isinstance(f, ast.Call) else f.value
    return [f] if isinstance(f, ast.Name) else []


def looked_at(test, entry):
    """The expression whose value the assert checks, or None."""
    body = ast.parse(test).body
    if len(body) != 1 or not isinstance(body[0], ast.Assert) or not calls(body[0], entry):
        return None
    test = body[0].test
    sides = []
    if _name(test) == "isclose":
        sides = test.args[:1]
    elif isinstance(test, ast.Compare) and len(test.ops) == 1:
        if isinstance(test.ops[0], (ast.Eq, ast.Is)):
            sides = [test.left, *test.comparators]
        elif isinstance(test.ops[0], (ast.Lt, ast.LtE)) and _name(test.left) == "abs":
            inside = test.left.args[0]
            if isinstance(inside, ast.BinOp) and isinstance(inside.op, ast.Sub):
                sides = [inside.left, inside.right]
    sides = [s for s in sides if calls(s, entry)]
    return sides[0] if len(sides) == 1 else ast.Call(ast.Name("bool", ast.Load()), [test], [])


def _name(node):
    """The name of the called function, else None."""
    return getattr(node.func, "attr", getattr(node.func, "id", None)) if isinstance(node, ast.Call) else None


def _number(node):
    """The value of a number, also of a negative one, else None."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node, sign = node.operand, -1
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return sign * node.value
    return None


def places(expression, entry):
    """Positions, in the order of ast.walk, of the literals in the arguments of the calls."""
    inside, hidden = set(), set()
    for call in calls(expression, entry):
        for a in [*call.args, *(k.value for k in call.keywords)]:
            inside.update(id(n) for n in ast.walk(a))
    for n in ast.walk(expression):
        if isinstance(n, ast.JoinedStr) or _number(n) is not None:
            hidden.update(id(x) for x in ast.walk(n) if x is not n)

    def literal(n):
        plain = isinstance(n, ast.Constant) and isinstance(n.value, (bool, str))
        return plain or _number(n) is not None or isinstance(n, (*DISPLAYS, ast.Dict))

    nodes = enumerate(ast.walk(expression))
    return [i for i, n in nodes if id(n) in inside and id(n) not in hidden and literal(n)]


def changes(node, rng):
    """Every changed version of one literal."""
    number = _number(node)
    if number is not None:
        steps = (1, -1) if isinstance(number, int) else (1, -1, 0.5)
        return [ast.parse(repr(v), mode="eval").body for v in [number + s for s in steps] + [-number]]
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return [ast.Constant(not node.value)]
    if isinstance(node, ast.Constant):
        s = node.value
        new = ["", s.upper(), s.lower(), s.capitalize(), s + s, s[::-1]]
        for more in (rng.choice(string.digits), " ", rng.choice(string.punctuation)):
            at = rng.randint(0, len(s))
            new.append(s[:at] + more + s[at:])
        return [ast.Constant(v) for v in new]
    items = list(zip(node.keys, node.values, strict=True)) if isinstance(node, ast.Dict) else node.elts
    mixed = rng.sample(items, len(items))
    versions = [[], items + items, items[::-1], mixed, items[:1] + items, items[:-1]]
    if isinstance(node, ast.Dict):
        return [ast.Dict([k for k, _ in v], [x for _, x in v]) for v in versions]
    if isinstance(node, ast.Set):
        versions = [v for v in versions if v]  # there is no display for an empty set
        return [ast.Set(v) for v in versions]
    return [type(node)(v, ast.Load()) for v in versions]


class _Swap(ast.NodeTransformer):
    def __init__(self, old, new):
        self.old, self.new = old, new

    def visit(self, node):
        return self.new if node is self.old else self.generic_visit(node)


def inputs(problem_id, tests, entry):
    """Expressions to evaluate: those of the asserts first, then changed ones."""
    rng = random.Random(f"{SEED}-{problem_id}")
    looked = [e for t in tests if (e := looked_at(t, entry)) is not None]
    plain = list(dict.fromkeys(ast.unparse(e) for e in looked))
    changed = {}
    for e in looked:
        for i in places(e, entry):
            for new in changes(list(ast.walk(e))[i], rng):
                c = copy.deepcopy(e)
                changed[ast.unparse(_Swap(list(ast.walk(c))[i], new).visit(c))] = None
    changed = [c for c in changed if c not in plain]
    return plain + rng.sample(changed, min(INPUTS, len(changed)))


def compare(problem_id, tests, entry, solution, answer):
    """What the rule says about one answer: status, how many inputs counted, and one that differs."""
    if any(outside(x) for x in (solution, answer, *tests)):
        return {"status": "not checked: uses more than its arguments", "used": 0}
    todo = inputs(problem_id, tests, entry)
    code = (f"{COMPARE}\n_dataset = Program({solution!r}, '<dataset>')\n"
            f"_answer = Program({answer!r}, '<answer to check>')\n")  # fmt: skip
    checks = [f"judge(_dataset, _answer, {x!r}, {SECONDS})" for x in todo]
    seen = [[] for _ in todo]
    for _ in range(RUNS):
        r = sandbox.run(code, checks, 60, 1024, PACKAGES)
        said = {f.test: f.error.removeprefix("Verdict: ") for f in r.failures}
        for s, c in zip(seen, checks, strict=True):
            s.append(said.get(c, "skip not reached"))
    used, bad = 0, []
    for x, s in zip(todo, seen, strict=True):
        words = [w.split() for w in s]
        if all(w[0] in ("same", "differs") for w in words) and len({w[1] for w in words}) == 1:
            used += 1
            if any(w[0] == "differs" for w in words):
                bad.append(x)
    status = "differs" if bad else "agrees" if used else "not checked: no usable input"
    return {"status": status, "inputs": len(todo), "used": used, "differing": len(bad), "example": bad[:1]}


def _one(job):
    row, p, solution = job
    return {"id": p.id, "answer": row["answer"],
            **compare(p.id, p.tests, p.entry, solution, extract_code(row["answer"]))}  # fmt: skip


def check_all(rows, problems, solutions, cache, workers=5):
    problems = {p.id: p for p in problems}
    done = {(r["id"], r["answer"]): r for r in read_cache(cache)}

    todo = [(r, problems[r["id"]], solutions[r["id"]]) for r in rows if (r["id"], r["answer"]) not in done]
    # building the inputs takes processor time too, so threads would wait for each other
    with ProcessPoolExecutor(workers) as pool, open(cache, "a") as f:
        for n, r in enumerate(pool.map(_one, todo), 1):
            done[r["id"], r["answer"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 500 == 0:
                print(f"compared {n}/{len(todo)}", flush=True)
    return [done[r["id"], r["answer"]] for r in rows]


def summary(rows, results):
    groups = {"all": lambda r: True, "not always solved": lambda r: not r["always solved"],
              "always solved": lambda r: r["always solved"]}  # fmt: skip
    pairs = list(zip(rows, results, strict=True))
    out = {}
    for name, belongs in groups.items():
        status = Counter(x["status"] for r, x in pairs if belongs(r))
        out[name] = {"answers": status.total(), "dropped": status["differs"],
                     "kept": status.total() - status["differs"], "status": dict(status)}  # fmt: skip
    return out


def stored_solutions(raw, ids):
    return {r["id"]: r["solution"] for r in candidates(raw)[0] if r["id"] in ids}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=5)
    sandbox.add_override(ap)
    args = ap.parse_args()
    rows = read_jsonl(args.train)
    solutions = stored_solutions(args.raw, {r["id"] for r in rows})
    problems = load(Path(args.data) / "pool.jsonl")
    results = check_all(rows, problems, solutions, f"{args.out}.compared", args.workers)
    write_jsonl(args.out, [r for r, x in zip(rows, results, strict=True) if x["status"] != "differs"])
    counts = {"seed": SEED, "changed inputs at most": INPUTS, "runs": RUNS, "seconds": SECONDS,
              **summary(rows, results)}  # fmt: skip
    Path(f"{args.out}.summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
