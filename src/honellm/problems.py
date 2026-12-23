"""Problems in one shape, whatever set they come from.

visible: asserts the model and the repair loop may see. tests: what an answer is scored on.
"""

import ast
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INVENTED = ROOT / "data" / "invented.jsonl"


@dataclass
class Problem:
    id: str
    text: str  # what the model is asked, without the visible asserts
    entry: str  # the function the tests call
    visible: list[str]
    tests: list[str]
    preamble: str = ""  # imports and helpers the prompt already gives
    solution: str = ""  # a known good answer, never shown to a model and never trained on
    extra: dict = field(default_factory=dict)

    def program(self, answer):
        return f"{self.preamble}\n{answer}\n"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load(path):
    return [Problem(**row) for row in read_jsonl(path)]


def dump(path, problems):
    write_jsonl(path, [asdict(p) for p in problems])


def load_invented():
    return load(INVENTED)


def parquet(path, columns="*", where="true"):
    import duckdb

    rel = duckdb.sql(f"select {columns} from read_parquet('{path}') where {where}")
    return [dict(zip(rel.columns, row, strict=True)) for row in rel.fetchall()]


# --- visible examples in HumanEval prompts ---------------------------------------------------

SEPARATOR = re.compile(r"\s*(?:#\s*)?(?:==>|=>|==|=|->|➞|should return|returns)\s*|[ \t]*\n\s*")


def docstring(prompt, entry):
    """The text of the entry function's docstring."""
    body = prompt[prompt.rfind(f"def {entry}") :]
    m = re.search(r'("""|\'\'\')(.*?)\1', body, re.S)
    return m[2] if m else ""


def _call_end(text, start):
    """Where the call that opens at `start` closes, or None."""
    depth, quote = 0, None
    for i in range(start, len(text)):
        c = text[i]
        if quote:
            quote = None if c == quote and text[i - 1] != "\\" else quote
        elif c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _literal(text):
    """The longest prefix of `text`, up to the next blank line, that is a Python literal."""
    block = re.split(r"\n\s*\n", text)[0]
    for end in range(len(block), 0, -1):
        text = block[:end].strip()
        try:
            ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError, MemoryError):
            continue
        return ast.unparse(ast.parse(text, mode="eval"))  # without comments
    return None


def examples(prompt, entry):
    """Asserts for every `entry(...)` in the docstring that is followed by a literal result.

    A separator (==, =, =>, ==>, ->, "returns", "should return") or, after a `>>>` line, a line
    break must stand between the two. Anything else is not an example.
    """
    doc, found = docstring(prompt, entry), []
    for m in re.finditer(rf"(?<![\w.]){entry}\(", doc):
        end = _call_end(doc, m.end() - 1)
        if end is None:
            continue
        call = doc[m.start() : end]
        sep = SEPARATOR.match(doc, end)
        prompted = doc[: m.start()].rstrip(" ").endswith(">>>")
        if not sep or (not sep[0].strip() and not prompted):
            continue
        value = _literal(doc[sep.end() :])
        try:
            ast.parse(call.strip())
        except SyntaxError:
            continue
        if value is not None:
            found.append(f"assert {' '.join(call.split())} == {' '.join(value.split())}")
    return list(dict.fromkeys(found))


# --- the primary test set --------------------------------------------------------------------

# The published script of HumanEval/32 swaps the arguments, so no answer can pass it, not even the
# benchmark's own. This is the check it means to make. Four of its 886 inputs are skipped, because
# the published expected value is not a root of the polynomial either.
BROKEN_CHECK = (
    "assert _poly(*candidate(*inp), inp) <= 0.0001",
    "assert abs(_poly(*inp, exp)) > 0.0001 or abs(_poly(*inp, candidate(*inp))) <= 0.0001",
)


def load_humaneval_plus(path):
    out = []
    for r in parquet(path):
        entry, prompt = r["entry_point"], r["prompt"]
        # the published script only defines check(candidate)
        script = r["test"].replace(*BROKEN_CHECK) + f"\ncheck({entry})\n"
        out.append(Problem(
            id=r["task_id"], entry=entry, text=f"Complete this function.\n\n```python\n{prompt.strip()}\n```",
            preamble=prompt[: prompt.rfind(f"def {entry}")], visible=examples(prompt, entry),
            tests=[script], solution=prompt + r["canonical_solution"],
            extra={"set": "humaneval+", "about": re.split(r">>>|Example", docstring(prompt, entry))[0]},
        ))  # fmt: skip
    return out


def mbpp_entry(code, asserts):
    names = re.findall(r"^def\s+(\w+)", code, re.M)
    called = [n for n in names if re.search(rf"\b{n}\s*\(", asserts[0])]
    return (called or names or [""])[-1]


def load_mbpp_plus(path):
    out = []
    for r in parquet(path):
        entry = mbpp_entry(r["code"], r["test_list"])
        setup = "\n".join(r["test_imports"])
        out.append(Problem(
            id=f"MBPP/{r['task_id']}", entry=entry, text=r["prompt"].strip(), preamble=setup,
            visible=list(r["test_list"]), tests=[r["test"]], solution=r["code"],
            extra={"set": "mbpp+", "about": r["prompt"]},
        ))  # fmt: skip
    return out


def keep_correct_examples(problems, run):
    """Drop visible examples that the benchmark's own solution does not satisfy (typos in a prompt).

    run(code, tests) returns a sandbox Result. Returns the number of dropped examples.
    """
    dropped = 0
    for p in problems:
        bad = {f.test for f in run(p.program(p.solution), p.visible).failures} if p.visible else set()
        dropped += len(bad)
        p.visible = [v for v in p.visible if v not in bad]
    return dropped


def load_primary(raw):
    """HumanEval+ and MBPP+ pooled: 542 problems, always in the same order."""
    pooled = load_humaneval_plus(Path(raw) / "heplus.parquet") + load_mbpp_plus(
        Path(raw) / "mbppplus.parquet"
    )
    return sorted(pooled, key=lambda p: (p.id.split("/")[0], int(p.id.split("/")[1])))
