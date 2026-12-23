from honellm.problems import Problem
from honellm.training_set import ANSWER_TOKENS, choose, distinct, needs_more

SUM = "def f(xs):\n    return sum(xs)"
DOC = 'def f(xs):\n    """Add."""\n    return sum(xs)  # all of them'
LOOP = "def f(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total"
RENAMED = LOOP.replace("total = 0", "total = 0.0")
FOLD = "from functools import reduce\n\ndef f(xs):\n    return reduce(lambda a, b: a + b, xs, 0)"


def test_near_duplicates_are_dropped():
    assert distinct([SUM, DOC, LOOP, RENAMED, FOLD], 4) == [SUM, LOOP, FOLD]
    assert distinct([SUM, LOOP, FOLD], 2) == [SUM, LOOP]


def test_choice():
    problems = [Problem(i, f"Task {i}", "f", ["assert f([]) == 0"], ["assert f([]) == 0"])
                for i in ("easy", "half", "rare", "never")]  # fmt: skip
    samples, verified = [], []

    def add(id, k, code, ok=True, tokens=20, finish="stop"):
        text = f"```python\n{code}\n```"
        samples.append({"id": id, "sample": k, "text": text, "tokens": tokens, "finish": finish})
        verified.append({"id": id, "sample": k, "passed": ok})

    for k in range(8):
        add("easy", k, LOOP if k % 2 else SUM)
        add("half", k, [SUM, LOOP][k % 2], ok=k < 6)
        add("rare", k, SUM, ok=False)
        add("never", k, SUM, ok=False)
    for k in range(8, 40):
        add("never", k, SUM, ok=False)
        add("rare", k, FOLD, ok=k in (20, 21), tokens=ANSWER_TOKENS + (k == 20))
    assert [p.id for p in needs_more(problems, verified)] == ["rare", "never"]

    rows, counts = choose(problems, samples, verified)
    assert [r["id"] for r in rows] == ["half", "rare", "half", "easy"]
    assert rows[1]["answer"] == f"```python\n{FOLD}\n```" and "assert f([]) == 0" in rows[0]["prompt"]
    assert counts["examples from not always solved"] == 3
    assert counts["problems with a verified answer"] == 3
    assert len(choose(problems, samples, verified, total=2)[0]) == 2
