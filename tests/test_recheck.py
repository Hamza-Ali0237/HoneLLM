from honellm.overlap import Item
from honellm.problems import Problem
from honellm.recheck import recheck

ADD = "assert add(1, 2) == 3\nassert add(4, 4) == 8"


def block(code):
    return f"```python\n{code}\n```"


def problem(id, text, entry, tests):
    return Problem(id, text, entry, tests[:1], tests)


def test_recheck(tmp_path):
    problems = [
        problem("fine", "Return the text backwards", "back", ["assert back('ab') == 'ba'"]),
        problem("same", "Give the sum of two whole numbers", "total", ["assert total(2, 2) == 4"]),
        problem("named", "Something about whole numbers", "Add", ["assert Add(1) == 2"]),
        problem("loops", "Count two whole numbers up", "count", ["assert count(1, 1) == 2"]),
    ]
    rows = [
        {"id": "fine", "answer": block("def back(s): return s[::-1]"), "always solved": False},
        {"id": "fine", "answer": block("def back(s): return s"), "always solved": False},
        {"id": "same", "answer": block("def total(a, b): return a + b"), "always solved": False},
        {"id": "same", "answer": block("def total(a, b): return 4"), "always solved": False},
        {"id": "named", "answer": block("def Add(x): return x + 1"), "always solved": True},
        # hangs on one problem of the other set and solves the next
        {"id": "loops", "answer": block("def count(a, b):\n    while a == 0: pass\n    return a + b"),
         "always solved": True},
    ]  # fmt: skip
    others = [
        Item(
            "z",
            "test",
            "What do two whole numbers make when zero is one of them",
            "zero",
            "assert zero(0, 1) == 5",
        ),
        Item("a", "test", "What do two whole numbers make when put together", "add", ADD),
    ]
    kept, counts = recheck(rows, problems, [(others, 10)], tmp_path / "c.jsonl")
    assert kept == rows[:1]
    assert counts["fail on the second machine"] == 1
    assert counts["flagged by text rules"] == 1
    assert counts["flagged by the behaviour rule"] == 3 and counts["behaves like"] == {"test": 2}
    assert recheck(rows, problems, [(others, 10)], tmp_path / "c.jsonl") == (kept, counts)
