import json

from honellm import data, overlap
from honellm.overlap import Index, Item

BENCH = [
    Item("b1", "mbpp", "Write a function to add the even numbers of a list and return the total sum of them",
         "sum_even", "assert sum_even([1, 2, 4]) == 6"),
    Item("b2", "mbpp", "Count the vowels", "count_vowels", "assert count_vowels('abe') == 2"),
]  # fmt: skip


def test_each_text_rule():
    index = Index(BENCH)
    assert index.hits("Say hello to the user", "hello") == set()
    assert index.hits("Something else", "SumEven") == {("function name", "mbpp")}
    long = "Please write a function to add the even numbers of a list or fail"
    assert ("long run", "mbpp") in index.hits(long, "g")
    half = "add the even numbers of a list and return the total"
    assert ("containment", "mbpp") in index.hits(half, "g")


def row(id, text, entry, solution, tests):
    return {"id": id, "text": text, "entry": entry, "solution": solution, "tests": tests}


def test_sandbox_checks(tmp_path):
    rows = [
        row("same", "Total of all values divisible by two", "g",
            "def g(v): return sum(x for x in v if x % 2 == 0)", ["assert g([2]) == 2", "assert g([3]) == 0"]),
        row("ok", "Reverse the words", "h", "def h(t): return t[::-1]",
            ["assert h('ab') == 'ba'", "assert h('') == ''"]),
        row("weak", "Return nothing", "n", "def n(t): return None", ["assert n(1) is None"]),
        row("broken", "Fail", "k", "def k(t): return 1", ["assert k(1) == 2"]),
    ]  # fmt: skip
    results = data.check_all(rows, [BENCH], tmp_path, workers=2)
    kept, counts = data.keep_good(rows, results)
    assert [r["id"] for r in kept] == ["ok"]
    assert counts == {
        "asserts a constant answer passes": 1,
        "asserts fail in our sandbox": 1,
        "behaves like mbpp": 1,
        "flagged by the behaviour check": 1,
    }
    cache = next(tmp_path.iterdir())
    before = cache.read_text()
    assert data.check_all(rows, [BENCH], tmp_path, workers=2) == results
    assert cache.read_text() == before  # nothing is run twice


def test_duplicates_and_order():
    text = "sort the given list of small integer numbers in rising order please"
    texts = [text, text + " now", "another problem about texts", "short one"]
    rows = [row(str(i), t, "f", "", []) for i, t in enumerate(texts)]
    assert [r["id"] for r in data.deduplicate(rows)] == ["0", "2", "3"]
    assert data.deduplicate(rows, chunk=1) == data.deduplicate(rows)
    assert data.order(rows) == data.order(rows[::-1])


def test_entry_must_be_called_by_every_assert():
    code = "def a(): pass\ndef b(): pass"
    assert data.entry_of(code, ["assert a() == 1", "assert a() == 2"]) == "a"
    assert data.entry_of(code, ["assert a() == 1", "assert b() == 2"]) is None


def test_pool_problems_do_not_carry_the_stored_solution():
    p = data.to_problem(row("x", "Text", "f", "def f(): secret", [f"assert f({i})" for i in range(6)]))
    assert "secret" not in json.dumps(vars(p)) and len(p.visible) == data.N_VISIBLE


def test_shorten_keeps_the_first_inputs():
    script = "inputs = [[1], [2], [3]]\nresults = [1, 2, 3]\nfor i, r in zip(inputs, results): pass"
    assert "inputs = [[1], [2]]" in overlap.shorten(script, keep=2)
