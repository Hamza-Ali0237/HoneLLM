import pytest

from honellm.differential import check_all, compare, inputs
from honellm.problems import Problem, read_jsonl

ADD = "def f(a, b): return a + b"


def status(solution, answer, *tests):
    return compare("x", list(tests), "f", solution, answer)["status"]


@pytest.mark.parametrize("solution, answer, test, expected", [
    (ADD, "def f(a, b): return b + a", "assert f(1, 2) == 3", "agrees"),
    (ADD, "def f(a, b): return 3", "assert f(1, 2) == 3", "differs"),
    # a float and an int of the same value are the same, a list and a tuple are not
    (ADD, "def f(a, b): return float(a + b)", "assert f(1, 2) == 3", "agrees"),
    ("def f(x): return [x]", "def f(x): return (x,)", "assert list(f(1)) == [1]", "agrees"),
    ("def f(x): return [x]", "def f(x): return (x,)", "assert len(f(1)) == 1 and f(1)", "agrees"),
    ("def f(x): return {'a': [x], 'b': {x}}", "def f(x): return dict(b={x}, a=[x])", "assert f(1) == {}",
     "agrees"),
    # exceptions raised on purpose count, a crash of the dataset's solution does not
    ("def f(x):\n    if x < 0:\n        raise ValueError('no')\n    return x", "def f(x): return x",
     "assert f(3) == 3", "differs"),
    ("def f(x):\n    if x < 0:\n        raise ValueError('no')\n    return x",
     "def f(x):\n    if x < 0:\n        raise UnicodeError('other text')\n    return x",
     "assert f(3) == 3", "agrees"),
    ("def f(x): return 6 // x", "def f(x): return 6 // x if x else 0", "assert f(1) == 6", "agrees"),
    ("def f(x): return 6 // x if x else 0", "def f(x): return 6 // x", "assert f(1) == 6", "differs"),
    # printed output
    ("def f(x): print('got', x)", "def f(x): print('has', x)", "assert f(1) is None", "differs"),
    # hangs
    ("def f(x): return x", "def f(x):\n    while x < 0: pass\n    return x", "assert f(1) == 1", "differs"),
    ("def f(x):\n    while x < 0: pass\n    return x", "def f(x): return abs(x)",
     "assert f(1) == 1", "agrees"),
    # not comparable, or not only a matter of the arguments
    ("def f(x): return lambda: x", "def f(x): return 1", "assert f(1) != 5", "agrees"),
    ("def f(x): return lambda: x", "def f(x): return 1", "assert f(1) == 1", "not checked: no usable input"),
    ("def f(x): return list({str(x), 'b', 'c', 'd', 'e', 'f'})", "def f(x): return []", "assert f('a') == []",
     None),
    ("import random\ndef f(x): return random.random()", "def f(x): return 1", "assert f(1) < 2",
     "not checked: uses more than its arguments"),
    (ADD, "def f(a, b): return a + b + 1e-9", "assert abs(f(1.0, 2.0) - 3) < 1e-3", "agrees"),
])  # fmt: skip
def test_rule(solution, answer, test, expected):
    found = status(solution, answer, test)
    # the order of a set of strings changes from run to run, so hardly any input is left
    assert found == expected if expected else found in ("not checked: no usable input", "differs")


def test_inputs_are_fixed_and_change_only_the_arguments():
    tests = ["assert g(f('ab', [1, -2], k=True)) == ['ab', 7]", "x = 1\nassert f(x) == 2"]
    found = inputs("id", tests, "f")
    assert found == inputs("id", tests, "f") and found != inputs("other", tests, "f")
    assert found[0] == "g(f('ab', [1, -2], k=True))" and all(x.startswith("g(f(") for x in found)
    for wanted in ("''", "'AB'", "'ba'", "[]", "[-2, 1]", "[2, -2]", "[1, 2]", "k=False"):
        assert any(wanted in x for x in found), wanted
    assert not any("7" in x and "'ab'," in x and "[1, -2]" in x for x in found)


def test_results_are_kept(tmp_path):
    p = Problem(id="p", text="", entry="f", visible=[], tests=["assert f(1, 2) == 3"])
    rows = [{"id": "p", "answer": f"```python\n{code}\n```"} for code in (ADD, "def f(a, b): return 3")]
    found = check_all(rows, [p], {"p": ADD}, tmp_path / "cache", 2)
    assert [x["status"] for x in found] == ["agrees", "differs"]
    assert check_all(rows, [p], {"p": "not used again"}, tmp_path / "cache", 2) == found
    assert len(read_jsonl(tmp_path / "cache")) == 2
