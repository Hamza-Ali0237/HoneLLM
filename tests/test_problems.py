import hashlib
import json

import pytest

from honellm import sandbox
from honellm.problems import (
    CORRECTED,
    INVENTED,
    ROOT,
    Problem,
    examples,
    keep_correct_examples,
    load_invented,
    read_cache,
)

INVENTED_SET = load_invented()


def test_examples_in_every_format():
    prompt = '''def f(x):
    """Double x. f(n) = 2 * n for all numbers n.
    >>> f(1)
    2
    f(2) == 4
    f([3, 4]) ==> [3, 4, 3, 4] # a comment
    f("a)") returns "a)a)".
    f(5) = 10
    f(6) should give twelve
    """
'''
    p = Problem("x", "", "f", examples(prompt, "f"), [], solution="def f(x): return x * 2")
    assert p.visible[0] == "assert f(n) == 2"  # a formula, not an example
    assert keep_correct_examples([p], sandbox.run) == 1
    assert p.visible == [
        "assert f(1) == 2",
        "assert f(2) == 4",
        "assert f([3, 4]) == [3, 4, 3, 4]",
        "assert f(\"a)\") == 'a)a)'",
        "assert f(5) == 10",
    ]


def test_example_needs_a_separator():
    assert examples('def f(x):\n    """Calls f(1) 2 times\n    f(3)\n    4\n    """', "f") == []


def test_corrected_check_still_rejects_wrong_answers():
    old, new = CORRECTED["MBPP/590"]
    script = (
        "def assertion(out, exp, atol):\n    assert abs(out - exp) < 1e-6\n"
        "for inp, exp in [((1,), (1.0, 2.0))]:\n"
    )
    assert old not in script + new
    for body, ok in (("(1.0 + 1e-12, 2.0)", True), ("(1.1, 2.0)", False), ("(1.0,)", False)):
        r = sandbox.run(f"def polar_rect(x): return {body}", [script + new])
        assert r.passed == ok, body


def test_invented_set_is_the_registered_one():
    want = json.loads((ROOT / "data" / "invented.sha256.json").read_text())
    assert hashlib.sha256(INVENTED.read_bytes()).hexdigest() == want["invented.jsonl"]
    assert len(INVENTED_SET) == want["problems"] == 60
    for p in INVENTED_SET:
        assert len(p.visible) == 3 and len(p.tests) >= 15 and set(p.visible) < set(p.tests)
        assert len(p.extra["wrong"]) == 3


@pytest.mark.parametrize("problem", INVENTED_SET, ids=lambda p: p.entry)
def test_invented_problem(problem):
    """The reference passes and every wrong solution fails."""
    r = sandbox.run(problem.solution, problem.tests)
    assert r.passed, r
    for wrong in problem.extra["wrong"]:
        assert not sandbox.run(wrong, problem.tests, timeout=2).passed, wrong


def test_a_line_cut_off_by_a_power_loss_is_removed(tmp_path):
    f = tmp_path / "x.jsonl"
    assert read_cache(f) == []
    f.write_text('{"id": 1}\n{"id": 2}\n{"id": 3, "te')
    assert read_cache(f) == [{"id": 1}, {"id": 2}]
    assert f.read_text() == '{"id": 1}\n{"id": 2}\n'
