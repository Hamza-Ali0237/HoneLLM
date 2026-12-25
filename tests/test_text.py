from honellm import prompts
from honellm.metrics import compare, holm, mcnemar_exact, verdict, wilson
from honellm.problems import Problem
from honellm.sandbox import Failure, Result

P = Problem("x", "Add one.", "f", ["assert f(1) == 2"], ["assert f(1) == 2", "assert f(5) == 6"])


def test_only_visible_tests_reach_the_model():
    r = Result(False, "failed", 1, 0, [Failure("assert f(1) == 2", "AssertionError", "3")])
    text = str(
        [
            prompts.solve_message(P),
            prompts.repair_messages(P, "```python\ndef f(x): return 3\n```", prompts.feedback(r)),
        ]
    )
    assert "f(1) == 2" in text and "returned: 3" in text
    assert "f(5)" not in text


def test_extract_code():
    assert (
        prompts.extract_code("Sure:\n```python\ndef f(): pass\n```\nDone ```python\nx\n```")
        == "def f(): pass"
    )
    assert prompts.extract_code("```python\ndef f():\n    return 1") == "def f():\n    return 1"
    assert prompts.extract_code("def f(): pass") == "def f(): pass"


def test_feedback_is_short():
    long = [Failure("assert f(1) == " + "9" * 5000, "AssertionError", "8" * 5000)] * 5
    assert len(prompts.feedback(Result(False, "failed", 5, 0, long))) <= prompts.FEEDBACK_LIMIT
    assert "NameError" in prompts.feedback(Result(False, "error", 1, 0, [], "NameError: x"))
    assert "in time" in prompts.feedback(Result(False, "timeout", 1, 0, [Failure("assert f()", "timeout")]))


def test_statistics():
    low, high = wilson(271, 542)
    assert round(low, 3) == 0.458 and round(high, 3) == 0.542
    assert mcnemar_exact(0, 0) == 1 and round(mcnemar_exact(1, 9), 4) == 0.0215
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_decision_rule():
    assert verdict(0.05, 0.01, 0.09) == "win"
    assert verdict(0.02, 0.001, 0.04) == "tie"  # real, but below 3 points
    assert verdict(0.05, -0.01, 0.1) == "tie"
    assert verdict(-0.02, -0.04, -0.001) == "loss"


def test_compare_is_paired():
    a, b = [True] * 60 + [False] * 40, [True] * 40 + [False] * 60
    r = compare(a, b, ["x"] * 50 + ["y"] * 50)
    assert (r["only_a"], r["only_b"], r["verdict_for_a"]) == (20, 0, "win")
    assert abs(r["difference"] - 0.2) < 1e-9 and r["ci95"][0] > 0.1
