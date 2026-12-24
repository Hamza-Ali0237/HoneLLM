"""Scoring again, the result files and the retention rule, with scripted stand-ins for the models."""

import json

import pytest
from test_evaluate import BAD, GOOD, HALF, OVERFIT, Model, problem

from honellm import retention
from honellm.evaluate import evaluate
from honellm.problems import read_jsonl
from honellm.report import gap_closed, kind_of, reading, report
from honellm.rescore import rescore


def test_report_and_second_scoring(tmp_path):
    problems = [problem("a"), problem("b"), problem("c"), problem("d", visible=0)]
    first = {"a": GOOD, "b": HALF, "c": OVERFIT, "d": BAD}
    retries = {"b": [BAD, HALF, BAD]}
    dirs = {m: tmp_path / m for m in ("base", "finetune", "reference")}
    for m, d in dirs.items():
        better = first | ({"d": GOOD} if m == "finetune" else {})
        found = evaluate(problems, Model(better, {"b": GOOD}, retries), d)
        (d / "results.json").write_text(
            json.dumps({"conditions": found, "model": m, "provenance": {}, "problems": {}})
        )

    again = rescore(problems, dirs.values(), tmp_path / "again.jsonl")
    # visible: a, c and the three different codes of b. full: a, c, d twice, and b before and after
    assert again["different answers run again"] == {"visible": 5, "full": 6}
    assert again["verdicts that differ"] == []

    passed, found, adjusted = report(problems, dirs, tmp_path / "out", {})
    assert [sum(passed[c].values()) for c in ("A", "B", "B0", "C", "D", "D0")] == [1, 2, 1, 2, 3, 2]
    assert found["C", "A"]["only_a"] == 1 and set(adjusted) == {("C", "A"), ("B", "A"), ("D", "C")}
    extra = json.loads((tmp_path / "out" / "breakdowns.json").read_text())
    assert extra["loop"]["B"]["fixed on repair"] == {"1": 1, "2": 0, "3": 0}
    assert extra["by part"]["no visible examples"]["C"]["passed"] == 1
    assert len(read_jsonl(tmp_path / "out" / "D" / "verdicts.jsonl")) == 4

    # a verdict that another machine does not confirm is listed and nothing is overwritten
    rows = read_jsonl(dirs["base"] / "scores.jsonl")
    rows[0]["passed"] = not rows[0]["passed"]
    (dirs["base"] / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(rescore(problems, dirs.values(), tmp_path / "again.jsonl")["verdicts that differ"]) == 1
    with pytest.raises(ValueError, match="do not agree"):
        report(problems, dirs, tmp_path / "out", {})


def test_gap_and_feedback_kinds():
    assert not gap_closed([1, 0] * 20, [1, 0] * 20, [1, 0] * 20, ["x"] * 40)["reported"]
    got = gap_closed([0] * 40, [1, 0] * 20, [1] * 40, ["x"] * 40)
    assert got["reported"] and got["share"] == 0.5
    assert kind_of("This example fails:\nassert f(1)\nError: KeyError: 1") == "exception in an example"
    assert kind_of("This example fails:\nassert f(1) == 2\nYour function returned: 3") == "wrong value"


def test_reading_of_an_interval():
    assert reading({"difference": 0.022, "ci95": [0.011, 0.035]}).endswith(
        "below the pre-registered bar of 3"
    )
    assert reading({"difference": 0.05, "ci95": [0.01, 0.09]}) == "a measurable gain of 5.0 points"
    assert reading({"difference": -0.05, "ci95": [-0.09, -0.01]}) == "a measurable loss of 5.0 points"
    assert reading({"difference": 0.05, "ci95": [0.0, 0.1]}).startswith("no measurable difference")


def test_retention(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "fetch", lambda *a: None)
    prompts = [
        {"key": k, "prompt": f"say {k}", "instruction_id_list": ["x"], "kwargs": [{}]} for k in range(4)
    ]
    (tmp_path / retention.PROMPTS).write_text("".join(json.dumps(p) + "\n" for p in prompts))
    asked = []

    def backend(chats, n, seeds):
        asked.extend(c[0]["content"] for c in chats)
        return [[("yes", 1, "stop")] for _ in chats]

    for c in ("A", "C"):
        retention.answer(tmp_path, tmp_path / f"{c}.jsonl", backend=backend, chunk=3)
        retention.answer(tmp_path, tmp_path / f"{c}.jsonl", backend=backend)  # nothing left to do
    assert len(asked) == 8

    def followed(lib, raw, answers):
        return [{"key": k, "passed": True, "followed": [True], "tokens": 1, "hit the token cap": False}
                for k in answers]  # fmt: skip

    monkeypatch.setattr(retention, "checker", lambda raw: None)
    monkeypatch.setattr(retention, "follow", followed)
    files = {c: tmp_path / f"{c}.jsonl" for c in ("A", "C")}
    got = retention.score(tmp_path, files, tmp_path / "out", {})
    assert got["retained"] and got["difference"] == 0
    assert json.loads((tmp_path / "out" / "A" / "metrics.json").read_text())["passed"] == 4
