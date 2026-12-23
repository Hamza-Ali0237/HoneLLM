"""First answer, repair loop and control on a CPU, with a scripted stand-in for the model."""

from honellm.evaluate import evaluate, final
from honellm.problems import Problem, read_jsonl

TESTS = ["assert add(1, 2) == 3", "assert add(0, 0) == 0", "assert add(5, 5) == 10"]
GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
HALF = "```python\ndef add(a, b):\n    return 0\n```"
OVERFIT = "```python\ndef add(a, b):\n    return 3 if a else 0\n```"
BAD = "```python\ndef add(a, b):\n    return -1\n```"


def problem(id, visible=2):
    return Problem(
        id=id, text=f"Task {id}: add two numbers.", entry="add", visible=TESTS[:visible], tests=TESTS
    )


class Model:
    """Answers by problem and kind of request, and remembers what it was asked."""

    def __init__(self, first, repairs, samples):
        self.first, self.repairs, self.samples = first, repairs, {k: list(v) for k, v in samples.items()}
        self.asked = []

    def __call__(self, chats, n, seeds):
        out = []
        for i, chat in enumerate(chats):
            id = chat[0]["content"].split("Task ")[1][0]
            self.asked.append((id, len(chat), seeds[i] if seeds else None))
            if seeds:
                text = self.samples[id].pop(0)
            elif len(chat) == 1:
                text = self.first[id]
            else:
                assert "This example fails" in chat[2]["content"] and "assert add" in chat[2]["content"]
                text = self.repairs[id]
            out.append([(text, 5, "stop")])
        return out


def test_loops(tmp_path):
    problems = [problem("a"), problem("b"), problem("c"), problem("d", visible=0)]
    first = {"a": GOOD, "b": HALF, "c": OVERFIT, "d": BAD}
    samples = {"b": [BAD, HALF, BAD]}
    model = Model(first, {"b": GOOD}, samples)
    found = evaluate(problems, model, tmp_path)

    # a passes at once. c passes its visible examples, so nobody repairs it. d has none to repair with
    assert found["first"]["verdicts"] == {"a": True, "b": False, "c": False, "d": False}
    assert found["feedback"]["verdicts"] == {"a": True, "b": True, "c": False, "d": False}
    assert found["feedback"]["passes by attempt"] == {0: 1, 1: 1}
    assert found["retry"]["passed"] == 1 and found["retry"]["answers"] == 4 + 3
    assert [x for x in model.asked if x[0] != "b"] == [("a", 1, None), ("c", 1, None), ("d", 1, None)]
    seeds = [s for _, _, s in model.asked if s]
    assert len(seeds) == 3 == len(set(seeds))
    assert sum(found["first"]["layers"].values()) == 3 + 4  # three visible runs, four full runs
    # the same code is not scored twice: four first answers and one repaired
    assert len(read_jsonl(tmp_path / "scores.jsonl")) == 5

    again = Model({}, {}, {})
    assert evaluate(problems, again, tmp_path) == found and not again.asked


def test_final_answer_is_the_best_and_then_the_earliest():
    rows = [{"attempt": i, "ok": ok, "visible passed": k}
            for i, (ok, k) in enumerate([(False, 0), (False, 1), (False, 1)])]  # fmt: skip
    assert final(rows)["attempt"] == 1
    assert final([*rows, {"attempt": 3, "ok": True, "visible passed": 2}])["attempt"] == 3
    assert final([{"attempt": 0}])["attempt"] == 0
