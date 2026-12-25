"""One task from the first answer to the last repair, one step at a time.

The messages, the number of repairs, the limits and the choice of the final answer are the evaluation's.
"""

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from honellm.evaluate import final, try_visible
from honellm.generate import ask
from honellm.problems import Problem
from honellm.prompts import MAX_REPAIRS, extract_code, feedback, repair_messages
from honellm.sandbox import Result

ATTEMPTS = MAX_REPAIRS + 1
Stream = Callable[[list[dict]], Iterator]

SELF_TESTS = """Write three short tests for the function `{name}`. Do not repeat the function.

Task:
{task}

Answer with one Python code block that contains only assert lines, one per line."""


@dataclass
class Attempt:
    number: int  # 0 is the first answer
    text: str
    tokens: int
    finish: str
    speed: float | None
    result: Result
    seconds: float

    @property
    def code(self) -> str:
        return extract_code(self.text)


@dataclass
class Run:
    problem: Problem
    attempts: list[Attempt] = field(default_factory=list)
    status: str = "running"  # passed, failed, repeated, not verified, cancelled, error
    seconds: float = 0.0
    error: str = ""
    own_tests: Result | None = None  # tests the model wrote itself, never a reason to say "passed"
    own_lines: list[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(a.tokens for a in self.attempts)

    @property
    def best(self) -> Attempt | None:
        """The attempt the evaluation would hand in."""
        if not self.attempts:
            return None
        return final([{"ok": a.result.passed, "visible passed": a.result.n_passed, "attempt": a}
                      for a in self.attempts])["attempt"]  # fmt: skip


def make_problem(task: str, tests: list[str], entry: str) -> Problem:
    return Problem(id="task", text=task.strip(), entry=entry, visible=tests, tests=[])


def solve(run: Run, stream: Stream) -> Iterator[tuple[str, object]]:
    """Fills `run` and yields what happens: writing, piece, testing, tested.

    Without examples there is one answer, which is only loaded, and the status is "not verified".
    """
    start, chat = time.monotonic(), None
    for number in range(ATTEMPTS if run.problem.visible else 1):
        before = chat
        if number:
            last = run.attempts[-1]
            chat = repair_messages(run.problem, last.text, feedback(last.result))
            if chat == before:  # the model is deterministic: it would give the same answer again
                run.status = "repeated"
                break
        else:
            chat = ask(run.problem)
        began = time.monotonic()
        yield "writing", number
        for piece in stream(chat):
            yield "piece", piece
        yield "testing", number
        result = try_visible(run.problem, piece.text)
        if run.status == "cancelled":  # while the examples were running
            return
        attempt = Attempt(number, piece.text, piece.tokens, piece.finish, piece.speed, result,
                          time.monotonic() - began)  # fmt: skip
        run.attempts.append(attempt)
        run.seconds = time.monotonic() - start
        if not run.problem.visible:
            run.status = "not verified"
        elif result.passed:
            run.status = "passed"
        yield "tested", attempt
        if run.status != "running":
            break
    if run.status == "running":
        run.status = "failed"
    run.seconds = time.monotonic() - start


def defined(code: str) -> str:
    """The function an answer without examples defines: the last one at the top level."""
    names = re.findall(r"^(?:async )?def\s+(\w+)", code, re.M)
    return names[-1] if names else ""


def write_own_tests(run: Run, stream: Stream) -> Iterator[tuple[str, object]]:
    """Let the model test its own answer. This proves little: the same model wrote both."""
    attempt = run.best
    name = defined(attempt.code)
    yield "writing", None
    for piece in stream([{"role": "user", "content": SELF_TESTS.format(name=name, task=run.problem.text)}]):
        yield "piece", piece
    lines = [x.strip() for x in extract_code(piece.text).splitlines()]
    run.own_lines = list(dict.fromkeys(x for x in lines if x.startswith("assert ")))
    yield "testing", None
    checked = Problem(**{**vars(run.problem), "visible": run.own_lines})
    run.own_tests = try_visible(checked, attempt.text) if run.own_lines else None
    yield "tested", run.own_tests


def rows(tests: list[str], result: Result) -> list[tuple[str, str, str]]:
    """(outcome, test, detail) for every test. outcome: passed, failed or not run."""
    failed = {f.test: f for f in result.failures}
    stopped = result.status not in ("passed", "failed")
    last = max((i for i, t in enumerate(tests) if t in failed), default=-1)
    out = []
    for i, test in enumerate(tests):
        shown = test.removeprefix("assert ")
        if test in failed:
            f = failed[test]
            if f.got is not None:
                detail = f"got {f.got}"
            elif f.error == "timeout":
                detail = "did not finish in time"
            else:
                detail = "the result is not true" if f.error == "AssertionError" else f.error
            out.append(("failed", shown, detail))
        elif stopped and (result.error or i > last):
            out.append(("not run", shown, ""))
        else:
            out.append(("passed", shown, ""))
    return out


def always_failing(run: Run) -> list[str]:
    """Examples that failed in every attempt. After several attempts the example itself may be wrong."""
    sets = [{t.test for t in a.result.failures} for a in run.attempts]
    return [t for t in run.problem.visible if len(sets) > 1 and all(t in s for s in sets)]
