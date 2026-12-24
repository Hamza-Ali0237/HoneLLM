"""The app without its screens: examples, repair loop, server and settings."""

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from stub_llama_server import Stub

from honellm.app import server as s
from honellm.app.examples import BadExample, parse
from honellm.app.loop import Run as Job
from honellm.app.loop import always_failing, make_problem, rows, solve, write_own_tests
from honellm.evaluate import evaluate
from honellm.sandbox import Failure, Result

STUB = Path(__file__).with_name("stub_llama_server.py")
TESTS = ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]


def code(expression):
    return f"```python\ndef add(a, b):\n    return {expression}\n```"


GOOD, HALF, BAD = code("a + b"), code("0"), code("-1")


# --- examples ---


def test_examples_in_both_forms():
    text = "add(1, 2) -> 3\n\n# a comment\n  assert add(0, 0) == 0\nadd(1, 1) == 2\nadd(1, 2)->3"
    assert parse(text) == ([*TESTS, "assert add(1, 1) == 2"], "add")
    assert parse("  \n# nothing\n") == ([], "")


def test_an_arrow_inside_a_string_is_not_the_separator():
    assert parse('arrow("a -> b") -> "b -> a"')[0] == ['assert arrow("a -> b") == "b -> a"']


def test_calls_of_python_functions_around_the_answer():
    assert parse("assert sorted(pick([2, 1])) == [1, 2]\npick([]) -> []")[1] == "pick"


@pytest.mark.parametrize("text, said", [
    ("add(1, 2) -> 3\nadd(1, 2) gives 3", "Line 2 is not an example"),
    ("add(1, 2)", "Line 1 is not an example"),
    ("add(1, 2) ->", "Line 1 is not an example"),
    ("1 + 1 -> 2", "Line 1 does not call"),
    ("add(1, 2) -> 3\nsub(1, 2) -> -1", "Line 2 calls another function"),
])  # fmt: skip
def test_bad_examples_are_explained(text, said):
    with pytest.raises(BadExample, match=said):
        parse(text)


# --- the loop ---


def scripted(*answers):
    """A stand-in for the client that remembers what it was asked."""
    left, asked = list(answers), []

    def stream(chat):
        asked.append(chat)
        text = left.pop(0)
        yield s.Piece(text[:5], 1)
        yield s.Piece(text, 7, "stop", 5.0)

    return stream, asked


def play(tests, *answers):
    job = Job(make_problem("Add two numbers with add(a, b).", tests, "add"))
    stream, asked = scripted(*answers)
    return job, [step for step, _ in solve(job, stream) if step != "piece"], asked


def test_stops_at_the_first_pass():
    job, steps, asked = play(TESTS, HALF, GOOD, BAD)
    assert job.status == "passed" and len(job.attempts) == 2 and job.tokens == 14
    assert steps == ["writing", "testing", "tested"] * 2
    assert "add(1, 2) == 3" in asked[1][2]["content"] and "returned: 0" in asked[1][2]["content"]


def test_gives_up_after_three_repairs_and_keeps_the_best():
    job, _, asked = play(TESTS, BAD, HALF, code("-2"), code("-3"), GOOD)
    assert job.status == "failed" and len(asked) == 4
    assert job.best.number == 1 and job.best.result.n_passed == 1
    assert always_failing(job) == TESTS[:1]


def test_stops_when_the_next_answer_would_be_the_same():
    job, _, asked = play(TESTS, HALF, HALF, GOOD)
    assert job.status == "repeated" and len(asked) == 2


def test_a_cancel_while_the_examples_run_stays_a_cancel():
    job = Job(make_problem("Add.", TESTS, "add"))
    for step, _ in solve(job, scripted(GOOD)[0]):
        if step == "testing":
            job.status = "cancelled"
    assert job.status == "cancelled" and not job.attempts


def test_without_examples_nothing_is_verified_or_repaired():
    job, _, asked = play([], BAD, GOOD)
    assert job.status == "not verified" and len(asked) == 1 and not job.best.result.error
    job, _, _ = play([], "```python\nimport nothing_like_this\n```")
    assert job.status == "not verified" and "ModuleNotFoundError" in job.best.result.error


def test_own_tests_never_change_the_status():
    job, _, _ = play([], GOOD)
    stream, asked = scripted("```python\nassert add(1, 1) == 2\nadd(2, 2)\nassert add(1, 1) == 3\n```")
    list(write_own_tests(job, stream))
    assert "`add`" in asked[0][0]["content"]
    assert job.own_tests.n_passed == 1 and job.own_tests.n_tests == 2 and job.status == "not verified"


def test_asks_exactly_what_the_evaluation_asks(tmp_path):
    answers = [BAD, HALF, code("-2"), code("-3")]
    job, _, asked = play(TESTS, *answers)
    left, seen = list(answers), []

    def backend(chats, n, seeds):
        seen.extend(chats)
        return [[(left.pop(0), 7, "stop")] for _ in chats]

    job.problem.tests = TESTS
    found = evaluate([job.problem], backend, tmp_path, loops=("feedback",))
    assert asked == seen
    assert not found["feedback"]["passed"]


def test_rows_say_what_was_not_run():
    tests = ["assert f(1) == 1", "assert f(2) == 2", "assert f(3) == 3"]
    stopped = Result(False, "timeout", 3, 1, [Failure(tests[1], "timeout")])
    assert [r[0] for r in rows(tests, stopped)] == ["passed", "failed", "not run"]
    broken = Result(False, "error", 3, 0, error="SyntaxError: invalid syntax")
    assert {r[0] for r in rows(tests, broken)} == {"not run"}
    wrong = Result(False, "failed", 3, 2, [Failure(tests[0], "AssertionError", "7")])
    assert rows(tests, wrong)[0] == ("failed", "f(1) == 1", "got 7")
    assert [r[0] for r in rows(tests, wrong)] == ["failed", "passed", "passed"]


# --- settings ---


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (s.MODEL_ENV, s.SERVER_ENV):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def gguf(path):
    path.write_bytes(b"GGUF and nothing else")
    return path


def test_model_from_option_environment_and_config(home, monkeypatch):
    a, b, c = (gguf(home / f"{x}.gguf") for x in "abc")
    (home / ".config/honellm").mkdir(parents=True)
    (home / ".config/honellm/config.toml").write_text('model = "~/c.gguf"\n')
    assert s.find_model() == c
    monkeypatch.setenv(s.MODEL_ENV, str(b))
    assert s.find_model() == b
    assert s.find_model(str(a)) == a


def test_what_is_missing_is_said_with_the_way_out(home, monkeypatch):
    with pytest.raises(s.Setup, match="No model file is set(.|\n)*--model"):
        s.find_model()
    with pytest.raises(s.Setup, match="no model file at this path"):
        s.find_model("nowhere.gguf")
    (home / "text.gguf").write_text("hello")
    with pytest.raises(s.Setup, match="not a GGUF model"):
        s.find_model(str(home / "text.gguf"))
    monkeypatch.setenv("PATH", str(home))
    with pytest.raises(s.Setup, match="was not found(.|\n)*--server"):
        s.find_server()
    with pytest.raises(s.Setup, match="no llama.cpp server program"):
        s.find_server(str(home / "text.gguf"))
    (home / ".config/honellm").mkdir(parents=True)
    (home / ".config/honellm/config.toml").write_text("model = ")
    with pytest.raises(s.Setup, match="cannot be read"):
        s.find_model()


# --- the server ---


@pytest.fixture
def program(tmp_path):
    path = tmp_path / "llama-server"
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{STUB}" "$@"\n')
    path.chmod(0o755)
    return path


def test_starts_and_stops_its_own_server(program, tmp_path):
    server = s.Server(program, gguf(tmp_path / "model.gguf"))
    server.start(30)
    assert server.ready() and server.model() == "model.gguf"
    assert server.command[server.command.index("--cache-ram") + 1] == "0"
    server.stop()
    server.stop()  # a second time does nothing
    assert server.process.poll() is not None and not server.ready()


def test_a_server_that_dies_while_loading_is_explained(program, tmp_path):
    server = s.Server(program, gguf(tmp_path / "broken.gguf"))
    with pytest.raises(s.Setup, match="stopped while loading(.|\n)*cannot be loaded"):
        server.start(30)


def test_stream_and_request():
    with Stub([GOOD]) as stub:
        pieces = list(s.Client(stub.url).stream([{"role": "user", "content": "hi"}]))
        assert s.Client(stub.url).model() == "stub.gguf"
    assert pieces[-1] == s.Piece(GOOD, len(GOOD.split(" ")), "stop", 50.0)
    assert stub.requests[0]["temperature"] == 0 and stub.requests[0]["max_tokens"] == 768
    assert stub.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_cancel_from_another_thread_ends_the_answer():
    with Stub(["word " * 400], pause=0.02) as stub:
        client = s.Client(stub.url)
        threading.Timer(0.3, client.cancel).start()
        start = time.monotonic()
        with pytest.raises(s.Cancelled):
            list(client.stream([]))
        assert time.monotonic() - start < 3
        assert stub.broken_off.wait(3)  # the server is told, so it stops writing


def test_errors_are_readable():
    too_long = {"type": "exceed_context_size_error", "message": "the request exceeds the context size"}
    with Stub([too_long, {"message": "odd"}]) as stub:
        with pytest.raises(s.ServerError, match="too long"):
            list(s.Client(stub.url).stream([]))
        with pytest.raises(s.ServerError, match="error .400.. odd"):
            list(s.Client(stub.url).stream([]))
    with pytest.raises(s.ServerError, match="broke off"):
        list(s.Client(f"http://127.0.0.1:{s.free_port()}").stream([]))
    with pytest.raises(s.Setup):
        s.Client("ftp://somewhere")


def test_help_explains_every_option():
    out = subprocess.run([sys.executable, "-m", "honellm.app.cli", "--help"], capture_output=True, text=True)
    for option in ("--model", "--server", "--server-url", "--gpu-layers", "--colors", "--allow-no-isolation"):
        assert option in out.stdout
