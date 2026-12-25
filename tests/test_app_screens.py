"""The app's main flows, driven like a user would, with the scripted test server instead of a model."""

import asyncio
import re

import pytest
from stub_llama_server import Stub

pytest.importorskip("textual")

from textual.widgets import Input, Static, TextArea  # noqa: E402

from honellm.app import cli, ui  # noqa: E402
from honellm.app.server import Client  # noqa: E402
from honellm.app.theme import FULL, SAFE  # noqa: E402

GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
HALF = GOOD.replace("a + b", "0")
SLOW = "```python\ndef add(a, b):\n" + "    # still writing\n" * 300 + "```"
EXAMPLES = "add(1, 2) -> 3\nadd(0, 0) -> 0"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    accepted = tmp_path / ".config/honellm/notice-accepted"
    accepted.parent.mkdir(parents=True)
    accepted.touch()
    monkeypatch.setattr(ui, "CLIPBOARDS", ())  # leave the real clipboard alone
    return tmp_path


def text(app, query):
    return str(app.screen.query_one(query, Static).render())


async def until(pilot, check, seconds=20):
    for _ in range(int(seconds / 0.05)):
        if check():
            return
        await pilot.pause(0.05)
    raise AssertionError("it did not happen in time")


def drive(answers, steps, task="Write add(a, b).", examples=EXAMPLES, size=(110, 36), pause=0.0):
    """Start the app, type the task and press run. `steps` goes on from there."""

    async def main():
        with Stub(answers, pause=pause) as stub:
            app = ui.HoneLLM(Client(stub.url), "none")
            async with app.run_test(size=size) as pilot:
                await until(pilot, app.loaded.is_set)
                app.screen.query_one("#task", TextArea).text = task
                app.screen.query_one("#examples", TextArea).text = examples
                await pilot.press("ctrl+r")
                await pilot.pause()
                await steps(app, pilot, stub)

    asyncio.run(main())


async def done(app, pilot):
    await until(pilot, lambda: app.jobs and app.jobs[-1].status != "running" and not app.screen.doing)
    await pilot.pause()


def test_empty_task_and_bad_example_stay_on_the_start_screen():
    async def empty(app, pilot, stub):
        assert isinstance(app.screen, ui.Start) and not app.jobs
        assert "Describe the function first" in text(app, "#message")
        app.screen.query_one("#task", TextArea).text = "Add two numbers"
        app.screen.query_one("#examples", TextArea).text = "add(1, 2) gives 3"
        await pilot.press("ctrl+r")
        assert "Line 1 is not an example" in text(app, "#message") and not app.jobs

    drive([], empty, task="  ")


def test_passing_run():
    async def steps(app, pilot, stub):
        await done(app, pilot)
        assert "✓ Passed 2 of 2 of your examples" in text(app, "#activity")
        assert "a + b" in text(app, "#source")
        assert text(app, "#tests").count("✓ passed") == 2
        await pilot.press("c")
        assert app.clipboard == "def add(a, b):\n    return a + b\n"

    drive([GOOD], steps)


def test_failing_run_with_repairs():
    answers = [GOOD.replace("a + b", f"{-n}") for n in range(1, 5)]

    async def steps(app, pilot, stub):
        await done(app, pilot)
        assert "✕ Failed after 4 attempts" in text(app, "#activity")
        assert "Passed" not in text(app, "#activity") and len(stub.requests) == 4
        assert "check the example too" in text(app, "#tests")
        assert "got -1" in text(app, "#tests")
        await pilot.press("3")
        assert "got -3" in text(app, "#tests") and "▎  2" in text(app, "#source")

    drive(answers, steps)


def test_a_repair_that_passes_marks_what_changed():
    async def steps(app, pilot, stub):
        await done(app, pilot)
        assert "✓ Passed 2 of 2 of your examples on repair 1" in text(app, "#activity")
        assert re.search(r"✕ first try.*✓ repair 1.*○ repair 2", text(app, "#rail"))
        assert "▎  2" in text(app, "#source") and "▎  1" not in text(app, "#source")

    drive([HALF, GOOD], steps)


def test_the_same_answer_twice_ends_the_run():
    async def steps(app, pilot, stub):
        await done(app, pilot)
        assert "Failed after 2 of 4 attempts" in text(app, "#activity")
        assert "Best attempt: 1 of 2" in text(app, "#activity")

    drive([HALF, HALF], steps)


def test_without_examples_never_says_passed():
    async def steps(app, pilot, stub):
        await done(app, pilot)
        assert "Not verified" in text(app, "#activity")
        await pilot.press("t")
        await until(pilot, lambda: app.jobs[0].own_tests and not app.screen.doing)
        await pilot.pause()
        assert "Not verified" in text(app, "#activity") and "Passed" not in text(app, "#activity")
        assert "wrote these itself" in text(app, "#tests")
        assert app.screen.query_one("#side").border_title == "self-written, unverified"

    drive([GOOD, "```python\nassert add(1, 1) == 2\n```"], steps, examples="")


def test_cancel_and_go_back_with_the_text_kept():
    async def steps(app, pilot, stub):
        await until(pilot, lambda: app.screen.piece and app.screen.piece.tokens > 5)
        await pilot.press("escape")
        assert "Cancelled" in text(app, "#activity") and not app.screen.doing
        await until(pilot, stub.broken_off.is_set)
        await pilot.press("escape")
        assert isinstance(app.screen, ui.Start)
        assert app.screen.query_one("#task", TextArea).text == "Write add(a, b)."
        await pilot.press("ctrl+r")  # the next run is not disturbed by the cancelled one
        await done(app, pilot)
        assert app.jobs[1].status == "passed" and app.jobs[0].status == "cancelled"

    drive([SLOW, GOOD], steps, pause=0.01)


def test_server_that_breaks_off():
    async def steps(app, pilot, stub):
        await done(app, pilot)
        assert "Stopped by an error" in text(app, "#activity") and "too long" in text(app, "#activity")

    drive([{"type": "exceed_context_size_error", "message": ""}], steps)


def test_save_asks_before_replacing(home):
    (home / "add.py").write_text("mine")

    async def steps(app, pilot, stub):
        await done(app, pilot)
        await pilot.press("s", "enter")
        assert "exists already" in text(app, "#problem") and (home / "add.py").read_text() == "mine"
        app.screen.query_one(Input).value = "../add.py"
        await pilot.press("enter")
        assert "without a folder" in text(app, "#problem")
        app.screen.query_one(Input).value = "add.py"
        await pilot.press("enter")
        await pilot.pause()
        assert (home / "add.py").read_text() == "def add(a, b):\n    return a + b\n"
        assert isinstance(app.screen, ui.Work)

    drive([GOOD], steps)


def test_history_opens_an_earlier_run():
    async def steps(app, pilot, stub):
        await done(app, pilot)
        await pilot.press("ctrl+n")
        assert app.screen.query_one("#task", TextArea).text == ""
        await pilot.press("ctrl+o")
        assert isinstance(app.screen, ui.History)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ui.Work) and "Passed 2 of 2" in text(app, "#activity")

    drive([GOOD], steps)


def test_text_that_looks_like_markup_is_shown_as_it_is():
    answer = "```python\ndef tag(x):\n    return '[red]' + x + '[/red]'\n```"

    async def steps(app, pilot, stub):
        await done(app, pilot)
        assert "'[red]'" in text(app, "#source") and "[b]x[/b]" in text(app, "#tests")
        assert "[bold]" in text(app, "#task-line")

    drive([answer], steps, task="Wrap [bold] text", examples="tag('x') -> '[b]x[/b]'")


@pytest.mark.parametrize("size, small", [((59, 30), True), ((80, 19), True), ((60, 20), False)])
def test_small_windows(size, small):
    async def steps(app, pilot, stub):
        await done(app, pilot)
        await pilot.pause()
        assert app.screen.query_one("#small").display is small
        assert app.screen.query_one("#body").display is not small

    drive([GOOD], steps, size=size)


def test_long_lines_keep_their_indent():
    line = ui.Content("  1      return first_long_name + second_long_name")
    assert ui.hang(line, 34, 10).plain.splitlines() == [
        "  1      return first_long_name +",
        "          second_long_name",
    ]
    assert ui.hang(ui.Content("x" * 50), 20, 4).plain.replace("\n    ", "") == "x" * 50


# --- what is wrong before the first task ---


def start(app, check):
    async def main():
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await check(app, pilot)

    asyncio.run(main())


def prepared(*argv):
    return ui.HoneLLM(*cli.prepare(cli.parser().parse_args(argv)))


def test_sandbox_refused(monkeypatch):
    monkeypatch.setattr(cli.sandbox, "_find_layer", lambda: "none")
    monkeypatch.delenv(cli.sandbox.ALLOW, raising=False)

    async def check(app, pilot):
        said = text(app, ".dialog Static")
        assert "nothing was run" in said and "--allow-no-isolation" in said
        assert "not a security boundary" in said
        await pilot.press("ctrl+r")
        assert isinstance(app.screen, ui.Trouble) and not app.jobs

    start(prepared("--server-url", "http://127.0.0.1:1"), check)


def test_missing_model(monkeypatch):
    monkeypatch.setattr(cli.sandbox, "_find_layer", lambda: "bwrap")
    monkeypatch.setenv("HONELLM_SERVER", "/bin/sh")

    async def check(app, pilot):
        assert "no model file at this path" in text(app, ".dialog Static")

    start(prepared("--model", "nowhere.gguf"), check)


def test_no_server_at_the_given_address(monkeypatch):
    monkeypatch.setattr(cli.sandbox, "_find_layer", lambda: "bwrap")

    async def check(app, pilot):
        await until(pilot, lambda: isinstance(app.screen, ui.Trouble))
        assert "No llama.cpp server answers" in text(app, ".dialog Static")

    start(prepared("--server-url", "http://127.0.0.1:1"), check)


def test_notice_is_shown_once(home):
    accepted = home / ".config/honellm/notice-accepted"
    accepted.unlink()

    async def check(app, pilot):
        assert isinstance(app.screen, ui.Notice)
        assert "It is not a security boundary" in text(app, ".dialog Static")
        await pilot.press("enter")
        assert accepted.exists() and isinstance(app.screen, ui.Start)
        await pilot.press("ctrl+g")
        assert isinstance(app.screen, ui.Help)

    with Stub() as stub:
        start(ui.HoneLLM(Client(stub.url), "bwrap"), check)


# --- colours ---


def test_every_colour_of_the_safe_palette_is_in_the_256_set():
    steps = {0, 95, 135, 175, 215, 255}
    for name, value in vars(SAFE).items():
        if name == "name":
            continue
        r, g, b = (int(value[i : i + 2], 16) for i in (1, 3, 5))
        assert {r, g, b} <= steps or (r == g == b and (r - 8) % 10 == 0 and 8 <= r <= 238), name


@pytest.mark.parametrize("palette", [FULL, SAFE])
def test_text_is_readable(palette):
    def light(value):
        parts = [int(value[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    for name in ("text", "dim", "steel", "accent", "good", "bad", "string", "number"):
        for behind in (palette.background, palette.raised):
            assert (light(getattr(palette, name)) + 0.05) / (light(behind) + 0.05) >= 4.5, name
