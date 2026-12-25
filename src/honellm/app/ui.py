"""The screens. All waiting happens in worker threads, the screens only show what they are told."""

import difflib
import shutil
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.highlight import highlight
from textual.screen import ModalScreen, Screen
from textual.widgets import Footer, Input, OptionList, Static, TextArea
from textual.worker import get_current_worker

from honellm.app import theme
from honellm.app.examples import BadExample, parse
from honellm.app.loop import (
    ATTEMPTS,
    Attempt,
    Run,
    always_failing,
    defined,
    make_problem,
    rows,
    solve,
    write_own_tests,
)
from honellm.app.server import Cancelled, Client, Piece, Server, ServerError, Setup
from honellm.problems import ROOT
from honellm.prompts import MAX_NEW_TOKENS, extract_code

TAGLINE = "Small model. Real tests. Three chances to fix it."
WORDMARK = (("╻ ╻┏━┓┏┓╻┏━╸", "╻  ╻  ┏┳┓"), ("┣━┫┃ ┃┃┗┫┣╸ ", "┃  ┃  ┃┃┃"), ("╹ ╹┗━┛╹ ╹┗━╸", "┗━╸┗━╸╹ ╹"))
NAMES = ["first try", "repair 1", "repair 2", "repair 3"]
SMALLEST = (60, 20)
CLIPBOARDS = ("pbcopy", "wl-copy", "clip.exe")  # not every terminal lets an app set the clipboard
ACCEPTED = Path("~/.config/honellm/notice-accepted")
LAYERS = {
    "sandbox-exec": ("sandbox-exec, no network, home folder blocked", "sandbox-exec"),
    "bwrap": ("bwrap, no network, your files are not visible", "bwrap"),
    "unshare": ("unshare, no network, FILES ARE NOT PROTECTED", "unshare, FILES OPEN"),
    "none": ("NO ISOLATION, network and files are open", "NO ISOLATION"),
}
HELP = """\
[b]What it does[/b]
You describe one Python function. A 1.7B model on this computer writes it, the code runs in a sandbox \
on your examples, and the model sees what failed. It gets up to three repairs.

[b]Examples[/b], one per line, compared with ==.
  add(1, 2) -> 3
  assert add(1, 2) == 3

[b]What a result means[/b]
  passed        only your examples were checked
  not verified  nothing was checked

[b]Limits[/b]
Python only, one function at a time. A model this small makes mistakes, also in code that passes your \
examples: read it before you use it. The sandbox is a safety measure, not a security boundary.

[b]Keys[/b]
  ctrl+r  run                  c    copy the code
  tab     next box             s    save the code to a file
  esc     cancel, or back      t    let the model write tests
  ctrl+n  new task             1-4  look at an attempt
  ctrl+o  earlier runs         ctrl+q  quit"""


def notice() -> str:
    """The threat model in the words of docs/SANDBOX.md, so that there is one wording."""
    lines = (ROOT / "docs" / "SANDBOX.md").read_text().splitlines()
    return next(line[2:] for line in lines if line.startswith("> "))


def duration(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{int(seconds) // 60} min {int(seconds) % 60:02} s"


def changed_lines(old: str, new: str) -> set[int]:
    """Numbers of the lines in `new` that are not in `old`, from 1."""
    parts = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False).get_opcodes()
    return {i + 1 for kind, _, _, start, end in parts if kind != "equal" for i in range(start, end)}


def hang(line: Content, width: int, indent: int) -> Content:
    """Break a line that is too long, at a space if there is one, and indent what follows."""
    parts, room = [], max(width, indent + 10)
    while len(line.plain) > room:
        cut = line.plain.rfind(" ", indent + 1, room + 1)
        cut = cut + 1 if cut > 0 else room
        parts.append(line[:cut].rstrip())
        line = Content(" " * indent) + line[cut:]
    return Content("\n").join([*parts, line])


class Page(Screen):
    """A full screen with a status bar, and a message when the terminal is too small."""

    HORIZONTAL_BREAKPOINTS = [(0, "-tiny"), (SMALLEST[0], "-narrow"), (90, "-wide")]
    VERTICAL_BREAKPOINTS = [(0, "-flat"), (SMALLEST[1], "-short"), (30, "-tall")]
    app: "HoneLLM"

    def small(self) -> Static:
        return Static(id="small", markup=False)

    def on_resize(self, event) -> None:
        self.query_one("#small", Static).update(
            f"HoneLLM needs a window of {SMALLEST[0]} x {SMALLEST[1]}.\n"
            f"This one is {event.size.width} x {event.size.height}.\n\nMake it larger to go on."
        )

    def on_mount(self) -> None:
        self.set_interval(0.25, self.tick)
        self.tick()

    def tick(self) -> None:
        if status := self.query(".status"):
            status.first(Static).update(self.status_text())

    def status_text(self, *extra: str) -> Content:
        look, wide = self.app.look, self.app.size.width >= 110
        layer = LAYERS[self.app.layer][0 if wide else 1]
        risky = self.app.layer in ("unshare", "none")
        parts = [(self.app.model_name, look.text), "   ", (layer, f"{look.bad} bold" if risky else look.dim)]
        for text in extra or (self.app.server_state,):
            parts += ["   ", (text, look.dim)]
        return Content.assemble(*parts)


class Start(Page):
    BINDINGS = [Binding("ctrl+r", "go", "run", priority=True)]
    AUTO_FOCUS = "#task"

    def compose(self) -> ComposeResult:
        look = self.app.look
        yield self.small()
        with Vertical(id="form"):
            lines = [Content.assemble((a, look.steel), " ", (b, look.accent)) for a, b in WORDMARK]
            yield Static(Content("\n").join(lines), id="mark")
            yield Static(self.app.brand(), id="name")
            yield Static(TAGLINE, id="tagline")
            task = TextArea(id="task", placeholder="Describe one Python function, with its name.")
            task.border_title = "task"
            yield task
            examples = TextArea(id="examples", placeholder="add(1, 2) -> 3\nassert add(0, 0) == 0")
            examples.border_title = "your examples, one per line"
            examples.border_subtitle = "without examples the result is not verified"
            yield examples
            yield Static(id="message", markup=False)
        yield Static(classes="status")
        yield Footer()

    def complain(self, text: str, box: str) -> None:
        self.query_one("#message", Static).update(Content.styled(f"✕ {text}", self.app.look.bad))
        self.query_one(box).focus()

    @on(TextArea.Changed)
    def forget_message(self) -> None:
        self.query_one("#message", Static).update("")

    def action_go(self) -> None:
        task = self.query_one("#task", TextArea).text
        if not task.strip():
            return self.complain("Describe the function first.", "#task")
        try:
            tests, entry = parse(self.query_one("#examples", TextArea).text)
        except BadExample as e:
            return self.complain(str(e), "#examples")
        job = Run(make_problem(task, tests, entry))
        self.app.jobs.append(job)
        self.app.push_screen(Work(job))

    def clear(self) -> None:
        for box in self.query(TextArea):
            box.text = ""
        self.query_one("#task").focus()


class Work(Page):
    """One task: the attempts, the code, the tests and the result. Also shows finished runs again."""

    BINDINGS = [
        Binding("escape", "cancel", "cancel"),
        Binding("escape", "back", "back"),
        Binding("c", "copy", "copy"),
        Binding("s", "save", "save"),
        Binding("t", "own_tests", "tests"),
        Binding("ctrl+n", "new", "new"),
        Binding("ctrl+q", "app.quit", show=False, priority=True),  # the footer has no room for it here
        *[Binding(str(i + 1), f"look({i})", show=False) for i in range(ATTEMPTS)],
    ]
    AUTO_FOCUS = "#code"

    def __init__(self, job: Run):
        super().__init__()
        self.job = job
        self.doing = ""  # what is happening now, empty when nothing is
        self.piece: Piece | None = None
        self.began = self.first_piece = 0.0
        self.shown: Attempt | None = None  # the attempt in the panels

    def compose(self) -> ComposeResult:
        yield self.small()
        with Horizontal(id="head"):
            yield Static(self.app.brand(), id="brand")
            yield Static(" ".join(self.job.problem.text.split()), id="task-line", markup=False)
        yield Static(id="rail")
        yield Static(id="activity")
        with Horizontal(id="body"):
            with VerticalScroll(id="code", classes="box"):
                yield Static(id="source")
            with VerticalScroll(id="side", classes="box"):
                yield Static(id="tests")
        yield Static(classes="status")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#code").border_title = "code"
        if self.job.status == "running":
            self.began = time.monotonic()
            self.doing = "waiting for the model to load"
            self.show_tests()
            self.solve()
        else:
            self.look_at(self.job.best)
        self.refresh_bindings()

    # --- the worker ---

    @work(thread=True, exclusive=True)
    def solve(self) -> None:
        worker = get_current_worker()
        while not self.app.loaded.wait(0.2):
            if worker.is_cancelled:
                return
        self.follow(worker, solve(self.job, self.app.client.stream))

    @work(thread=True, exclusive=True)
    def test_itself(self) -> None:
        self.follow(get_current_worker(), write_own_tests(self.job, self.app.client.stream), own=True)

    def follow(self, worker, steps, own=False) -> None:
        """Runs in the worker thread: pass every step on to the screen until the end or a cancel."""
        problem = ""
        try:
            for step, value in steps:
                if worker.is_cancelled:
                    return
                self.app.call_from_thread(self.show_own if own else self.show, step, value)
        except Cancelled:
            return
        except ServerError as e:
            problem = str(e)
        if not worker.is_cancelled:
            self.app.call_from_thread(self.finish, problem, own)

    def show(self, step: str, value) -> None:
        number = len(self.job.attempts)
        if self.job.status == "cancelled":
            return
        if step == "writing":
            if value == 0:
                self.began = time.monotonic()
            self.doing, self.piece = "reading the failure" if value else "reading the task", None
        elif step == "piece":
            if self.piece is None:
                self.first_piece = time.monotonic()
                self.doing = f"writing repair {number}" if number else "writing"
            self.piece = value
            self.show_code(extract_code(value.text) if "\n" in value.text else "", live=True)
        elif step == "testing":
            self.doing = "running your examples" if self.job.problem.visible else "loading the code"
        elif step == "tested":
            self.look_at(value)
        self.tick()

    def show_own(self, step: str, value) -> None:
        self.doing = {"writing": "the model reads its code", "piece": "the model writes its own tests",
                      "testing": "running the model's own tests"}.get(step, "")  # fmt: skip
        if step == "piece" and (self.piece is None or value.tokens == 1):
            self.first_piece = time.monotonic()
        self.piece = value if step == "piece" else None
        self.tick()

    def finish(self, problem: str = "", own: bool = False) -> None:
        self.doing, self.piece = "", None
        if own:
            if problem or not self.job.own_lines:
                self.notify(problem or "The model wrote no usable tests.", markup=False)
        elif problem:
            self.job.status, self.job.error = "error", problem
        self.job.seconds = self.job.seconds or time.monotonic() - self.began
        self.look_at(self.job.best)
        self.refresh_bindings()
        self.tick()

    # --- drawing ---

    def on_resize(self, event) -> None:
        super().on_resize(event)
        if self.shown and not self.piece:
            self.call_after_refresh(self.look_at, self.shown)  # long lines are broken for the new width
        elif self.is_mounted:
            self.call_after_refresh(self.show_tests)

    def tick(self) -> None:
        super().tick()
        self.query_one("#rail", Static).update(self.rail())
        self.query_one("#activity", Static).update(self.activity())

    def status_text(self) -> Content:
        if not self.doing:
            return super().status_text()
        number = min(len(self.job.attempts) + 1, ATTEMPTS)
        of = f"attempt {number} of {ATTEMPTS}" if self.job.problem.visible else "one attempt"
        return super().status_text(of, duration(time.monotonic() - self.began))

    def rail(self) -> Content:
        look, job = self.app.look, self.job
        if not job.problem.visible:
            return Content.styled("One attempt. Without examples there is nothing to repair.", look.dim)
        parts = []
        for i, name in enumerate(NAMES):
            if i:
                parts.append((" ── ", look.border))
            under = " underline" if self.shown and self.shown.number == i and not self.doing else ""
            if i < len(job.attempts):
                ok = job.attempts[i].result.passed
                parts.append((f"{'✓' if ok else '✕'} {name}", (look.good if ok else look.bad) + under))
            elif i == len(job.attempts) and self.doing:
                parts.append((f"● {name}", f"{look.accent} bold"))
            else:
                parts.append((f"○ {name}", look.dim))
        return Content.assemble(*parts)

    def activity(self) -> Content:
        look = self.app.look
        if not self.doing:
            return self.verdict()
        parts = [("● ", look.accent), (self.doing, f"{look.accent} bold"),
                 (f"   {duration(time.monotonic() - self.began)}", look.text)]  # fmt: skip
        if self.piece:
            parts.append((f"   {self.piece.tokens} tokens", look.dim))
            spent = time.monotonic() - self.first_piece
            if self.piece.tokens > 5 and spent > 1:
                parts.append((f"   {(self.piece.tokens - 1) / spent:.1f} tokens/s", look.dim))
        return Content.assemble(*parts)

    def verdict(self) -> Content:
        look, job = self.app.look, self.job
        n, used, best = len(job.problem.visible), len(job.attempts), job.best
        said = {
            "passed": (look.good, f"✓ Passed {n} of {n} of your examples"),
            "failed": (look.bad, f"✕ Failed after {used} attempts"),
            "repeated": (look.bad, f"✕ Failed after {used} of {ATTEMPTS} attempts"),
            "not verified": (look.accent, "? Not verified"),
            "cancelled": (look.dim, "○ Cancelled"),
            "error": (look.bad, "✕ Stopped by an error"),
        }
        color, text = said.get(job.status, (look.dim, ""))
        more = f"   {duration(job.seconds)}" + (f", {job.tokens} tokens" if self.app.size.width >= 80 else "")
        if job.status == "passed" and used > 1:
            more = f" on {NAMES[used - 1]}" + more
        lines = [Content.assemble((text, f"{color} bold"), (more, look.dim))]
        if job.status == "error":
            lines.append(Content.styled(job.error, look.text))
        elif job.status == "not verified":
            state = f"The code stops: {best.result.error}" if best.result.error else "The code loads."
            lines.append(Content.styled(f"No examples, so nothing was checked. {state}", look.text))
        elif job.status in ("failed", "repeated"):
            text = f"Best attempt: {best.result.n_passed} of {n} examples."
            if job.status == "repeated":
                text = f"The model repeated its answer, so more repairs change nothing. {text}"
            lines.append(Content.styled(text, look.text))
        if best and any(a.finish == "length" for a in job.attempts):
            lines.append(Content.styled(f"An answer was cut off at {MAX_NEW_TOKENS} tokens.", look.text))
        return Content("\n").join(lines)

    def look_at(self, attempt: Attempt | None) -> None:
        self.shown = attempt
        if attempt is None:
            return
        before = self.job.attempts[attempt.number - 1] if attempt.number else None
        self.show_code(attempt.code, before)
        code = self.query_one("#code")
        code.border_subtitle = NAMES[attempt.number] + (", changed lines marked" if attempt.number else "")
        changed = changed_lines(before.code, attempt.code) if before else ()
        code.scroll_to(y=max(0, min(changed, default=0) - 4), animate=False)
        self.show_tests()

    def show_code(self, code: str, before: Attempt | None = None, live: bool = False) -> None:
        if not code.strip():
            return  # the previous code stays until there is something new
        look = self.app.look
        changed = changed_lines(before.code, code) if before else set()
        lines = highlight(code, language="python", theme=look.code()).split("\n")
        width, drawn = self.query_one("#source").size.width, []
        for i, line in enumerate(lines, 1):
            inner = len(line.plain) - len(line.plain.lstrip())
            mark = "▎" if i in changed else " "
            line = Content.assemble((mark, look.accent), (f"{i:>3}  ", look.dim), line)
            drawn.append(hang(line, width, 6 + inner + 4))
        self.query_one("#source", Static).update(Content("\n").join(drawn))
        if live:
            box = self.query_one("#code")
            box.border_subtitle = NAMES[len(self.job.attempts)] + ", being written"
            box.scroll_end(animate=False)

    def show_tests(self) -> None:
        look, job = self.app.look, self.job
        side, tests = self.query_one("#side"), job.problem.visible
        side.border_title, side.border_subtitle = ("your examples" if tests else "no examples"), ""
        lines: list[Content] = []
        if self.shown and tests:
            side.border_subtitle = f"{NAMES[self.shown.number]}: {self.shown.result.n_passed} of {len(tests)}"
            lines += self.outcome(tests, self.shown.result)
            if always := always_failing(job) if job.status in ("failed", "repeated") else []:
                lines += [Content(""), Content.styled("Failed in every attempt, so check the example too:",
                                                      look.text)]  # fmt: skip
                lines += [Content.styled(f"  {t.removeprefix('assert ')}", look.dim) for t in always]
        elif tests:
            lines += [Content.styled(f"○ {t.removeprefix('assert ')}", look.dim) for t in tests]
        elif job.own_tests:
            side.border_title = "self-written, unverified"
            lines += [Content.styled("The model wrote these itself. They can be wrong, and passing them "
                                     "does not verify the code.", look.text), Content("")]  # fmt: skip
            lines += self.outcome(job.own_lines, job.own_tests)
        else:
            lines.append(Content.styled("Nothing to check against. Give examples to get a result that means "
                                        "something.", look.dim))  # fmt: skip
        self.query_one("#tests", Static).update(Content("\n").join(lines))

    def outcome(self, tests: list[str], result) -> list[Content]:
        look, width, lines = self.app.look, self.query_one("#tests").size.width, []
        if result.error:
            lines += [Content.styled("The code stops before any example runs:", look.text),
                      Content.styled(result.error, look.bad), Content("")]  # fmt: skip
        marks = {"passed": ("✓", look.good), "failed": ("✕", look.bad), "not run": ("○", look.dim)}
        for kind, test, detail in rows(tests, result):
            mark, color = marks[kind]
            line = Content.assemble((f"{mark} {kind}  ", color), (test, look.text))
            lines.append(hang(line, width, 4))
            if detail:
                lines.append(hang(Content.styled(f"  {detail}", color), width, 4))
        if result.output.strip():
            lines += [Content(""), Content.styled("The code printed:", look.dim)]
            lines.append(Content.styled(result.output.strip()[:500], look.dim))
        return lines

    # --- keys ---

    def check_action(self, action: str, parameters) -> bool | None:
        busy = bool(self.doing)
        if action == "cancel":
            return busy
        if action in ("back", "new", "look"):
            return not busy
        if action in ("copy", "save"):
            return not busy and bool(self.job.attempts)
        if action == "own_tests":
            return (not busy and self.job.status == "not verified" and not self.job.own_tests
                    and not self.job.best.result.error and bool(defined(self.job.best.code)))  # fmt: skip
        return True

    def action_cancel(self) -> None:
        if self.job.status == "running":
            self.job.status = "cancelled"
            self.job.seconds = time.monotonic() - self.began
        self.workers.cancel_node(self)
        self.app.client.cancel()
        self.finish()

    def action_back(self) -> None:
        self.app.pop_screen()

    def action_new(self) -> None:
        self.app.pop_screen()
        self.app.home.clear()

    def action_look(self, number: int) -> None:
        if number < len(self.job.attempts):
            self.look_at(self.job.attempts[number])
            self.tick()

    def action_own_tests(self) -> None:
        self.began, self.doing = time.monotonic(), "the model reads its code"
        self.refresh_bindings()
        self.test_itself()

    def action_copy(self) -> None:
        code = self.shown.code + "\n"
        for tool in CLIPBOARDS:
            if shutil.which(tool):
                with suppress(OSError, subprocess.SubprocessError):
                    subprocess.run([tool], input=code.encode(), check=True, timeout=5)
                    return self.notify("Copied.")
        self.app.copy_to_clipboard(code)
        self.notify("Sent to the terminal's clipboard.")

    def action_save(self) -> None:
        name = self.job.problem.entry or defined(self.shown.code) or "solution"
        self.app.push_screen(Save(f"{name}.py", self.shown.code + "\n"))


class Dialog(ModalScreen):
    BINDINGS = [Binding("escape", "dismiss", "close")]
    app: "HoneLLM"


class Help(Dialog):
    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog") as box:
            box.border_title, box.border_subtitle = "help", "esc closes"
            yield Static(HELP)


class Save(Dialog):
    """Asks for a name and writes the code into the folder the app was started from."""

    def __init__(self, name: str, code: str):
        super().__init__()
        self.suggested, self.code, self.sure = name, code, ""

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog") as box:
            box.border_title, box.border_subtitle = "save", "enter saves, esc cancels"
            yield Static("Save the code in the folder HoneLLM was started from, as:")
            yield Input(self.suggested, select_on_focus=False)
            yield Static(id="problem", markup=False)

    @on(Input.Submitted)
    def write(self, event: Input.Submitted) -> None:
        name, say = event.value.strip(), self.query_one("#problem", Static).update
        if not name or Path(name).name != name or name.startswith("."):
            return say("Give a plain file name, without a folder.")
        path = Path(name)
        if path.exists() and self.sure != name:
            self.sure = name
            return say(f"{name} exists already. Press enter again to replace it.")
        try:
            path.write_text(self.code)
        except OSError as e:
            return say(f"It could not be saved: {e.strerror}")
        self.app.notify(f"Saved as {name}.", markup=False)
        self.dismiss()


class History(Dialog):
    """The runs of this session, the last one first."""

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog") as box:
            box.border_title, box.border_subtitle = "runs in this session", "enter opens, esc closes"
            jobs = self.app.finished()
            if not jobs:
                yield Static("Nothing yet.")
                return
            yield OptionList(*[self.line(job) for job in jobs])

    def line(self, job: Run) -> Content:
        look = self.app.look
        color = {"passed": look.good, "not verified": look.accent, "cancelled": look.dim}.get(
            job.status, look.bad
        )
        status = "failed" if job.status == "repeated" else job.status
        task = " ".join(job.problem.text.split())
        room = min(42, self.app.size.width - 32)
        task = task if len(task) <= room else task[: room - 3] + "..."
        return Content.assemble((f"{status:<14}", color), (f"{task:<{room + 2}}", look.text),
                                (duration(job.seconds), look.dim))  # fmt: skip

    @on(OptionList.OptionSelected)
    def open(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self.app.finished()[event.option_index])


class Notice(ModalScreen):
    """Shown once, before the first run."""

    BINDINGS = [Binding("enter", "accept", "understood"), Binding("escape", "app.quit", "quit")]
    app: "HoneLLM"

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog") as box:
            box.border_title, box.border_subtitle = "before the first run", "enter: understood, esc: quit"
            yield Static(notice(), markup=False)
            yield Static(f"\nOn this machine: {LAYERS[self.app.layer][0]}.", markup=False)

    def action_accept(self) -> None:
        path = ACCEPTED.expanduser()
        with suppress(OSError):  # then it is shown again next time
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.dismiss()


class Trouble(Screen):
    """The app cannot work like this: what is wrong, and what to do about it."""

    BINDINGS = [Binding("escape,q", "app.quit", "quit")]

    def __init__(self, title: str, text: str):
        super().__init__()
        self.heading, self.text = title, text

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog") as box:
            box.border_title, box.border_subtitle = self.heading, "esc quits"
            yield Static(self.text, markup=False)


class HoneLLM(App):
    TITLE = "HoneLLM"
    CSS_PATH = "style.tcss"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("ctrl+g,f1", "help", "help", priority=True),
        Binding("ctrl+o", "history", "runs", priority=True),
        Binding("ctrl+q", "quit", "quit", priority=True),
    ]

    def __init__(self, client: Client | None, layer: str, trouble: tuple[str, str] | None = None):
        super().__init__()
        self.client, self.layer, self.trouble = client, layer, trouble
        self.look = theme.pick(self.console.color_system)
        self.register_theme(self.look.theme())
        self.theme = self.look.name
        self.jobs: list[Run] = []
        self.loaded = threading.Event()
        self.model_name = client.file.name if isinstance(client, Server) else "no model"
        self.server_state = "loading the model"
        self.home = Start()

    def brand(self) -> Content:
        return Content.assemble(("Hone", self.look.steel), ("LLM", self.look.accent))

    def finished(self) -> list[Run]:
        return [job for job in reversed(self.jobs) if job.status != "running"]

    def on_mount(self) -> None:
        if self.trouble:
            self.push_screen(Trouble(*self.trouble))
            return
        self.push_screen(self.home)
        if not ACCEPTED.expanduser().exists():
            self.push_screen(Notice())
        self.load()

    @work(thread=True)
    def load(self) -> None:
        worker = get_current_worker()
        try:
            if isinstance(self.client, Server):
                self.client.start()
            elif not self.client.ready():
                raise Setup(f"No llama.cpp server answers at {self.client.host}.\n\nStart it first, or leave "
                            "out --server-url to let HoneLLM start its own.")  # fmt: skip
            name = self.client.model()
        except Setup as e:
            if not worker.is_cancelled:
                self.call_from_thread(self.push_screen, Trouble("the model did not start", str(e)))
            return
        self.model_name, self.server_state = name, "ready"
        self.loaded.set()

    def action_help(self) -> None:
        if not isinstance(self.screen, (ModalScreen, Trouble)):
            self.push_screen(Help())

    def action_history(self) -> None:
        busy = isinstance(self.screen, Work) and self.screen.doing
        if not isinstance(self.screen, (ModalScreen, Trouble)) and not busy:
            self.push_screen(History(), self.reopen)

    def reopen(self, job: Run | None) -> None:
        if job is None:
            return
        if isinstance(self.screen, Work):
            self.switch_screen(Work(job))
        else:
            self.push_screen(Work(job))

    async def action_quit(self) -> None:
        self.close_server()
        self.exit()

    def close_server(self) -> None:
        if self.client:
            self.client.cancel()
        if isinstance(self.client, Server):
            self.client.stop()
