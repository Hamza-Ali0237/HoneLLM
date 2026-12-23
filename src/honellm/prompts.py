"""The exact text the models see, and how code is read from their answers. Fixed in EVAL_PLAN.md."""

import re

from honellm.problems import ROOT

SOLVE = (ROOT / "prompts" / "solve.txt").read_text().strip()
REPAIR = (ROOT / "prompts" / "repair.txt").read_text().strip()

MAX_REPAIRS = 3
MAX_NEW_TOKENS = 768
SHOWN_FAILURES = 3
LINE_LIMIT = 300  # characters, for each quoted test, value or error
FEEDBACK_LIMIT = 1200  # characters, for the whole feedback


def cut(text, limit):
    text = str(text).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def solve_message(problem):
    """HumanEval prompts carry their examples in the docstring, so those are not repeated."""
    task = problem.text
    if problem.extra.get("set") != "humaneval+" and problem.visible:
        task += "\n\nThe function must pass these examples:\n\n```python\n"
        task += "\n".join(problem.visible) + "\n```"
    return SOLVE.replace("{task}", task)


def extract_code(answer):
    """The first Python code block. Without a closed block, everything after the opening fence, or
    the whole answer if there is no fence at all."""
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*?)(?:\n```|\Z)", answer, re.S | re.I)
    return (m[1] if m else answer).strip("\n")


def feedback(result):
    """What the repair loop tells the model about a sandbox run on the visible examples."""
    if result.error:
        text = f"The code stops with an error before any example runs:\n{cut(result.error, LINE_LIMIT)}"
        return cut(text, FEEDBACK_LIMIT)
    parts = []
    for f in result.failures[:SHOWN_FAILURES]:
        part = f"This example fails:\n{cut(f.test, LINE_LIMIT)}"
        if f.got is not None:
            part += f"\nYour function returned: {cut(f.got, LINE_LIMIT)}"
        elif f.error == "timeout":
            part += "\nIt did not finish in time."
        elif f.error != "AssertionError":
            part += f"\nError: {cut(f.error, LINE_LIMIT)}"
        parts.append(part)
    return cut("\n\n".join(parts) or f"The run ended with: {result.status}", FEEDBACK_LIMIT)


def repair_messages(problem, answer, result):
    """Only the task, the latest answer and its feedback. Earlier attempts are left out."""
    return [
        {"role": "user", "content": solve_message(problem)},
        {"role": "assistant", "content": f"```python\n{extract_code(answer)}\n```"},
        {"role": "user", "content": REPAIR.replace("{feedback}", feedback(result))},
    ]
