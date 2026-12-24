"""The examples box: one example per line, as `add(1, 2) -> 3` or as an assert line."""

import ast
import builtins


class BadExample(ValueError):
    """A line that is not an example. The message says which line and what is expected."""


def _parse(text, mode="exec"):
    try:
        return ast.parse(text, mode=mode)
    except (SyntaxError, ValueError):
        return None


def _to_assert(line):
    """The line as an assert statement, or None if it is not an example."""
    tree = _parse(line)
    if tree and len(tree.body) == 1:
        if isinstance(tree.body[0], ast.Assert):
            return line
        if isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Compare):
            return f"assert {line}"
    # an arrow may also be part of a string, so every one is tried
    at = line.find("->")
    while at >= 0:
        call, expected = line[:at].strip(), line[at + 2 :].strip()
        if _parse(call, "eval") and _parse(expected, "eval"):
            return f"assert {call} == {expected}"
        at = line.find("->", at + 1)
    return None


def _called(test):
    """Names of the functions a test calls, without Python's own ones."""
    names = [n.func.id for n in ast.walk(ast.parse(test))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]  # fmt: skip
    return {n for n in names if not hasattr(builtins, n)}


def parse(text):
    """The examples as assert lines, and the name of the function they all call."""
    tests, shared = [], None
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        test = _to_assert(line)
        if test is None:
            raise BadExample(f"Line {number} is not an example. Write it like: add(1, 2) -> 3")
        called = _called(test)
        if not called:
            raise BadExample(f"Line {number} does not call your function. Write it like: add(1, 2) -> 3")
        if shared is not None and not shared & called:
            raise BadExample(f"Line {number} calls another function than the lines above. Use one function.")
        shared = called if shared is None else shared & called
        if test not in tests:
            tests.append(test)
    return tests, min(shared) if shared else ""
