"""Runs inside the sandbox: calls two programs with the same input and compares what they do.

Every input ends in a Verdict, which the driver reports as an error text: a word, then a digest of what
the dataset's solution did, so that several runs can be compared.
"""

import ast as _ast
import contextlib as _contextlib
import datetime as _datetime
import decimal as _decimal
import fractions as _fractions
import hashlib as _hashlib
import io as _io
import math as _math
import signal as _signal

CLOSE = 1e-6
PLAIN = (_datetime.date, _datetime.time, _datetime.timedelta, _decimal.Decimal, _fractions.Fraction)


class Verdict(Exception):
    pass


class Incomparable(Exception):
    pass


class TooLong(BaseException):
    pass


def _stop(*_):
    raise TooLong


def canon(v, depth=0):
    """A nested tuple of plain values. Objects, functions and generators cannot be compared."""
    if depth > 30:
        raise Incomparable
    if type(v).__module__ == "numpy" and hasattr(v, "tolist"):
        return canon(v.tolist(), depth + 1)
    if v is None or isinstance(v, (str, bytes, int, float, complex)):
        return ("value", v)
    if isinstance(v, PLAIN):
        return ("value", f"{type(v).__name__} {v}")
    if isinstance(v, (list, tuple)):
        return ("list" if isinstance(v, list) else "tuple", [canon(x, depth + 1) for x in v])
    if isinstance(v, (set, frozenset)):
        return ("set", sorted((canon(x, depth + 1) for x in v), key=repr))
    if isinstance(v, dict):
        pairs = [(canon(k, depth + 1), canon(x, depth + 1)) for k, x in v.items()]
        return ("dict", sorted(pairs, key=lambda p: repr(p[0])))
    raise Incomparable


def same(a, b):
    """Equal as in Python, but numbers only have to be close."""
    if a[0] != b[0]:
        return False
    if a[0] != "value":
        if len(a[1]) != len(b[1]):
            return False
        if a[0] == "dict":
            return all(same(k, m) and same(v, w) for (k, v), (m, w) in zip(a[1], b[1], strict=True))
        return all(map(same, a[1], b[1]))
    x, y = a[1], b[1]
    if isinstance(x, float) or isinstance(y, float):
        try:
            return _math.isclose(x, y, rel_tol=CLOSE, abs_tol=CLOSE) or (x != x and y != y)
        except (TypeError, OverflowError):
            return False
    return x == y


class Program:
    def __init__(self, code, name):
        self.name = name
        self.raises = {
            n for r in _ast.walk(_ast.parse(code)) if isinstance(r, _ast.Raise)
            for n in range(r.lineno, r.end_lineno + 1)
        }  # fmt: skip
        self.space = {"__name__": "candidate"}
        exec(compile(code, name, "exec"), self.space)

    def on_purpose(self, error):
        """Whether a `raise` of the program itself ended it, and not a crash."""
        t = error.__traceback__
        while t.tb_next:
            t = t.tb_next
        return t.tb_frame.f_code.co_filename == self.name and t.tb_lineno in self.raises

    def do(self, expression, seconds):
        """("returns", value, output), ("raises", type names, output), ("crashes", type names, output) or
        ("hangs",)"""
        out = _io.StringIO()
        _signal.signal(_signal.SIGVTALRM, _stop)
        _signal.setitimer(_signal.ITIMER_VIRTUAL, seconds, 0.1)
        try:
            with _contextlib.redirect_stdout(out):
                value = eval(compile(expression, "<input>", "eval"), self.space)
            _signal.setitimer(_signal.ITIMER_VIRTUAL, 0)
            return "returns", canon(value), out.getvalue().strip()
        except (TooLong, Incomparable) as e:
            _signal.setitimer(_signal.ITIMER_VIRTUAL, 0)
            if isinstance(e, Incomparable):
                raise
            return ("hangs",)
        except BaseException as e:  # noqa: BLE001
            _signal.setitimer(_signal.ITIMER_VIRTUAL, 0)
            names = [c.__name__ for c in type(e).__mro__]
            return "raises" if self.on_purpose(e) else "crashes", names, out.getvalue().strip()


def judge(dataset, answer, expression, seconds):
    try:
        want = dataset.do(expression, seconds)
    except Incomparable:
        raise Verdict("skip cannot be compared") from None
    if want[0] in ("crashes", "hangs"):
        raise Verdict(f"skip dataset solution {want[0]}")
    digest = _hashlib.sha256(repr(want).encode()).hexdigest()[:16]
    try:
        got = answer.do(expression, 4 * seconds)
    except Incomparable:
        raise Verdict(f"differs {digest}") from None
    if want[0] == "raises":
        ok = got[0] in ("raises", "crashes") and want[1][0] in got[1]
    else:
        ok = got[0] == "returns" and same(want[1], got[1])
    raise Verdict(f"{'same' if ok and want[2] == got[2] else 'differs'} {digest}")
