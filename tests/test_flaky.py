import pytest

from honellm.flaky import chance_in, check, reasons


def flags(code, *tests, group="test"):
    job = {"id": "x", "group": group, "code": code, "tests": list(tests), "seconds": 10, "memory": 1024}
    return reasons(job, check(job))


@pytest.mark.parametrize("code, test, reasons", [
    ("def f(x): return x + 1", "assert f(1) == 2", []),
    ("import random\ndef f(): return random.random()", "assert 0 <= f() < 1", []),
    ("import random\ndef f(): return random.random()", "assert f() == 0.5", []),
    ("import os\ndef f(): return os.urandom(1)[0] % 2", "assert [f() for _ in range(3)] == [0, 0, 1]", None),
    ("def f(): return list({'a', 'b', 'c', 'd', 'e'})", "assert f()[0] in 'abc'", None),
    ("from datetime import date\ndef f(y): return date.today().year - y", "assert f(2000) < 22",
     ["differs between clocks"]),
    ("from __future__ import annotations\nimport datetime\ndef f(d): return d.year",
     "assert f(datetime.date(2020, 1, 1)) == 2020", []),
])  # fmt: skip
def test_outcomes(code, test, reasons):
    found = flags(code, test)
    # chance decides whether eight runs differ, so these only have to be free of the wrong reasons
    assert found == reasons if reasons is not None else not any("asserts use" in x for x in found)


def test_what_the_asserts_use():
    assert chance_in(["assert f(['date', 'random']) == {'time': 1}", "assert f(datetime(2020, 1, 1))"]) == []
    assert chance_in(["assert f() == datetime.now().year"]) == ["clock"]
    assert chance_in(["assert f() <= time.time()"]) == ["clock"]
    assert chance_in(["assert f(random.choice([1]))"]) == ["random"]
    assert chance_in(["assert f(1) == hash('a')", "assert id(f(x)) != id(x)"]) == ["address or hash"]
    assert chance_in(["assert f() == list({1, 2})"]) == ["set order"]
    assert chance_in(["assert sorted(set(f())) == [1]", "assert f() == {1, 2}"]) == []


def test_a_coin_is_found_with_many_asserts():
    code = "import os\ndef f(): return os.urandom(1)[0] % 2"
    assert "differs between runs" in flags(code, *[f"assert f() + {i} == {i}" for i in range(12)])


def test_a_pool_problem_must_still_pass():
    assert flags("def f(): return 1", "assert f() == 2", group="pool") == ["passed before, fails now"]
    assert flags("def f(): return 1", "assert f() == 1", group="pool") == []
