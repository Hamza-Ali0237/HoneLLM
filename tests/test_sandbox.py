import argparse
import logging
import platform
from pathlib import Path

import numpy
import pytest

from honellm import probes, sandbox

ALL_LAYERS = ("sandbox-exec", "bwrap", "unshare", "none")


@pytest.mark.parametrize("layer", ALL_LAYERS)
@pytest.mark.parametrize("name", probes.NAMES)
def test_probe(name, layer):
    if layer != "none" and layer not in sandbox.LAYERS:
        pytest.skip(f"{layer} does not exist on {platform.system()}")
    if not (layer == "none" or sandbox.works(layer)):
        pytest.skip(f"{layer} is missing or blocked on this machine")
    if name not in probes.EXPECTED[layer]:
        pytest.skip(f"known gap: {layer} is not expected to contain '{name}'")
    row = probes.probe(name, layer)
    assert row["contained"], row


def test_every_test_must_pass():
    code = "def f(x): return x + 1"
    assert sandbox.run(code, ["assert f(1) == 2", "assert f(2) == 3"]).passed
    r = sandbox.run(code, ["assert f(1) == 2", "assert f(1) == 5", "assert f('a') == 'b'"])
    assert (r.passed, r.status, r.n_passed, r.n_tests) == (False, "failed", 1, 3)
    assert [f.test for f in r.failures] == ["assert f(1) == 5", "assert f('a') == 'b'"]
    assert r.failures[0].got == "2"
    assert r.failures[1].error.startswith("TypeError")


def test_status_names_what_went_wrong():
    assert sandbox.run("def f(:", ["assert True"]).status == "error"
    assert sandbox.run("raise SystemExit(0)", ["assert True"]).status == "error"
    r = sandbox.run("def f():\n    while True: pass", ["assert True", "assert f()"], timeout=1)
    assert r.timeout and r.n_passed == 1 and r.failures[0].test == "assert f()"


def test_exit_inside_a_test_is_not_a_pass():
    r = sandbox.run("import os\ndef f(): os._exit(0)", ["assert f() == 1"])
    assert not r.passed and r.status == "exited early"


def test_output_is_cut_and_does_not_block():
    r = sandbox.run("print('x' * 10_000_000)", ["assert True"])
    assert r.passed and len(r.output) == sandbox.OUTPUT


def test_packages_are_importable_only_when_given():
    code = "import numpy as np"
    site = Path(numpy.__file__).parent.parent
    assert sandbox.run(code, ["assert np.ones(3).sum() == 3"], packages=[site], memory_mb=2048).passed
    assert sandbox.run(code, ["assert True"]).status == "error"


@pytest.fixture
def no_layer(monkeypatch):
    """A machine where no isolation layer works, with the override unset."""
    monkeypatch.setattr(sandbox, "works", lambda layer: False)
    monkeypatch.setenv(sandbox.ALLOW, "")
    sandbox._find_layer.cache_clear()
    yield
    sandbox._find_layer.cache_clear()


def test_refuses_to_run_without_isolation(no_layer, tmp_path):
    marker = tmp_path / "ran"
    with pytest.raises(sandbox.NoIsolation, match="nothing was run"):
        sandbox.run(f"open({str(marker)!r}, 'w')", ["assert True"])
    assert not marker.exists()


@pytest.mark.parametrize("value", ["0", "yes", "true"])
def test_only_the_exact_override_counts(no_layer, monkeypatch, value):
    monkeypatch.setenv(sandbox.ALLOW, value)
    with pytest.raises(sandbox.NoIsolation):
        sandbox.run("", ["assert True"])


def test_override_by_variable_or_flag(no_layer, monkeypatch, caplog):
    monkeypatch.setenv(sandbox.ALLOW, "1")
    with caplog.at_level(logging.WARNING, logger="honellm.sandbox"):
        r = sandbox.run("", ["assert True"])
    assert r.passed and r.layer == "none" and "SANDBOX MISSING" in caplog.text
    monkeypatch.setenv(sandbox.ALLOW, "")
    parser = argparse.ArgumentParser()
    sandbox.add_override(parser)
    parser.parse_args([])
    with pytest.raises(sandbox.NoIsolation):
        sandbox.best_layer()
    parser.parse_args(["--allow-no-isolation"])
    assert sandbox.best_layer() == "none"


def test_temporary_folder_is_removed():
    r = sandbox.run("import os; print(os.getcwd())", ["assert True"])
    assert r.output.strip() and not Path(r.output.strip()).exists()
