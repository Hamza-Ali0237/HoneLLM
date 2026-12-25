"""Run model-written Python with the containment this platform offers.

A safety measure for a research demo, not a security boundary. See docs/SANDBOX.md.
Without a working isolation layer nothing is run, unless ALLOW is set or --allow-no-isolation is given.
"""

import argparse
import ctypes
import json
import logging
import os
import platform
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

log = logging.getLogger("honellm.sandbox")

MAC = platform.system() == "Darwin"
MB = 1024 * 1024
FILE_SIZE = 5 * MB
OUTPUT = 4096
DRIVER = Path(__file__).with_name("_driver.py")
PYTHON = Path(sys.executable).resolve()
RUNTIME = sorted({str(PYTHON.parent.parent), str(Path(sys.base_prefix).resolve())})
LAYERS = ("sandbox-exec",) if MAC else ("bwrap", "unshare")
ALLOW = "HONELLM_ALLOW_NO_ISOLATION"  # "1" accepts time and memory limits as the only protection


class NoIsolation(RuntimeError):
    """No isolation layer works here, and running without one was not allowed."""


class _Allow(argparse.Action):
    def __call__(self, *_):
        os.environ[ALLOW] = "1"


def add_override(parser):
    parser.add_argument("--allow-no-isolation", action=_Allow, nargs=0, default=argparse.SUPPRESS,
                        help="run code even if no sandbox layer works here, see docs/SANDBOX.md")  # fmt: skip


@dataclass
class Failure:
    test: str
    error: str
    got: str | None = None


@dataclass
class Result:
    passed: bool
    status: str  # passed, failed, error, exited early, timeout, memory limit
    n_tests: int
    n_passed: int
    failures: list[Failure] = field(default_factory=list)
    error: str = ""
    output: str = ""
    seconds: float = 0.0
    layer: str = "none"

    @property
    def timeout(self):
        return self.status == "timeout"


def _seatbelt(work, readable):
    home = Path.home().resolve()
    allow = "\n".join(f'(allow file-read* (subpath "{p}"))' for p in (str(work), str(DRIVER), *readable))
    return f"""(version 1)
(allow default)
(deny network*)
(deny process-fork)
(deny file-write*)
(allow file-write* (subpath "{work}") (literal "/dev/null"))
(deny file-read* (subpath "{home}") (subpath "/Volumes"))
(deny file-read* (subpath "/private/tmp") (subpath "/private/var/folders"))
(allow file-read-metadata (subpath "{home}"))
{allow}
(deny signal (target others))
(deny mach-lookup)
(deny appleevent-send)
"""


def _wrap(layer, work, inner, packages=()):
    readable = [*RUNTIME, *packages]
    if layer == "sandbox-exec":
        return ["/usr/bin/sandbox-exec", "-p", _seatbelt(work, readable), *inner]
    if layer == "bwrap":
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--proc", "/proc"]
        cmd += ["--dev", "/dev", "--tmpfs", "/tmp"]
        for p in ("/usr", "/lib", "/lib64", "/bin", *readable, str(DRIVER)):
            if Path(p).exists():
                cmd += ["--ro-bind", p, p]
        return [*cmd, "--bind", str(work), str(work), "--chdir", str(work), *inner]
    if layer == "unshare":
        return ["unshare", "--map-root-user", "--net", "--pid", "--fork", "--kill-child", *inner]
    return inner


@lru_cache
def works(layer):
    """Whether the mechanism runs a trivial Python program here, tried for real."""
    exe = {"sandbox-exec": "/usr/bin/sandbox-exec"}.get(layer, layer)
    if not shutil.which(exe):
        return False
    work = Path(tempfile.mkdtemp(prefix="hone_")).resolve()
    try:
        cmd = _wrap(layer, work, [str(PYTHON), "-I", "-S", "-c", "print('ready')"])
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return p.stdout.strip() == "ready"
    except (OSError, subprocess.TimeoutExpired):
        return False
    finally:
        shutil.rmtree(work, ignore_errors=True)


def best_layer():
    layer = _find_layer()
    if layer == "none" and os.environ.get(ALLOW) != "1":
        raise NoIsolation(
            f"No sandbox layer works on this machine ({', '.join(LAYERS)}), so nothing was run. On a "
            f"throwaway machine without network and credentials, --allow-no-isolation or {ALLOW}=1 "
            "accepts time and memory limits only. See docs/SANDBOX.md."
        )
    return layer


@lru_cache
def _find_layer():
    for layer in LAYERS:
        if works(layer):
            if layer == "unshare":
                log.warning("SANDBOX REDUCED: bwrap does not work here. Files can be read and written.")
            return layer
        log.warning("SANDBOX: %s is missing or blocked on this machine.", layer)
    log.warning("SANDBOX MISSING: only time and memory limits apply. Files and network are NOT protected.")
    return "none"


def _limits(seconds, memory):
    def apply():
        cpu = int(seconds) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE, FILE_SIZE))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        if not MAC:  # macOS ignores an address space limit, _group_memory covers it
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))

    return apply


@lru_cache
def _libproc():
    return ctypes.CDLL("/usr/lib/libproc.dylib")


def _group_memory(pgid):
    """Resident bytes of a process group on macOS. Reading it this way costs far less than `ps`."""
    pids = (ctypes.c_int * 256)()
    by_group, task_info = 2, 4  # PROC_PGRP_ONLY and PROC_PIDTASKINFO in libproc.h
    n = _libproc().proc_listpids(by_group, pgid, pids, ctypes.sizeof(pids)) // ctypes.sizeof(ctypes.c_int)
    total = 0
    for pid in pids[:n]:
        info = (ctypes.c_uint64 * 12)()  # struct proc_taskinfo, resident size comes second
        if pid and _libproc().proc_pidinfo(pid, task_info, 0, info, ctypes.sizeof(info)) > 0:
            total += info[1]
    return total


def _kill(pgid):
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


def _drain(stream, keep, into):
    """Read to the end so the child never blocks, but keep only the first bytes."""
    size = 0
    while data := stream.read1(65536):
        if size < keep:
            into.append(data[: keep - size])
        size += len(data)


def run(code, tests, timeout=5.0, memory_mb=512, packages=(), layer=None):
    """Execute `code`, then every test (a string of Python), and return a Result.

    layer: None picks the best one that works here and raises NoIsolation if there is none. Naming
    one, or "none", is for the probes.
    packages: folders the tests may import from. They are readable inside the sandbox.
    """
    layer = layer or best_layer()
    packages = [str(Path(p).resolve()) for p in packages]
    token = secrets.token_hex(16)
    work = Path(tempfile.mkdtemp(prefix="hone_")).resolve()
    report_r, report_w = os.pipe()
    env = {"PATH": "/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work), "LANG": "en_US.UTF-8",
           "PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}  # fmt: skip
    inner = [str(PYTHON), "-I", "-S", "-B", str(DRIVER), str(report_w)]
    # Linux only: fork is refused by the profile on macOS, and root is exempt from this limit
    job = {"token": token, "code": code, "tests": list(tests), "packages": packages}
    job["no_new_processes"] = not MAC
    start = time.monotonic()
    out, report, reason = [], [], None
    try:
        p = subprocess.Popen(_wrap(layer, work, inner, packages), cwd=work, env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, pass_fds=(report_w,),
                             start_new_session=True, preexec_fn=_limits(timeout, memory_mb * MB))  # fmt: skip
        os.close(report_w)
        report_w = None
        readers = [
            threading.Thread(target=_drain, args=(p.stdout, OUTPUT, out), daemon=True),
            threading.Thread(target=_drain, args=(os.fdopen(report_r, "rb"), 8 * MB, report), daemon=True),
        ]
        for t in readers:
            t.start()
        try:
            p.stdin.write(json.dumps(job).encode())
            p.stdin.close()
        except BrokenPipeError:
            pass
        while p.poll() is None and reason is None:
            if time.monotonic() - start > timeout:
                reason = "timeout"
            elif MAC and _group_memory(p.pid) > memory_mb * MB:
                reason = "memory limit"
            else:
                time.sleep(0.01)
        _kill(p.pid)  # also any stragglers left in the group
        p.wait()
        for t in readers:
            t.join(2)
    finally:
        if report_w is not None:
            os.close(report_w)
        shutil.rmtree(work, ignore_errors=True)  # only the folder created above
    result = _read_report(b"".join(report).decode(errors="replace"), token, job["tests"], reason)
    result.output = b"".join(out).decode(errors="replace")
    result.seconds = round(time.monotonic() - start, 3)
    result.layer = layer
    return result


def _read_report(text, token, tests, reason):
    lines = [json.loads(x[len(token):]) for x in text.splitlines() if x.startswith(token)]  # fmt: skip
    outcomes = {x["test"]: x for x in lines if x["stage"] == "test"}
    load = next((x["error"] for x in lines if x["stage"] == "load"), "")
    done = any(x["stage"] == "done" for x in lines)
    failures = [Failure(tests[i], x["error"], x["got"]) for i, x in outcomes.items() if not x["ok"]]
    good = sum(x["ok"] for x in outcomes.values())
    if not done and not load:
        # stopped in the middle: name the test that was running
        started = [x["test"] for x in lines if x["stage"] == "start"]
        if started and started[-1] not in outcomes:
            failures.append(Failure(tests[started[-1]], reason or "the program stopped during this test"))
    passed = done and good == len(tests) and reason is None
    memory = any("MemoryError" in f.error for f in failures) or "MemoryError" in load
    if passed:
        status = "passed"
    elif reason or memory:
        status = reason or "memory limit"
    elif load:
        status = "error"
    else:
        status = "failed" if done else "exited early"
    return Result(passed, status, len(tests), good, failures, load)
