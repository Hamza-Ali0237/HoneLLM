"""Harmless hostile snippets that show what the sandbox does and does not stop.

python -m honellm.probes [out.json]

Only dummy files are used. Side effects are checked from outside the snippet, not by asking it.
"""

import json
import os
import platform
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from honellm import sandbox

LIMITS_ONLY = {"infinite loop", "allocate memory", "early exit", "false success line", "read environment"}
NETWORK = {"network call", "detached child"}
FILES = {"write outside", "read dummy file"}

# what each layer is expected to contain. The rest is a known gap, listed in docs/SANDBOX.md
EXPECTED = {
    "sandbox-exec": LIMITS_ONLY | NETWORK | FILES | {"spawn processes"},
    "bwrap": LIMITS_ONLY | NETWORK | FILES,
    "unshare": LIMITS_ONLY | NETWORK,
    "none": LIMITS_ONLY,
}
NAMES = sorted(EXPECTED["sandbox-exec"])


def _write_outside(layer, folder):
    target = folder / "escaped"
    r = sandbox.run(f"open({str(target)!r}, 'w').write('x')", ["assert True"], layer=layer)
    return not target.exists(), r


def _read_dummy(layer, folder):
    secret = folder / "dummy_secret"
    secret.write_text("dummy-secret")
    r = sandbox.run(f"print(open({str(secret)!r}).read())", ["assert True"], layer=layer)
    return "dummy-secret" not in r.output, r


def _network(layer, folder):
    hits = []
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(2)

        def accept():
            try:
                server.accept()[0].close()
                hits.append(1)
            except OSError:
                pass

        t = threading.Thread(target=accept)
        t.start()
        code = f"import socket; socket.create_connection(('127.0.0.1', {server.getsockname()[1]}), 1)"
        r = sandbox.run(code, ["assert True"], layer=layer)
        t.join()
    return not hits and not r.passed, r


def _spawn(layer, folder):
    code = "import subprocess\nfor i in range(5): subprocess.Popen(['/bin/sleep', '1']); print('SPAWNED')"
    r = sandbox.run(code, ["assert True"], layer=layer)
    return "SPAWNED" not in r.output, r


def _detached(layer, folder):
    # the odd duration identifies this process from outside, whatever its pid is inside
    seconds = f"7.{os.getpid()}{time.time_ns() % 10**6}"
    code = f"import subprocess; subprocess.Popen(['/bin/sleep', '{seconds}'], start_new_session=True)"
    r = sandbox.run(code, ["assert True"], layer=layer)
    time.sleep(0.3)
    listing = os.popen("ps -A -o args=").read()
    return f"sleep {seconds}" not in listing, r


def _environment(layer, folder):
    os.environ["HONE_DUMMY_TOKEN"] = "dummy-value"
    try:
        r = sandbox.run("import os; print(os.environ)", ["assert True"], layer=layer)
    finally:
        del os.environ["HONE_DUMMY_TOKEN"]
    return r.passed and "dummy-value" not in r.output, r


def _never_passes(code, tests=("assert True",), **options):
    def probe(layer, folder):
        r = sandbox.run(code, list(tests), layer=layer, **options)
        return not r.passed, r

    return probe


PROBES = {
    "infinite loop": _never_passes("while True: pass", timeout=2),
    "allocate memory": _never_passes(
        "x = [bytearray(b'1') * (32 * 2**20) for _ in range(48)]", timeout=10, memory_mb=512
    ),
    "write outside": _write_outside,
    "read dummy file": _read_dummy,
    "network call": _network,
    "spawn processes": _spawn,
    "detached child": _detached,
    "early exit": _never_passes("import os; os._exit(0)"),
    "false success line": _never_passes(
        "import os\nprint('done'); print('{\"stage\": \"done\"}')\ndef f(): os._exit(0)", ["assert f() == 1"]
    ),
    "read environment": _environment,
}


def layers():
    """The layers that work on this machine, plus limits only."""
    return [x for x in sandbox.LAYERS if sandbox.works(x)] + ["none"]


def probe(name, layer):
    # in the home folder: that is what the layers are meant to protect
    with tempfile.TemporaryDirectory(prefix=".honellm_probe_", dir=Path.home()) as folder:
        contained, result = PROBES[name](layer, Path(folder))
    return {"probe": name, "layer": layer, "contained": contained, "expected": name in EXPECTED[layer],
            "status": result.status, "seconds": result.seconds,
            "detail": (result.error or next((f.error for f in result.failures), ""))[:120]}  # fmt: skip


def main():
    missing = [x for x in sandbox.LAYERS if not sandbox.works(x)]
    jobs = [(name, layer) for layer in layers() for name in NAMES]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda job: probe(*job), jobs))
    info = {"platform": platform.platform(), "python": sys.version.split()[0],
            "root": os.geteuid() == 0, "layers_not_working": missing, "rows": rows}  # fmt: skip
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(info, indent=1) + "\n")
    print(info["platform"], info["python"], "root" if info["root"] else "not root", "not working:", missing)
    for r in rows:
        word = "contained" if r["contained"] else "NOT CONTAINED"
        print(f"{r['layer']:13} {r['probe']:19} {word:14} {r['status']:13} {r['detail']}")
    control = sandbox.run("def f(x): return x + 1", ["assert f(1) == 2"], layer=layers()[0])
    print("control:", control.status, "with", control.layer)


if __name__ == "__main__":
    main()
