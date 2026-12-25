"""Runs inside the sandbox: executes a candidate, then its tests, and reports on a separate pipe.

The job, with the per-run token, arrives on stdin. It never touches the disk or the command line.
Every report line starts with the token, and the last one is only written after the last test.
"""

import ast
import json
import os
import sys

LIMIT = 300


def short(value):
    try:
        text = repr(value)
    except BaseException as e:  # noqa: BLE001  the object belongs to the candidate
        text = f"<unprintable {type(e).__name__}>"
    return text if len(text) <= LIMIT else text[:LIMIT] + "..."


def describe(error):
    return f"{type(error).__name__}: {error}"[:LIMIT] if str(error) else type(error).__name__


def got(test, space):
    """For a failed `assert <call> == <expected>`, what the left side gave."""
    try:
        node = ast.parse(test.strip()).body[0].test
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Eq):
            return short(eval(compile(ast.Expression(node.left), "<test>", "eval"), space))
    except BaseException:  # noqa: BLE001
        pass
    return None


def main():
    report = os.fdopen(int(sys.argv[1]), "w")
    job = json.loads(sys.stdin.buffer.read())
    token = job["token"]
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    sys.path[:0] = job["packages"]
    if job["no_new_processes"]:
        import resource

        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))

    def send(**line):
        report.write(token + json.dumps(line) + "\n")
        report.flush()

    space = {"__name__": "candidate", "__builtins__": __builtins__}
    try:
        exec(compile(job["code"], "<answer>", "exec"), space)
    except BaseException as e:  # noqa: BLE001  SystemExit and KeyboardInterrupt are failures too
        send(stage="load", error=describe(e))
        return
    for i, test in enumerate(job["tests"]):
        send(stage="start", test=i)
        try:
            exec(compile(test, "<test>", "exec"), space)
        except BaseException as e:  # noqa: BLE001
            send(stage="test", test=i, ok=False, error=describe(e),
                 got=got(test, space) if isinstance(e, AssertionError) else None)  # fmt: skip
        else:
            send(stage="test", test=i, ok=True)
    send(stage="done")


main()
