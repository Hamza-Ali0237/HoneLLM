"""Writing result files that say which plan and which code they belong to."""

import json
import subprocess
from pathlib import Path

from honellm.problems import ROOT

PLAN = ["EVAL_PLAN.md", "prompts"]  # the data has its own checksums
EXPORTED = ROOT / "provenance.json"


def git(*args):
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def provenance():
    """The commit of the last change to the plan or its prompts, and the code's commit.

    An exported copy without git carries these values in a file.
    """
    if EXPORTED.exists():
        return json.loads(EXPORTED.read_text())
    return {
        "eval_plan_commit": git("log", "-1", "--format=%H", "--", *PLAN),
        "eval_plan_modified": bool(git("status", "--porcelain", "--", *PLAN)),
        "code_commit": git("rev-parse", "HEAD"),
        "code_modified": bool(git("status", "--porcelain", "--", "src")),
    }


def data_hashes():
    """Checksums of the pool, the validation set and the invented set, as registered."""
    data = ROOT / "data"
    pool = json.loads((data / "manifest.json").read_text())["outputs"]
    return pool | json.loads((data / "invented.sha256.json").read_text())


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({**content, "data": data_hashes(), "provenance": provenance()}, indent=2) + "\n"
    )
