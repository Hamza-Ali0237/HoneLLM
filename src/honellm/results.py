"""Writing result files that say which plan and which code they belong to."""

import json
import subprocess
from pathlib import Path

from honellm.problems import ROOT

PLAN = ["EVAL_PLAN.md", "prompts", "data"]


def git(*args):
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def provenance():
    """The commit of the last change to the plan, its prompts or its data, and the code's commit."""
    return {
        "eval_plan_commit": git("log", "-1", "--format=%H", "--", *PLAN),
        "eval_plan_modified": bool(git("status", "--porcelain", "--", *PLAN)),
        "code_commit": git("rev-parse", "HEAD"),
        "code_modified": bool(git("status", "--porcelain", "--", "src")),
    }


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**content, "provenance": provenance()}, indent=2) + "\n")
