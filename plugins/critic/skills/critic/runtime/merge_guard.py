"""Pre-dispatch merge guard: skip reviewing a target that already landed.

Fail-open toward reviewing: only CONFIRMED evidence skips. Missing gh, no
GitHub remote, network errors or ambiguous PR state all mean "review".
Evidence sources, in order:
1. GitHub PR state via `gh` (handles squash/rebase merges, closed and
   superseded PRs), only when the repository has an origin remote.
2. The remote-tracking default branch (refs/remotes/origin/HEAD). Local
   branches are deliberately ignored: a commit on an unpushed local main is
   exactly what a pre-push review should still inspect.
An explicit post-merge audit bypasses this guard entirely.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import shutil
import subprocess
from typing import Callable

from .core import ContractError, Target, Task
from .git_target import Git

STATES = ("merged", "closed", "superseded")
GH_TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class MergeVerdict:
    state: str          # merged | closed | superseded
    evidence: str       # gh-pr-merged | gh-pr-closed | gh-pr-superseded | remote-default-branch
    pr_number: int | None = None

    @property
    def reason(self) -> str:
        return {"merged": "skipped-already-merged", "closed": "skipped-closed",
                "superseded": "skipped-superseded"}[self.state]


def _gh_prs(repo: str, head: str, runner: Callable | None) -> list | None:
    if runner is None:
        if shutil.which("gh") is None:
            return None
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1", NO_COLOR="1")

        def runner(args):
            done = subprocess.run(["gh", *args], cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  stdin=subprocess.DEVNULL, env=env, timeout=GH_TIMEOUT_SECONDS, check=False)
            return done.stdout if done.returncode == 0 else None
    try:
        raw = runner(["pr", "list", "--state", "all", "--search", head, "--limit", "20",
                      "--json", "number,state,headRefOid"])
        if raw is None:
            return None
        rows = json.loads(raw)
    except (OSError, subprocess.TimeoutExpired, ValueError, UnicodeError):
        return None
    if type(rows) is not list or not all(type(r) is dict and type(r.get("number")) is int
                                         and r.get("state") in ("OPEN", "MERGED", "CLOSED")
                                         and type(r.get("headRefOid")) is str for r in rows):
        return None
    return rows


def _is_ancestor(git: Git, repo: str, older: str, newer: str) -> bool:
    try:
        git.run(repo, "merge-base", "--is-ancestor", older, newer)
        return True
    except ContractError:
        return False


def target_verdict(target: Target, *, git: Git | None = None, gh: Callable | None = None) -> MergeVerdict | None:
    git = git or Git()
    try:
        remote = git.run(target.repo, "remote").decode("utf-8").split()
    except (ContractError, UnicodeError):
        return None
    if "origin" not in remote:
        return None
    prs = _gh_prs(target.repo, target.head, gh)
    if prs:
        exact = [r for r in prs if r["headRefOid"] == target.head]
        if any(r["state"] == "OPEN" for r in exact):
            return None  # the reviewed head is a live PR head: review it
        merged = [r for r in prs if r["state"] == "MERGED"]
        if merged:
            return MergeVerdict("merged", "gh-pr-merged", merged[0]["number"])
        if exact and all(r["state"] == "CLOSED" for r in exact):
            return MergeVerdict("closed", "gh-pr-closed", exact[0]["number"])
        newer = [r for r in prs if r["state"] == "OPEN" and r["headRefOid"] != target.head
                 and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", r["headRefOid"])
                 and _is_ancestor(git, target.repo, target.head, r["headRefOid"])]
        if newer:
            return MergeVerdict("superseded", "gh-pr-superseded", newer[0]["number"])
    try:
        default = git.run(target.repo, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD").decode().strip()
    except (ContractError, UnicodeError):
        return None
    if default.startswith("refs/remotes/origin/") and _is_ancestor(git, target.repo, target.head, default):
        return MergeVerdict("merged", "remote-default-branch")
    return None


def task_verdict(task: Task, *, git: Git | None = None, gh: Callable | None = None) -> MergeVerdict | None:
    """Skip only when EVERY target is a Git target confirmed landed/closed/superseded."""
    if not task.targets or not all(isinstance(t, Target) for t in task.targets):
        return None
    verdicts = []
    for target in task.targets:
        verdict = target_verdict(target, git=git, gh=gh)
        if verdict is None:
            return None
        verdicts.append(verdict)
    for state in STATES:
        found = [v for v in verdicts if v.state == state]
        if found:
            return found[0]
    return None
