"""Feature-final integration-tree targets.

A feature-final review inspects the whole integrated surface of a feature, not
only the tip merge candidate. Each associated pull request contributes a
base-to-head range; merged PRs pin the merge commit, open PRs pin their live
head. ``gh`` is required and any gh failure is a ContractError: feature-final is
an explicit elevated review and never silently degrades to a single tip.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from typing import Callable

from .core import ContractError, Target, require

GH_TIMEOUT_SECONDS = 15
HEX = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
DEFAULT_CAP = 16
STATES = ("OPEN", "MERGED", "CLOSED")


def github_slug(git, repo: str) -> str:
    """owner/repo from the repository's origin remote; no network access."""
    try:
        url = git.run(repo, "remote", "get-url", "origin").decode("utf-8").strip()
    except (ContractError, UnicodeError) as exc:
        raise ContractError("feature-final needs a GitHub origin remote") from exc
    match = (re.fullmatch(r"git@github\.com:(?P<slug>[^/]+/[^/]+?)(?:\.git)?", url)
             or re.fullmatch(r"https?://github\.com/(?P<slug>[^/]+/[^/]+?)(?:\.git)?/?", url))
    require(match is not None, "origin remote is not a GitHub repository")
    return match.group("slug")


def _runner(github: str, prs: tuple[int, ...], *, deadline: float | None = None) -> list:
    if shutil.which("gh") is None:
        raise ContractError("feature-gh-unavailable")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1", NO_COLOR="1")
    rows = []
    for pr in prs:
        timeout = GH_TIMEOUT_SECONDS if deadline is None else min(GH_TIMEOUT_SECONDS, deadline-time.monotonic())
        require(timeout > 0, 'feature-gh-deadline-exhausted')
        argv = ["gh", "pr", "view", str(pr), "--repo", github, "--json",
                "number,state,baseRefOid,headRefOid,mergeCommit"]
        try:
            done = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  stdin=subprocess.DEVNULL, env=env, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ContractError("feature-gh-unavailable") from exc
        if done.returncode != 0:
            raise ContractError("feature-gh-error")
        try:
            row = json.loads(done.stdout)
        except (ValueError, UnicodeError) as exc:
            raise ContractError("feature-gh-response-invalid") from exc
        require(type(row) is dict and row.get("number") == pr and row.get("state") in STATES
                and type(row.get("baseRefOid")) is str and type(row.get("headRefOid")) is str,
                "feature-gh-response-invalid")
        rows.append(row)
    return rows


def fetch_prs(github: str, prs: tuple[int, ...], *, runner: Callable[[str, int], dict] | None = None,
              deadline: float | None = None) -> list:
    """Resolve every PR via gh; a caller may inject a fixture runner."""
    require(type(github) is str and re.fullmatch(r"[^/]+/[^/]+", github) is not None, "invalid github slug")
    require(bool(prs) and all(type(pr) is int and pr > 0 for pr in prs), "feature PRs required")
    if runner is None:
        return _runner(github, tuple(prs), **({'deadline':deadline} if deadline is not None else {}))
    rows = []
    for pr in prs:
        require(deadline is None or time.monotonic() < deadline, 'feature-gh-deadline-exhausted')
        row = runner(github, pr)
        require(type(row) is dict and row.get("number") == pr and row.get("state") in STATES,
                "feature-gh-response-invalid")
        rows.append(row)
    return rows


def _range(row: dict) -> tuple[str, str] | None:
    base = row.get("baseRefOid")
    if type(base) is not str or HEX.fullmatch(base) is None:
        raise ContractError("feature-pr-base-invalid")
    if row.get("state") == "MERGED":
        merge = row.get("mergeCommit")
        head = merge.get("oid") if type(merge) is dict else row.get("headRefOid")
    elif row.get("state") == "OPEN":
        head = row.get("headRefOid")
    else:
        return None  # Closed-but-unmerged PRs contribute no integrated surface.
    if type(head) is not str or HEX.fullmatch(head) is None:
        raise ContractError("feature-pr-head-invalid")
    return base, head


def build_targets(rows, current: Target, *, cap: int = DEFAULT_CAP) -> tuple[Target, ...]:
    """Tip candidate plus each PR range, deduplicated, bounded by ``cap``."""
    require(isinstance(current, Target), "feature-final needs a current checkout target")
    targets = [current]
    seen = {(current.base, current.head)}
    for row in rows:
        pair = _range(row)
        if pair is None or pair in seen:
            continue
        seen.add(pair)
        targets.append(Target(current.repo, pair[0], pair[1]))
    require(len(targets) <= cap, "feature-tree-exceeds-cap")
    return tuple(targets)


def integration_targets(git, current: Target, github: str, prs: tuple[int, ...], *,
                        gh_runner: Callable[[str, int], dict] | None = None,
                        cap: int = DEFAULT_CAP, metadata_sink: list | None = None) -> tuple[Target, ...]:
    rows = fetch_prs(github, tuple(prs), runner=gh_runner)
    targets = build_targets(rows, current, cap=cap)
    if metadata_sink is not None:
        metadata_sink.extend(dict(row) for row in rows)
    return targets
