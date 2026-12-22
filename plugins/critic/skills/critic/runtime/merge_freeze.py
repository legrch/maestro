"""Merge candidate freeze evidence for the expensive review phases.

A merge-ready or feature-final review binds its verdict to an exact commit and
tree. Before an expensive Strong/Frontier leaf is dispatched the frozen head and
tree are re-read; any change fails closed as ``target-drift``. Nothing here
rebases, checks out or rewrites a ref: the owner's branch is never mutated.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .core import ContractError, Target, Task, require

HEX = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
FREEZE_PHASES = ("merge-ready", "feature-final")


def required(phase: str) -> bool:
    """Checkpoint is a cheap local pass and never carries freeze evidence."""
    return phase in FREEZE_PHASES


@dataclass(frozen=True)
class Freeze:
    repo: str
    base: str
    head: str
    tree: str

    def __post_init__(self) -> None:
        require(type(self.repo) is str and self.repo.startswith("/"), "freeze repo must be absolute")
        for name in ("base", "head", "tree"):
            require(type(getattr(self, name)) is str and HEX.fullmatch(getattr(self, name)) is not None,
                    f"invalid frozen {name}")

    def telemetry(self) -> dict:
        """Receipt shape: exactly base/head/tree, no repository path."""
        return {"base": self.base, "head": self.head, "tree": self.tree}

    def receipt(self) -> dict:
        return {"repo": self.repo, **self.telemetry()}


def capture(git, target: Target) -> Freeze:
    """Pin the target commit and its tree. Historical ranges use head^{tree}."""
    head = target.head
    tree = git.run(target.repo, "rev-parse", "--verify", "--end-of-options",
                   head + "^{tree}").decode().strip()
    require(HEX.fullmatch(tree) is not None, "invalid tree identity")
    return Freeze(target.repo, target.base, head, tree)


def capture_task(git, task: Task) -> tuple[Freeze, ...]:
    """One freeze per Git target. Artifact-only tasks freeze nothing."""
    return tuple(capture(git, t) for t in task.targets if isinstance(t, Target))


def telemetry(freezes: tuple[Freeze, ...]) -> dict | None:
    """Receipt blob: one {base,head,tree}, or a list for a multi-target run."""
    if not freezes:
        return None
    rows = [freeze.telemetry() for freeze in freezes]
    return rows[0] if len(rows) == 1 else {"targets": rows}



def verify(git, freeze: Freeze, *, tip: bool = False) -> None:
    """Fail closed with ``target-drift`` when the frozen commit or its tree moved.

    For the live tip candidate (``tip=True``), HEAD must still equal the frozen
    head so a later commit on the branch cannot silently reuse an old freeze.
    Historical feature-tree ranges only need the commit/tree identity.
    """
    head = git.run(freeze.repo, "rev-parse", "--verify", "--end-of-options",
                   freeze.head + "^{commit}").decode().strip()
    tree = git.run(freeze.repo, "rev-parse", "--verify", "--end-of-options",
                   freeze.head + "^{tree}").decode().strip()
    require(head == freeze.head and tree == freeze.tree, "target-drift")
    if tip:
        current = git.run(freeze.repo, "rev-parse", "--verify", "--end-of-options",
                          "HEAD^{commit}").decode().strip()
        require(current == freeze.head, "target-drift")


def verify_task(git, freezes: tuple[Freeze, ...], task: Task) -> None:
    """Re-verify every frozen Git target; unreadable state also fails closed."""
    for index, freeze in enumerate(freezes):
        verify(git, freeze, tip=(index == 0))


def expect_base(target: Target, expected: str | None) -> None:
    """Optional ``--expect-base SHA``: helps hosts that already rebased."""
    if expected is None:
        return
    require(type(expected) is str and HEX.fullmatch(expected) is not None, "invalid --expect-base")
    require(target.base == expected, "resolved base does not match --expect-base")


@dataclass(frozen=True)
class LiveAnchors:
    """Original checkout heads and open PR identities, separate from historical ranges."""
    roots: tuple[Target, ...]
    github: str | None = None
    prs: tuple[tuple[int, str, str, str], ...] = ()


def capture_live(targets, *, github=None, rows=()) -> LiveAnchors:
    roots = tuple(dict.fromkeys(target for target in targets if isinstance(target, Target)))
    prs = tuple((row['number'], row['state'], row['baseRefOid'], row['headRefOid'])
                for row in rows if row['state'] != 'MERGED')
    return LiveAnchors(roots, github, prs)


def verify_live(git, anchors: LiveAnchors, *, gh_runner=None, deadline=None) -> None:
    """Re-read every live root and PR; immutable historical commits remain separate."""
    try:
        for root in anchors.roots:
            git.verify_one(root, deadline=deadline)
        if anchors.prs:
            from .feature_tree import fetch_prs
            rows = fetch_prs(anchors.github, tuple(row[0] for row in anchors.prs), runner=gh_runner, deadline=deadline)
            observed = tuple((row['number'], row['state'], row['baseRefOid'], row['headRefOid']) for row in rows)
            require(observed == anchors.prs, 'target-drift')
    except (ContractError, KeyError, TypeError, UnicodeError) as exc:
        raise ContractError('target-drift') from exc
