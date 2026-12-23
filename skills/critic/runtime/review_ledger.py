"""Deterministic review keys and an in-memory, single-flight review ledger.

The ledger lives only as long as one live controller (a HostReview or a
standalone Runner). It is NOT a persistent Critic database and it never turns
a review with findings, an unknown outcome or a failure into acceptance:

* COMPLETE   - a completed ACCEPT with no findings and no limitations. Its
               source coverage may be reused without another model call.
* REWORK     - completed with findings, whatever the verdict (ACCEPT may carry
               P2/P3 findings). The existing findings are reported again; the
               same assignment is not rerun.
* INSUFFICIENT - completed without enough evidence. Held, never reused as
               coverage and never rerun automatically.
* UNKNOWN    - no confirmed terminal outcome (interrupted, lost receipt).
               Never rerun automatically; it needs explicit reconciliation.
* IN_FLIGHT  - another caller is reviewing the same key; join it.

Definite terminal failures (timeout, denial, invalid output, ...) release the
key: a later dispatch is an explicit new attempt, not a dedup hit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Callable, Iterable

from .core import ArtifactTarget, ContractError, Target, Task, digest, require

KEY_VERSION = 1
IN_FLIGHT, COMPLETE, REWORK, INSUFFICIENT, UNKNOWN = "in-flight", "complete", "rework", "insufficient", "unknown"
# Telemetry names; the run summary `dedup` field uses exactly these values.
DEDUP_REASONS = ("reused-complete", "reused-rework", "joined-in-flight", "held-insufficient",
                 "held-unknown", "skipped-already-merged", "skipped-closed", "skipped-superseded")
HIT = {COMPLETE: "reused-complete", REWORK: "reused-rework", IN_FLIGHT: "joined-in-flight",
       INSUFFICIENT: "held-insufficient", UNKNOWN: "held-unknown"}


def repo_identity(repo: str) -> str:
    """Stable identity shared by all worktrees of one local repository.

    Uses the realpath of Git's common directory; falls back to the literal
    absolute path, which only reduces reuse (fail-closed), never widens it.
    """
    from .git_target import Git
    try:
        raw = Git().run(repo, "rev-parse", "--path-format=absolute", "--git-common-dir", timeout=10)
        value = raw.decode("utf-8").strip()
        if value:
            return "git:" + str(Path(value).resolve())
    except (ContractError, OSError, UnicodeError):
        pass
    return "path:" + repo


def target_identity(target, identity: Callable[[str], str] = repo_identity) -> dict:
    if isinstance(target, Target):
        return {"kind": "git", "repo": identity(target.repo), "base": target.base, "head": target.head}
    require(isinstance(target, ArtifactTarget), "unknown review target")
    return {"kind": "artifact", "path": target.path, "sha256": target.sha256, "size_bytes": target.size_bytes}


def task_scope(task: Task) -> dict:
    """Everything about the task except intent prose and target identity."""
    return {"risk": task.risk, "risk_basis_sha256": digest(task.risk_basis), "profile": task.profile,
            "task_lenses": sorted(task.lenses), "external_triggers": sorted(task.external_triggers),
            "author_family": task.author_family}


def review_key(*, task: Task, role: str, lenses: Iterable[str], assessment_kind: str, model: str | None,
               effort: str | None, template_sha256: str, policy_revision: str,
               assessment_scope: object = None, identity: Callable[[str], str] = repo_identity) -> str:
    """sha256 of the canonical review assignment. Never run, attempt or time IDs.

    `assessment_scope` carries extra content that defines a corrective review
    (before target, changed files, assigned finding CONTENT), never IDs.
    """
    require(assessment_kind in ("initial", "recheck", "adjudication", "amendment"), "unknown assessment kind")
    targets = [target_identity(t, identity) for t in task.targets]
    return digest({
        "version": KEY_VERSION,
        "targets": targets,
        "scope_sha256": digest({"task": task_scope(task), "assessment": assessment_scope}),
        "role": role,
        "lenses": sorted(lenses),
        "assessment_kind": assessment_kind,
        "model": model,
        "effort": effort,
        "template_sha256": template_sha256,
        "policy_revision": policy_revision,
        "intent_sha256": digest(task.intent),
    })


@dataclass
class Entry:
    key: str
    state: str
    owner: str
    findings: tuple = ()
    verdict: str | None = None
    review: object = None
    joined: list = field(default_factory=list)


@dataclass(frozen=True)
class Claim:
    """`dispatch` means the caller owns the only model call for this key."""
    action: str  # dispatch | reuse | join | hold
    reason: str | None
    entry: Entry | None


def state_for(status: str, terminal_confirmed: bool, review) -> str | None:
    """Map one terminal observation; None releases the key (definite failure)."""
    if not terminal_confirmed or status == "outcome-unknown":
        return UNKNOWN
    if status != "completed" or review is None:
        return None
    if review.verdict == "INSUFFICIENT_EVIDENCE" or review.limitations:
        return INSUFFICIENT
    if review.verdict == "ACCEPT" and not review.findings:
        return COMPLETE
    return REWORK


class ReviewLedger:
    """Thread-safe single flight; one instance per live controller."""

    def __init__(self):
        self._entries: dict[str, Entry] = {}
        self._lock = threading.Condition()
        self.hits: list[tuple[str, str]] = []

    def claim(self, key: str, owner: str) -> Claim:
        require(type(key) is str and len(key) == 64, "invalid review key")
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._entries[key] = Entry(key, IN_FLIGHT, owner)
                return Claim("dispatch", None, None)
            reason = HIT[entry.state]
            self.hits.append((key, reason))
            if entry.state == IN_FLIGHT:
                entry.joined.append(owner)
                return Claim("join", reason, entry)
            return Claim("reuse" if entry.state in (COMPLETE, REWORK) else "hold", reason, entry)

    def settle(self, key: str, owner: str, state: str | None, *, findings: tuple = (),
               verdict: str | None = None, review: object = None) -> None:
        """Owner-only. An UNKNOWN entry may later be reconciled by the SAME owner's
        confirmed terminal observation; nobody else can clear it."""
        with self._lock:
            entry = self._entries.get(key)
            require(entry is not None and entry.owner == owner and entry.state in (IN_FLIGHT, UNKNOWN),
                    "only the dispatching owner settles a review key")
            if state is None:
                del self._entries[key]
            else:
                require(state in (COMPLETE, REWORK, INSUFFICIENT, UNKNOWN), "invalid ledger state")
                entry.state, entry.findings, entry.verdict, entry.review = state, tuple(findings), verdict, review
            self._lock.notify_all()

    def wait(self, key: str, timeout: float | None) -> Entry | None:
        """Block until the owner settles. None means released (owner failed) or timeout."""
        timeout = None if timeout is None else max(0.0, min(float(timeout), 86400.0))
        with self._lock:
            self._lock.wait_for(lambda: key not in self._entries or self._entries[key].state != IN_FLIGHT,
                                timeout=timeout)
            entry = self._entries.get(key)
            return None if entry is None or entry.state == IN_FLIGHT else entry

    def get(self, key: str) -> Entry | None:
        with self._lock:
            return self._entries.get(key)
