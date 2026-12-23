"""One review per change, enforced (owner decision 2026-12-08, repeated 2026-12-18).

A full `critic.py run` that returned a review records the reviewed head in the repository's own Git common
directory. A later full run whose head descends from (or equals) a recorded head on the same base is a repeat
of the review, which the one-round closure forbids: the host closes the findings, sends only a P0 fix to one
delta check (`--check-stdin` `operation: fix`) and runs `critic.py close`. Only an owner redesign makes a new
candidate; `--new-candidate "<the owner's decision>"` states it and the run goes ahead.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

REVIEWED_STATUSES = frozenset({'review-complete', 'rework'})


def complete_review(value: dict) -> bool:
    """A review that ran every assignment; an early REWORK with unrun assignments still owes one fresh full run."""
    return value.get('status') in REVIEWED_STATUSES and not value.get('unrun_assignment_ids')
REFUSAL = 'one-review-per-change-use-the-p0-delta-check'


def guarded(*, operation: str, prior_findings: bool, phase: str | None, post_merge_audit: bool) -> bool:
    """Whether the ledger applies: a full review run. A wave-2 or checkpoint run is a step of a review, and an explicit
    post-merge audit reviews landed code by its own decision, so neither is refused nor recorded."""
    return operation == 'run' and not prior_findings and phase != 'checkpoint' and not post_merge_audit


def _git(repo: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(['git', '-C', repo, *args], capture_output=True, text=True, check=False)


def _ledger(repo: str) -> Path | None:
    done = _git(repo, 'rev-parse', '--path-format=absolute', '--git-common-dir')
    return Path(done.stdout.strip()) / 'spine-critic' / 'reviews.jsonl' if done.returncode == 0 and done.stdout.strip() else None


def _rows(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if type(row) is dict and type(row.get('head')) is str and type(row.get('base')) is str:
            rows.append(row)
    return rows


def _ancestor(repo: str, older: str, newer: str) -> bool:
    return _git(repo, 'merge-base', '--is-ancestor', older, newer).returncode == 0


def prior_review(repo: str, base: str, head: str, risk: int | None = None) -> dict | None:
    """The recorded review this head repeats: same base lineage and a reviewed head the new head contains.

    A higher risk than the recorded review's is a new tier, not a repeat: a change re-classified upward (R1 to R3, say) owes
    the full review its new tier selects, so a row reviewed at a lower risk does not block it.
    """
    for row in reversed(_rows(_ledger(repo))):
        if risk is not None and type(row.get('risk')) is int and risk > row['risk']:
            continue
        # A reviewed head that the new base already contains was merged: the new range is a later, independent change.
        if _ancestor(repo, row['head'], base):
            continue
        if _ancestor(repo, row['head'], head) and _ancestor(repo, row['base'], head) and (
                row['base'] == base or _ancestor(repo, row['base'], base) or _ancestor(repo, base, row['base'])):
            return row
    return None


def record(repo: str, base: str, head: str, *, risk: int, run_id: str | None, new_candidate: str | None) -> None:
    path = _ledger(repo)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {'base': base, 'head': head, 'risk': risk, 'run_id': run_id, 'at': int(time.time()),
           **({'new_candidate': new_candidate} if new_candidate else {})}
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, sort_keys=True) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
