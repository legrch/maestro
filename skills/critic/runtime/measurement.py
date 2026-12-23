"""Measurement gates over the metadata journal.

Small, pure predicates the tests use to prove the ladder and freeze policy from
the events a run actually wrote. No I/O and no provider access.
"""
from __future__ import annotations

from typing import Iterable

EXPENSIVE = ("strong", "frontier")
FREEZE_PHASES = ("merge-ready", "feature-final")


def _rows(events: Iterable[dict]) -> list[dict]:
    return [row for row in events if type(row) is dict]


def run_phases(events: Iterable[dict]) -> dict[str, str]:
    """run_id -> phase, from run-started rows only."""
    return {row["run_id"]: row.get("phase")
            for row in _rows(events)
            if row.get("event") == "run-started" and type(row.get("run_id")) is str}


def expensive_attempts(events: Iterable[dict]) -> list[dict]:
    return [row for row in _rows(events)
            if row.get("event") == "attempt-started" and row.get("role") in EXPENSIVE]


def checkpoint_expensive_attempts(events: Iterable[dict]) -> list[dict]:
    """No Strong/Frontier attempt may exist for a checkpoint run."""
    phases = run_phases(events)
    return [row for row in expensive_attempts(events)
            if phases.get(row.get("run_id")) == "checkpoint"]


def completed_without_freeze(events: Iterable[dict]) -> list[str]:
    """run_ids of finished formal runs whose run-started row carries no freeze."""
    rows = _rows(events)
    phases = run_phases(rows)
    completed = {row.get("run_id") for row in rows if row.get("event") == "run-finished"}
    missing = []
    for row in rows:
        if row.get("event") != "run-started":
            continue
        run_id, phase = row.get("run_id"), row.get("phase")
        if (phase in FREEZE_PHASES and row.get("freeze") is None
                and (run_id in completed or row.get("status") == "running")):
            missing.append(run_id)
    return missing


def violations(events: Iterable[dict]) -> list[str]:
    """Human-readable gate violations; empty means the run respected policy."""
    rows = _rows(events)
    problems = ["checkpoint-dispatched-expensive-role:" + str(row.get("role"))
                for row in checkpoint_expensive_attempts(rows)]
    problems += ["formal-run-missing-freeze:" + str(run_id) for run_id in completed_without_freeze(rows)]
    return problems
