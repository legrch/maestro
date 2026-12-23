"""Per-role review ceilings derived from observed durations.

Owner decision 2026-12-05: a slow but healthy reviewer must not be cut off, while a normal
run stays fast. A static cap says nothing about how long a role really takes, so the
effective timeout is the larger of that static value and a ceiling learned from the
owner's own completed `attempt-finished` telemetry rows:

    ceiling = ceil(p99 of completed durations * 1.5)

grouped by (role, route), falling back to (role, runtime) when the exact route has too few
samples. The result never shortens today's value, and an explicit task `--timeout` is not
routed through here at all.

Telemetry is observational. Any failure to read it (missing directory, unsafe file,
invalid row, disabled store) silently yields no ceiling; it can never block or change a
run except by lengthening a timeout that the static value would have cut short.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any, Mapping

from .route_names import canonical_route


MIN_SAMPLES = 20
PERCENTILE = 99
# 3/2, kept in integers so a ceiling never depends on float rounding.
FACTOR_NUMERATOR, FACTOR_DENOMINATOR = 3, 2
# Rows longer than this are clock or bookkeeping artifacts, not real review runs.
OUTLIER_SECONDS = 4 * 3600
# Largest timeout any layer accepts (core.positive, host policy and the JS drivers).
HARD_MAX_SECONDS = 4 * 3600
ROLES = frozenset({"general", "specialist", "strong", "frontier"})

SOURCE_STATIC = "static"
SOURCE_HISTORY = "history"
SOURCE_TASK = "task"


def percentile_ms(durations_ms: list[int], percent: int = PERCENTILE) -> int | None:
    """Nearest-rank percentile, the same rule as the statistics report."""
    ordered = sorted(durations_ms)
    if not ordered:
        return None
    index = min(len(ordered) - 1, max(0, math.ceil(percent * len(ordered) / 100) - 1))
    return ordered[index]


def ceiling_seconds(durations_ms: list[int]) -> int | None:
    """None without enough healthy samples; otherwise ceil(p99 * 1.5) seconds, capped."""
    kept = [d for d in durations_ms if type(d) is int and 0 < d <= OUTLIER_SECONDS * 1000]
    if len(kept) < MIN_SAMPLES:
        return None
    p99 = percentile_ms(kept)
    millis = p99 * FACTOR_NUMERATOR
    seconds = -(-millis // (1000 * FACTOR_DENOMINATOR))
    return max(1, min(HARD_MAX_SECONDS, seconds))


@dataclass(frozen=True)
class DurationHistory:
    """Immutable ceiling snapshot taken once per process, so a run sees stable values."""
    by_route: Mapping[tuple[str, str], int]
    by_runtime: Mapping[tuple[str, str], int]

    def ceiling(self, role: str, route_id: str) -> int | None:
        route_id = canonical_route(route_id)
        exact = self.by_route.get((role, route_id))
        if exact is not None:
            return exact
        return self.by_runtime.get((role, route_id.split("/", 1)[0]))

    def apply(self, static: int, role: str, route_id: str) -> tuple[int, str]:
        """(effective seconds, source): never shorter than the static value."""
        learned = self.ceiling(role, route_id)
        if learned is not None and learned > static:
            return min(learned, HARD_MAX_SECONDS), SOURCE_HISTORY
        return static, SOURCE_STATIC


EMPTY = DurationHistory({}, {})


def build(rows) -> DurationHistory:
    """Group completed attempt-finished rows; the latest row per attempt wins."""
    latest: dict[str, dict] = {}
    for row in rows:
        if type(row) is dict and row.get("event") == "attempt-finished" and type(row.get("attempt_id")) is str:
            latest[row["attempt_id"]] = row
    routes: dict[tuple[str, str], list[int]] = {}
    runtimes: dict[tuple[str, str], list[int]] = {}
    for row in latest.values():
        role, route, duration = row.get("role"), row.get("route"), row.get("duration_ms")
        if (row.get("status") != "completed" or role not in ROLES or type(route) is not str
                or "/" not in route or type(duration) is not int or duration <= 0):
            continue
        route = canonical_route(route)
        routes.setdefault((role, route), []).append(duration)
        runtimes.setdefault((role, route.split("/", 1)[0]), []).append(duration)
    return DurationHistory(
        {key: value for key, durations in routes.items() if (value := ceiling_seconds(durations)) is not None},
        {key: value for key, durations in runtimes.items() if (value := ceiling_seconds(durations)) is not None})


_CACHE: dict[str, DurationHistory] = {}
_LOCK = threading.Lock()


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def load(host: Mapping[str, Any] | None) -> DurationHistory:
    """Snapshot of the configured telemetry store, or EMPTY on any problem.

    `host` is the policy's `host` object (it owns the `telemetry` settings). The first
    read in a process fixes the snapshot for that store root; telemetry written during
    the run therefore cannot move a timeout mid-run.
    """
    try:
        from .telemetry import default_store, read_events
        settings = host["telemetry"]
        store = default_store(settings)
        if not store.enabled:
            return EMPTY
        key = str(Path(store.root))
        with _LOCK:
            cached = _CACHE.get(key)
        if cached is not None:
            return cached
        snapshot = build(read_events(store.journal_paths()))
        with _LOCK:
            return _CACHE.setdefault(key, snapshot)
    except Exception:
        return EMPTY
