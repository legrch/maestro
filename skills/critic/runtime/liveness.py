"""In-memory no-activity lease for a streaming reviewer.

Owner decision 2026-12-05: a reviewer is stopped for silence, not for being slow. Every
output chunk the child writes renews the lease; the child is killed only when nothing has
been written for the whole idle window, or when the per-role ceiling is reached first.
Only codex JSON events on stdout count as activity; stderr and plain stdout text do not, so
a child that only logs noise is still a hang. The lease does no filesystem or network work
and is safe to call from the output loop.
"""
from __future__ import annotations

import json
import math
import threading
import time

from .core import require
from .limits import NATIVE_RECORD_BYTES


# The event types `codex exec --json` writes, one JSON object per line. Anything else, however
# event-shaped (`log.progress`, say), is not proof the reviewer is working.
CODEX_EVENT_TYPES = frozenset(("thread.started", "turn.started", "turn.completed", "turn.failed",
                               "item.started", "item.updated", "item.completed", "error"))


def _is_event(line: bytes) -> bool:
    """A complete stdout line that parses as a JSON object with a codex event `type`."""
    if len(line) > NATIVE_RECORD_BYTES:
        return False  # past the memory guard: never parsed, even when it arrived whole
    try:
        row = json.loads(line)
    except (ValueError, UnicodeError, RecursionError):
        return False  # malformed, or nested so deeply that the parser gave up: not an event
    return type(row) is dict and type(row.get("type")) is str and row["type"] in CODEX_EVENT_TYPES


class IdleLease:
    def __init__(self, idle_seconds, *, clock=time.monotonic):
        require(type(idle_seconds) in (int, float) and math.isfinite(idle_seconds) and 0 < idle_seconds <= 86400,
                "invalid idle window")
        self.idle_seconds = float(idle_seconds)
        self.clock = clock
        self._lock = threading.Lock()
        self._expires = clock() + self.idle_seconds
        self._partial = b""  # the stdout line still being written, kept only until its newline
        self._discard = False  # inside a line past the memory guard: ignored up to its newline

    def deadline(self) -> float:
        """The absolute monotonic instant at which silence becomes a timeout."""
        with self._lock:
            return self._expires

    def output(self, channel, chunk) -> None:
        """Renew the lease for a codex JSON event; output after expiry cannot revive it.

        Called with each stdout or stderr chunk. Only a complete, newline-terminated stdout line
        that parses as a JSON object with a `type` from `CODEX_EVENT_TYPES` renews. A partial line never does,
        and neither does stderr, plain text or any other JSON object, so output that only looks
        busy leaves the deadline where it was."""
        if channel != "stdout" or not chunk:
            return
        with self._lock:
            lines = (self._partial + bytes(chunk)).split(b"\n")
            self._partial = lines.pop()
            if self._discard:
                if lines:
                    lines, self._discard = lines[1:], False  # the newline ended the oversized line
                else:
                    self._partial = b""  # still inside it
            if len(self._partial) > NATIVE_RECORD_BYTES:
                self._partial, self._discard = b"", True  # a record past the memory guard is not parsed
            alive = any(_is_event(line) for line in lines)
            now = self.clock()
            if alive and now < self._expires:
                self._expires = max(self._expires, now + self.idle_seconds)

    def idle_ended(self, ceiling: float) -> bool:
        """True when this lease, not the fixed ceiling, is what expired first."""
        with self._lock:
            return self._expires < ceiling and self.clock() >= self._expires
