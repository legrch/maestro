"""Bounded private evidence, not resumable state or acceptance authority.

The root lock reserves a full per-run allowance before creating a journal.
Appending then needs only the writer's own lock and file, not a directory scan.
A closed, fsynced journal becomes read-only and releases its unused allowance
for subsequent writers. Mode is a quota convention, never review authority.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid

from .limits import NATIVE_RECORD_BYTES

KINDS = frozenset({"started", "issued", "native-observation", "classified",
                   "decision", "command-rejected", "run-summary", "closed", "request-packet"})
JOURNAL_NAME = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\.jsonl\Z")
# A record holds one native prompt or review plus framing, so it follows the shared record bound.
# The run and root quotas keep their old proportions (four records per run, 128 runs per root):
# they protect the owner's disk, not the size of a review.
MAX_RECORD_BYTES = NATIVE_RECORD_BYTES + 100_000
MAX_RUN_BYTES = 4 * NATIVE_RECORD_BYTES
MAX_ROOT_BYTES = 128 * MAX_RUN_BYTES
MAX_JOURNALS = 4096
RETENTION_DAYS = 90
MAINTENANCE_INTERVAL = 24 * 60 * 60
MAX_EXPIRY_DELETIONS = 128
MAINTENANCE_NAME = ".maintenance.json"


class ArchiveError(ValueError):
    """Fixed diagnostics only; no payloads or filesystem exception strings."""


def _json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _private_file(info: os.stat_result) -> bool:
    return (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
            and not info.st_mode & 0o077 and info.st_nlink == 1)


def _root_fd(root: Path) -> int:
    if not root.is_absolute() or ".." in root.parts:
        raise ArchiveError("invalid-archive-root")
    fd = os.open(root.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in root.parts[1:]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ArchiveError("archive-root-not-private")
        return fd
    except BaseException:
        os.close(fd)
        raise


class ReviewArchive:
    """Single writer, fixed reservation, opportunistic expiry, no disk resume.

    Same-UID malicious code and external filesystem edits are outside the
    diagnostic-store trust boundary. Damaged/unclosed files are conservatively
    charged a full allowance. Saturation stops recording, never grants approval.
    """
    def __init__(self, root: Path, run_id: str, *, now=time.time):
        if type(run_id) is not str or str(uuid.UUID(run_id)) != run_id:
            raise ArchiveError("invalid-archive-run")
        self.root, self.run_id, self.now = Path(root), run_id, now
        self.name = run_id + ".jsonl"
        self.fd = self.lock_fd = self.directory = None
        self.sequence = self.bytes_written = 0
        self.closed = False
        self._thread_lock = threading.RLock()
        try:
            self.directory = _root_fd(self.root)
            self.lock_fd = os.open(".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
                                   0o600, dir_fd=self.directory)
            if not _private_file(os.fstat(self.lock_fd)):
                raise ArchiveError("archive-lock-not-private")
            with self._locked():
                prune = self._maintenance_due()
                count, charged = self._usage(prune=prune)
                if count >= MAX_JOURNALS or charged + MAX_RUN_BYTES > MAX_ROOT_BYTES:
                    raise ArchiveError("archive-root-quota")
                self.fd = os.open(self.name, os.O_CREAT | os.O_EXCL | os.O_WRONLY
                                  | os.O_APPEND | os.O_NOFOLLOW, 0o600, dir_fd=self.directory)
                os.fchmod(self.fd, 0o600)
        except BaseException:
            self.release()
            raise

    @contextmanager
    def _locked(self):
        with self._thread_lock:
            try:
                fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ArchiveError("archive-busy") from exc
            try:
                yield
            finally:
                fcntl.flock(self.lock_fd, fcntl.LOCK_UN)

    def _maintenance_due(self) -> bool:
        try:
            fd = os.open(MAINTENANCE_NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                         dir_fd=self.directory)
        except FileNotFoundError:
            return True
        try:
            if not _private_file(os.fstat(fd)):
                raise ArchiveError("archive-maintenance-not-private")
            raw = os.read(fd, 513)
        finally:
            os.close(fd)
        try:
            state = json.loads(raw)
            last = state["completed_at"]
            if (len(raw) > 512 or set(state) != {"version", "completed_at"}
                    or state["version"] != 1 or type(last) not in (int, float)
                    or not math.isfinite(last)):
                return True
            age = self.now() - last
            return age < 0 or age >= MAINTENANCE_INTERVAL
        except (KeyError, TypeError, ValueError, UnicodeError):
            return True  # Cache corruption schedules maintenance, never deletion permission.

    def _mark_maintenance(self) -> None:
        name = ".maintenance-" + str(uuid.uuid4()) + ".tmp"
        fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                     0o600, dir_fd=self.directory)
        try:
            data = _json({"version": 1, "completed_at": self.now()})
            view = memoryview(data)
            while view:
                size = os.write(fd, view)
                if size <= 0:
                    raise ArchiveError("archive-short-write")
                view = view[size:]
            os.fsync(fd)
            os.replace(name, MAINTENANCE_NAME, src_dir_fd=self.directory,
                       dst_dir_fd=self.directory)
        finally:
            os.close(fd)
            try:
                os.unlink(name, dir_fd=self.directory)
            except FileNotFoundError:
                pass

    def _expired_closed(self, fd: int, info: os.stat_result, name: str) -> bool:
        if info.st_size == 0:
            return False
        os.lseek(fd, max(0, info.st_size - 65536), os.SEEK_SET)
        tail = os.read(fd, 65536)
        if not tail.endswith(b"\n"):
            return False
        try:
            row = json.loads(tail.splitlines()[-1])
            body = row["record"]
            stamp = datetime.fromisoformat(body["timestamp"])
            return (set(row) == {"record", "sha256"} and body["version"] == 1
                    and body["kind"] == "closed" and body["run_id"] + ".jsonl" == name
                    and stamp.tzinfo is not None
                    and hashlib.sha256(_json(body)).hexdigest() == row["sha256"]
                    and self.now() - stamp.timestamp() > RETENTION_DAYS * 86400)
        except (KeyError, TypeError, ValueError, UnicodeError):
            return False

    def _intact_closed(self, fd: int, info: os.stat_result, name: str) -> bool:
        """Validate every bounded record before deletion; a good footer is insufficient."""
        if not 0 < info.st_size <= MAX_RUN_BYTES:
            return False
        os.lseek(fd, 0, os.SEEK_SET)
        with os.fdopen(os.dup(fd), "rb") as stream:
            sequence = 0
            closed = False
            while line := stream.readline(MAX_RECORD_BYTES + 1):
                sequence += 1
                if (closed or sequence > 256 or len(line) > MAX_RECORD_BYTES
                        or not line.endswith(b"\n")):
                    return False
                try:
                    row = json.loads(line)
                    body = row["record"]
                    if (set(row) != {"record", "sha256"}
                            or set(body) != {"version", "run_id", "sequence", "timestamp", "kind", "data"}
                            or type(body["version"]) is not int or body["version"] != 1
                            or body["run_id"] + ".jsonl" != name
                            or type(body["sequence"]) is not int or body["sequence"] != sequence
                            or body["kind"] not in KINDS or type(body["data"]) is not dict
                            or datetime.fromisoformat(body["timestamp"]).tzinfo is None
                            or hashlib.sha256(_json(body)).hexdigest() != row["sha256"]):
                        return False
                    closed = body["kind"] == "closed"
                except (KeyError, TypeError, ValueError, UnicodeError):
                    return False
        return closed

    def _usage(self, *, prune: bool = False) -> tuple[int, int]:
        # Called once per new writer, NEVER per record. Metadata-only quota scan;
        # bounded footer reads are needed only during a due expiry pass.
        names = os.listdir(self.directory)
        if len(names) > MAX_JOURNALS + 64:
            raise ArchiveError("archive-root-entry-bound")
        count = charged = deleted = 0
        deferred = False
        for name in names:
            if JOURNAL_NAME.fullmatch(name) is None:
                continue
            info = os.stat(name, dir_fd=self.directory, follow_symlinks=False)
            if not _private_file(info):
                raise ArchiveError("archive-journal-not-private")
            if prune and name != self.name:
                if deleted >= MAX_EXPIRY_DELETIONS:
                    deferred = True
                else:
                    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                 dir_fd=self.directory)
                    try:
                        opened = os.fstat(fd)
                        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                            raise ArchiveError("archive-journal-changed")
                        if (self._expired_closed(fd, opened, name)
                                and self._intact_closed(fd, opened, name)):
                            current = os.stat(name, dir_fd=self.directory, follow_symlinks=False)
                            if (current.st_dev, current.st_ino, current.st_size) != (
                                    opened.st_dev, opened.st_ino, opened.st_size):
                                raise ArchiveError("archive-journal-changed")
                            os.unlink(name, dir_fd=self.directory)
                            deleted += 1
                            continue
                    finally:
                        os.close(fd)
            count += 1
            # Only a closed writer changes its file to 0400 after fsync.
            # Crashed/active/legacy writable journals retain the full reservation.
            charged += info.st_size if stat.S_IMODE(info.st_mode) == 0o400 else max(info.st_size, MAX_RUN_BYTES)
        if prune and not deferred:
            self._mark_maintenance()
        return count, charged

    def append(self, kind: str, data: dict) -> dict:
        if kind not in KINDS or type(data) is not dict or self.closed or self.fd is None:
            raise ArchiveError("invalid-archive-record")
        stamp = datetime.fromtimestamp(self.now(), timezone.utc).isoformat(timespec="milliseconds")
        with self._thread_lock:
            if self.closed or self.fd is None:
                raise ArchiveError("invalid-archive-record")
            body = {"version": 1, "run_id": self.run_id, "sequence": self.sequence + 1,
                    "timestamp": stamp, "kind": kind, "data": data}
            digest = hashlib.sha256(_json(body)).hexdigest()
            line = _json({"record": body, "sha256": digest}) + b"\n"
            if len(line) > MAX_RECORD_BYTES:
                raise ArchiveError("archive-record-too-large")
            info = os.fstat(self.fd)
            current = os.stat(self.name, dir_fd=self.directory, follow_symlinks=False)
            if (not _private_file(info) or stat.S_IMODE(info.st_mode) != 0o600
                    or (info.st_dev, info.st_ino, info.st_size) != (
                        current.st_dev, current.st_ino, self.bytes_written)):
                raise ArchiveError("archive-journal-changed")
            if self.sequence >= 256 or info.st_size + len(line) > MAX_RUN_BYTES:
                raise ArchiveError("archive-run-quota")
            offset = info.st_size
            view = memoryview(line)
            while view:
                n = os.write(self.fd, view)
                if n <= 0:
                    raise ArchiveError("archive-short-write")
                view = view[n:]
            # Preserve raw outcomes and closure durably. Intermediate metadata is
            # written normally and included in the next flush, not an fsync each.
            if kind in ("started", "native-observation", "closed", "request-packet"):
                os.fsync(self.fd)
            self.sequence += 1
            self.bytes_written += len(line)
            self.closed = kind == "closed"
            if self.closed:
                os.fchmod(self.fd, 0o400)
                os.fsync(self.fd)
            return {"path": str(self.root / self.name), "offset": offset,
                    "bytes": len(line), "sha256": digest,
                    "raw_sha256": hashlib.sha256(line).hexdigest()}

    def release(self) -> None:
        """Close descriptors only; never invent a completed-run marker."""
        for name in ("fd", "lock_fd", "directory"):
            fd = getattr(self, name, None)
            if fd is not None:
                os.close(fd)
                setattr(self, name, None)
