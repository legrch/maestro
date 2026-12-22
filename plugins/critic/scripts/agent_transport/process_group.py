"""Shared macOS and Linux proof that an owned, unreaped process group is quiescent.

XNU's killpg1 excludes zombies and returns EPERM when its existing group has no
signalable members. EPERM alone therefore proves neither denial nor completion.
Only a complete, twice-checked group snapshot can establish quiescence. On Darwin no
signal, process-table-wide query, command line, environment or credential is read here.

ABI and behavior: apple-oss-distributions/xnu, commit
f6217f891ac0bb64f3d375211650a4c1ff8ca1ea:
bsd/kern/kern_sig.c (killpg1), bsd/kern/proc_info.c (proc_listpids/proc_pidinfo),
bsd/sys/proc_info.h (PROC_PGRP_ONLY, PROC_PIDT_SHORTBSDINFO, proc_bsdshortinfo).
See skills/critic/references/darwin-process-group-contract.md for the source-to-ABI mapping
and the boundary of this pinned contract.

Linux has no group-only listing call, so LinuxGroup reads /proc/<pid>/stat for every
visible PID and keeps only the PID, state, PPID, PGID and thread count. It never reads
a command line, environment, status file or credential and sends no signal. See
skills/critic/references/linux-process-group-contract.md.
"""
from __future__ import annotations

import ctypes
import errno
import os
import sys
from typing import Callable


PROC_PGRP_ONLY = 2
PROC_PIDT_SHORTBSDINFO = 13
SZOMB = 5
MAX_MEMBERS = 4096


class _BSDShortInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("pid", "ppid", "pgid", "status")] + [
        ("comm", ctypes.c_char * 16),
    ] + [(name, ctypes.c_uint32) for name in (
        "flags", "uid", "gid", "ruid", "rgid", "svuid", "svgid", "reserved",
    )]


class DarwinGroup:
    """Inspect only a direct child's reserved process group; never adopt a PID.

    The caller must keep its Popen leader unreaped throughout this observation.
    A True result means every listed member is a zombie and the second complete
    listing contains no unexamined member. False means a live member was seen.
    Any denial, missing leader, truncation, ABI mismatch or race raises OSError.
    """

    def __init__(self, library=None, *, parent_pid: Callable[[], int] = os.getpid):
        self.lib = library if library is not None else ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        self.parent_pid = parent_pid
        self.lib.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        self.lib.proc_listpids.restype = ctypes.c_int
        self.lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        self.lib.proc_pidinfo.restype = ctypes.c_int
        if ctypes.sizeof(_BSDShortInfo) != 64:
            raise OSError(errno.ENOTSUP, "unsupported process metadata ABI")

    def _members(self, pgid: int) -> frozenset[int]:
        # One spare slot detects a full/truncated result without a global count.
        buffer = (ctypes.c_int * (MAX_MEMBERS + 1))()
        capacity = ctypes.sizeof(buffer)
        ctypes.set_errno(0)
        size = self.lib.proc_listpids(PROC_PGRP_ONLY, pgid, buffer, capacity)
        error = ctypes.get_errno()
        if size <= 0:
            raise OSError(error or errno.ESRCH, "owned process group is not observable")
        if size >= capacity or size % ctypes.sizeof(ctypes.c_int):
            raise OSError(errno.EOVERFLOW, "incomplete process group snapshot")
        members = tuple(buffer[:size // ctypes.sizeof(ctypes.c_int)])
        if any(pid <= 1 for pid in members) or len(set(members)) != len(members):
            raise OSError(errno.EPROTO, "invalid process group snapshot")
        if pgid not in members:
            raise OSError(errno.ECHILD, "unreaped group leader not observed")
        return frozenset(members)

    def _info(self, pid: int) -> _BSDShortInfo:
        info = _BSDShortInfo()
        ctypes.set_errno(0)
        # Nonzero arg explicitly includes zombies in this metadata flavor.
        size = self.lib.proc_pidinfo(pid, PROC_PIDT_SHORTBSDINFO, 1,
                                     ctypes.byref(info), ctypes.sizeof(info))
        error = ctypes.get_errno()
        if size != ctypes.sizeof(info):
            raise OSError(error or errno.EPROTO, "process metadata unavailable")
        if info.pid != pid or info.status not in (1, 2, 3, 4, 5):
            raise OSError(errno.EPROTO, "invalid process metadata")
        return info

    def quiescent(self, pgid: int) -> bool:
        if type(pgid) is not int or pgid <= 1:
            raise OSError(errno.EINVAL, "invalid owned process group")
        first = self._members(pgid)
        # Validate ownership before examining any other group's member.
        leader = self._info(pgid)
        if leader.ppid != self.parent_pid() or leader.pgid != pgid:
            raise OSError(errno.ECHILD, "process group is not the caller's child")
        if leader.status != SZOMB:
            return False
        for pid in first - {pgid}:
            info = self._info(pid)
            if info.pgid != pgid:
                raise OSError(errno.ESTALE, "process left the owned group")
            if info.status != SZOMB:
                return False
        second = self._members(pgid)
        # Gone zombies are harmless. Newly observed PIDs may be live, even if
        # their parent exited between the first listing and its metadata read.
        if not second <= first:
            raise OSError(errno.EAGAIN, "process group changed during inspection")
        return True


class LinuxGroup:
    """Inspect only a direct child's reserved process group through procfs.

    The same contract as DarwinGroup: the caller keeps its Popen leader
    unreaped, so the group ID cannot be reused during the observation. True
    means two complete procfs scans saw only single-thread zombies in the group
    and the second scan saw no new member. False means a live member was seen.
    Denial, hidden processes, a foreign PID namespace, a missing leader or a
    changing group raise OSError.
    """

    def __init__(self, root: str = "/proc", *, parent_pid: Callable[[], int] = os.getpid):
        self.root = root
        self.parent_pid = parent_pid
        self._require_complete_view()

    def _require_complete_view(self) -> None:
        # hidepid=2/invisible omits other users' PIDs from the listing, and a
        # hidden member could never be proven retired. Accept only an explicit
        # proc mount at /proc whose options do not hide processes.
        # A procfs from another PID namespace would make every PID and PPID
        # comparison meaningless; require procfs to resolve "self" to us.
        if os.readlink(os.path.join(self.root, "self")) != str(os.getpid()):
            raise OSError(errno.ENOTSUP, "procfs belongs to another PID namespace")
        with open(os.path.join(self.root, "self", "mountinfo"), "rb") as handle:
            lines = handle.read().decode("utf-8", "strict").splitlines()
        mount = None
        for line in lines:
            fields = line.split(" ")
            if "-" not in fields:
                raise OSError(errno.EPROTO, "invalid mount table")
            separator = fields.index("-")
            if len(fields) < separator + 4 or separator < 6:
                raise OSError(errno.EPROTO, "invalid mount table")
            if fields[4] == "/proc":
                # The last entry is the visible mount, whatever its type.
                mount = fields[separator + 3] if fields[separator + 1] == "proc" else None
        if mount is None:
            raise OSError(errno.ENOTSUP, "procfs is not mounted at /proc")
        for option in mount.split(","):
            if option.startswith("hidepid=") and option not in ("hidepid=0", "hidepid=off"):
                raise OSError(errno.EACCES, "procfs hides processes")

    def _stat(self, pid: int) -> tuple[str, int, int, int] | None:
        """Return (state, ppid, pgid, threads), or None for a PID that is gone."""
        try:
            with open(os.path.join(self.root, str(pid), "stat"), "rb") as handle:
                raw = handle.read(4096)
        except (FileNotFoundError, ProcessLookupError):
            return None
        # The command name is parenthesised and may contain spaces or ")".
        head, closing, tail = raw.rpartition(b")")
        prefix, opening, _name = head.partition(b" (")
        fields = tail.split()
        if not closing or not opening or prefix != str(pid).encode() or len(fields) < 18:
            raise OSError(errno.EPROTO, "invalid process metadata")
        state = fields[0].decode("ascii", "strict")
        try:
            ppid, pgid, threads = int(fields[1]), int(fields[2]), int(fields[17])
        except ValueError:
            raise OSError(errno.EPROTO, "invalid process metadata") from None
        if len(state) != 1 or not state.isalpha() or ppid < 0 or pgid < 0 or threads < 0:
            raise OSError(errno.EPROTO, "invalid process metadata")
        return state, ppid, pgid, threads

    def _members(self, pgid: int) -> dict[int, tuple[str, int, int]]:
        members = {}
        for name in os.listdir(self.root):
            if not name.isdigit() or name != str(int(name)):
                continue
            pid = int(name)
            record = self._stat(pid)
            if record is None or record[2] != pgid:
                continue
            if pid <= 1 or len(members) >= MAX_MEMBERS:
                raise OSError(errno.EOVERFLOW, "incomplete process group snapshot")
            members[pid] = (record[0], record[1], record[3])
        if pgid not in members:
            raise OSError(errno.ECHILD, "unreaped group leader not observed")
        return members

    @staticmethod
    def _retired(record: tuple[str, int, int]) -> bool:
        # A thread-group leader whose own thread exited reports "Z" while its
        # other threads still run; only one remaining thread means the process
        # itself is a zombie. "X" is a zombie being released by its parent.
        state, _ppid, threads = record
        return (state == "Z" and threads == 1) or (state == "X" and threads <= 1)

    def quiescent(self, pgid: int) -> bool:
        if type(pgid) is not int or pgid <= 1:
            raise OSError(errno.EINVAL, "invalid owned process group")
        first = self._members(pgid)
        if first[pgid][1] != self.parent_pid():
            raise OSError(errno.ECHILD, "process group is not the caller's child")
        if not all(self._retired(record) for record in first.values()):
            return False
        second = self._members(pgid)
        # Gone zombies are harmless. A new PID may be live, so it is never
        # accepted on this pass; a later bounded attempt re-reads the group.
        if not second.keys() <= first.keys() or second[pgid][1] != self.parent_pid():
            raise OSError(errno.EAGAIN, "process group changed during inspection")
        if not all(self._retired(record) for record in second.values()):
            return False
        return True


def _observer_factory():
    if sys.platform == "darwin":
        return DarwinGroup
    if sys.platform.startswith("linux"):
        return LinuxGroup
    return None


def observer_available() -> bool:
    """Whether this host can construct a group observer at all.

    It says nothing about any one group; group_quiescent still decides each
    observation. Tests use it to expect proof exactly where the host has one.
    """
    factory = _observer_factory()
    if factory is None:
        return False
    try:
        factory()
    except (OSError, AttributeError, ValueError):
        return False
    return True


def group_quiescent(pgid: int) -> bool | None:
    """None is unavailable evidence, never permission to call it empty."""
    factory = _observer_factory()
    if factory is None:
        return None
    try:
        observer = factory()
        for _ in range(3):
            try:
                return observer.quiescent(pgid)
            except OSError as error:
                # A zombie may be reaped between listing and metadata read.
                # Retry only a bounded read race, never a permission denial.
                if error.errno not in (errno.ESRCH, errno.EAGAIN, errno.ESTALE):
                    return None
    except (OSError, AttributeError, ValueError):
        return None
    return None
