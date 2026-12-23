"""Read only the original Darwin bridge group, bound to a captured birth identity.

No PID adoption, process-wide scan, signal delivery, state file or daemon. This
does not recover an exit code or any reviewer result. Missing/denied evidence
stays unknown. The existing DarwinGroup owns complete zombie-group snapshots.
"""
from __future__ import annotations

import ctypes
import errno
import os
import sys

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

from .process_group import DarwinGroup, SZOMB

REVISION = "darwin-startup-group-v1"


class _BSDInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "flags", "status", "xstatus", "pid", "ppid", "uid", "gid", "ruid",
        "rgid", "svuid", "svgid", "reserved",
    )] + [("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32)] + [
        (name, ctypes.c_uint32) for name in ("nfiles", "pgid", "pjobc", "tdev", "tpgid")
    ] + [("nice", ctypes.c_int32), ("start_sec", ctypes.c_uint64), ("start_usec", ctypes.c_uint64)]


def validate(identity: object) -> dict:
    require(type(identity) is dict and set(identity) == {"revision", "pid", "start_sec", "start_usec"},
            "invalid startup process identity")
    require(identity["revision"] == REVISION and type(identity["pid"]) is int
            and 1 < identity["pid"] <= 2147483647
            and type(identity["start_sec"]) is int and 0 < identity["start_sec"] < 2**53
            and type(identity["start_usec"]) is int and 0 <= identity["start_usec"] < 1000000,
            "invalid startup process identity")
    return identity


class StartupGroup(DarwinGroup):
    def birth(self, pid: int) -> _BSDInfo:
        if ctypes.sizeof(_BSDInfo) != 136:
            raise OSError(errno.ENOTSUP, "unsupported startup metadata ABI")
        info = _BSDInfo()
        ctypes.set_errno(0)
        size = self.lib.proc_pidinfo(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info))
        if size != ctypes.sizeof(info):
            raise OSError(ctypes.get_errno() or errno.EPROTO, "startup metadata unavailable")
        if info.pid != pid or info.status not in (1, 2, 3, 4, 5):
            raise OSError(errno.EPROTO, "invalid startup metadata")
        return info


def _identity(info: _BSDInfo) -> dict:
    return {"revision": REVISION, "pid": info.pid, "start_sec": info.start_sec, "start_usec": info.start_usec}


def capture(*, observer_factory=None) -> dict | None:
    """Called by the server itself before readiness, only for its own group."""
    if sys.platform != "darwin" or os.getpid() != os.getpgrp():
        return None
    try:
        info = (observer_factory or StartupGroup)().birth(os.getpid())
        return validate(_identity(info)) if info.pgid == info.pid else None
    except (OSError, ValueError, AttributeError):
        return None



def capture_child(pid: int, *, observer=None) -> dict | None:
    """Capture only the just-created direct Popen child's reserved group.

    Call before any reap. This function cannot adopt an arbitrary later PID.
    A failed metadata read remains unavailable and does not change execution.
    """
    if sys.platform != 'darwin' or type(pid) is not int or pid <= 1:
        return None
    try:
        info = (observer or StartupGroup()).birth(pid)
        if info.ppid != os.getpid() or info.pgid != pid:
            return None
        return validate(_identity(info))
    except (OSError, ValueError, AttributeError):
        return None


def observe(identity: object, *, observer=None, group_probe=None) -> dict:
    identity = validate(identity)
    reply = {"identity": identity, "provider_calls": 0, "cleanup_complete": False, "status": "unknown"}
    if sys.platform != "darwin":
        return {**reply, "reason": "unsupported-host"}
    try:
        probe = observer or StartupGroup()
        try:
            before = probe.birth(identity["pid"])
        except OSError as error:
            if error.errno != errno.ESRCH:
                raise
            before = None
        if before is not None and _identity(before) == identity:
            if before.pgid != identity["pid"]:
                return {**reply, "reason": "original-group-changed"}
            if before.status != SZOMB:
                return {**reply, "status": "alive", "reason": "same-start-identity"}
            # The birth identity brackets the existing complete group proof.
            probe.parent_pid = lambda: before.ppid
            if probe.quiescent(identity["pid"]) and _identity(probe.birth(identity["pid"])) == identity:
                return {**reply, "status": "retired", "cleanup_complete": True, "reason": "original-group-quiescent"}
            return {**reply, "reason": "original-group-not-retired"}
        # A missing/reused PID is not cleanup proof. ESRCH from signal 0 on
        # this exact formerly isolated group is the separate empty-group proof.
        try:
            (group_probe or os.killpg)(identity["pid"], 0)
        except OSError as error:
            if error.errno == errno.ESRCH:
                return {**reply, "status": "retired", "cleanup_complete": True, "reason": "original-group-absent"}
            raise
        return {**reply, "reason": "original-group-not-retired"}
    except (OSError, ValueError, AttributeError):
        return {**reply, "reason": "inspection-unavailable"}
