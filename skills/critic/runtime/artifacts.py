"""Exact document/decision identities without copying or persisting artifacts."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import time

from .core import ArtifactTarget, ContractError, require

MAX_BYTES = 16 * 1024 * 1024


def _identity(info: os.stat_result) -> tuple:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def read(path: str, *, deadline: float | None = None, max_bytes: int | None = None) -> bytes:
    limit = MAX_BYTES if max_bytes is None else max_bytes
    require(type(limit) is int and 0 <= limit <= MAX_BYTES, "invalid artifact acquisition limit")
    def in_time() -> None:
        require(deadline is None or time.monotonic() < deadline, "artifact read deadline exhausted")
    in_time()
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_size <= limit,
                "artifact must be a bounded regular file")
        chunks = []
        total = 0
        while True:
            in_time()
            chunk = os.read(fd, min(65536, limit + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            require(total <= limit, "artifact exceeds size limit")
            chunks.append(chunk)
        after = os.fstat(fd)
        current = os.stat(path, follow_symlinks=False)
        require(_identity(before) == _identity(after) == _identity(current)
                and stat.S_ISREG(current.st_mode) and total == before.st_size,
                "artifact changed during acquisition")
        return b"".join(chunks)
    except OSError as exc:
        raise ContractError("artifact read unavailable") from exc
    finally:
        if fd is not None:
            os.close(fd)


def resolve(path: str) -> ArtifactTarget:
    selected = Path(path).expanduser().absolute()
    require(not selected.is_symlink(), "artifact symlinks are not review targets")
    try:
        resolved = selected.resolve(strict=True)
    except OSError as exc:
        raise ContractError("artifact path unavailable") from exc
    data = read(str(resolved))
    return ArtifactTarget(str(resolved.parent), str(resolved), hashlib.sha256(data).hexdigest(), len(data))


def verify(target: ArtifactTarget, *, deadline: float | None = None, max_bytes: int | None = None) -> bytes:
    path = Path(target.path)
    require(str(path.parent.resolve()) == target.repo and str(path.absolute()) == target.path,
            "artifact directory does not match target")
    data = read(target.path, deadline=deadline, **({"max_bytes": max_bytes} if max_bytes is not None else {}))
    require(len(data) == target.size_bytes and hashlib.sha256(data).hexdigest() == target.sha256,
            "artifact content changed")
    return data
