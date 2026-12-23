"""Repository display label derived from Git's common directory.

Same rules as Maestro's ledger alias: a short, non-opaque name of the
repository (not the checkout folder), with `unlabeled` when it cannot be named.
No import of Maestro code; this keeps Critic standalone.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:+-]{0,79}$")
UUID_LABEL = re.compile(
    r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
OPAQUE_LABEL = re.compile(r"^[A-Za-z0-9_-]{32,}$")
UNLABELED = "unlabeled"
TIMEOUT_SECONDS = 10


def _valid(value: str) -> bool:
    return bool(LABEL.fullmatch(value)) and not UUID_LABEL.fullmatch(value) and not OPAQUE_LABEL.fullmatch(value)


def repo_label(path: str | Path) -> str:
    cwd = Path(path)
    try:
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        result = subprocess.run(
            ["git", "-C", os.fspath(cwd), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=TIMEOUT_SECONDS, env=env, check=False)
        if result.returncode != 0:
            raise OSError("git could not name the repository")
        raw = result.stdout.strip()
        if not raw:
            raise ValueError("empty git common directory")
        common = Path(os.fsdecode(raw))
        if not common.is_absolute():
            raise ValueError("git common directory is not absolute")
        candidate = (common.parent.name if common.name == ".git"
                     else common.name.removesuffix(".git"))
    except (OSError, UnicodeError, ValueError, subprocess.SubprocessError):
        candidate = cwd.name
    return candidate if _valid(candidate) else UNLABELED
