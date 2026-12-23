"""The owner's review mode: one optional key of the `critic` table in the account file `~/.spine/config.toml`.
No provider calls.

    schema = 1
    [critic]
    mode = {claude = "lean", codex = "balanced"}   # one depth per family
    #mode = "balanced"                              # or one word for both: balanced | lean

`mode = "balanced"` runs the blind second review (and its rechecks at R4) and the Frontier (Astra at R3 and R4). `mode =
"lean"` skips the blind second review and the Codex Frontier: Strong (Sol) stands in wherever the tables name the
Codex Frontier. A Claude-family Frontier (Opus High as the ladder's own Frontier, as with `reviewers = "claude"`) is never
swapped, so under lean it still runs. The two depths are the family vocabulary of the run output, telemetry and
`critic.py budget`: the Claude mode (the blind second review) and the Codex mode (Frontier), each lean or balanced. A word sets both; a
table `{claude = ..., codex = ...}` sets each, and a family it leaves out is balanced. So `{claude = "lean"}` saves
the blind second review and keeps the Codex Frontier. The key is optional; nothing set means balanced.

The path comes from the real account home (`pwd.getpwuid(os.getuid()).pw_dir`) and never reads HOME,
SPINE_CONFIG_HOME, XDG_CONFIG_HOME or any other environment variable, so a task environment cannot point
a review at another root. Only this one file decides the modes: the settings resolver (scripts/spine_config.py)
refuses this key in a task config, removes it unread from every personal file, and so the resolver's
snapshots, digests and fingerprints do not know it. In every other layer `critic.mode` is still a review
recipe name; in the personal file `critic.mode` is only the depth and `critic.reviewers` is the recipe (the resolver
renames it to `critic.mode`, at the same position). This module
reads `critic.mode` and checks the key names of the `critic` tables; it never writes: the owner edits the file
by hand.

Threat model (owner decision, 2026-12-06): the owner's local account is trusted. The file guards
against a task or worktree layer choosing the mode, not against someone with write access to the
account's files; symlinks, ownership and ACLs are deliberately not policed.

An absent file or an absent key means `balanced`. A file that is present must be strict TOML with `schema` the
integer 1, and `critic.mode` must be valid, or the review stops (`review settings unusable`), never falling back.
So must the key names: `[critic]` knows `reviewers`, `mode`, `ladder` and the Critic role names, `[hosts.<host>.critic]`
the same without `mode` (the depth is file-wide), and any other key (a typo such as `fable = true`) is refused
instead of silently leaving the mode as it was. The retired `[review]` table is refused with the key to use instead, and any
`critic.mode` other than `balanced` or `lean` (a recipe name included) is refused with fixed text that points to
`critic.reviewers` and never repeats the value. The rest of the file is the settings resolver's
business and is not validated here. The resolver never validates
this key at all (a typo there must not block a run below R3); only this reader does, and only the callers at R3 and
R4 call it. Tests inject a home directory by patching `home_dir`, never through the environment.

The file was `config.json` until 2026-12-07. A `config.json` beside no `config.toml` is an unmigrated file: the
review stops (`review settings unusable`, migrate it). Beside a `config.toml` it is ignored, and `legacy_warning` says so.
Reading TOML needs Python 3.11 or newer (`tomllib`); an older interpreter stops the review with that reason.
"""
from __future__ import annotations

import os
from pathlib import Path
import pwd
import re
import stat

from .core import ContractError

MODES = ("lean", "balanced")
CLAUDE = "claude"
CODEX = "codex"
FAMILIES = (CLAUDE, CODEX)
FALLBACK = "balanced"
SECTION = "critic"
MODE_KEY = "mode"
# The `critic` table keys the account file may carry: the shorthand, the mode and the resolver's Critic role rows.
# Kept equal to scripts/spine_config.py ROLES by a test.
ROLE_KEYS = ("general", "specialist", "strong", "frontier", "advisor", "verifier")
CRITIC_KEYS = ("reviewers", MODE_KEY, "ladder", *ROLE_KEYS)
HOST_CRITIC_KEYS = ("reviewers", "ladder", *ROLE_KEYS)
RETIRED_SECTION = "review"
SCHEMA = 1
LEGACY_NAME = "review-mode.json"
NAME = "config.toml"
RETIRED_NAME = "config.json"
DIRECTORY = ".spine"
UNUSABLE = "review settings unusable"
MAX_BYTES = 131072  # The settings resolver's own bound for a configuration file.
SAFE_NAME = re.compile(r"[A-Za-z0-9_-]{1,32}")


def home_dir() -> Path:
    """The real account home from the user database; the environment is never consulted."""
    try:
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        raise ContractError(f"{UNUSABLE}: the current uid has no account entry") from None
    if not home.is_absolute():
        # An empty or relative account home would resolve against the working directory, a task worktree.
        raise ContractError(f"{UNUSABLE}: the account home {str(home)!r} is not an absolute path")
    return home


def path() -> Path:
    return home_dir() / DIRECTORY / NAME


def _name(text) -> str:
    """A key or host name from the file, quotable only when it is a short plain identifier. The file is data: a
    multiline or odd value is never copied into a diagnostic (budget output, run reports, warnings), so the message
    is fixed text plus, at most, a name that cannot carry a line break, a quote or markup."""
    return text if type(text) is str and SAFE_NAME.fullmatch(text) else ""


def _unusable(file: Path, why: str) -> ContractError:
    return ContractError(f"{UNUSABLE} ({file}): {why}")


def _read_bytes(file: Path) -> bytes | None:
    try:
        fd = os.open(file, os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _unusable(file, f"unreadable: {exc.strerror or exc}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _unusable(file, "is not a regular file")
        with os.fdopen(os.dup(fd), "rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    except OSError as exc:
        raise _unusable(file, f"unreadable: {exc.strerror or exc}") from None
    finally:
        os.close(fd)
    if len(raw) > MAX_BYTES:
        raise _unusable(file, "is too large")
    return raw


def _known_keys(file: Path, where: str, table: dict, allowed=CRITIC_KEYS) -> None:
    """Only the keys a critic table knows: a misspelled key must never leave the mode unchanged. The message is fixed:
    it names the table and the allowed keys, and the offending key only when it is a plain short name."""
    for key in table:
        if key == MODE_KEY and key not in allowed:
            raise _unusable(file, f"{where}.{MODE_KEY}: review depth is file-wide; use [{SECTION}] mode, or reviewers for the recipe")
        if key not in allowed:
            shown = _name(key)
            raise _unusable(file, f"an unknown key in [{where}]{f' ({shown})' if shown else ''}; allowed: {', '.join(allowed)}")


def _parse(raw: bytes, file: Path) -> dict:
    try:
        import tomllib
    except ImportError:
        raise _unusable(file, "is TOML and needs Python 3.11 or newer (tomllib)") from None
    try:
        # ValueError covers TOMLDecodeError and the interpreter's integer-digit limit.
        value = tomllib.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise _unusable(file, "is not valid TOML") from None
    # The same settings-format gate the resolver applies: a file of another or no schema is not a settings file
    # this reader understands, so its review keys are never believed.
    if type(value.get("schema")) is not int or value["schema"] != SCHEMA:
        raise _unusable(file, f"schema must be the integer {SCHEMA}")
    if RETIRED_SECTION in value:
        raise _unusable(file, "the [review] table is retired: set critic.mode = \"balanced\" or \"lean\" in its place")
    hosts = value.get("hosts")
    if type(hosts) is dict:
        for name, row in hosts.items():
            nested = row.get(SECTION) if type(row) is dict else None
            if nested is not None:
                where = f"hosts.{_name(name) or '<host>'}.{SECTION}"
                if type(nested) is not dict:
                    raise _unusable(file, f"{where} is not a table")
                _known_keys(file, where, nested, HOST_CRITIC_KEYS)
    if SECTION not in value:
        return {}
    section = value[SECTION]
    if type(section) is not dict:
        raise _unusable(file, f"{SECTION} is not a table")
    _known_keys(file, SECTION, section)
    found = {}
    if MODE_KEY in section:
        mode = section[MODE_KEY]
        if type(mode) is str and mode in MODES:
            found[MODE_KEY] = (mode, mode)
        elif type(mode) is dict:
            # One depth per family: {claude = "lean", codex = "balanced"}. A family left out is balanced.
            for key, depth in mode.items():
                if key not in FAMILIES:
                    shown = _name(key)
                    raise _unusable(file, f"an unknown family in {SECTION}.{MODE_KEY}{f' ({shown})' if shown else ''}; allowed: {', '.join(FAMILIES)}")
                if type(depth) is not str or depth not in MODES:
                    raise _unusable(file, f'{SECTION}.{MODE_KEY}.{key} must be exactly "balanced" or "lean" (lowercase)')
            found[MODE_KEY] = (mode.get(CLAUDE, FALLBACK), mode.get(CODEX, FALLBACK))
        else:
            # The value is never echoed: a recipe name, a typo and a multiline string all get the same fixed text.
            raise _unusable(file, f'{SECTION}.{MODE_KEY} must be exactly "balanced" or "lean" (lowercase); to choose a recipe use {SECTION}.reviewers')
    return found


def read() -> dict | None:
    """The review key the file sets (`mode` as a (Claude, Codex) pair, which may be absent), None when the file is absent; a bad file or key
    raises."""
    file = path()
    raw = _read_bytes(file)
    if raw is None:
        retired = file.with_name(RETIRED_NAME)
        if os.path.lexists(retired):
            raise _unusable(file, f"is missing but {retired} exists: migrate ~/{DIRECTORY}/{RETIRED_NAME} to ~/{DIRECTORY}/{NAME}")
        return None
    return _parse(raw, file)


def modes() -> tuple[str, str, str]:
    """(Claude mode, Codex mode, source): `critic.mode` per family, balanced when absent."""
    file = path()
    found = read()
    if found is None:
        return FALLBACK, FALLBACK, f"default: {FALLBACK} ({file} absent)"
    claude, codex = found.get(MODE_KEY, (FALLBACK, FALLBACK))
    return claude, codex, f"{file} ({SECTION})"


def claude_mode() -> tuple[str, str]:
    """(mode, source): the section's Claude mode, or balanced when the file or the key is absent."""
    claude, _, source = modes()
    return claude, source


def codex_mode() -> tuple[str, str]:
    """(mode, source): the section's Codex mode, or balanced when the file or the key is absent."""
    _, codex, source = modes()
    return codex, source


def legacy_warning() -> str | None:
    """Notes on the retired files: `~/.spine/review-mode.json` and a `config.json` beside the current file are no
    longer read. No migration."""
    notes = []
    try:
        base = home_dir() / DIRECTORY
        if os.path.lexists(base / LEGACY_NAME):
            notes.append(f"{base / LEGACY_NAME} is no longer read; move its modes to critic.mode in {NAME} (~/{DIRECTORY}/{NAME})")
        if os.path.lexists(base / RETIRED_NAME) and os.path.lexists(base / NAME):
            notes.append(f"{base / RETIRED_NAME} is ignored; only {NAME} is read")
    except (ContractError, OSError):
        return None
    return "; ".join(notes) or None
