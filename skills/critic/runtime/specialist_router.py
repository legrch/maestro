"""Pure rule-based Specialist lens selection; no Git I/O, skill loads or agents.

The Host must verify the exact changed-path and semantic-risk evidence against
the frozen Git target before using the returned task in the existing planner.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from .core import MAX_REVIEW_LENSES, ContractError

_RULE_NAME = re.compile(r"[a-z][a-z0-9-]{0,63}\Z")
_SIGNAL = _RULE_NAME
_LENS = _RULE_NAME
_CHECKLIST = re.compile(r"skills/[a-z][a-z0-9-]*/(?:[a-z0-9-]+/)*[A-Za-z0-9][A-Za-z0-9._-]*\.md\Z")
_PATTERN = re.compile(r"[A-Za-z0-9._/*?@+\-]{1,200}\Z")
MAX_RULES = 24


@lru_cache(maxsize=None)
def glob_regex(pattern: str) -> re.Pattern:
    """Compile a slash-aware glob: `**` spans zero or more directories; `*`
    and `?` never cross `/`; every other character is literal."""
    pieces = pattern.split("/")
    regex, consumed = "", True
    for index, piece in enumerate(pieces):
        if not consumed:
            regex += "/"
        if piece == "**":
            regex += r"(?:[^/]+/)*"
            if index + 1 == len(pieces):
                regex += r"[^/]+"
            # The directory repetition already carries its trailing slash.
            # Adding another one before the following segment breaks a/**/b.
            consumed = True
        else:
            regex += "".join(r"[^/]*" if ch == "*" else r"[^/]" if ch == "?" else re.escape(ch)
                             for ch in piece)
            consumed = False
    return re.compile(regex + r"\Z")


class SpecialistRouterError(ContractError):
    """Stable validation codes; never print arbitrary path or prompt payloads."""


def ensure(ok: bool, code: str) -> None:
    if not ok:
        raise SpecialistRouterError(code)


def safe_relative_path(path, *, pattern=False) -> bool:
    if type(path) is not str or len(path.encode("utf-8", "surrogatepass")) > 240:
        return False
    if path.startswith(("/", "./")) or "\\" in path:
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        return False
    pieces = path.split("/")
    if any(part in ("", ".", "..", ".git") for part in pieces):
        return False
    if pattern:
        # Config-authored patterns stay on a conservative ASCII charset, so a
        # hostile policy file cannot smuggle regex, shell or unicode syntax.
        return _PATTERN.fullmatch(path) is not None
    # Concrete Git paths accept any printable name (brackets, spaces, unicode);
    # only glob metacharacters stay reserved so evidence cannot impersonate a
    # pattern.
    return not any("*" in part or "?" in part for part in pieces)


@dataclass(frozen=True)
class SpecialistRule:
    name: str
    paths: tuple[str, ...]
    semantic_signals: tuple[str, ...]
    lenses: tuple[str, ...]
    checklists: tuple[str, ...]


@dataclass(frozen=True)
class SpecialistRouter:
    rules: tuple[SpecialistRule, ...]

    @classmethod
    def load(cls, value: dict, *, allowed_lenses: set[str]) -> "SpecialistRouter":
        ensure(type(value) is dict and set(value) == {"schema", "rules"}, "invalid-router-fields")
        ensure(type(value["schema"]) is int and value["schema"] == 1, "unsupported-router-schema")
        rows = value["rules"]
        ensure(type(rows) is list and len(rows) <= MAX_RULES, "invalid-router-rule-count")
        names = set()
        rules = []
        for entry in rows:
            ensure(type(entry) is dict and set(entry) ==
                   {"name", "paths", "semantic_signals", "lenses", "checklists"},
                   "invalid-router-rule-fields")
            name = entry["name"]
            ensure(type(name) is str and _RULE_NAME.fullmatch(name) is not None,
                   "invalid-router-rule-name")
            ensure(name not in names, "duplicate-router-rule")
            names.add(name)
            paths, signals, lenses, checklists = (
                entry["paths"], entry["semantic_signals"], entry["lenses"], entry["checklists"]
            )
            ensure(type(paths) is list and len(paths) <= 12
                   and all(safe_relative_path(v, pattern=True) for v in paths)
                   and len(set(paths)) == len(paths), "invalid-router-patterns")
            ensure(type(signals) is list and len(signals) <= 12
                   and all(type(v) is str and _SIGNAL.fullmatch(v) is not None for v in signals)
                   and len(set(signals)) == len(signals), "invalid-router-signals")
            ensure(bool(paths or signals), "router-rule-without-trigger")
            ensure(type(lenses) is list and 0 < len(lenses) <= 8
                   and all(type(v) is str and v in allowed_lenses for v in lenses)
                   and len(set(lenses)) == len(lenses), "invalid-router-lenses")
            ensure(type(checklists) is list and len(checklists) <= 8
                   and all(type(v) is str and _CHECKLIST.fullmatch(v) is not None
                           and all(part not in (".", "..") for part in v.split("/"))
                           for v in checklists)
                   and len(set(checklists)) == len(checklists), "invalid-router-checklists")
            rules.append(SpecialistRule(name, tuple(paths), tuple(signals),
                                        tuple(lenses), tuple(checklists)))
        return cls(tuple(rules))


@dataclass(frozen=True)
class SpecialistRouting:
    """Derived choices; checklist names are references, not loaded instructions."""

    lenses: tuple[str, ...]
    matched_rules: tuple[str, ...]
    checklist_refs: tuple[str, ...]


def route_lenses(router: SpecialistRouter, explicit_lenses: tuple[str, ...], *,
                 changed_paths: tuple[str, ...] | None = None,
                 semantic_signals: tuple[str, ...] | None = None
                 ) -> SpecialistRouting:
    ensure(isinstance(router, SpecialistRouter), "invalid-router")
    ensure(type(explicit_lenses) is tuple and
           all(type(v) is str and _LENS.fullmatch(v) for v in explicit_lenses)
           and len(set(explicit_lenses)) == len(explicit_lenses), "invalid-explicit-lenses")
    ensure(changed_paths is None or (type(changed_paths) is tuple
           and all(safe_relative_path(path) for path in changed_paths)
           and len(set(changed_paths)) == len(changed_paths)), "invalid-changed-paths")
    ensure(semantic_signals is None or (type(semantic_signals) is tuple and len(semantic_signals) <= 32
           and all(type(v) is str and _SIGNAL.fullmatch(v) for v in semantic_signals)
           and len(set(semantic_signals)) == len(semantic_signals)), "invalid-semantic-signals")
    # Omitted evidence is indistinguishable from a forgotten Git diff, so every
    # armed channel must be supplied explicitly; () attests a confirmed-empty
    # set and never a forgotten call.
    ensure(not any(rule.paths for rule in router.rules) or changed_paths is not None,
           "missing-path-evidence")
    ensure(not any(rule.semantic_signals for rule in router.rules) or semantic_signals is not None,
           "missing-semantic-evidence")
    paths = changed_paths or ()
    signals = semantic_signals or ()
    selected = list(explicit_lenses)
    matched, references = [], []
    for rule in router.rules:
        path_match = any(glob_regex(pattern).fullmatch(path) is not None
                         for path in paths for pattern in rule.paths)
        semantic_match = bool(set(rule.semantic_signals).intersection(signals))
        if not (path_match or semantic_match):
            continue
        matched.append(rule.name)
        for lens in rule.lenses:
            if lens not in selected:
                selected.append(lens)
        for path in rule.checklists:
            if path not in references:
                references.append(path)
    ensure(len(selected) <= MAX_REVIEW_LENSES, "too-many-effective-lenses")
    return SpecialistRouting(tuple(selected), tuple(matched), tuple(references))
