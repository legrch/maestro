"""Compact observational JSONL. Never a review receipt, authority or transcript.

No I/O on import. The host chooses a private directory once; payload projection
is allowlisted. Write failure is returned to the host, never an acceptance gate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import fcntl
import hashlib
import itertools
import math
from statistics import median
import os
from pathlib import Path
import re
import stat
import threading
import uuid
from typing import Any, Iterable

from .core import ContractError, FINDING_SCOPES, FINDING_TYPES, canonical, parse_json, require

EVENTS = frozenset({"run-started", "attempt-started", "attempt-finished", "run-finished", "finding-triaged", "recheck-finished", "attempt-dispatched", "attempt-cancel-requested", "finding-disposed", "finding-reconsidered", "adjudication-finished", "run-summary", "fable-step"})
STATUSES = frozenset({"running", "completed", "review-complete", "rework", "blocked", "needs-triage",
                      "unavailable", "denied", "failed", "invalid-output", "timeout", "cancelled", "outcome-unknown",
                      "skipped", "skipped-already-merged", "checkpoint-l0", "policy-pending",
                      "second-family-complete", "wave-2-complete", "repeat-wave",
                      "owner-escalation", "decision-review-required"})
REASONS = frozenset({"none", "permission", "auth", "quota", "model-unavailable", "protocol", "timeout",
                     "cancelled", "capability", "target-changed", "missing-evidence", "findings", "other",
                     "already-merged", "native-gate-closed-fable-owed"})
DISPOSITIONS = frozenset({"confirmed", "false-positive", "duplicate", "unresolved", "fixed", "fix-now", "deferred", "optional", "accept", "reject", "drop",
                          # One-round closure outcomes (finding-closure-3); the older names stay readable in old journals.
                          "refuted", "downgraded", "backlog", "invalid", "dropped", "owner", "escalate"})
LABELS = frozenset({"harness", "role", "route", "requested_model", "actual_model", "requested_effort", "actual_effort", "execution", "implementation_basis",
                    "provider", "runtime", "task_ref", "preset", "review_mode", "phase", "feature_id", "repo",
                    "verification_mode", "verification_reason", "timeout_source",
                    "claude_mode", "codex_mode", "profile", "fable_kind"})
HASHES = frozenset({"config_sha256", "policy_sha256", "plan_sha256", "target_sha256", "prompt_sha256", "template_sha256", "evidence_sha256", "implementation_sha256", "model_registry_sha256",
                    "preset_sha256", "resolved_config_sha256"})
IDS = frozenset({"run_id", "attempt_id", "finding_id", "canonical_finding_id", "recheck_of"})
NUMBERS = frozenset({"wave", "risk", "duration_ms", "input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens", "limitations_count",
                     "producer_sequence",
                     "timeout_seconds", "route_timeout_seconds", "role_timeout_seconds",
                     "issue_to_dispatch_ms", "dispatch_to_observation_ms", "drain_ms", "model_duration_ms",
                     "requests", "cost_microusd", "findings_confirmed", "findings_fix", "findings_accept",
                     "findings_false_positive", "usage_model_count",
                     "feature_pr_count", "integration_target_count", "provider_calls", "generation_dispatches", "adapter_calls",
                     "findings_selected", "findings_total", "findings_sent",
                     "waves", "rechecks", "repeat_waves", "findings_fixed", "findings_rejected"})
# The review cadence (owner decision 2026-12-06, v3): which modes a run froze, what it planned and skipped, and
# what a recheck or a Fable step did. Closed value sets, so a typo never reaches the journal.
CADENCE_ENUMS = {"claude_mode": ("lean", "balanced"), "codex_mode": ("lean", "balanced"),
                 "profile": ("code", "ready", "gitlab-mr", "document", "decision"),
                 "fable_kind": ("blind", "delta", "decision"),
                 # The reviewer's own judgment of the chosen design (owner decision 2026-12-07); None without a review.
                 "approach": (None, "ok", "rethink", "sound"),  # "sound" is the pre-rename value, still valid in old rows
                 "frontier_skipped": (None, "codex-lean"), "fable_skipped": (None, "claude-lean"),
                 "repeat_wave_condition": (None, "malformed-field", "limitation", "coverage-not-applicable",
                                           "new-risk-surface-with-blocker", "new-risk-surface-unnamed")}
HEADS = frozenset({"head_sha"})
ROLE_LISTS = frozenset({"wave_roles"})
# One flat row per run of any model and role, Critic or not, via Maestro or solo.
# Unknown measurements stay null; they are never recorded as zero.
SUMMARY_ENUMS = {"via": ("maestro", "solo"), "tests": (None, "passed", "failed", "not-run"),
                 "accepted": (None, "accepted", "rework", "rejected", "unknown"),
                 "cost_basis": (None, "free", "rate-card", "reported", "unknown"),
                 # A review NOT run: in-controller dedup or the pre-dispatch merge guard.
                 "dedup": (None, "reused-complete", "reused-rework", "joined-in-flight", "held-insufficient",
                           "held-unknown", "same-queue-result", "skipped-already-merged", "skipped-closed", "skipped-superseded")}
FIELDS = LABELS | HASHES | IDS | NUMBERS | {"event", "timestamp", "event_id", "status", "reason", "verdict", "severity_counts", "introduced_counts", "type_counts", "scope_counts", "disposition", "identity_evidence", "assessment_kind", "lenses", "freeze", "quota_fallback"} | set(SUMMARY_ENUMS) | set(CADENCE_ENUMS) | HEADS | ROLE_LISTS
_EVENT_SEQUENCE = itertools.count(1)
_EVENT_ORDER_LOCK = threading.Lock()


def telemetry_event(event: str, **fields: Any) -> dict:
    """Only protocol metadata is accepted. Unknown fields fail before any write."""
    require(event in EVENTS and set(fields) <= FIELDS - {"event", "event_id", "timestamp", "producer_sequence"}, "invalid telemetry fields")
    with _EVENT_ORDER_LOCK:
        sequence = next(_EVENT_SEQUENCE)
    row = {"event": event, "event_id": str(uuid.uuid4()),
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
           "producer_sequence": sequence, **fields}
    validate_event(row)
    return row


_FREEZE_HEX = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")


def _validate_freeze(value: Any) -> None:
    """Only frozen commit/tree identities; never a path, message or payload."""
    if type(value) is dict and set(value) == {"targets"}:
        value = value["targets"]
    rows = value if type(value) is list else [value]
    require(0 < len(rows) <= 16, "invalid freeze row count")
    for row in rows:
        require(type(row) is dict and set(row) == {"base", "head", "tree"}, "invalid freeze receipt")
        for key in ("base", "head", "tree"):
            require(type(row[key]) is str and _FREEZE_HEX.fullmatch(row[key]) is not None,
                    "invalid freeze identity")


def validate_event(row: dict) -> None:
    require(type(row) is dict and set(row) <= FIELDS, "invalid telemetry object")
    require(row.get("event") in EVENTS, "invalid telemetry event")
    for key in ("event_id", "run_id"):
        require(type(row.get(key)) is str and str(uuid.UUID(row[key])) == row[key], "invalid telemetry identity")
    stamp = datetime.fromisoformat(row.get("timestamp", ""))
    require(stamp.tzinfo is not None, "telemetry time must have timezone")
    for key in LABELS & row.keys():
        value = row[key]
        require(value is None or (type(value) is str and len(value) <= 160 and
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*", value) is not None), "invalid metadata label")
    for key in HASHES & row.keys():
        require(type(row[key]) is str and re.fullmatch(r"[0-9a-f]{64}", row[key]) is not None, "invalid metadata digest")
    for key in (IDS - {"run_id"}) & row.keys():
        require(type(row[key]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,159}", row[key]) is not None, "invalid correlation ID")
    for key in NUMBERS & row.keys():
        require(row[key] is None or (type(row[key]) is int and 0 <= row[key] <= 10**12), "invalid numeric metadata")
    if "risk" in row:
        require(type(row["risk"]) is int and row["risk"] <= 4, "invalid risk metadata")
    if "status" in row:
        require(row["status"] in STATUSES, "invalid status metadata")
    if "reason" in row:
        require(row["reason"] in REASONS, "invalid reason metadata")
    if "verdict" in row:
        require(row["verdict"] in (None, "ACCEPT", "REWORK", "INSUFFICIENT_EVIDENCE"), "invalid verdict metadata")
    if "disposition" in row:
        require(row["disposition"] in DISPOSITIONS, "invalid triage metadata")
    if "identity_evidence" in row:
        require(row["identity_evidence"] in ("host-reported", "request-bound", "unreported"), "invalid identity evidence")
    if "assessment_kind" in row:
        require(row["assessment_kind"] in ("initial", "recheck", "adjudication"), "invalid assessment kind")
    if row.get("freeze") is not None:
        _validate_freeze(row["freeze"])
    if row.get("quota_fallback") is not None:
        fallback = row["quota_fallback"]
        require(type(fallback) is dict and set(fallback) == {"from", "to", "reason"}
                and fallback["reason"] == "subscription-quota-exhausted"
                and type(fallback["from"]) is str and type(fallback["to"]) is str and fallback["from"] != fallback["to"],
                "invalid quota fallback receipt")
    for key in SUMMARY_ENUMS.keys() & row.keys():
        require(row[key] in SUMMARY_ENUMS[key], "invalid run summary metadata")
    for key in CADENCE_ENUMS.keys() & row.keys():
        require(row[key] in CADENCE_ENUMS[key], "invalid review cadence metadata")
    for key in HEADS & row.keys():
        require(type(row[key]) is str and _FREEZE_HEX.fullmatch(row[key]) is not None, "invalid head identity")
    for key in ROLE_LISTS & row.keys():
        require(type(row[key]) is list and len(row[key]) <= 8 and all(
            type(v) is str and re.fullmatch(r"[a-z][a-z-]{0,39}", v) for v in row[key]), "invalid role list")
    if row["event"] == "fable-step":
        require(row.get("fable_kind") in CADENCE_ENUMS["fable_kind"] and type(row.get("risk")) is int
                and row.get("status") == "completed", "a fable step needs its kind, risk and a completed status")
    if row["event"] == "run-summary":
        require(row.get("via") in SUMMARY_ENUMS["via"] and type(row.get("role")) is str
                and (row.get("actual_model") or row.get("requested_model")), "run summary needs role, via and model")
        basis, cost = row.get("cost_basis"), row.get("cost_microusd")
        require(cost is None or basis in ("free", "rate-card", "reported"), "cost needs a measured basis")
        require(basis != "free" or cost == 0, "free cost must be zero")
    if "severity_counts" in row:
        values = row["severity_counts"]
        require(type(values) is dict and set(values) == {"P0", "P1", "P2", "P3"}, "invalid severity counts")
        require(all(type(v) is int and 0 <= v <= 10**12 for v in values.values()), "invalid finding count")
    # `introduced_counts` is the retired pair; old journal rows keep it and still validate.
    for name, keys in (("introduced_counts", ("this-pr", "pre-existing")), ("type_counts", FINDING_TYPES),
                       ("scope_counts", FINDING_SCOPES)):
        if name in row:
            values = row[name]
            require(type(values) is dict and set(values) == set(keys), "invalid " + name.replace("_", " "))
            require(all(type(v) is int and 0 <= v <= 10**12 for v in values.values()), "invalid finding count")
    if "lenses" in row:
        require(type(row["lenses"]) is list and len(row["lenses"]) <= 16 and all(
            type(v) is str and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", v) for v in row["lenses"]), "invalid lens metadata")
    require(len(canonical(row).encode("utf-8")) <= 8192, "telemetry event too large")


def review_shape_telemetry(review) -> dict:
    """The `approach`, `type_counts` and `scope_counts` of one review (a Review or its dict); empty without a review.

    Counts only, like `severity_counts`: no finding text reaches the journal. `approach` was retired on 2026-12-09
    (a reviewer is a consultant, not a gate): new rows write null, and stored rows keep the value they hold.
    """
    if review is None:
        return {}
    get = review.get if isinstance(review, dict) else (lambda key, default=None: getattr(review, key, default))
    types, scopes = dict.fromkeys(FINDING_TYPES, 0), dict.fromkeys(FINDING_SCOPES, 0)
    for finding in get("findings", ()) or ():
        # A finding of a legacy record has no type (None) and counts only under its scope.
        if finding.get("type") in types:
            types[finding["type"]] += 1
        if finding.get("scope") in scopes:
            scopes[finding["scope"]] += 1
    return {"approach": None,
            "type_counts": types, "scope_counts": scopes}


def default_store(settings: dict) -> "JSONLStore":
    test_root = os.environ.get("SPINE_TEST_TELEMETRY_ROOT")
    root = Path(test_root) if test_root is not None else Path.home().resolve() / ".local" / "state" / "critic" / "telemetry"
    require(test_root is None or bool(test_root) and root.is_absolute(), "test telemetry root must be absolute")
    return JSONLStore(root,
                      enabled=settings["enabled"], max_daily_bytes=settings["max_daily_bytes"],
                      retention_days=settings["retention_days"])


class JSONLStore:
    """A bounded private daily journal, not a durable execution coordinator.

    Directory walking refuses symlinks; pass a resolved trusted host path on
    platforms where /tmp is itself a link. No global chmod and no raw fallback.
    The root must be dedicated to telemetry, never a repository/evidence folder.
    """
    def __init__(self, root: Path, *, enabled: bool = True, max_daily_bytes: int = 8388608,
                 retention_days: int = 90):
        require(type(enabled) is bool and type(max_daily_bytes) is int and 8192 <= max_daily_bytes <= 67108864,
                "invalid telemetry store limit")
        require(type(retention_days) is int and 1 <= retention_days <= 3650, "invalid retention")
        root = Path(root).expanduser()
        require(root.is_absolute() and ".." not in root.parts, "telemetry root must be absolute")
        self.root, self.enabled = root, enabled
        self.max_daily_bytes, self.retention_days = max_daily_bytes, retention_days
        self._lock = threading.Lock()
        self._maintenance_day = None

    def _directory(self, *, create: bool = True) -> int:
        # Walk with directory descriptors, including each parent. New parents
        # are private; existing ancestor permissions are never modified.
        fd = os.open(self.root.anchor, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for component in self.root.parts[1:]:
                try:
                    next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    try:
                        os.mkdir(component, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                    next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = next_fd
            info = os.fstat(fd)
            require(info.st_uid == os.getuid() and not info.st_mode & 0o077, "telemetry directory is not private")
            return fd
        except Exception:
            os.close(fd)
            raise

    def append(self, row: dict) -> str:
        if not self.enabled:
            return "disabled"
        try:
            validate_event(row)
            encoded = (canonical(row) + "\n").encode("utf-8")
        except (ContractError, ValueError, TypeError):
            return "invalid-event"
        if not self._lock.acquire(timeout=0.05):
            return "busy"
        directory = fd = None
        try:
            directory = self._directory()
            day = datetime.fromisoformat(row["timestamp"]).astimezone(timezone.utc).date().isoformat()
            if date.fromisoformat(day) < datetime.now(timezone.utc).date() - timedelta(days=self.retention_days):
                return "expired-event"
            fd = os.open(day + ".jsonl", os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                         0o600, dir_fd=directory)
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid()
                    and not info.st_mode & 0o077, "unsafe telemetry file")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            size = os.fstat(fd).st_size
            if size and os.pread(fd, 1, size - 1) != b"\n":
                return "partial-record"
            if size + len(encoded) > self.max_daily_bytes:
                return "daily-limit"
            if os.write(fd, encoded) != len(encoded):
                return "partial-record"
            os.fsync(fd)
            return "written"
        except BlockingIOError:
            return "busy"
        except (OSError, ContractError):
            return "write-failed"
        finally:
            if fd is not None:
                os.close(fd)
            if directory is not None:
                os.close(directory)
            self._lock.release()

    def maintain(self) -> str:
        """Explicit run-start maintenance, at most once per store/observed UTC day.

        No marker, background task or event-clock dependency. A failed/partial pass
        retains uncertain entries and remains visible to the caller.
        """
        if not self.enabled:
            return "disabled"
        if not self._lock.acquire(timeout=0.05):
            return "busy"
        directory = None
        try:
            today = datetime.now(timezone.utc).date()
            if self._maintenance_day == today:
                return "not-due"
            directory = self._directory()
            self._maintenance_day = today
            result = self._prune_expired(directory)
            os.fsync(directory)
            return "maintained" if result else "retention-failed"
        except (OSError, ContractError):
            return "retention-failed"
        finally:
            if directory is not None:
                os.close(directory)
            self._lock.release()

    def _prune_expired(self, directory: int) -> bool:
        """Prune only exact private journal files through the verified directory fd."""
        threshold = datetime.now(timezone.utc).date() - timedelta(days=self.retention_days)
        complete = True
        for name in os.listdir(directory):
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.jsonl", name) is None:
                continue
            try:
                if date.fromisoformat(name[:-6]) >= threshold:
                    continue
            except ValueError:
                continue
            old_fd = None
            try:
                before = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                        or before.st_uid != os.getuid() or before.st_mode & 0o077):
                    complete = False
                    continue
                old_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                opened = os.fstat(old_fd)
                if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                    complete = False
                    continue
                fcntl.flock(old_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                current = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino):
                    complete = False
                    continue
                os.unlink(name, dir_fd=directory)
            except FileNotFoundError:
                continue
            except (OSError, BlockingIOError):
                complete = False
            finally:
                if old_fd is not None:
                    os.close(old_fd)
        return complete

    def journal_paths(self) -> tuple[Path, ...]:
        """List private daily files through the same no-symlink directory walk as writes."""
        try:
            directory = self._directory(create=False)
        except FileNotFoundError:
            return ()
        try:
            result = []
            for name in sorted(os.listdir(directory)):
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.jsonl", name) is None:
                    continue
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                        and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                        "unsafe telemetry file")
                result.append(self.root / name)
            return tuple(result)
        finally:
            os.close(directory)

    def retention_candidates(self, *, today: date | None = None) -> tuple[Path, ...]:
        """Read-only preview of files that explicit maintenance may prune."""
        try:
            directory = self._directory(create=False)
        except FileNotFoundError:
            return ()
        threshold = (today or datetime.now(timezone.utc).date()) - timedelta(days=self.retention_days)
        result = []
        try:
            for name in os.listdir(directory):
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.jsonl", name) is None:
                    continue
                try:
                    if date.fromisoformat(name[:-6]) >= threshold:
                        continue
                except ValueError:
                    continue
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                        and info.st_uid == os.getuid() and not info.st_mode & 0o077):
                    result.append(self.root / name)
        finally:
            os.close(directory)
        return tuple(sorted(result))


# Report semantics are independent of the event schema and execution policy.
PROVENANCE_FIELDS = ("implementation_sha256", "implementation_basis", "model_registry_sha256", "risk")
FILTER_FIELDS = frozenset(PROVENANCE_FIELDS + ("provenance_status", "assessment_kind"))


def _time(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None, "statistics time must have timezone")
    return stamp


def _order(row: dict) -> tuple:
    # A live invocation has one producer. Preserve its order within a clock
    # tick without inventing timestamps or reconstructing order for old rows.
    return (_time(row["timestamp"]), row.get("producer_sequence") or 0, canonical(row))


def _coverage(observed: int, expected: int | None) -> dict:
    state = ("unmeasured" if expected is None or expected == 0 else
             "none" if observed == 0 else "full" if observed == expected else "partial")
    return {"state": state, "observed": observed, "expected": expected}


def _analytics_rows(rows: Iterable[dict], until: datetime | None) -> tuple:
    """Deduplicate semantic copies; quarantine every variant of a colliding ID."""
    copies = defaultdict(dict)
    invalid, invalid_starts = 0, set()
    for row in rows:
        try:
            valid = True
            validate_event(row)
        except (ContractError, ValueError, TypeError):
            valid = False
        # Parseable invalid run-starts must not let another copy supply false provenance.
        run = row.get("run_id") if type(row) is dict else None
        try:
            stamp = _time(row["timestamp"])
        except (KeyError, ValueError, TypeError, ContractError):
            stamp = None
        if until is not None and stamp is not None and stamp > until:
            continue
        if not valid:
            invalid += 1
            if type(row) is dict and row.get("event") == "run-started" and type(run) is str:
                invalid_starts.add(run)
        if type(row) is not dict or type(row.get("event_id")) is not str:
            continue
        try:
            event_id = str(uuid.UUID(row["event_id"]))
            require(event_id == row["event_id"], "invalid event identity")
            encoded = canonical(row)
        except (ContractError, ValueError, TypeError):
            continue
        variant = copies[event_id].setdefault(encoded, [row, valid, 0])
        variant[2] += 1
    clean, conflicts, conflicted_starts = [], [], set()
    duplicates = 0
    for event_id, variants in sorted(copies.items()):
        count = sum(v[2] for v in variants.values())
        if len(variants) > 1:
            conflicts.append({"event_id": event_id, "copies": count, "variants": len(variants),
                              "variant_sha256": sorted(hashlib.sha256(v.encode()).hexdigest() for v in variants)})
            conflicted_starts.update(v[0]["run_id"] for v in variants.values()
                                     if v[0].get("event") == "run-started" and type(v[0].get("run_id")) is str)
        else:
            row, valid, count = next(iter(variants.values()))
            if valid:
                clean.append(row)
                duplicates += count - 1
    return (sorted(clean, key=_order), invalid, invalid_starts, conflicted_starts,
            {"identical_duplicates": duplicates, "conflicting_event_ids": len(conflicts),
             "quarantined_copies": sum(c["copies"] for c in conflicts), "conflicts": conflicts})


def _run_provenance(rows: list[dict], invalid_starts: set, conflicted_starts: set) -> dict:
    starts = defaultdict(list)
    for row in rows:
        if row["event"] == "run-started":
            starts[row["run_id"]].append(row)
    result = {}
    for run in set(starts) | invalid_starts | conflicted_starts:
        records = starts[run]
        fields = {k: {r[k] for r in records if r.get(k) is not None} for k in PROVENANCE_FIELDS}
        tainted = run in invalid_starts or run in conflicted_starts
        status = ("conflicted" if run in conflicted_starts or any(len(v) > 1 for v in fields.values()) else
                  "unknown" if tainted or not records or
                  any(r.get(k) is None for r in records for k in PROVENANCE_FIELDS) else "known")
        # A sound field remains filterable without promoting an incomplete tuple.
        # Invalid starts and quarantined ID collisions cannot provide sound fields.
        values = {k: next(iter(v)) if len(v) == 1 and not tainted else None for k, v in fields.items()}
        result[run] = {**values, "provenance_status": status,
                       "field_started_at": {k: min(_time(r["timestamp"]) for r in records if r.get(k) is not None)
                                            for k, v in values.items() if v is not None},
                       "started_at": min((_time(r["timestamp"]) for r in records), default=None)}
    return result


# Host decisions a journal can carry: the closure-3 outcomes first, then the pre-closure-3 names old rows still use.
HOST_ACTIONS = ("fixed", "refuted", "downgraded", "backlog", "invalid", "dropped", "owner", "escalate",
                "accept", "reject", "fix-now", "drop", "withdrawn")


def summarize_dispositions(rows: Iterable[dict]) -> dict:
    """Latest evidence-bound host decisions per run/finding/target, not defect yield."""
    latest, targets, applicable = {}, {}, {}
    transitions = Counter()
    missing = 0
    for order, row in enumerate(sorted(rows, key=_order)):
        stamp = (datetime.fromisoformat(row["timestamp"]), order)
        run, target = row["run_id"], row.get("target_sha256")
        if target and (run not in targets or stamp > targets[run][0]):
            targets[run] = (stamp, target)
        legacy_withdrawal = row["event"] == "finding-triaged" and row.get("disposition") == "unresolved"
        if row["event"] not in ("finding-disposed", "finding-reconsidered") and not legacy_withdrawal:
            continue
        finding, evidence = row.get("finding_id"), row.get("evidence_sha256")
        if legacy_withdrawal:
            prior = applicable.get((run, finding))
            if prior is None or prior[1] != "fix-now":
                continue
        action = "withdrawn" if row["event"] == "finding-reconsidered" or legacy_withdrawal else row.get("disposition")
        if not target or not finding or not evidence or action not in HOST_ACTIONS:
            missing += 1
            continue
        transitions[action] += 1
        key = (run, finding, target)
        if key not in latest or stamp > latest[key][0]:
            latest[key] = (stamp, action)
            applicable[(run, finding)] = (stamp, action, target)
    actions = HOST_ACTIONS
    counts = Counter(action for _, action in latest.values())
    current = Counter(action for (run, _, target), (_, action) in latest.items()
                      if targets.get(run, (None, None))[1] == target)
    return {"latest_counts": {a: counts[a] for a in actions},
            "current_target_counts": {a: current[a] for a in actions},
            "transition_counts": {a: transitions[a] for a in actions},
            "missing_binding_or_evidence": missing, "target_bound_records": len(latest),
            "unit": "run-finding-target-records-not-unique-defects"}


def _latest_attempts(rows: Iterable[dict]) -> dict:
    attempts = {}
    for row in rows:
        if row["event"] != "attempt-finished" or "attempt_id" not in row:
            continue
        key = (row["run_id"], row["attempt_id"])
        old = attempts.get(key)
        if old is None or _time(row["timestamp"]) > _time(old["timestamp"]) or (
                _time(row["timestamp"]) == _time(old["timestamp"])
                and old.get("status") == "outcome-unknown" and row.get("status") != "outcome-unknown"):
            attempts[key] = row
    return attempts


DISPATCH_KEY_FIELDS = ("target_sha256", "role", "assessment_kind", "requested_model",
                       "requested_effort", "template_sha256", "config_sha256")
REPEAT_TRIGGERS = ("fix", "duplicate", "blocked-recovery", "manual", "changed-head", "unknown")


def _repeat_trigger(row: dict, previous: dict) -> str:
    explicit = row.get("repeat_trigger")
    if explicit in REPEAT_TRIGGERS:
        return explicit
    if row.get("assessment_kind") in ("recheck", "adjudication"):
        return "fix"
    if row.get("run_id") == previous.get("run_id"):
        return "duplicate"
    if previous.get("status") != "completed":
        return "blocked-recovery"
    if previous.get("run_id") is not None:
        return "manual"
    return "unknown"


def attempt_accounting(rows: Iterable[dict]) -> dict:
    """Distinct invoked attempts, not every attempt-finished observation.

    Repeated observations of one attempt (outcome-unknown, then a terminal
    status) are one attempt. Row order never decides: a terminal row wins.
    Dedup/skipped rows are avoided invocations and only counted as skipped.
    """
    observed = defaultdict(list)
    observations = skipped = 0
    for row in rows:
        if row.get("event") != "attempt-finished" or row.get("attempt_id") is None:
            continue
        reason = row.get("reason")
        if row.get("status") == "skipped" or (type(reason) is str and reason.startswith("dedup:")):
            skipped += 1
            continue
        observations += 1
        observed[(row.get("run_id"), row["attempt_id"])].append(row)
    representatives = {}
    for key, attempt_rows in observed.items():
        ordered = sorted(attempt_rows, key=_order)
        terminal = [r for r in ordered if r.get("status") != "outcome-unknown"]
        representatives[key] = (terminal or ordered)[-1]
    unknown_observed = sum(any(r.get("status") == "outcome-unknown" for r in attempt_rows)
                           for attempt_rows in observed.values())
    unknown_resolved = sum(any(r.get("status") == "outcome-unknown" for r in attempt_rows)
                           and any(r.get("status") != "outcome-unknown" for r in attempt_rows)
                           for attempt_rows in observed.values())
    dispatch_groups = defaultdict(list)
    for key, row in representatives.items():
        values = tuple(row.get(field) for field in DISPATCH_KEY_FIELDS)
        if any(value is None for value in values):
            continue
        dispatch_groups[values].append((key, row))
    triggers = dict.fromkeys(REPEAT_TRIGGERS, 0)
    duplicate_dispatch = 0
    for entries in dispatch_groups.values():
        entries.sort(key=lambda entry: (_order(entry[1]), entry[0]))
        for (_, row), (_, previous) in zip(entries[1:], entries[:-1]):
            duplicate_dispatch += 1
            triggers[_repeat_trigger(row, previous)] += 1
    return {"attempts": len(representatives), "observations": observations,
            "duplicate_observation": observations - len(representatives),
            "unknown_observed": unknown_observed, "unknown_resolved": unknown_resolved,
            "unknown_unresolved": unknown_observed - unknown_resolved,
            "duplicate_dispatch": duplicate_dispatch, "skipped_not_invoked": skipped,
            "repeat_trigger": triggers}


def _recheck_bindings(rows: list[dict]) -> dict:
    """Observed finding/target links, not controller authority or inferred closure."""
    attempts = _latest_attempts(rows)
    bindings = {}
    for row in rows:
        if (row["event"] != "recheck-finished" or row.get("status") != "completed" or
                not all(row.get(k) for k in ("recheck_of", "target_sha256", "plan_sha256", "evidence_sha256"))):
            continue
        attempt = attempts.get((row["run_id"], row.get("attempt_id")))
        if (attempt is None or attempt.get("assessment_kind") != "recheck" or
                attempt.get("status") != "completed" or attempt.get("limitations_count") != 0 or
                attempt.get("verdict") not in ("ACCEPT", "REWORK") or
                any(attempt.get(k) != row.get(k) for k in ("target_sha256", "plan_sha256", "verdict")) or
                _time(attempt["timestamp"]) > _time(row["timestamp"])):
            continue
        key = (row["run_id"], row["recheck_of"], row["target_sha256"])
        stamp = _time(row["timestamp"])
        bindings[key] = min(bindings.get(key, stamp), stamp)
    return bindings


def summarize(rows: Iterable[dict], *, group_by: str = "combined", filters: dict | None = None,
              since: str | None = None, until: str | None = None) -> dict:
    """Distinct attempts and latest observed host triage, not model self-grading.

    Yield denominators exclude infrastructure failures. Unknown usage is never
    zero; actual vs requested identity stays visible. A finite dataset cannot
    establish causal savings or recall over undiscovered defects.
    """
    require(group_by in ("combined", "provenance"), "invalid statistics grouping")
    filters = dict(filters or {})
    require(set(filters) <= FILTER_FIELDS, "invalid statistics filter")
    for key, value in filters.items():
        if key == "provenance_status":
            require(value in ("known", "unknown", "conflicted"), "invalid provenance filter")
        elif key == "assessment_kind":
            require(value in ("initial", "recheck", "adjudication", "unclassified"), "invalid assessment filter")
        else:
            validate_event({"event": "run-started", "run_id": str(uuid.UUID(int=0)),
                            "event_id": str(uuid.UUID(int=0)), "timestamp": "2000-01-01T00:00:00+00:00", key: value})
    lower, upper = _time(since) if since else None, _time(until) if until else None
    require(lower is None or upper is None or lower <= upper, "invalid statistics interval")
    rows, invalid, invalid_starts, conflicted_starts, integrity = _analytics_rows(rows, upper)
    provenance = _run_provenance(rows, invalid_starts, conflicted_starts)
    unknown = {**dict.fromkeys(PROVENANCE_FIELDS), "provenance_status": "unknown", "started_at": None}

    def cohort(row):
        value = provenance.get(row["run_id"], unknown)
        stamp = _time(row["timestamp"])
        if value["started_at"] is not None and stamp < value["started_at"]:
            return unknown
        # Repeated partial starts cannot backfill a field into earlier observations.
        return {**value, **{k: None for k, recorded in value.get("field_started_at", {}).items()
                           if stamp < recorded}}

    def selected(row):
        values = {**cohort(row), "assessment_kind": row.get("assessment_kind", "unclassified")}
        return all(values.get(k) == v for k, v in filters.items())

    # Assessment filters select attempt-linked records, never unrelated finding decisions.
    eligible_attempts = {(r["run_id"], r["attempt_id"]) for r in rows
                         if r["event"] in ("attempt-started", "attempt-finished") and
                         "attempt_id" in r and selected(r)}
    starts, finished_runs, triage = {}, set(), {}
    triage_rows = []
    issued_attempts = set()
    disposition_rows = []
    finished = {}
    for row in rows:
        if lower is not None and _time(row["timestamp"]) < lower:
            continue
        if not all(cohort(row).get(k) == v for k, v in filters.items() if k != "assessment_kind"):
            continue
        if "assessment_kind" in filters:
            if (row["run_id"], row.get("attempt_id")) not in eligible_attempts:
                continue
            if "assessment_kind" in row and not selected(row):
                continue
        run = row["run_id"]
        disposition_rows.append(row)
        if row["event"] == "run-started":
            starts[run] = row
        elif row["event"] == "run-finished":
            finished_runs.add(run)
            if run not in finished or datetime.fromisoformat(row['timestamp']) >= datetime.fromisoformat(finished[run]['timestamp']):
                finished[run] = row
        elif row["event"] == "attempt-started" and "attempt_id" in row:
            issued_attempts.add((run, row["attempt_id"]))
        elif row["event"] == "finding-triaged" and "finding_id" in row:
            triage_rows.append(row)
    attempts = _latest_attempts(disposition_rows)
    # Supporting rechecks remain available through cutoff even when the displayed
    # assessment filter excludes recheck groups; they add no attempts or credit.
    rechecks = _recheck_bindings(rows)
    for row in triage_rows:
        run, finding = row["run_id"], row["finding_id"]
        attempt = attempts.get((run, row.get("attempt_id")))
        if attempt is None:
            continue
        target, original = row.get("target_sha256"), attempt.get("target_sha256")
        if target and target != original:
            checked = rechecks.get((run, finding, target))
            if row.get("disposition") != "fixed" or checked is None or checked > _time(row["timestamp"]):
                continue
        # Validate before latest-label reduction so an unrelated late label cannot
        # erase an earlier valid confirmation. Legacy unbound labels stay compatible.
        triage[(run, finding)] = row
    groups = {}
    claims = defaultdict(list)
    confirmed = {(run, e.get("canonical_finding_id", e["finding_id"])) for (run, _), e in triage.items()
                 if e.get("disposition") in ("confirmed", "fixed")}
    first_findings = {}
    triage_by_attempt = defaultdict(list)
    for (run, _), decision in triage.items():
        triage_by_attempt[(run, decision.get("attempt_id"))].append(decision)
    for key, row in attempts.items():
        identity = (row.get("harness"), row.get("role"), row.get("route"), row.get("requested_model"),
                    row.get("requested_effort"), row.get("actual_model"), row.get("actual_effort"),
                    row.get("identity_evidence"), row.get("policy_sha256"),
                    row.get("assessment_kind", "unclassified"), row.get("template_sha256"),
                    tuple(row.get("lenses", ())))
        if group_by == "provenance":
            identity += tuple(cohort(row)[k] for k in PROVENANCE_FIELDS + ("provenance_status",))
        group = groups.setdefault(identity, {"attempts": 0, "valid_reviews": 0, "infrastructure_failures": 0,
                                             "durations": [], "confirmed_unique": set(), "false_positive": 0,
                                             "triaged": 0, "token_observations": 0, "observed_tokens_sum": 0,
                                             "quality_expected": 0, "quality_observed": 0, "quality_measured": True, "quality_complete": True,
                                             "verdict_counts": {v: 0 for v in ("ACCEPT", "REWORK", "INSUFFICIENT_EVIDENCE")},
                                             "status_counts": {}, "reason_counts": {}, "evidence_gap_reviews": 0})
        group["attempts"] += 1
        valid = row.get("status") == "completed" and row.get("verdict") in ("ACCEPT", "REWORK", "INSUFFICIENT_EVIDENCE")
        group["valid_reviews" if valid else "infrastructure_failures"] += 1
        status = row.get("status", "unreported")
        group["status_counts"][status] = group["status_counts"].get(status, 0) + 1
        reason = row.get("reason", "unreported")
        group["reason_counts"][reason] = group["reason_counts"].get(reason, 0) + 1
        if valid:
            group["verdict_counts"][row["verdict"]] += 1
            group["evidence_gap_reviews"] += row["verdict"] == "INSUFFICIENT_EVIDENCE" or (row.get("limitations_count") or 0) > 0
        if type(row.get("duration_ms")) is int:
            group["durations"].append(row["duration_ms"])
        if all(type(row.get(k)) is int for k in ("input_tokens", "output_tokens")):
            group["token_observations"] += 1
            group["observed_tokens_sum"] += row["input_tokens"] + row["output_tokens"]
        decisions = triage_by_attempt.get(key, ())
        counts = row.get("severity_counts")
        if valid:
            observed = sum(e.get("disposition") in ("confirmed", "fixed", "false-positive") or
                           (e.get("disposition") == "duplicate" and
                            (key[0], e.get("canonical_finding_id", e["finding_id"])) in confirmed)
                           for e in decisions)
            group["quality_observed"] += observed
            if (counts is None or row.get("assessment_kind") in ("recheck", "adjudication") or
                    (row.get("verdict") == "REWORK" and not sum(counts.values())) or
                    row.get("verdict") == "INSUFFICIENT_EVIDENCE" or (row.get("limitations_count") or 0) > 0):
                group["quality_measured"] = False
            else:
                expected = sum(counts.values())
                group["quality_expected"] += expected
                group["quality_complete"] &= observed == expected
        for event in decisions:
            run = key[0]
            group["triaged"] += 1
            if row.get("assessment_kind") in ("recheck", "adjudication"):
                continue
            canonical_id = (run, event.get("canonical_finding_id", event["finding_id"]))
            if event.get("disposition") in ("confirmed", "fixed", "duplicate") and canonical_id in confirmed:
                group["confirmed_unique"].add(canonical_id)
                claims[canonical_id].append((identity, row.get("wave", 0)))
                stamp = datetime.fromisoformat(row["timestamp"])
                first_findings[run] = min(first_findings.get(run, stamp), stamp)
            group["false_positive"] += event.get("disposition") == "false-positive"
    output = []
    for identity, group in groups.items():
        times = sorted(group.pop("durations"))
        distinct_ids = group.pop("confirmed_unique")
        unique = len(distinct_ids)
        exclusive, incremental, shared_first_wave = 0, 0, 0
        for ident in distinct_ids:
            entries = claims[ident]
            first_wave = min(w for _, w in entries)
            all_groups = {g for g, _ in entries}
            first_groups = {g for g, w in entries if w == first_wave}
            exclusive += all_groups == {identity}
            incremental += first_groups == {identity}
            shared_first_wave += identity in first_groups and len(first_groups) > 1
        labels = dict(zip(("harness", "role", "route", "requested_model", "requested_effort",
                           "actual_model", "actual_effort", "identity_evidence", "policy_sha256",
                           "assessment_kind", "template_sha256", "lenses") +
                          (PROVENANCE_FIELDS + ("provenance_status",) if group_by == "provenance" else ()), identity))
        labels["lenses"] = list(labels["lenses"])
        expected = group.pop("quality_expected")
        if not group.pop("quality_measured") or not group["valid_reviews"]:
            expected = None
        observed = group.pop("quality_observed")
        quality = _coverage(observed, expected)
        # A measured clean review can establish zero observed yield, not recall.
        if expected == 0:
            quality["state"] = "full" if observed == 0 else "partial"
        if not group.pop("quality_complete") and quality["state"] == "full":
            quality["state"] = "partial"
        tokens = _coverage(group["token_observations"], group["attempts"])
        output.append({**labels,
                       **group, "confirmed_unique": unique,
                       "exclusive_confirmed": exclusive, "incremental_confirmed": incremental,
                       "shared_first_wave": shared_first_wave,
                       "median_ms": median(times) if times else None,
                       "p95_ms": times[max(0, math.ceil(len(times)*0.95)-1)] if times else None,
                       "triage_coverage": quality, "token_coverage": tokens,
                       "reported_tokens": group["observed_tokens_sum"] if tokens["state"] == "full" else None,
                       "yield_per_valid_review": unique/group["valid_reviews"] if
                       quality["state"] == "full" and group["valid_reviews"] else None})
    first_ms = []
    for run, stamp in first_findings.items():
        if run in starts:
            delta = (stamp - datetime.fromisoformat(starts[run]["timestamp"])).total_seconds() * 1000
            if delta >= 0:
                first_ms.append(round(delta))
    return {"report_semantics_version": 2, "group_by": group_by,
            "selection": {"filters": filters, "since": since, "until": until},
            "version_attribution": "unsuitable-combined-view" if group_by == "combined" else "known-provenance-groups-only",
            "provenance_counts": dict(sorted(Counter(cohort(r)["provenance_status"] for r in attempts.values()).items())),
            "event_integrity": integrity,
            "host_dispositions": summarize_dispositions(disposition_rows), "groups": sorted(output, key=canonical), "unfinished_runs": len(set(starts) - finished_runs), "invalid_events": invalid,
            "runs": {"started": len(starts), "finished": len(finished_runs),
                     "status_counts": dict(Counter(r.get("status", "unreported") for r in finished.values())),
                     "reason_counts": dict(Counter(r.get("reason", "unreported") for r in finished.values()))},
            "median_time_to_first_confirmed_finding_ms": median(first_ms) if first_ms else None,
            "time_to_first_finding_samples": len(first_ms),
            "attempt_metadata": {"issued":len(issued_attempts), "observed":len(attempts),
                                 "missing_observations":len(issued_attempts-attempts.keys()),
                                 "unresolved":sum(r.get("status")=="outcome-unknown" for r in attempts.values())},
            "observational_only": True, "cost_estimate": None,
            "attribution": "confirmed_unique is within group; incremental credits only an exclusive earliest wave, not the fastest parallel responder"}


def read_events(paths: Iterable[Path], *, max_bytes: int = 67108864, diagnostics: dict | None = None,
                include_invalid: bool = False) -> list[dict]:
    """Rows of the given journal files in the order given (oldest first).

    The byte guard is a memory bound, and when it bites it drops the oldest data, never the
    newest: files are read newest first, and the file that straddles the guard is read from its
    tail. `diagnostics['truncated']` says that older rows were left out."""
    chunks, consumed, invalid, incomplete, files = [], 0, 0, 0, 0
    truncated = False
    for path in reversed(list(paths)):
        path = Path(path)
        require(path.is_absolute() and ".." not in path.parts, "telemetry input path must be absolute")
        directory = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for component in path.parts[1:-1]:
                next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                  dir_fd=directory)
                os.close(directory)
                directory = next_fd
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                         dir_fd=directory)
        finally:
            os.close(directory)
        rows = []
        try:
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                    "telemetry input must be a private regular file")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                remaining = max_bytes - consumed
                if info.st_size > remaining:
                    truncated = True
                    if remaining <= 0:
                        break
                    # Keep this file's newest `remaining` bytes, starting at a record boundary.
                    start = info.st_size - remaining
                    stream.seek(start - 1)
                    if stream.read(1) != b"\n":
                        while True:
                            skipped = stream.readline(8193)
                            if not skipped or skipped.endswith(b"\n"):
                                break
                files += 1
                while True:
                    line = stream.readline(8193)
                    if not line:
                        break
                    consumed += len(line)
                    if consumed > max_bytes:
                        truncated = True
                        break
                    if len(line) > 8192:
                        invalid += 1
                        while line and not line.endswith(b"\n"):
                            line = stream.readline(8193)
                            consumed += len(line)
                            if consumed > max_bytes:
                                truncated = True
                                break
                        if truncated:
                            break
                        continue
                    if not line.endswith(b"\n"):
                        incomplete += 1
                        break
                    try:
                        row = parse_json(line.decode("utf-8"))
                        try:
                            validate_event(row)
                        except (ContractError, ValueError, TypeError):
                            invalid += 1
                            if include_invalid:
                                rows.append(row)
                            continue
                        rows.append(row)
                    except (ContractError, ValueError, UnicodeError, TypeError):
                        invalid += 1
        finally:
            os.close(fd)
            chunks.append(rows)
        if truncated:
            break
    rows = [row for chunk in reversed(chunks) for row in chunk]
    if diagnostics is not None:
        diagnostics.update(files=files, bytes_read=consumed, invalid_records=invalid,
                           incomplete_tail_records=incomplete, truncated=truncated)
    return rows


# Unified per-run summaries: one `run-summary` row per run of any model/role,
# with or without Maestro. Writing is best-effort and never a gate.
SUMMARY_GROUPS = ("model", "risk", "role", "via", "runtime", "provider", "repo", "phase")


def record_run_summary(store: "JSONLStore", **fields: Any) -> str:
    """Append one run summary. Returns the store status; never raises."""
    try:
        fields.setdefault("run_id", str(uuid.uuid4()))
        if fields.get("cost_basis") == "free":
            fields["cost_microusd"] = 0
        return store.append(telemetry_event("run-summary", **fields))
    except (ContractError, ValueError, TypeError):
        return "invalid-event"
    except Exception:
        return "write-failed"


# Set by a Maestro conductor before it launches a Critic or worker run, so the
# same row says whether the run was orchestrated or solo. Its value is never stored.
PARENT_RUN_ENV = "SPINE_PARENT_RUN"


def run_via() -> str:
    return "maestro" if os.environ.get(PARENT_RUN_ENV) else "solo"


def review_run_summary(store: "JSONLStore | None", route: Any, *, role: str, **fields: Any) -> str:
    """One `run-summary` for one Critic review attempt; best-effort, never raises.

    `route` is the Critic route (runtime, family, model, billing) or None.
    Specialists keep their role; every other Critic tier is recorded as critic.
    Cost is zero for free/local routes and unknown otherwise, never guessed.
    """
    try:
        if store is None:
            return "disabled"
        summary = {"role": "specialist" if role == "specialist" else "critic", "via": run_via()}
        if route is not None:
            summary.update(route=route.id, runtime=route.runtime, provider=route.family,
                           requested_model=route.model or route.id,
                           cost_basis="free" if route.billing in ("free", "local") else "unknown")
        summary.update({k: v for k, v in fields.items() if v is not None})
        return record_run_summary(store, **summary)
    except Exception:
        return "write-failed"


def _measured(values: list) -> dict:
    """Sum only with full coverage; partial and unmeasured totals stay null."""
    observed = [v for v in values if type(v) is int]
    return {"sum": sum(observed) if values and len(observed) == len(values) else None,
            "observed_sum": sum(observed), "coverage": _coverage(len(observed), len(values))}


def summarize_runs(rows: Iterable[dict], *, by: Iterable[str] = ("model", "risk"),
                   since: str | None = None, until: str | None = None) -> dict:
    """Per-group comparison of run summaries. Observational, never a gate."""
    by = tuple(by)
    require(by and set(by) <= set(SUMMARY_GROUPS) and len(set(by)) == len(by), "invalid run summary grouping")
    lower, upper = _time(since) if since else None, _time(until) if until else None
    clean, invalid, _, _, integrity = _analytics_rows(rows, upper)
    groups: dict = {}
    dedup: dict = {}
    for row in clean:
        if row["event"] != "run-summary" or (lower is not None and _time(row["timestamp"]) < lower):
            continue
        values = {**row, "model": row.get("actual_model") or row.get("requested_model")}
        if row.get("dedup"):
            # Avoided reviews are counted, never mixed into measured runs.
            bucket = dedup.setdefault(tuple(values.get(k) for k in by), Counter())
            bucket[row["dedup"]] += 1
            continue
        group = groups.setdefault(tuple(values.get(k) for k in by), {
            "runs": 0, "durations": [], "tokens": [], "cost": [], "requests": [],
            "severity": {s: 0 for s in ("P0", "P1", "P2", "P3")}, "severity_reported": 0,
            "confirmed": [], "false_positive": [], "status": Counter(), "verdict": Counter(),
            "tests": Counter(), "accepted": Counter()})
        group["runs"] += 1
        group["durations"].append(row.get("duration_ms"))
        tokens = (row.get("input_tokens"), row.get("output_tokens"))
        group["tokens"].append(sum(tokens) if all(type(v) is int for v in tokens) else None)
        group["cost"].append(row.get("cost_microusd"))
        group["requests"].append(row.get("requests"))
        group["confirmed"].append(row.get("findings_confirmed"))
        group["false_positive"].append(row.get("findings_false_positive"))
        if "severity_counts" in row:
            group["severity_reported"] += 1
            for key, count in row["severity_counts"].items():
                group["severity"][key] += count
        for key in ("status", "verdict", "tests", "accepted"):
            group[key][row.get(key) or "unreported"] += 1
    result = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        durations = [v for v in group["durations"] if type(v) is int]
        ran = group["tests"]["passed"] + group["tests"]["failed"]
        decided = sum(group["accepted"][k] for k in ("accepted", "rework", "rejected"))
        result.append({**dict(zip(by, key)), "runs": group["runs"],
            "median_duration_ms": round(median(durations)) if durations else None,
            "duration_coverage": _coverage(len(durations), group["runs"]),
            "tokens": _measured(group["tokens"]), "cost_microusd": _measured(group["cost"]),
            "requests": _measured(group["requests"]),
            # Like other totals: complete only when every run reported severities.
            "severity_counts": group["severity"] if group["severity_reported"] == group["runs"] else None,
            "severity_observed": group["severity"],
            "severity_coverage": _coverage(group["severity_reported"], group["runs"]),
            "findings_confirmed": _measured(group["confirmed"]),
            "findings_false_positive": _measured(group["false_positive"]),
            "status_counts": dict(group["status"]), "verdict_counts": dict(group["verdict"]),
            "tests_counts": dict(group["tests"]),
            "tests_pass_rate": round(group["tests"]["passed"] / ran, 4) if ran else None,
            "accepted_counts": dict(group["accepted"]),
            "acceptance_rate": round(group["accepted"]["accepted"] / decided, 4) if decided else None})
    skipped = [{**dict(zip(by, key)), "dedup_counts": dict(counts), "skipped_reviews": sum(counts.values())}
               for key, counts in sorted(dedup.items(), key=lambda item: tuple(str(v) for v in item[0]))]
    attempt_rows = [row for row in clean if row["event"] == "attempt-finished"
                    and (lower is None or _time(row["timestamp"]) >= lower)]
    return {"report": "run-summary", "version": 1, "group_by": list(by), "groups": result,
            "deduplicated": skipped, "attempt_accounting": attempt_accounting(attempt_rows),
            "invalid_events": invalid, "event_integrity": integrity, "observational_only": True}
