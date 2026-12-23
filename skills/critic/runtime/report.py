"""Per-model, per-role statistics over the existing Critic telemetry journal.

The dollars are a rate card: tokens times configs/model-rate-cards.json. They are not
the subscription charge. A missing price stays blank rather than becoming zero.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import math
import sys

from .telemetry import JSONLStore, default_store, read_events

MAX_MICRO = 10**12
ROOT = Path(__file__).resolve().parents[3]


def shared_registry():
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import model_registry
    return model_registry


def prices() -> dict[str, dict | None]:
    registry = shared_registry()
    with (ROOT / "configs" / "model-rate-cards.json").open("rb") as handle:
        value = registry.parse(handle.read(registry.MAX_BYTES + 1))
    if type(value.get("schema")) is not int or value["schema"] != 1 or type(value.get("rates")) is not dict:
        raise ValueError("invalid model rate cards")
    for model_id, rate in value["rates"].items():
        if not registry.MODEL.fullmatch(model_id):
            raise ValueError("invalid rate card model ID")
        registry.validate_rate_card(rate)
    return value["rates"]


def price_of(card: dict, model: str) -> dict | None:
    return card.get(shared_registry().rate_key(card, model))


def rate_card_micro(price: dict | None, fresh: int | None, cached: int | None, output: int | None) -> int | None:
    # Missing cache measurement is unknown cost, not a free assumption of zero.
    if not price or fresh is None or cached is None or output is None:
        return None
    rates = (price.get("in"), price.get("cached"), price.get("out"))
    if any(type(value) not in (int, float) or value != value or value in (float("inf"), float("-inf"))
           for value in rates):
        return None
    if cached > fresh:
        cached = fresh
    # Prices are USD per million tokens. The result is integer microdollars.
    micro = (fresh - cached) * price["in"] + cached * price["cached"] + output * price["out"]
    if micro != micro or micro in (float("inf"), float("-inf")):
        return None
    return min(MAX_MICRO, max(0, round(micro)))


def family_name(row: dict) -> str:
    named = row.get("provider") or row.get("runtime")
    if type(named) is str and named:
        return named
    model = str(row.get("actual_model") or row.get("requested_model") or "")
    if model.startswith("gpt-"):
        return "openai"
    if model.startswith("claude-") or model in {"haiku", "sonnet", "opus"}:
        return "anthropic"
    if model.startswith("opencode/"):
        return "opencode"
    return "unknown"


def _percentile(values: list[int], percent: float) -> int | None:
    ordered = sorted(v for v in values if type(v) is int)
    if not ordered:
        return None
    index = min(len(ordered) - 1, max(0, math.ceil(percent / 100 * len(ordered)) - 1))
    return ordered[index]


def _since(days: int | None, since: str | None) -> datetime | None:
    if since:
        stamp = datetime.fromisoformat(since)
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
    if days is not None:
        return datetime.now(timezone.utc) - timedelta(days=days)
    return None


def journal_paths_for_since(paths: tuple[Path, ...] | list[Path], since: datetime | None) -> tuple[Path, ...]:
    """Keep daily journals that can contain the requested window, oldest first."""
    if since is None:
        return tuple(paths)
    threshold = since.astimezone(timezone.utc).date()
    selected = []
    for path in paths:
        try:
            day = date.fromisoformat(Path(path).stem)
        except ValueError:
            continue
        if day >= threshold:
            selected.append(Path(path))
    return tuple(selected)


def _group(groups, model, role, effort, family):
    return groups.setdefault((model, role, effort), {
        "model": model, "role": role, "effort": effort,
        "runs": 0, "timeouts": 0, "outcome_unknown": 0,
        "durations": [], "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
        "token_rows": 0, "cost_microusd": 0, "cost_rows": 0, "unknown_cost_rows": 0,
        "findings": {"P0": 0, "P1": 0, "P2": 0, "P3": 0},
        "accepted": 0, "rejected": 0, "disposed": 0, "verified_fix": 0, "verified_drop": 0,
        "finding_ids": set(), "family": family, "modes": defaultdict(int),
    })


# The one-round closure outcomes count too: backlog, downgraded and owner are accepted findings; refuted, invalid and
# dropped are rejected ones. The older names stay readable.
ACCEPTED = ("accept", "backlog", "downgraded", "owner")
REJECTED = ("reject", "drop", "false-positive", "refuted", "invalid", "dropped")
CONFIRMED = ("accept", "fix-now", "fixed", "confirmed", "backlog", "downgraded", "owner")


def build_tiers(rows: list[dict], latest_attempt: dict, latest_disposition: dict, canonical: dict,
                card: dict, since: datetime | None) -> list[dict]:
    """The cadence audit: per risk tier, how long reviews took and what they cost and found.

    Wall time is a run's own `run-finished` duration (a skipped review is not a run). Cost is the rate card on
    measured tokens, null when any attempt lacks them. Findings are counted per reviewer role: the severities the
    reviewer reported, how many the host confirmed (accepted or fixed), and how many only that reviewer found.
    Fable steps come from `critic.py fable-log`. Observational, never a gate."""
    def inside(row: dict) -> bool:
        return since is None or "timestamp" not in row or datetime.fromisoformat(row["timestamp"]) >= since

    tiers: dict[int, dict] = {}

    def tier(risk) -> dict | None:
        if type(risk) is not int:
            return None
        return tiers.setdefault(risk, {"risk": risk, "walls": [], "rechecks": 0, "repeat_waves": 0, "waves": 0,
                                       "fable_steps": 0, "verifier_calls": 0, "cost": 0, "cost_rows": 0,
                                       "unknown_cost_rows": 0, "skipped": defaultdict(int), "reviewers": {}})

    def reviewer(bucket: dict, role: str) -> dict:
        return bucket["reviewers"].setdefault(role, {"attempts": 0, "findings": {"P0": 0, "P1": 0, "P2": 0, "P3": 0},
                                                      "confirmed": 0, "ids": set()})

    finished: dict[str, dict] = {}
    for row in rows:
        if row.get("event") == "run-finished" and inside(row) and type(row.get("run_id")) is str:
            finished[row["run_id"]] = row
    for row in finished.values():
        bucket = tier(row.get("risk"))
        if bucket is None or row.get("status") in ("skipped", "skipped-already-merged", "checkpoint-l0"):
            continue
        if type(row.get("duration_ms")) is int:
            bucket["walls"].append(row["duration_ms"])
        for key in ("rechecks", "repeat_waves", "waves"):
            if type(row.get(key)) is int:
                bucket[key] += row[key]
    for row in rows:
        if not inside(row):
            continue
        if row.get("event") == "run-started":
            bucket = tier(row.get("risk"))
            if bucket is not None:
                for flag in ("frontier_skipped", "fable_skipped"):
                    if row.get(flag):
                        bucket["skipped"][flag] += 1
        elif row.get("event") == "fable-step":
            bucket = tier(row.get("risk"))
            if bucket is None:
                continue
            bucket["fable_steps"] += 1
            # Rows from before 2026-12-21 carry no route: Fable ran those. A later model gets its own line.
            route = row.get("route") or "claude/fable"
            entry = reviewer(bucket, "fable" if route == "claude/fable" else "blind " + route)
            entry["attempts"] += 1
            for severity in ("P0", "P1", "P2", "P3"):
                entry["findings"][severity] += (row.get("severity_counts") or {}).get(severity, 0)
            entry["confirmed"] += row.get("findings_fixed") or 0
            # A Fable step carries a cost only when the host measured and logged one; otherwise it is unknown.
            if type(row.get("cost_microusd")) is int:
                bucket["cost"] += row["cost_microusd"]
                bucket["cost_rows"] += 1
            else:
                bucket["unknown_cost_rows"] += 1
        elif row.get("event") == "run-summary" and row.get("role") == "finding-verifier":
            bucket = tier(row.get("risk"))
            # Only a verifier that really called a model is a cost; zero-call coverage is metadata.
            if bucket is not None and ((row.get("provider_calls") or 0) > 0 or (row.get("generation_dispatches") or 0) > 0):
                bucket["verifier_calls"] += 1
                model = row.get("actual_model") or row.get("requested_model") or "unknown"
                fresh, cached, output = row.get("input_tokens"), row.get("cached_input_tokens"), row.get("output_tokens")
                cost = rate_card_micro(price_of(card, model), fresh if type(fresh) is int else None,
                                       cached if type(cached) is int else None, output if type(output) is int else None)
                if type(cost) is int:
                    bucket["cost"] += cost
                    bucket["cost_rows"] += 1
                else:
                    bucket["unknown_cost_rows"] += 1
    attempt_meta = {}
    for attempt_id, row in latest_attempt.items():
        if not inside(row):
            continue
        bucket = tier(row.get("risk"))
        if bucket is None:
            continue
        role = row.get("role") or "unknown"
        attempt_meta[attempt_id] = (bucket, role)
        entry = reviewer(bucket, role)
        entry["attempts"] += 1
        for severity, count in (row.get("severity_counts") or {}).items():
            if type(count) is int:
                entry["findings"][severity] += count
        model = row.get("actual_model") or row.get("requested_model") or "unknown"
        fresh, cached, output = row.get("input_tokens"), row.get("cached_input_tokens"), row.get("output_tokens")
        cost = (None if type(row.get("usage_model_count")) is int and row["usage_model_count"] > 1 else
                rate_card_micro(price_of(card, model), fresh if type(fresh) is int else None,
                                cached if type(cached) is int else None, output if type(output) is int else None))
        if type(cost) is int:
            bucket["cost"] += cost
            bucket["cost_rows"] += 1
        else:
            bucket["unknown_cost_rows"] += 1
    identities: dict[tuple, set] = defaultdict(set)
    for (run_id, finding), row in latest_disposition.items():
        meta = attempt_meta.get(row.get("attempt_id"))
        if meta is None:
            continue
        bucket, role = meta
        identity = canonical.get((run_id, finding), (run_id, finding))
        entry = reviewer(bucket, role)
        if row.get("disposition") in CONFIRMED:
            entry["confirmed"] += 1
        entry["ids"].add(identity)
        identities[(bucket["risk"], identity)].add(role)
    result = []
    for risk in sorted(tiers):
        bucket = tiers[risk]
        walls = bucket["walls"]
        cost_known = bucket["unknown_cost_rows"] == 0 and bucket["cost_rows"] > 0
        # A Fable finding has no identity in the journal, so no other reviewer's finding can be called unique
        # in a tier where Fable ran.
        fable_ran = bucket["fable_steps"] > 0
        reviewers = {}
        for role, entry in sorted(bucket["reviewers"].items()):
            reported = sum(entry["findings"].values())
            unique = (sum(1 for ident in entry["ids"] if identities[(risk, ident)] == {role})
                      if entry["ids"] and len(entry["ids"]) >= reported and not fable_ran else None)
            reviewers[role] = {"attempts": entry["attempts"], "findings": entry["findings"],
                               "confirmed": entry["confirmed"], "unique": unique,
                               "unique_basis": ("dispositions" if unique is not None else
                                                "unestablished: blind review findings are counted, not identified" if fable_ran
                                                else "unestablished: findings not all disposed")}
        result.append({"risk": risk, "runs": len(walls), "wall_median_ms": _percentile(walls, 50),
                       "wall_p90_ms": _percentile(walls, 90), "waves": bucket["waves"],
                       "rechecks": bucket["rechecks"], "repeat_waves": bucket["repeat_waves"],
                       "fable_steps": bucket["fable_steps"], "verifier_calls": bucket["verifier_calls"],
                       "cost_microusd": bucket["cost"] if cost_known else None,
                       "cost_basis": "rate-card" if cost_known else ("partial" if bucket["cost_rows"] else "unknown"),
                       "lean_skips": dict(bucket["skipped"]), "reviewers": reviewers})
    return result


def build(rows: list[dict], *, card: dict[str, dict | None] | None = None,
          since: datetime | None = None) -> dict:
    card = prices() if card is None else card
    runs: dict[str, dict] = {}
    groups: dict[tuple, dict] = {}
    latest_attempt: dict[str, dict] = {}
    for row in rows:
        if row.get("event") == "run-started":
            runs[row["run_id"]] = row
        elif row.get("event") == "attempt-finished" and row.get("attempt_id"):
            latest_attempt[row["attempt_id"]] = row
    for row in rows:
        stamp = datetime.fromisoformat(row["timestamp"]) if "timestamp" in row else None
        if since is not None and stamp is not None and stamp < since:
            continue
        if row.get("event") == "run-summary" and row.get("role") == "finding-verifier":
            # Zero-call coverage stays metadata. Only a real verifier call is an execution.
            called = (row.get("provider_calls") or 0) > 0 or (row.get("generation_dispatches") or 0) > 0
            if not called:
                continue
            model = row.get("actual_model") or row.get("requested_model") or "unknown"
            effort = row.get("actual_effort") or row.get("requested_effort") or "unreported"
            group = _group(groups, model, "finding-verifier", effort, family_name(row))
            group["runs"] += 1
            status = row.get("status")
            reason = row.get("verification_reason") or ""
            if status == "timeout" or reason == "verifier-deadline-exceeded":
                group["timeouts"] += 1
            if status == "outcome-unknown" or reason == "verifier-outcome-unknown":
                group["outcome_unknown"] += 1
            if type(row.get("duration_ms")) is int:
                group["durations"].append(row["duration_ms"])
            # findings_fix is the real fix count; findings_confirmed also counted accepts.
            if type(row.get("findings_fix")) is int:
                group["verified_fix"] += row["findings_fix"]
            if type(row.get("findings_false_positive")) is int:
                group["verified_drop"] += row["findings_false_positive"]
            started = runs.get(row.get("run_id"))
            mode = (started or {}).get("review_mode") or (started or {}).get("preset")
            if mode:
                group["modes"][mode] += 1
            continue
        if row.get("event") == "run-summary" and row.get("role") == "verified-source":
            # Synthetic attribution rows are never executions.
            continue
        if row.get("event") != "attempt-finished":
            continue
        if row.get("attempt_id") and latest_attempt.get(row["attempt_id"]) is not row:
            continue
        model = row.get("actual_model") or row.get("requested_model") or "unknown"
        role = row.get("role") or "unknown"
        effort = row.get("actual_effort") or row.get("requested_effort") or "unreported"
        group = _group(groups, model, role, effort, family_name(row))
        group["runs"] += 1
        if row.get("status") == "timeout":
            group["timeouts"] += 1
        if row.get("status") == "outcome-unknown":
            group["outcome_unknown"] += 1
        if type(row.get("duration_ms")) is int:
            group["durations"].append(row["duration_ms"])
        counts = row.get("severity_counts") or {}
        for severity in ("P0", "P1", "P2", "P3"):
            if type(counts.get(severity)) is int:
                group["findings"][severity] += counts[severity]
        fresh, cached, output = row.get("input_tokens"), row.get("cached_input_tokens"), row.get("output_tokens")
        if all(type(v) is int for v in (fresh, cached, output)):
            group["input_tokens"] += fresh
            group["cached_input_tokens"] += cached
            group["output_tokens"] += output
            group["token_rows"] += 1
        # Always compute from the catalogue. Provider-recorded costs are not the rate card.
        # Aggregated Claude helper usage cannot be priced as the answering model alone.
        if type(row.get("usage_model_count")) is int and row["usage_model_count"] > 1:
            cost = None
        else:
            cost = rate_card_micro(price_of(card, model), fresh if type(fresh) is int else None,
                                   cached if type(cached) is int else None,
                                   output if type(output) is int else None)
        if type(cost) is int:
            group["cost_microusd"] += cost
            group["cost_rows"] += 1
        else:
            group["unknown_cost_rows"] += 1
        started = runs.get(row.get("run_id"))
        mode = (started or {}).get("review_mode") or (started or {}).get("preset")
        if mode:
            group["modes"][mode] += 1
        group.setdefault("attempts", {})[row.get("attempt_id")] = group

    attempt_group = {}
    for group in groups.values():
        for attempt_id in group.get("attempts", {}):
            if attempt_id:
                attempt_group[attempt_id] = group
    def _in_window(row: dict) -> bool:
        if since is None:
            return True
        stamp = datetime.fromisoformat(row["timestamp"]) if "timestamp" in row else None
        return stamp is None or stamp >= since

    # Duplicate triage points every copy at one canonical finding id.
    canonical: dict[tuple, object] = {}
    for row in rows:
        if not _in_window(row):
            continue
        if row.get("event") != "finding-triaged" or row.get("disposition") != "duplicate":
            continue
        finding = row.get("finding_id")
        root = row.get("canonical_finding_id")
        if finding and root:
            canonical[(row.get("run_id"), finding)] = (row.get("run_id"), root)
    owners: dict[tuple, set] = defaultdict(set)
    # Latest live disposition per finding. Reconsideration and legacy withdrawals clear it.
    latest_disposition: dict[tuple, dict] = {}
    for row in rows:
        if not _in_window(row):
            continue
        finding = row.get("canonical_finding_id") or row.get("finding_id")
        if not finding:
            continue
        key = (row.get("run_id"), finding)
        if row.get("event") == "finding-disposed":
            latest_disposition[key] = row
        elif row.get("event") == "finding-reconsidered":
            latest_disposition.pop(key, None)
        elif row.get("event") == "finding-triaged" and row.get("disposition") == "unresolved":
            prior = latest_disposition.get(key)
            if prior is not None and prior.get("disposition") == "fix-now":
                latest_disposition.pop(key, None)
    for (run_id, finding), row in latest_disposition.items():
        attempt_id = row.get("attempt_id")
        group = attempt_group.get(attempt_id)
        if group is None:
            continue
        action = row.get("disposition")
        group["disposed"] += 1
        if action in ACCEPTED:
            group["accepted"] += 1
        elif action in REJECTED:
            group["rejected"] += 1
        identity = canonical.get((run_id, finding), (run_id, finding))
        group["finding_ids"].add(identity)
        owners[identity].add(id(group))
    table = []
    for group in groups.values():
        disposed = group["disposed"]
        reported = sum(group["findings"].values())
        # Uniqueness is unknown unless every reported finding has disposition evidence.
        unique = (sum(1 for finding in group["finding_ids"] if len(owners[finding]) == 1)
                  if reported and disposed >= reported and group["finding_ids"] else None)
        tokens_complete = group["token_rows"] == group["runs"] and group["runs"] > 0
        cost_complete = group["unknown_cost_rows"] == 0 and group["cost_rows"] == group["runs"] and group["runs"] > 0
        table.append({
            "model": group["model"], "role": group["role"], "effort": group["effort"],
            "family": group["family"], "runs": group["runs"], "timeouts": group["timeouts"],
            "outcome_unknown": group["outcome_unknown"],
            "duration_median_ms": _percentile(group["durations"], 50),
            "duration_p90_ms": _percentile(group["durations"], 90),
            "input_tokens": group["input_tokens"] if tokens_complete else None,
            "cached_input_tokens": group["cached_input_tokens"] if tokens_complete else None,
            "output_tokens": group["output_tokens"] if tokens_complete else None,
            "cost_microusd": group["cost_microusd"] if cost_complete else None,
            "cost_basis": "rate-card" if cost_complete else ("partial" if group["cost_rows"] else "unknown"),
            "findings": group["findings"], "unique_findings": unique,
            "verified_fix": group["verified_fix"], "verified_drop": group["verified_drop"],
            "accepted_pct": round(100 * group["accepted"] / disposed) if disposed else None,
            "rejected_pct": round(100 * group["rejected"] / disposed) if disposed else None,
            "modes": dict(group["modes"]),
        })
    tiers = build_tiers(rows, latest_attempt, latest_disposition, canonical, card, since)
    table.sort(key=lambda row: (row["family"], row["role"], row["model"], row["effort"]))
    families: dict[str, dict] = {}
    modes: dict[str, int] = defaultdict(int)
    for row in table:
        bucket = families.setdefault(row["family"], {"runs": 0, "cost_microusd": 0, "measured_runs": 0})
        bucket["runs"] += row["runs"]
        if type(row["cost_microusd"]) is int:
            bucket["cost_microusd"] += row["cost_microusd"]
            bucket["measured_runs"] += row["runs"]
        for mode, count in row["modes"].items():
            modes[mode] += count
    for bucket in families.values():
        bucket["cost_known"] = bucket["measured_runs"] == bucket["runs"] and bucket["runs"] > 0
        if not bucket["cost_known"]:
            bucket["cost_microusd"] = None
    return {"rows": table, "families": families, "modes": dict(modes), "tiers": tiers, "cost_basis": "rate-card",
            "read_incomplete": False}


def _dollars(micro: int | None) -> str:
    if micro is None:
        return "-"
    return f"{micro / 1_000_000:.2f}"


def render(report: dict) -> str:
    lines = ["model role effort runs timeouts unknown median_s p90_s in cached out $ P0 P1 P2 P3 unique accepted% rejected%"]
    for row in report["rows"]:
        findings = row["findings"]
        median = "-" if row["duration_median_ms"] is None else f"{row['duration_median_ms'] / 1000:.0f}"
        p90 = "-" if row["duration_p90_ms"] is None else f"{row['duration_p90_ms'] / 1000:.0f}"
        lines.append(" ".join(str("-" if part is None else part) for part in (
            row["model"], row["role"], row["effort"], row["runs"], row["timeouts"], row["outcome_unknown"],
            median, p90, row["input_tokens"], row["cached_input_tokens"], row["output_tokens"],
            _dollars(row["cost_microusd"]), findings["P0"], findings["P1"], findings["P2"], findings["P3"],
            row["unique_findings"],
            row["accepted_pct"], row["rejected_pct"])))
    lines.append("cost_basis rate-card")
    for row in report.get("tiers", ()):
        wall = lambda v: "-" if v is None else f"{v / 1000:.0f}"
        lines.append(f"tier R{row['risk']} runs {row['runs']} wall_median_s {wall(row['wall_median_ms'])} "
                     f"wall_p90_s {wall(row['wall_p90_ms'])} waves {row['waves']} rechecks {row['rechecks']} "
                     f"repeat_waves {row['repeat_waves']} fable_steps {row['fable_steps']} "
                     f"verifier_calls {row['verifier_calls']} $ {_dollars(row['cost_microusd'])} "
                     f"cost_basis {row['cost_basis']}")
        for role, found in row["reviewers"].items():
            counts = found["findings"]
            lines.append(f"  reviewer {role} attempts {found['attempts']} P0 {counts['P0']} P1 {counts['P1']} "
                         f"P2 {counts['P2']} P3 {counts['P3']} confirmed {found['confirmed']} "
                         f"unique {'-' if found['unique'] is None else found['unique']}")
    if report.get("read_incomplete"):
        lines.append("read_incomplete true")
    for family, bucket in sorted(report["families"].items()):
        lines.append(f"family {family} runs {bucket['runs']} $ {_dollars(bucket.get('cost_microusd'))}")
    for mode, count in sorted(report["modes"].items()):
        lines.append(f"mode {mode} attempts {count}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Critic telemetry report. Rate-card dollars, not a bill.")
    parser.add_argument("--days", type=int)
    parser.add_argument("--since")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--telemetry-dir", type=Path)
    parser.add_argument("--file", type=Path, help="Read one JSONL fixture instead of the private store.")
    args = parser.parse_args(argv)
    since = _since(args.days, args.since)
    diagnostics = {}
    if args.file:
        rows = [json.loads(line) for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        config = json.loads((ROOT / "skills" / "critic" / "config.json").read_text(encoding="utf-8"))
        store = JSONLStore(args.telemetry_dir) if args.telemetry_dir else default_store(config["host"]["telemetry"])
        paths = journal_paths_for_since(store.journal_paths(), since)
        rows = read_events(paths, diagnostics=diagnostics) if paths else []
    report = build(rows, since=since)
    report["read_incomplete"] = bool(diagnostics.get("truncated")
                                     or diagnostics.get("invalid_records")
                                     or diagnostics.get("incomplete_tail_records"))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
