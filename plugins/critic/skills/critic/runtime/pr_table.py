"""Render the PR Review tables, with who found each finding, from raw Critic run reports.

Read-only: it parses the JSON that `critic.py run` printed and writes Markdown to stdout.
It launches no provider and decides nothing; the host still owns every finding decision.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from .core import FINDING_SCOPES, FINDING_TYPES, LEGACY_INTRODUCED_SCOPE
from .route_names import canonical_route

ROLE_ORDER = ("general", "specialist", "strong", "frontier")
SEVERITIES = ("P0", "P1", "P2", "P3")
DECISIONS = ("Fixed", "Deferred", "Accepted", "Rejected", "Dropped")
# A deferred P2 reads `until <kind> <gate name> — <backlog item>`: it names the gate that will
# close it and links its item (skills/critic/references/finding-closure.md, "P2: fix now or
# defer to a gate"). Gate and item are parsed as separate fields, so neither can stand in for the other.
DEFERRAL = re.compile(r"until\s+(?P<kind>feature-final|release|milestone)\s+(?P<gate>.+?)\s+[—–-]\s+(?P<item>\S.*)",
                      re.IGNORECASE)
# The item field starts with a URL, an issue (`#12`, `repo#12`, `owner/repo#12`), a Markdown link
# or a file path.
ITEM_LINK = re.compile(r"https?://\S|[\w.-]*(/[\w.-]+)?#\d+\b|\[[^\]]+\]\([^)\s]+\)|[\w./-]+\.md\b|[\w.-]+/[\w./-]+")
VERIFIER_WORDS = {"fix": "fix", "accept": "accept", "drop": "drop", "needs_evidence": "needs evidence"}


def _cell(text) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _duration(seconds) -> str:
    total = int(round(float(seconds or 0)))
    return f"{total // 60}m {total % 60}s" if total >= 60 else f"{total}s"


def reviewer(attempt: dict) -> str:
    """Stable reviewer label: role, assignment number and model, e.g. `Specialist 2 · claude/haiku`."""
    role = str(attempt.get("role") or "unknown")
    number = str(attempt.get("assignment_id") or "").rpartition(":")[2]
    route = str(attempt.get("route") or attempt.get("actual_model") or "?")
    label = role.capitalize()
    if role == "specialist" and number.isdigit():
        label += f" {number}"
    return f"{label} · {canonical_route(route)}"


def _group(attempt: dict) -> tuple:
    """Usefulness rows group by role and model, not by assignment number."""
    role = str(attempt.get("role") or "unknown")
    route = canonical_route(str(attempt.get("route") or "?"))
    rank = ROLE_ORDER.index(role) if role in ROLE_ORDER else len(ROLE_ORDER)
    return rank, role, route


def _group_label(role: str, route: str) -> str:
    return reviewer({"role": role, "route": route, "assignment_id": ""})


def _rank(severity: str) -> int:
    return SEVERITIES.index(severity) if severity in SEVERITIES else len(SEVERITIES)


def _scope_of(raw: dict):
    """The scope of a stored finding; a record from before 2026-12-08 holds `introduced` instead."""
    scope = raw.get("scope")
    return scope if scope in FINDING_SCOPES else LEGACY_INTRODUCED_SCOPE.get(raw.get("introduced"))


def _type_of(raw: dict):
    kind = raw.get("type")
    return kind if kind in FINDING_TYPES else None


def _closest(first, second):
    """Of two readings of one finding the scope nearest the diff wins: one reviewer tracing it to the PR is enough."""
    known = [s for s in (first, second) if s in FINDING_SCOPES]
    return min(known, key=FINDING_SCOPES.index) if known else None


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def collect(reports: list) -> tuple:
    """Return (findings, attempts) with one entry per distinct finding per run."""
    findings, attempts = [], []
    for run, report in enumerate(reports, start=1):
        verdicts, clusters, assessed = {}, {}, {}
        for number, row in enumerate((report.get("verification") or {}).get("clusters", ()) or ()):
            for ident in row.get("finding_ids", ()):
                verdicts[ident] = VERIFIER_WORDS.get(row.get("decision"), row.get("decision"))
                clusters[ident] = (f"cluster:{number}", str(row.get("title", "")))
                # the verifier's own rating; render() lets it raise a row, never lower it
                severity = row.get("assessed_severity")
                assessed[ident] = ("P1" if row.get("open_blocker") and severity not in ("P0", "P1")
                                   else severity if severity in SEVERITIES else None)
        seen = {}
        for attempt in report.get("attempts", ()):
            review = attempt.get("review")
            if attempt.get("status") != "completed" or not isinstance(review, dict):
                attempts.append((run, attempt))  # time spent without a review still counts
                continue
            if str(attempt.get("detail") or "").startswith("dedup:"):
                continue  # reused coverage, not a fresh review
            attempts.append((run, attempt))
            own_titles = set()
            for index, raw in enumerate(review.get("findings", ()), start=1):
                ident = f"{attempt.get('assignment_id')}:F{index}"
                severity = raw.get("severity", "P3")
                key = _norm(str(raw.get("title", ""))) or ident
                if ident in clusters:
                    key = clusters[ident][0]  # the verifier established one root cause
                elif key in own_titles:
                    key = ident  # two findings of one review are distinct, whatever their titles
                own_titles.add(key)
                if key in seen:
                    entry = seen[key]
                    entry["severity"] = min(entry["severity"], severity, key=_rank)
                    entry["found_by"].append(reviewer(attempt))
                    entry["groups"].append(_group(attempt))
                    entry["severities"].append(severity)
                    entry["ids"].append(ident)
                    entry["scope"] = _closest(entry["scope"], _scope_of(raw))
                    entry["type"] = entry["type"] or _type_of(raw)
                else:
                    entry = {"run": run, "severity": severity, "title": clusters[ident][1] if ident in clusters else str(raw.get("title", "")),
                             "found_by": [reviewer(attempt)], "groups": [_group(attempt)], "severities": [severity],
                             "ids": [ident], "verifier": None, "assessed": None,
                             "type": _type_of(raw), "scope": _scope_of(raw)}
                    seen[key] = entry
                    findings.append(entry)
                if verdicts.get(ident):
                    entry["verifier"] = verdicts[ident]
                if assessed.get(ident):
                    entry["assessed"] = min(entry["assessed"] or "P3", assessed[ident], key=_rank)
    findings.sort(key=lambda f: (f["run"], SEVERITIES.index(f["severity"]) if f["severity"] in SEVERITIES else 9))
    for number, entry in enumerate(findings, start=1):
        entry["number"] = f"F{number}"
    return findings, attempts


def _tag(entry: dict, severity: str) -> str:
    """`[P1][Data][In-diff]`: severity, type and scope. A finding that records neither (an older run) shows its severity bare."""
    parts = [severity] + [part for part in (entry.get("type"), (entry.get("scope") or "").capitalize()) if part]
    return "".join(f"[{part}]" for part in parts) if len(parts) > 1 else severity


def _decision_word(text: str):
    match = re.match(r"\W*([A-Za-z]+)", text)
    word = match.group(1).capitalize() if match else ""
    return word if word in DECISIONS else None


SAME_AS = re.compile(r"^\s*same as (F\d+)\s*$", re.IGNORECASE)


def _merge_duplicates(findings: list, decisions: dict) -> list:
    """`"F14": "Same as F10"` folds F14's reviewers into F10; numbers stay stable.

    Chains resolve to their surviving root; a cycle or an unknown target is an error, so
    no finding can silently vanish from the record.
    """
    by_number = {f["number"]: f for f in findings}
    known = set(by_number) | {ident for f in findings for ident in f["ids"]}
    for key in decisions:
        if key not in known:
            raise ValueError(f"decision key {key} matches no finding")

    def target_of(number):
        match = SAME_AS.match(decisions.get(number, ""))
        return match.group(1).upper() if match else None

    for number, text in decisions.items():
        if not re.fullmatch(r"F\d+", number) and SAME_AS.match(text):
            raise ValueError(f"'Same as' needs an F-number key, not {number}")
        if not SAME_AS.match(text) and _decision_word(text) is None:
            raise ValueError(f"{number}: decision must start with Fixed, Deferred, Accepted, Rejected, Dropped "
                             "or Same as")
        target = target_of(number)
        if target is not None and target not in by_number:
            raise ValueError(f"{number} is the same as {target}, which is not a finding")
    kept = []
    for f in findings:
        root, seen = f["number"], {f["number"]}
        while target_of(root) is not None:
            root = target_of(root)
            if root in seen:
                raise ValueError(f"'Same as' decisions form a cycle through {root}")
            seen.add(root)
        if root == f["number"]:
            kept.append(f)
            continue
        target = by_number[root]
        target["found_by"] += f["found_by"]
        target["groups"] += f["groups"]
        target["severities"] += f["severities"]
        target["ids"] += f["ids"]
        target["severity"] = min(target["severity"], f["severity"], key=_rank)
        target["scope"] = _closest(target["scope"], f["scope"])
        target["type"] = target["type"] or f["type"]
        target["verifier"] = target["verifier"] or f["verifier"]
        if f["assessed"]:
            target["assessed"] = min(target["assessed"] or "P3", f["assessed"], key=_rank)
    return kept


def _decision_for(finding: dict, decisions: dict) -> str:
    """One decision per row, whichever of its F-number or finding IDs carries it."""
    found = list(dict.fromkeys(decisions[k] for k in (finding["number"], *finding["ids"]) if k in decisions))
    if len(found) > 1:
        raise ValueError(f"{finding['number']} has conflicting decisions: {' / '.join(found)}")
    return found[0] if found else ""


def _check_deferral(finding: dict, severity: str, rest: str) -> None:
    number = finding["number"]
    if severity != "P2":
        raise ValueError(f"{number} is {severity}; only a P2 can be deferred")
    match = DEFERRAL.fullmatch(rest)
    gate = match.group("gate").split() if match else []
    kind = match.group("kind").lower() if match else ""
    named = gate and all(re.search(r"\w", part) for part in gate)
    if not named or (kind == "release" and len(gate) < 2) or (kind == "feature-final" and len(gate) != 1):
        raise ValueError(f"{number}: a deferred P2 needs 'until <gate> — <backlog item>', where the gate is "
                         "feature-final <id>, release <product> <version or train> or milestone <name>")
    if not ITEM_LINK.match(match.group("item")):
        raise ValueError(f"{number}: a deferred P2 needs a link to its backlog item after the gate")


def render(reports: list, decisions: dict) -> str:
    findings, attempts = collect(reports)
    findings = _merge_duplicates(findings, decisions)
    for key in decisions:  # finding IDs repeat across runs; a key must name one surviving row
        if sum(key == f["number"] or key in f["ids"] for f in findings) > 1:
            raise ValueError(f"decision key {key} matches several findings; use the F-number")
    lines = ["| # | Severity | Run | Found by | Finding | Decision |", "|---|---|---|---|---|---|"]
    for f in findings:
        found = ", ".join(dict.fromkeys(f["found_by"]))
        if f["verifier"]:
            found += f" (verifier: {f['verifier']})"
        decision = _decision_for(f, decisions)
        word = _decision_word(decision)
        decision = decision or "{Fixed|Deferred|Accepted|Rejected}: {commit, gate or reason}"
        # a verifier may raise a row's severity for these checks, never lower it: advisory or
        # partial assessments must not turn a reported blocker into something deferrable
        severity = min(f["severity"], f["assessed"] or f["severity"], key=_rank)
        if word == "Dropped" and severity != "P3":
            raise ValueError(f"{f['number']} is {severity}; only a P3 can be dropped")
        if word:
            rest = re.sub(r"^\W*[A-Za-z]+\W*", "", decision).strip()
            if word == "Deferred":
                _check_deferral(f, severity, rest)
            joiner = " " if re.match(r"(in|as|until) ", rest) else ": "  # "**Fixed** in abc123"
            decision = f"**{word}**{joiner}{rest}" if rest else f"**{word}**"
        lines.append(f"| {f['number']} | {_tag(f, f['severity'])} | {f['run']} | {_cell(found)} | {_cell(f['title'])} | {_cell(decision)} |")
    if not findings:
        lines.append("| — | — | — | — | No findings | — |")

    groups = {}
    for run, attempt in attempts:
        key = _group(attempt)
        g = groups.setdefault(key, {"runs": set(), "seconds": 0.0, "counts": dict.fromkeys(SEVERITIES, 0),
                                    "fixed": 0, "only": 0})
        g["runs"].add(run)
        g["seconds"] += float(attempt.get("duration_seconds") or 0)
    for f in findings:
        word = _decision_word(_decision_for(f, decisions))
        finders = list(dict.fromkeys(f["groups"]))
        own = {}
        for key, severity in zip(f["groups"], f["severities"]):
            # once per finding, at the highest severity this reviewer reported for it
            own[key] = min(own.get(key, severity), severity, key=_rank)
        for key in finders:
            g = groups[key]
            if own[key] in g["counts"]:
                g["counts"][own[key]] += 1
            g["fixed"] += word == "Fixed"
            g["only"] += len(finders) == 1
    have_decisions = bool(decisions)
    lines += ["", "| Reviewer | Runs | Time | P0 | P1 | P2 | P3 | Fixed | Unique |",
              "|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(groups):
        g = groups[key]
        c = g["counts"]
        fixed = str(g["fixed"]) if have_decisions else "—"
        lines.append(f"| {_group_label(key[1], key[2])} | {len(g['runs'])} | {_duration(g['seconds'])} | "
                     f"{c['P0']} | {c['P1']} | {c['P2']} | {c['P3']} | {fixed} | {g['only']} |")
    lines += ["", "| Verifier run | Status | Mode | Route | Time | Dispatches | Provider calls | Outcome |",
              "|---|---|---|---|---|---|---|---|"]
    for run, report in enumerate(reports, start=1):
        receipt = report.get("verification")
        if not isinstance(receipt, dict):
            outcome = "Missing verification receipt; execution and completion unknown"
            closure = report.get("finding_closure", report.get("closure"))
            if isinstance(closure, dict) and closure.get("state"):
                outcome += "; closure: " + str(closure["state"])
            lines.append(f"| {run} | not reported | unknown | unknown | unknown | unknown | unknown | {_cell(outcome)} |")
            continue
        duration = receipt.get("duration_seconds")
        dispatches = receipt.get("generation_dispatches")
        # Older receipts used provider_calls for command dispatch. Preserve that
        # evidence explicitly; never reinterpret it as measured API usage.
        legacy = "generation_dispatches" not in receipt and receipt.get("provider_calls") is not None
        calls = receipt.get("provider_calls") if not legacy or receipt.get("provider_calls") == 0 else None
        outcome = [str(receipt["reason"])] if receipt.get("reason") else []
        if legacy and receipt.get("provider_calls") != 0:
            outcome.append("legacy call count: " + str(receipt["provider_calls"]))
        batches = receipt.get("batches")
        if isinstance(batches, list) and len(batches) > 1:
            # A long review is verified in several calls; say which of them decided and which did not.
            good = [b.get("index") for b in batches if isinstance(b, dict) and b.get("status") == "completed"]
            bad = [str(int(b.get("index", 0)) + 1) for b in batches if isinstance(b, dict) and b.get("status") != "completed"]
            outcome.append(f"{len(batches)} batches, {len(good)} decided" + (f"; batch {', '.join(bad)} left open" if bad else ""))
            used = [(str(int(b.get("index", 0)) + 1), b.get("route"), b.get("actual_model")) for b in batches
                    if isinstance(b, dict) and b.get("status") != "skipped" and b.get("route")]
            if len({route for _, route, _ in used}) > 1 or len({model for _, _, model in used}) > 1:
                outcome.append("routes: " + ", ".join(f"batch {n} {route}" + (f" ({model})" if model else "")
                                                       for n, route, model in used))
        closure = report.get("finding_closure", report.get("closure"))
        if isinstance(closure, dict) and closure.get("state"):
            outcome.append("closure: " + str(closure["state"]))
        cells = [run, receipt.get("status") or "unknown", receipt.get("mode") or "unknown",
                 canonical_route(receipt.get("route") or "unknown"), _duration(duration) if duration is not None else "unknown",
                 dispatches if dispatches is not None else "unknown",
                 calls if calls is not None else "unknown", "; ".join(outcome) or "not reported"]
        lines.append("| " + " | ".join(_cell(value) for value in cells) + " |")
    checks = [report.get("verification") for report in reports if isinstance(report.get("verification"), dict)]
    ran = [v for v in checks if v.get("status") == "completed"]
    if ran:
        total = {k: sum(int((v.get("counts") or {}).get(k, 0)) for v in ran) for k in VERIFIER_WORDS}
        routes = sorted({canonical_route(str(part.get("route") or v.get("route") or "")) for v in ran
                         for part in (v["batches"] if isinstance(v.get("batches"), list) and len(v["batches"]) > 1 else [v])
                         if isinstance(part, dict) and (part.get("route") or v.get("route")) != "mixed"
                         and (part.get("route") or v.get("route")) and part.get("status") == "completed"})
        label = "Verifier" + (f" · {canonical_route(routes[0])}" if len(routes) == 1 else "")
        lines.append("")
        advisory = any(v.get("mode") == "advisory" for v in ran)
        lines.append(f"**{label}** {'advised on' if advisory else 'decided'} {sum(total.values())} root causes: "
                     f"{total['fix']} fix, {total['accept']} accept, {total['drop']} drop, "
                     f"{total['needs_evidence']} needs evidence.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="critic.py pr-table",
        description="Print the PR Review findings table with who found each finding, plus per-reviewer stats.")
    parser.add_argument("reports", nargs="+", type=Path, help="raw `critic.py run` JSON reports, in run order")
    parser.add_argument("--decisions", type=Path,
                        help='JSON object mapping F-number or finding id to "Fixed: ...", '
                             '"Deferred: until <gate> — <backlog link>" (a P2), "Accepted: ...", '
                             '"Rejected: ...", "Dropped: ..." or "Same as F3" (a duplicate)')
    args = parser.parse_args(argv)
    try:
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
        decisions = json.loads(args.decisions.read_text(encoding="utf-8")) if args.decisions else {}
    except (OSError, ValueError) as exc:
        print(f"pr-table: {exc}", file=sys.stderr)
        return 2
    if not all(isinstance(r, dict) and isinstance(r.get("attempts"), list) for r in reports):
        print("pr-table: each report must be a raw `critic.py run` JSON object with an attempts list",
              file=sys.stderr)
        return 2
    if not isinstance(decisions, dict):
        print("pr-table: the decisions file must be a JSON object", file=sys.stderr)
        return 2
    try:
        text = render(reports, {(str(k).upper() if re.fullmatch(r"[fF]\d+", str(k)) else str(k)): str(v)
                              for k, v in decisions.items()})
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        print(f"pr-table: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0
