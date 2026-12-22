"""One-round closure: the host decides every finding once, and merge-readiness is derived, never asserted.

Owner decision 2026-12-08 (references/finding-closure.md). A change gets one review. The reviewer gave the fix, so
the author applies it with a test and the finding is closed. Only a P0 fix goes back to the reviewer, once, as a
delta check; nothing else does and there is no second round. Owner decision 2026-12-09: a reviewer is a consultant,
not a gate. There is no `rethink` hold, and the delta check is advice: a check that returned a review is done, and a
P0 it did not confirm stays open until the host fixes it again per its advice, with no further check. This module is
pure: it validates one decision and derives the closure state from a record. It calls no provider and keeps no state.

Severity says how bad a finding is; the outcome says what the host did about it. An agent never refutes a P0 or
accepts its risk: that is `escalate`, then `owner` with the owner's words.
"""
from __future__ import annotations

from dataclasses import dataclass

from .core import Review, require, text

POLICY_REVISION = "finding-closure-4"
# What the host did. `owner` is the owner's own decision on a P0 (their words are the reference); `escalate` hands a
# P0 the agent wants to refute or accept to the owner and closes nothing.
ACTIONS = frozenset({"fixed", "refuted", "downgraded", "backlog", "invalid", "dropped", "owner", "escalate"})
# Where the defect sits, as a finding's `scope`; `baseline` is the earlier name of `risk` and stays readable.
SCOPES = frozenset({"in-diff", "adjacent", "risk", "baseline"})
ALLOWED = {
    "P0": frozenset({"fixed", "owner", "escalate"}),
    "P1": frozenset({"fixed", "refuted", "downgraded", "backlog"}),
    "P2": frozenset({"fixed", "backlog", "invalid"}),
    "P3": frozenset({"fixed", "dropped"}),
}
# A fix of a blocker names the test that fails before the fix; a backlog entry names its link; `owner` the owner's
# words. The reference is that record. Every other outcome needs only its reason.
REFERENCE_REQUIRED = {"P0": frozenset({"fixed", "owner"}), "P1": frozenset({"fixed", "backlog"}),
                      "P2": frozenset({"backlog"}), "P3": frozenset()}
AGENT_CANNOT_CLOSE_P0 = frozenset({"refuted", "downgraded", "backlog", "invalid", "dropped"})
STATUSES = ("merge-ready", "report-required", "owner-escalation", "delta-check-required", "delta-check-unavailable",
            "review-incomplete", "fable-review-missing", "open-findings", "open-limitations", "self-review-missing")


@dataclass(frozen=True)
class Disposition:
    action: str
    scope: str
    rationale: str
    evidence: str
    followup: str | None = None  # the commit that fixed again after the delta check's advice (`critic.py close` verifies it)


def check_outcome(ident: str, severity: str, action: str) -> None:
    """The one table of allowed outcomes by severity."""
    require(severity in ALLOWED, "unknown finding severity")
    require(action in ACTIONS, "unknown closure action")
    require(not (severity == "P0" and action in AGENT_CANNOT_CLOSE_P0),
            f"{ident}: an agent cannot refute a P0 or accept its risk; that is the owner's "
            "(outcome owner, with the owner's words)")
    require(action in ALLOWED[severity],
            f"{ident}: {action} is not an outcome of a {severity} finding (allowed: {', '.join(sorted(ALLOWED[severity]))})")


def disposition(finding: dict, action: str, scope: str,
                rationale: str, evidence: str, ident: str = "finding", followup: str | None = None) -> Disposition:
    """Validate one host decision against its severity. `rationale` is the reason, `evidence` the reference."""
    require(type(action) is str, "unknown closure action")
    require(type(scope) is str and scope in SCOPES, "unknown finding scope")
    text(rationale, "host rationale", 4000)
    text(evidence, "host evidence", 4000)
    check_outcome(ident, finding["severity"], action)
    require(followup is None or (type(followup) is str and followup.strip() and action == "fixed"),
            f"{ident}: followup is the commit of a `fixed` outcome")
    return Disposition(action, scope, rationale, evidence, followup)


def closes(severity: str, action: str) -> bool:
    """Whether this outcome ends the finding. A P0 `fixed` still waits for its delta check; `escalate` closes nothing."""
    return action in ALLOWED[severity] and action != "escalate" and not (severity == "P0" and action == "fixed")


def assess(review: Review, ids: tuple[str, ...], decisions: dict[str, Disposition],
           resolved: set[str]) -> str:
    """The state of one review answer: `missing-evidence`, `rework` (a blocker is open), `needs-triage` (an
    unrecorded P2) or `satisfied`. `resolved` holds the findings a delta check confirmed fixed."""
    require(len(ids) == len(review.findings), "finding identity mismatch")
    if review.limitations or review.verdict == "INSUFFICIENT_EVIDENCE":
        return "missing-evidence"
    pending = False
    for ident, finding in zip(ids, review.findings):
        if ident in resolved:
            continue
        decision = decisions.get(ident)
        severity = finding["severity"]
        if severity in ("P0", "P1"):
            if decision is None or not closes(severity, decision.action):
                return "rework"
        elif severity == "P2" and decision is None:
            pending = True
    return "needs-triage" if pending else "satisfied"


def read_decisions(value, known: dict[str, str]) -> dict:
    """The host's decisions file: `{dispositions: [{id, outcome, reason, reference?, severity?}], closed_limitations,
    self_review}`, keyed by finding id. `known` maps every id the reports (and the delta check) hold
    to its severity; an unknown id, a severity that differs from the report's, a repeated id or an outcome the
    severity does not allow is refused. The retired `design_decision` key is accepted and ignored."""
    require(type(value) is dict and set(value) <= {"dispositions", "closed_limitations", "design_decision", "self_review"},
            "decisions file keys are dispositions, closed_limitations, self_review")
    rows = value.get("dispositions", [])
    require(type(rows) is list, "dispositions must be a list")
    decided: dict[str, dict] = {}
    for item in rows:
        require(type(item) is dict and {"id", "outcome"} <= set(item)
                and set(item) <= {"id", "outcome", "reason", "reference", "severity", "followup"},
                "a disposition is {id, outcome, reason, reference?, followup?}")
        ident, outcome = item["id"], item["outcome"]
        require(type(outcome) is str, "a disposition outcome is text")
        require(type(ident) is str and ident in known, f"unknown finding id {ident!r}: it is in no report")
        require(ident not in decided, f"{ident}: decided twice")
        severity = known[ident]
        require(item.get("severity", severity) == severity,
                f"{ident}: severity {item.get('severity')} differs from the report's {severity}; a host cannot change it")
        check_outcome(ident, severity, outcome)
        require(item.get("followup") is None or (type(item["followup"]) is str and item["followup"].strip()
                                                 and outcome == "fixed" and severity == "P0"),
                f"{ident}: followup is the commit that fixed a P0 again after the delta check's advice (outcome fixed)")
        if outcome != "escalate":
            text(item.get("reason"), f"{ident} reason", 4000)
            if outcome in REFERENCE_REQUIRED[severity]:
                text(item.get("reference"), f"{ident} reference (test, link or owner words)", 4000)
        decided[ident] = item
    closed = value.get("closed_limitations", [])
    require(type(closed) is list and all(type(x) is str for x in closed), "closed_limitations is a list of gap texts")
    return {"decided": decided, "closed_limitations": closed, "self_review": value.get("self_review")}


def report_required() -> dict:
    """The closure of a close that was given no report: never merge-ready, whatever the heads say (R1 and above)."""
    why = ("no original review report was passed: the review's own report is the only evidence that a review "
           "happened and what it found; pass --report FILE")
    return {"policy_revision": POLICY_REVISION, "status": "report-required", "merge_ready": False,
            "blockers": [{"status": "report-required", "why": why}], "findings": [], "p0": [], "fixed_p0": [],
            "delta_check_required": False, "delta_check_unavailable": False, "delta_check_required_ids": [],
            "new_p0": [], "advice_open": [], "followup_refused": {},
            "delta_check": None, "unrecorded_p2": [], "self_review_line": None, "integration_approved": False}


def derive(facts: dict, decisions: dict | None, *, delta_ok: bool = True, delta_reverts: bool = False,
           reverts: bool = False, self_review_needed: bool = True, reviewed: str | None = None,
           final: str | None = None, unchanged: bool = False, followup_ok=frozenset(),
           followup_why: dict | None = None, fix_restored: bool = False, restored_ids=frozenset()) -> dict:
    """Merge-readiness, computed from the original reports and the host's decisions.

    `facts` (reports.py): `findings` [{id, severity, title, found_by}], `limitations` [gap], `delta` (the normalised
    delta-check report, or None). `decisions` is `read_decisions` output (None: none yet).
    The caller reads Git and says: `delta_ok` the delta check ran on the reviewed head's line, no later than the final
    head; `delta_reverts` / `reverts` the delta head / final head has the very tree the P0 was found in (a fix that was
    undone fixes nothing); `unchanged` the final tree is the reviewed tree (a fix of any severity changed nothing);
    `followup_ok` the ids whose disposition names a `followup` commit that `critic.py close` verified against Git (it
    descends from the delta check's head, is on the line to the final head, and changes something); `followup_why`
    says why one was refused; `fix_restored` the paths the delta check's fix changed are back at their reviewed
    content at the final head (undone, unless a verified followup fixed that P0 another way); `reviewed` and `final`
    the full ids a self-review must name.

    The delta check is advice. One that returned a review is done, whatever its diagnostics say. A fixed P0 it did not
    confirm, and a P0 it found that the host marked fixed, stay open (`open-findings`) until their own `followup` commit
    is verified; there is no second check and no owner round. A check that could not run or returned no review is
    terminal (`delta-check-unavailable`): the merge stays blocked, with no retry and no substitute reviewer.
    """
    decisions = decisions or {"decided": {}, "closed_limitations": [], "self_review": None}
    decided = decisions["decided"]
    delta = facts.get("delta")
    followup_why = followup_why or {}
    # A check that returned no review (unavailable, quota, unreadable) is not a check: the attempt is terminal.
    checked = delta is not None and bool(delta.get("answered", True))
    rows = [dict(f) for f in facts["findings"]]
    delta_rows = [dict(f, found_by=delta["role"]) for f in delta["findings"]] if delta else []
    for row in rows + delta_rows:
        row["outcome"] = decided.get(row["id"], {}).get("outcome")
    p0 = [r["id"] for r in rows if r["severity"] == "P0"]
    fixed_p0 = [r["id"] for r in rows if r["severity"] == "P0" and r["outcome"] == "fixed"]
    # `escalate` is the one way a P0 reaches the owner: the host wants to refute or accept it instead of fixing it.
    escalated = [r["id"] for r in rows + delta_rows if r["severity"] == "P0" and r["outcome"] == "escalate"]
    unfixed_p0 = [r["id"] for r in rows if r["severity"] == "P0" and r["outcome"] is None]
    if delta:
        require(delta_ok, "the delta check must sit on the reviewed head's line, no later than the final head")
    resolved = set(delta["resolved"]) if checked else set()
    require(not delta or set(delta["assigned"]) <= set(p0), "the delta check was assigned a finding that is not an original P0")
    restored = set(fixed_p0) if fix_restored else set(restored_ids)
    owed = [i for i in fixed_p0 if not (reverts or delta_reverts or unchanged or (i in restored and i not in followup_ok))]
    pending = owed if delta is None else []  # no check was run yet: dispatch it
    unavailable = owed if (delta is not None and not checked) else []  # attempted, no review: terminal, blocks
    # Advice, not escalation: a fixed P0 the check did not confirm resolved stays open until the host fixes it again,
    # and says which commit did (`followup`, verified by Git); a commit the disposition does not name fixes nothing.
    advice = [i for i in fixed_p0 if checked and i not in resolved]
    # A fixed P0 the one check was never assigned has no reviewer's read of its fix: its own followup commit cannot
    # stand in for one, so it stays open until it is added to the check or escalated.
    unassigned = [i for i in advice if i not in set(delta["assigned"])]
    advice_open = [i for i in advice if i in unassigned or i not in followup_ok]
    # The paths a fix changed sit back at their reviewed content: the fix was undone, unless a verified followup
    # commit fixed that P0 another way (it restores the first fix's paths and changes others).
    reverted = fixed_p0 if reverts or delta_reverts else [i for i in fixed_p0 if i in restored and i not in followup_ok]
    # Nothing changed between the reviewed and the final tree: no `fixed` outcome of any severity can be true.
    nothing_changed = [r["id"] for r in rows if r["outcome"] == "fixed"] if unchanged else []
    reverted = reverted + [i for i in nothing_changed if i not in reverted]
    # A P0 the check itself found is an ordinary finding: the host fixes it (no further check) or escalates it. A
    # `fixed` outcome needs a head after the check's own.
    new_p0 = [r["id"] for r in delta_rows if r["severity"] == "P0"]
    new_unfixed = [i for i in new_p0 if decided.get(i, {}).get("outcome") == "fixed" and i not in followup_ok]
    open_findings = [r["id"] for r in rows + delta_rows if r["severity"] in ("P0", "P1") and r["outcome"] is None]
    limitations = [g for g in facts["limitations"] if g not in decisions["closed_limitations"]]
    require(set(decisions["closed_limitations"]) <= set(facts["limitations"]),
            "closed_limitations names a gap that no report lists")
    blockers: list[dict] = []
    if escalated:
        blockers.append({"status": "owner-escalation", "findings": escalated,
                         "why": "a P0 the host wants to refute or accept instead of fixing: the owner decides "
                                "(outcome owner, with the owner's words); there is no further round"})
    if pending:
        blockers.append({"status": "delta-check-required", "findings": pending,
                         "why": "a P0 was fixed: one delta check of only that fix by the reviewer that found it, "
                                "covering every outstanding P0 (or an owner decision on it)"})
    if unavailable:
        reason = delta.get("reason") or "no-review-returned"
        blockers.append({"status": "delta-check-unavailable", "findings": unavailable, "reason": reason,
                         "why": f"the one P0 delta check could not run or returned no review ({reason}). It blocks the "
                                "merge: unavailability is not retried and no other reviewer takes its place; only the "
                                "owner's decision on the P0 (outcome owner) releases it"})
    incomplete = list(facts.get("incomplete", []))
    if incomplete:
        blockers.append({"status": "review-incomplete", "reviews": incomplete,
                         "why": "a review the run required did not complete: no findings from it can be assumed absent"})
    if facts.get("fable_owed") and not facts.get("fable_review"):
        blockers.append({"status": "fable-review-missing",
                         "why": "the run owes the blind second review of the head; only a report whose review has role "
                                "fable (--report) clears it"})
    open_all = list(dict.fromkeys(open_findings + reverted + advice_open + new_unfixed))
    if open_all:
        blockers.append({"status": "open-findings", "findings": open_all,
                         "why": ("a P0 marked fixed sits on the very tree it was found in: the fix was undone; "
                                 if set(reverted) & set(fixed_p0) else "")
                         + ("marked fixed but nothing changed: the final tree is the reviewed tree; "
                            if nothing_changed else "")
                         + ("the delta check did not confirm the P0 resolved: fix it per the delta check's advice and "
                            "record the fixing commit as the disposition's `followup` (a commit after the check's head, "
                            "on the line to the final head, that changes something); no further check; "
                            if [i for i in advice_open if i not in unassigned] else "")
                         + "".join(f"{i}: was not assigned to the one check: no reviewer read its fix; include it in the "
                                   "check or escalate it (outcome escalate, then owner); " for i in unassigned)
                         + ("a P0 found by the delta check is marked fixed without a verified `followup` commit; "
                            if new_unfixed else "")
                         + "".join(f"{i}: followup refused ({followup_why[i]}); " for i in open_all if i in followup_why)
                         + "every P0/P1 needs an allowed outcome"})
    if limitations:
        blockers.append({"status": "open-limitations", "limitations": limitations,
                         "why": "a limitation with blocks true is open"})
    self_review = decisions["self_review"]
    pr_line = None
    if self_review is not None:
        require(type(self_review) is dict and set(self_review) == {"reviewed", "final", "tests"}
                and type(self_review["tests"]) is list and self_review["tests"]
                and all(type(x) is str and x.strip() for x in self_review["tests"])
                and type(self_review["reviewed"]) is str and type(self_review["final"]) is str,
                "self_review is {reviewed, final, tests: [suites that passed]} with at least one suite")
        if reviewed is not None and final is not None:
            require(self_review["reviewed"] == reviewed and self_review["final"] == final,
                    "self_review must cover the full fix delta, reviewed head to final head")
        pr_line = (f"self-review: {self_review['reviewed'][:12]}..{self_review['final'][:12]}, "
                   f"tests: {', '.join(self_review['tests'])} passed")
    elif self_review_needed:
        blockers.append({"status": "self-review-missing",
                         "why": "no self-review of the full fix delta; no line, no merge"})
    status = blockers[0]["status"] if blockers else "merge-ready"
    shown = [{k: r.get(k) for k in ("id", "severity", "title", "found_by", "outcome")} for r in rows + delta_rows]
    return {"policy_revision": POLICY_REVISION, "status": status, "merge_ready": not blockers,
            "blockers": blockers, "findings": shown, "p0": p0, "fixed_p0": fixed_p0,
            "delta_check_required": bool(pending), "delta_check_unavailable": bool(unavailable),
            "delta_check_required_ids": pending + [i for i in unfixed_p0 if pending],
            "new_p0": new_p0, "advice_open": advice_open, "followup_refused": dict(followup_why),
            "delta_check": None if delta is None else {k: delta.get(k) for k in
                                                       ("role", "assigned", "resolved", "answered", "diagnostics", "reason")},
            "unrecorded_p2": [r["id"] for r in rows + delta_rows if r["severity"] == "P2" and r["outcome"] is None],
            "self_review_line": pr_line, "integration_approved": False}
