"""The original review reports as the one source of a closure's findings (`critic.py close`).

Owner decision 2026-12-08 on the threat model: `close` protects against an honest agent's mistake, not against a host
that forges reports. So `close` does not take a finding list from the host. It reads the reports the reviewers
produced, derives every finding id, severity and limitation from them, and checks that they describe
the reviewed base and head. The host adds only its decisions, keyed by finding id. Nothing is signed or stored.

Three shapes carry the same facts and all normalise to one:
- `critic.py run` JSON (`attempts`, `targets`): finding id `<invocation_id>:<index>`;
- the host-native summary (`summary.closure.original_report`) with its findings map;
- the generic form `{targets, reviews: [{attempt_id, role, limitations, findings: [{id, severity, title, type?, scope?}]}]}`
  (also how the host hands over a Fable answer, which no run produces).
The delta check of a P0 fix is a second report: the stateless correction result (`scope: recheck`) or the host-native
`summary.closure.delta_check`; it normalises to `{role, before_head, after_head, assigned, resolved, answered,
findings}` and its findings are the delta findings `D1`, `D2`, ...
"""
from __future__ import annotations

import re

from .core import FINDING_SCOPES, FINDING_TYPES, require, scope_severity
from .route_names import canonical_route

SEVERITIES = ("P0", "P1", "P2", "P3")
ROLES = ("general", "specialist", "strong", "frontier", "fable")
ALIAS = re.compile(r"F([1-9][0-9]*)")
# A stateless check result that says the check has not run yet, as opposed to one that ran and failed.
NOT_RUN_REASONS = frozenset({"host-self-review-and-tests-required"})


def _object(value, label: str) -> dict:
    require(type(value) is dict, label + " must be a JSON object")
    return value


def _finding(item, ident: str, *, initial: bool = False) -> dict | None:
    """One finding of a report. `type` and `scope` are carried when the report has them.

    `initial` marks a finding of an initial review: it is read by the same rule as `Review.load` (a `risk` P1 is
    capped to P2 with `reported_severity` kept, a `risk` P3 is dropped, a P0 is never lowered). A delta check, an
    amendment or an adjudication reads `scope` against the original base and is never capped, as `cap_risk=False`
    does on the wire; it still drops a `risk` P3: this returns None and the caller skips the row. A finding without `scope` (a legacy record, or a report that
    predates the flag) is read as it stands: it is never capped, whatever its retired `introduced` flag said. A
    finding without a `type` is also legacy and may keep a stored `risk` P3.
    """
    require(type(item) is dict and item.get("severity") in SEVERITIES, "a finding needs a severity P0 to P3")
    title = item.get("title", "")
    require(type(title) is str, "a finding title is text")
    kind, scope = item.get("type"), item.get("scope")
    require(kind is None or kind in FINDING_TYPES, "a finding type is one of " + ", ".join(FINDING_TYPES))
    require(scope is None or scope in FINDING_SCOPES, "a finding scope is one of " + ", ".join(FINDING_SCOPES))
    row = {"id": ident, "severity": item["severity"], "title": title[:300]}
    if kind is not None:
        row["type"] = kind
    if scope is not None:
        row["scope"] = scope
        severity, reported = scope_severity(item["severity"], scope, cap_risk=initial, legacy=kind is None)
        if severity is None:
            return None
        row["severity"] = severity
        # A finding the host already capped (a native export) keeps the severity its reviewer reported.
        if reported or (scope == "risk" and row["severity"] == "P2" and item.get("reported_severity") == "P1"):
            row["reported_severity"] = "P1"
    return row


def _kept(rows) -> list[dict]:
    """The rows a report keeps: a finding `scope_severity` drops (a `risk` P3) is skipped, never an error."""
    return [row for row in rows if row is not None]


def _targets(raw) -> list[dict]:
    require(type(raw) is list and raw, "report has no targets: it cannot be matched to the reviewed base and head")
    rows = []
    for item in raw:
        require(type(item) is dict and all(type(item.get(k)) is str for k in ("repo", "base", "head")),
                "a report target is {repo, base, head}")
        row = {k: item[k] for k in ("repo", "base", "head")}
        # Optional: the repository identity recorded at review time, for a review worktree that is gone by now.
        if type(item.get("identity")) is str and item["identity"]:
            row["identity"] = item["identity"]
        rows.append(row)
    return rows


KINDS = ("initial", "amendment", "adjudication")


def _review(attempt: str, role, limitations, findings, *, role_optional: bool = False,
            target=None, kind=None, binding=None) -> dict:
    require(type(attempt) is str and attempt, "a review needs an attempt id")
    # A generic report may leave the role out (the finding then goes to the tier's rechecker); an unknown role is
    # refused everywhere, and a `critic.py run` attempt always has one.
    require((role is None and role_optional) or role in ROLES, "a review's role is one of " + ", ".join(ROLES))
    require(type(limitations) is list and all(type(g) is str for g in limitations), "limitations are texts")
    # A report that still carries the retired `approach` is read and the value dropped: it holds nothing.
    review = {"attempt_id": attempt, "role": role, "limitations": list(limitations), "findings": findings}
    # Provenance of a native amendment or adjudication: the kind of review and the target it read.
    require(kind is None or kind in KINDS, "a review's kind is one of " + ", ".join(KINDS))
    if kind is not None:
        review["kind"] = kind
    if binding is not None:
        review["binding"] = binding
    if target is not None:
        review["target"] = _targets([target])[0]
    return review


def reviewer_binding(raw) -> dict | None:
    if type(raw) is not dict or not all(type(raw.get(key)) is str and raw[key] for key in ("route", "effort")):
        return None
    return {"route": canonical_route(raw["route"]), "effort": raw["effort"]}


def fable_obligation(raw):
    if raw is None:
        return None
    binding = reviewer_binding(raw)
    require(binding is not None, "the blind review obligation needs a route and effort")
    return binding


def _run(raw) -> dict:
    """What the run itself says about completeness: reviews it required that did not complete, and a Fable review it
    still owes. A generic report may carry both (`incomplete`, `fable_owed`)."""
    incomplete = raw.get("incomplete", [])
    require(type(incomplete) is list and all(type(x) is str for x in incomplete), "run incomplete is a list of ids")
    return {"incomplete": list(incomplete), "fable_owed": raw.get("fable_owed") is True,
            "fable_binding": fable_obligation(raw.get("fable_binding"))}


def original(raw) -> dict:
    """Normalise one original report to `{targets, reviews, run}`; refuse a shape that is none of the three."""
    raw = _object(raw, "report")
    if "reviews" in raw:
        reviews = []
        require(type(raw["reviews"]) is list and raw["reviews"], "a report has at least one review")
        for row in raw["reviews"]:
            row = _object(row, "review")
            found = row.get("findings")
            require(type(found) is list, "review findings are a list")
            ids = [_object(f, "finding").get("id") for f in found]
            require(all(type(i) is str and i for i in ids), "every finding has an id")
            # An amendment or an adjudication is read like a delta check: scope is not capped there.
            initial = row.get("kind") in (None, "initial")
            reviews.append(_review(row.get("attempt_id"), row.get("role"),
                                   row.get("limitations", []), _kept(_finding(f, f["id"], initial=initial) for f in found),
                                   role_optional=True, target=row.get("target"), kind=row.get("kind"),
                                   binding=reviewer_binding(row)))
        return {"targets": _targets(raw.get("targets")), "reviews": reviews,
                "run": _run(_object(raw.get("run", {}), "run"))}
    if "attempts" in raw:
        reviews = []
        for attempt in raw["attempts"]:
            record = _object(attempt, "attempt").get("review")
            if attempt.get("status") != "completed" or record is None:
                continue
            record = _object(record, "review")
            ident = attempt.get("invocation_id")
            # A wave-2 attempt (a recheck) holds its assessment and was loaded uncapped (`cap_risk=False`): it is read
            # that way here, so a `risk` P1 it kept stays P1.
            reviews.append(_review(ident, attempt.get("role"),
                                   list(record.get("limitations", [])),
                                   _kept(_finding(f, f"{ident}:{i}", initial=attempt.get("assessment") is None)
                                         for i, f in enumerate(record.get("findings", [])))))
        require(reviews, "the run report holds no completed review")
        # A required attempt that did not complete, or a role the ladder never ran, is an incomplete review.
        missing = [str(a.get("invocation_id") or a.get("assignment_id") or "attempt") for a in raw["attempts"]
                   if type(a) is dict and a.get("required") and a.get("status") != "completed"]
        missing += [str(i) for i in raw.get("unrun_assignment_ids") or []] + [str(r) for r in raw.get("pending_roles") or []]
        return {"targets": _targets(raw.get("targets")), "reviews": reviews,
                "run": _run({"incomplete": missing, "fable_owed": raw.get("fable_required"),
                             "fable_binding": raw.get("fable_binding")})}
    summary = raw.get("summary")
    block = summary.get("closure", {}).get("original_report") if type(summary) is dict and type(summary.get("closure")) is dict else None
    if block is not None:
        result = original(block)
        handoff = summary.get("fable_handoff")
        if type(handoff) is dict and handoff.get("required") is True:
            result["run"]["fable_owed"] = True
            result["run"]["fable_binding"] = fable_obligation(handoff.get("binding"))
        return result
    raise_unknown = "report is none of: a critic.py run report, a host-native result with its summary, or {targets, reviews}"
    require(False, raise_unknown)


def embedded_delta(raw):
    """The delta check a host-native result carries in its summary, or None. Any check that ran belongs to the closure."""
    summary = raw.get("summary") if type(raw) is dict else None
    closure = summary.get("closure") if type(summary) is dict else None
    check = closure.get("delta_check") if type(closure) is dict else None
    return check if type(check) is dict else None


def delta(raw) -> dict:
    """Normalise the report of the one P0 delta check."""
    raw = _object(raw, "delta report")
    summary = raw.get("summary")
    if type(summary) is dict and type(summary.get("closure")) is dict and "delta_check" in summary["closure"]:
        raw = _object(summary["closure"]["delta_check"], "delta check")
    require("assigned_finding_ids" in raw and ("assessment" in raw or "resolved" in raw),
            "delta report is a correction result (scope recheck) or a host-native delta_check")
    origin = raw.get("original_attempt_id")

    def full(ident):
        # A correction result names findings by the alias F<n> of its origin review; a host-native one by full id.
        found = ALIAS.fullmatch(ident) if type(ident) is str and "assessment" in raw else None
        if found is None:
            return ident
        require(type(origin) is str and origin, "an alias finding id needs original_attempt_id")
        return f"{origin}:{int(found.group(1)) - 1}"

    require(type(raw["assigned_finding_ids"]) in (list, tuple)
            and all(type(i) is str for i in raw["assigned_finding_ids"]), "delta report assigned ids are a list of ids")
    assigned = [full(i) for i in raw["assigned_finding_ids"]]
    # A stateless check that gave no answer carries `assessment: null` (and `review: null`): unanswered, nothing resolved.
    given = raw["assessment"]["resolved_finding_ids"] if type(raw.get("assessment")) is dict else (
        [] if "assessment" in raw else raw["resolved"])
    require(type(given) in (list, tuple), "delta report resolved ids are a list")
    require(all(type(i) is str for i in given), "delta report resolved ids are ids")
    resolved = [full(i) for i in given]
    require(type(raw.get("after_head")) is str and type(raw.get("before_head")) is str,
            "delta report names before_head and after_head")
    review = raw.get("review")
    findings = review.get("findings", []) if type(review) is dict else raw.get("findings", [])
    answered = raw.get("answered")
    if "assessment" not in raw and "review" not in raw:
        # A host-native delta_check carries no review or assessment: whether it answered must be stated, or an
        # omission would read as an attempted check that returned nothing (terminal, blocking).
        require(type(answered) is bool, "a host-native delta_check states answered: true or false")
    if answered is None:
        # A correction result. A check that returned a review is done, whatever its diagnostics
        # (`repeat_wave_condition`, prior_coverage_applicable, new_risk_surface) say: they never make it unanswered.
        answered = type(review) is dict and type(raw.get("assessment")) is dict
    require(set(resolved) <= set(assigned), "delta report resolves a finding it was not assigned")
    assessment = raw.get("assessment") if type(raw.get("assessment")) is dict else {}
    held = raw.get("limitations") if type(raw.get("limitations")) in (list, tuple) else (
        review.get("limitations") if type(review) is dict and type(review.get("limitations")) in (list, tuple) else [])
    diagnostics = dict(raw["diagnostics"]) if type(raw.get("diagnostics")) is dict else {
        "repeat_wave_condition": raw.get("repeat_wave_condition"),
        "prior_coverage_applicable": assessment.get("prior_coverage_applicable"),
        "new_risk_surface": assessment.get("new_risk_surface")}
    # The blocking limitations the check named: kept with it, so close can say why a check was only an evidence gap.
    diagnostics.setdefault("limitations", [g for g in held if type(g) is str])
    kept = _kept(_finding(f, f"D{i + 1}") for i, f in enumerate(findings))
    reason = raw.get("reason") if type(raw.get("reason")) is str and not answered else None
    if answered and not resolved and diagnostics["limitations"] and not any(f["severity"] in ("P0", "P1") for f in kept):
        # The derived verdict is INSUFFICIENT_EVIDENCE and nothing was resolved: a review that read none of the fix
        # (the missing-packet shape) is no review, whichever route handed it over.
        answered, reason = False, "evidence-gap"
    # Why a check could not run or returned no review (preflight refused, quota, denied, timeout, unreadable, only an
    # evidence gap...): kept, so `close` can say that the merge is blocked instead of telling the host to dispatch it
    # again. Only the host's own self-review not yet asserted (NOT_RUN_REASONS) is re-dispatchable: that check never
    # started, so it is still to be run.
    not_run = reason in NOT_RUN_REASONS
    return {"role": raw.get("role"), **({"binding": binding} if (binding := reviewer_binding(raw)) else {}),
            "before_head": raw["before_head"], "after_head": raw["after_head"],
            "assigned": assigned, "pending": raw.get("pending") is True or not_run,
            "resolved": resolved if answered else [], "reason": reason,
            "answered": bool(answered), "diagnostics": diagnostics,
            "findings": kept}
