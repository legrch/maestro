"""Consequence-based risk floor from risk-policy.json (no provider calls)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .core import ContractError

POLICY_PATH = Path(__file__).resolve().parents[1] / "risk-policy.json"
SCHEMA = "spine.critic.risk-policy/v1"


class RiskPolicyError(ContractError):
    pass


@dataclass(frozen=True)
class Classification:
    floor: int
    triggers: tuple[str, ...]
    escalations: tuple[str, ...]
    reasons: tuple[str, ...]

    def data(self, policy: dict) -> dict:
        tier = policy["tiers"][str(self.floor)]
        return {"floor": self.floor, "name": tier["name"], "gate": tier["gate"],
                "second_family": policy["second_family"].get(str(self.floor), "optional"),
                "triggers": list(self.triggers), "escalations": list(self.escalations),
                "reasons": list(self.reasons)}


def load(path: Path = POLICY_PATH) -> dict:
    policy = json.loads(Path(path).read_text())
    if policy.get("schema") != SCHEMA or set(policy["tiers"]) != {"0", "1", "2", "3", "4"}:
        raise RiskPolicyError("invalid-risk-policy")
    seen: set[str] = set()
    for tier in policy["tiers"].values():
        for name in tier["triggers"]:
            if name in seen:
                raise RiskPolicyError(f"duplicate-risk-trigger:{name}")
            seen.add(name)
    if seen & set(policy["escalate_one_tier"]):
        raise RiskPolicyError("trigger-and-escalation-overlap")
    _validate_review_ladder(policy)
    _validate_budget(policy)
    _validate_recheck(policy)
    return policy


MODES = {"lean", "balanced"}
# Owner decision 2026-12-13 (Codex review ladder, balanced): the Frontier (Astra) reviews from R3 (medium at R3, high at R4);
# the blind second review is owed only from R4. Pinned below so a policy edit cannot quietly move either.
# Owner decision 2026-12-21: Opus High runs that step in place of Fable. The `fable` names of the step (policy key,
# role, flags, telemetry event) stay as its wire names, so older runs and their reports still close.
BLIND_REVIEW_BINDING = ("claude/opus", "high")
FRONTIER_FROM_RISK = 3
FABLE_FROM_RISK = 4
CODEX_MODE_REQUIRED_FROM_RISK = 4  # an R3 run from before 2026-12-13 recorded no Codex mode: it freezes balanced
MODES_FROM_RISK = min(FRONTIER_FROM_RISK, FABLE_FROM_RISK)  # the first tier either review mode can change
# Owner decision 2026-12-06 (v3), pinned like the budget table so a policy edit cannot quietly change who
# rechecks what: the tier's own reviewer (the blind second reviewer where the balanced Claude mode adds it), one call on the whole
# delta. There is no second key; the lean Codex mode swaps the Frontier for Strong at run time.
RECHECK_PINNED = {
    "rechecker": {"balanced": {"1": "specialist", "2": "strong", "3": "frontier", "4": "fable"},
                  "lean": {"1": "specialist", "2": "strong", "3": "frontier", "4": "frontier"}},
}


def _validate_review_ladder(policy: dict) -> None:
    ladder = policy.get("review_ladder")
    if type(ladder) is not dict or set(ladder) != {"tiers", "fable"}:
        raise RiskPolicyError("invalid-review-ladder")
    tiers, fable = ladder["tiers"], ladder["fable"]
    roles = {"1": "specialist", "2": "strong", "3": "frontier", "4": "frontier"}
    if type(tiers) is not dict or set(tiers) != roles.keys():
        raise RiskPolicyError("invalid-review-ladder-tiers")
    for risk, role in roles.items():
        row = tiers[risk]
        if (type(row) is not dict or set(row) != {"role", "route", "effort"} or row["role"] != role
                or row["route"] not in ("codex/luna", "codex/terra", "codex/sol", "codex/astra") or row["effort"] not in ("medium", "high")):
            raise RiskPolicyError("invalid-review-ladder-tier")
    if (type(fable) is not dict or set(fable) != {"route", "effort", "automatic_from"}
            or (fable["route"], fable["effort"]) != BLIND_REVIEW_BINDING
            or type(fable["automatic_from"]) is not int or fable["automatic_from"] != FABLE_FROM_RISK):
        raise RiskPolicyError("invalid-review-ladder-fable")


def _validate_recheck(policy: dict) -> None:
    """The recheck table is mandatory and strictly shaped; a missing or edited one fails the load."""
    table = policy.get("recheck")
    if (type(table) is not dict or set(table) != {"note", "rechecker"}
            or any(table[name] != RECHECK_PINNED[name] for name in RECHECK_PINNED)):
        raise RiskPolicyError("invalid-recheck-policy")


def _validate_budget(policy: dict) -> None:
    """The review-budget table is mandatory and strictly shaped; a missing or malformed one fails the load."""
    budget = policy.get("budget")
    claude = budget.get("claude") if type(budget) is dict else None
    fable = claude.get("fable_from_risk") if type(claude) is dict else None
    if (type(fable) is not dict or set(fable) != MODES
            or any(v is not None and (type(v) is not int or not 1 <= v <= 4) for v in fable.values())):
        raise RiskPolicyError("invalid-budget-policy")
    # Owner rule 2026-12-06, pinned so a policy edit cannot quietly change what a mode means:
    # Claude lean never runs the blind second review, balanced runs it from R4; Codex lean never runs the Frontier (Strong
    # stands in), balanced runs it from R3.
    if fable != {"lean": None, "balanced": FABLE_FROM_RISK}:
        raise RiskPolicyError("invalid-budget-policy")
    codex = budget.get("codex")
    frontier = codex.get("frontier_from_risk") if type(codex) is dict else None
    if (type(budget) is not dict or set(budget) != {"note", "claude", "codex"} or type(frontier) is not dict
            or set(frontier) != MODES or frontier != {"lean": None, "balanced": FRONTIER_FROM_RISK}):
        raise RiskPolicyError("invalid-budget-policy")


def tier_of(policy: dict) -> dict[str, int]:
    return {name: int(tier) for tier, row in policy["tiers"].items() for name in row["triggers"]}


def classify(policy: dict, names) -> Classification:
    names = tuple(dict.fromkeys(names))
    if not names:
        raise RiskPolicyError("risk-trigger-required: name at least one --risk-trigger "
                              "(see `critic.py risk-policy`)")
    tiers, escalations = tier_of(policy), policy["escalate_one_tier"]
    unknown = [n for n in names if n not in tiers and n not in escalations]
    if unknown:
        raise RiskPolicyError("unknown-risk-trigger: " + ", ".join(unknown))
    triggers = tuple(n for n in names if n in tiers)
    escalated = tuple(n for n in names if n in escalations)
    if not triggers:
        raise RiskPolicyError("risk-trigger-required: escalations need at least one tier trigger")
    floor = max(tiers[n] for n in triggers)
    reasons = [f"highest trigger R{floor}: " + ", ".join(n for n in triggers if tiers[n] == floor)]
    combine = policy["combine"]
    same = sum(1 for n in triggers if tiers[n] == floor)
    if str(floor) in combine["raise_tiers"] and same >= combine["same_tier_count_raises"]:
        floor += 1
        reasons.append(f"{same} R{floor - 1} triggers raise to R{floor}")
    if escalated and floor < 4:
        floor += 1
        reasons.append(f"escalated to R{floor}: " + ", ".join(escalated))
    return Classification(floor, triggers, escalated, tuple(reasons))


def enforce(risk: int, names, basis: str | None, policy: dict | None = None) -> str | None:
    """Refuse a risk below the triggers' floor; return the basis tagged with the triggers."""
    policy = policy or load()
    found = classify(policy, names)
    if risk < found.floor:
        raise RiskPolicyError(f"risk-below-policy-floor: --risk {risk} < R{found.floor} ("
                              + "; ".join(found.reasons) + ")")
    if basis is None:
        return None
    return f"{basis} [risk-policy R{found.floor}: " + ", ".join(found.triggers + found.escalations) + "]"


def summary(policy: dict) -> dict:
    return {"schema": policy["schema"], "note": policy["note"],
            "tiers": {k: {"name": v["name"], "gate": v["gate"], "triggers": v["triggers"]}
                      for k, v in policy["tiers"].items()},
            "combine": policy["combine"]["note"], "escalate_one_tier": policy["escalate_one_tier"],
            "second_family": policy["second_family"], "provider_calls": 0}


def route_receipt(policy: dict, classification: Classification, risk: int, report, *,
                  second_family: bool = False, wave_two: bool = False, runtime: str | None = None) -> dict:
    """The R4 required-route gate for this run.

    A ladder run is `pending` while a required route did not complete in it. A
    `--second-family` run is only evidence for another family's ladder run: it never
    closes the gate itself and never asks for its own complement."""
    required = tuple(policy.get("required_routes", {}).get(str(risk), ()))
    ran = {a.route for a in report.attempts if a.required and a.status == "completed"}
    missing = [r for r in required if r not in ran]
    receipt = {**classification.data(policy), "risk": risk, "required_routes": list(required),
               "missing_routes": missing,
               "scope": "second-family-frontier" if second_family else "wave-2" if wave_two else "ladder"}
    expected = policy.get("second_family_routes", {}).get(runtime or "") if second_family else None
    if wave_two:
        # A wave-2-only run never closes the R4 gate by itself: the wave-1 report must be clean too.
        receipt["gate"] = "wave-2-evidence" if report.status == "review-complete" else "wave-2-failed"
        receipt["missing_routes"] = []
        receipt["next"] = ("Wave 2 ran alone on the fixed head. It closes the R4 gate only together with the "
                           "wave-1 report of the same review (every wave-1 P0/P1 listed in "
                           "resolved_finding_ids, no new P0/P1) and the blind second review in balanced mode. "
                           "Record both in the PR.")
        return receipt
    if second_family and expected not in ran:
        receipt["gate"] = "pending"
        receipt["missing_routes"] = [expected or f"second-family-route-for-{runtime}"]
        receipt["next"] = ("The configured second-family Frontier route " + str(expected) + " did not complete "
                           "(unavailable, or blocked by quota or a rate limit). There is no fallback to another "
                           "model. This run is not evidence. Retry when the route is available.")
    elif second_family and report.status != "review-complete":
        receipt["gate"] = "second-family-failed"
        receipt["missing_routes"] = []
        receipt["next"] = "Not evidence: fix the findings and run the second-family check again on the new head."
        return receipt
    elif second_family:
        receipt["gate"] = "second-family-evidence"
        receipt["missing_routes"] = []
        receipt["next"] = ("Only a second-family-complete result (exit 4) is evidence: record it in the PR beside "
                           "the required ladder run on the same head. It is optional evidence and never replaces "
                           "the required ladder; a rework or blocked result needs a fix and a fresh run.")
    elif missing:
        receipt["gate"] = "pending"
        receipt["next"] = "Required routes did not complete: " + ", ".join(missing)
    else:
        receipt["gate"] = "routes-complete"
    return receipt
