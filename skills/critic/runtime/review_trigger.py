"""Pure review-phase policy: when a formal Critic gate is actually required.

No I/O, provider access or mutable state. A checkpoint may never dispatch an
expensive role; a feature-final review is at least risk 3.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

from .core import ContractError, require

PHASES = ("checkpoint", "merge-ready", "feature-final")
DEFAULT_PHASE = "merge-ready"
CHEAP_ROLES = ("general",)
FEATURE_FINAL_MIN_RISK = 3
FEATURE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class Trigger:
    phase: str
    optional_review: bool = False
    feature_id: str | None = None
    feature_prs: tuple[int, ...] = ()


def load_trigger(phase: str, optional_review: bool, feature_id: str | None,
                 feature_prs) -> Trigger:
    if phase not in PHASES:
        raise ContractError("unknown review phase")
    if type(optional_review) is not bool:
        raise ContractError("invalid checkpoint review option")
    if optional_review and phase != "checkpoint":
        raise ContractError("optional review is checkpoint-only")
    try:
        prs = tuple(feature_prs or ())
    except TypeError:
        raise ContractError("invalid feature PRs") from None
    if feature_id is not None and phase != "feature-final":
        raise ContractError("feature identity is feature-final-only")
    if prs and phase != "feature-final":
        raise ContractError("feature PRs are feature-final-only")
    if phase == "feature-final":
        if type(feature_id) is not str or FEATURE_ID.fullmatch(feature_id) is None:
            raise ContractError("feature-final needs a valid feature id")
        if not prs:
            raise ContractError("feature-final needs at least one feature PR")
        require(all(type(pr) is int and 1 <= pr <= 10**9 for pr in prs),
                "feature PRs must be positive integers")
        require(len(set(prs)) == len(prs), "feature PRs must be unique")
    return Trigger(phase, optional_review, feature_id, prs)


def effective_risk(trigger: Trigger, risk: int) -> int:
    if trigger.phase == "feature-final":
        return max(risk, FEATURE_FINAL_MIN_RISK)
    return risk


def allowed_roles(trigger: Trigger) -> tuple[str, ...] | None:
    if trigger.phase != "checkpoint":
        return None
    return CHEAP_ROLES if trigger.optional_review else ()


def plan_roles(trigger: Trigger, risk: int) -> tuple[str, ...] | None:
    """The roles a plan is built from. A checkpoint's optional review is the cheap General role at any risk
    above R0, so it is planned on its own: the tier's waves (REVIEW_WAVES) no longer hold a General lane."""
    return CHEAP_ROLES if trigger.phase == "checkpoint" and risk >= 1 else None


def filter_requests(trigger: Trigger, requests) -> tuple:
    allowed = allowed_roles(trigger)
    if allowed is None:
        return tuple(requests)
    kept = []
    for request in requests:
        if request.role not in allowed:
            continue
        kept.append(request)
        if trigger.phase == "checkpoint":
            break
    return tuple(kept)



def filter_core_plan(plan, trigger):
    """Keep only cheap checkpoint assignments; None means unrestricted."""
    allowed = allowed_roles(trigger)
    if allowed is None:
        return plan
    kept, phases = 0, []
    for phase in plan.phases:
        agents = []
        for assignment in phase.agents:
            if assignment.role in allowed and kept < 1:
                agents.append(assignment)
                kept += 1
        external = []
        for assignment in phase.external:
            if assignment.role in allowed and kept < 1:
                external.append(assignment)
                kept += 1
        if agents or external:
            phases.append(replace(phase, agents=tuple(agents), external=tuple(external)))
    return replace(plan, phases=tuple(phases))


def telemetry(trigger: Trigger) -> dict:
    fields = {"phase": trigger.phase}
    if trigger.feature_id is not None:
        fields["feature_id"] = trigger.feature_id
    if trigger.feature_prs:
        fields["feature_pr_count"] = len(trigger.feature_prs)
    return fields
