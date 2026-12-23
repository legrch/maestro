"""Task role-queue contracts and thin delegation to existing adapters.

The caller retains permissions, process ownership and result validation. Evidence
comes from trusted adapters, never model prose. Receipts cannot resume a
controller, establish provider capability, or authorize metered execution.
"""
from dataclasses import asdict, dataclass
import re
import uuid

from .core import ContractError, Route, billing_exclusion, digest, require

QUEUE_ROLES = ("worker", "general", "specialist", "strong", "frontier", "verifier")
FREE_ATTEMPT_SECONDS = 600  # Compatibility name; no longer a clipping cap.
BILLING_ORDER = {"free": 0, "metered": 1, "subscription": 2}
EFFORTS = {"low", "medium", "high", "xhigh", "max", "ultra"}
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from config_routes import OPENCODE_ALIASES, billing, response_billing
from opencode_policy import MAX_QUEUE_ENTRIES, attempt_envelope_seconds, queue_rank
from model_registry import canonical, parse


def response_identity_billing(alias, identity, models):
    """Bind declared billing to the frozen identity, including legacy aliases."""
    try:
        require(identity.get('runtime') == 'opencode' and identity.get('provider') in ('opencode-zen', 'opencode-go'),
                'response provider or runtime mismatch')
        mode = billing(alias, identity)
        if alias not in OPENCODE_ALIASES or (identity.get('provider') == 'opencode-go' and 'execution' in identity):
            for other_alias, other in models.items():
                if other_alias != alias and other.get('runtime') == 'opencode' and other.get('id') == identity['id']:
                    raise ContractError('duplicate response model identity')
        return mode
    except ValueError as exc:
        raise ContractError('invalid response identity or billing: ' + str(exc)) from exc


def qualified_metered(candidate):
    if candidate.alias not in OPENCODE_ALIASES and candidate.execution_json is None:
        return False
    try:
        if candidate.execution_json is not None:
            identity = parse(candidate.execution_json)
            mode = billing(candidate.alias, identity)
            require(identity['id'] == candidate.route.model and identity['provider'] == candidate.provider,
                    'candidate identity mismatch')
        else:
            mode = response_billing(candidate.route.model, alias=candidate.alias)
    except (ValueError, KeyError, TypeError):
        return False
    return (candidate.provider == 'opencode-zen' and candidate.route.runtime == 'opencode'
            and candidate.route.transport == 'agent'
            and (candidate.route.effort is None or candidate.route.effort in EFFORTS)  # model variant
            and mode == 'metered')


def qualified_declared_go(candidate):
    if candidate.execution_json is None:
        return False
    try:
        identity = parse(candidate.execution_json)
        return ('execution' in identity and billing(candidate.alias, identity) == 'subscription'
                and identity['provider'] == candidate.provider == 'opencode-go'
                and identity['id'] == candidate.route.model
                and candidate.route.runtime == 'opencode' and candidate.route.transport == 'agent'
                and (candidate.route.effort is None or candidate.route.effort in EFFORTS)  # model variant
                and candidate.route.billing == 'subscription')
    except (ValueError, KeyError, TypeError):
        return False


@dataclass(frozen=True)
class Entry:
    model: str
    effort: str | None
    billing: str


def parse_queues(value):
    require(type(value) is dict and set(value) <= set(QUEUE_ROLES), "unknown queue role")
    result = []
    for role in QUEUE_ROLES:
        if role not in value:
            continue
        rows = value[role]
        require(type(rows) is list and 0 < len(rows) <= MAX_QUEUE_ENTRIES, "queue needs one to %d entries" % MAX_QUEUE_ENTRIES)
        entries = []
        for row in rows:
            require(type(row) is dict and set(row) == {"model", "effort", "billing"},
                    "queue entry needs model alias, effort and billing")
            require(type(row["model"]) is str and
                    re.fullmatch(r"[a-z][a-z0-9-]{0,63}", row["model"]) is not None,
                    "queue model must be a registry alias")
            require(row["effort"] is None or type(row["effort"]) is str and row["effort"] in EFFORTS,
                    "unsupported queue effort")
            require(type(row["billing"]) is str and row["billing"] in BILLING_ORDER,
                    "unsupported queue billing")
            entries.append(Entry(**row))
        require(len({e.model for e in entries}) == len(entries), "duplicate queue model")
        result.append((role, tuple(entries)))
    return tuple(result)


@dataclass(frozen=True)
class Candidate:
    alias: str
    provider: str
    route: Route
    execution_json: str | None = None


@dataclass(frozen=True)
class QueuePlan:
    role: str
    preset: str
    preset_source: str
    preset_sha256: str
    registry_sha256: str
    candidates: tuple[Candidate, ...]

    @property
    def timeout_seconds(self):
        """Bound the whole frozen queue without changing any attempt limit."""
        return sum(attempt_envelope_seconds(c.route.runtime, c.route.model, c.route.timeout_seconds)
                   for c in self.candidates)

    def receipt(self):
        body = asdict(self)
        # Historical queue receipts remain byte-for-byte unchanged.
        for candidate in body['candidates']:
            if candidate['execution_json'] is None:
                del candidate['execution_json']
        return {**body, "queue_sha256": digest(body), "execution": "explicit-dispatch-only"}

    @property
    def sha256(self):
        return self.receipt()["queue_sha256"]


def resolve_queue(preset, registry, routes, role):
    require(role in QUEUE_ROLES, "unknown queue role")
    entries = dict(preset.role_queues).get(role)
    require(bool(entries), "preset does not define this role queue")
    models = registry.data()["models"]
    candidates = []
    for entry in entries:
        require(entry.model in models, "queue names an unknown registry alias")
        identity = models[entry.model]
        expected_billing = (response_identity_billing(entry.model, identity, models)
                            if identity['runtime'] == 'opencode' else None)
        require(expected_billing is None or entry.billing == expected_billing,
                'admitted response model billing mismatch')
        require(identity["runtime"] in ("opencode", "codex", "claude-code"),
                "queue runtime is not qualified for this role")
        if identity["runtime"] == "claude-code":
            # A Claude tail runs through the Claude Code host's native consumer.
            # Family/version inference cannot qualify a model; the exact
            # registry identity and an explicit effort are required.
            require(identity["provider"] == "anthropic",
                    "unsupported Claude queue identity")
            require(entry.billing == "subscription", "Claude queues require subscription billing")
            require(entry.effort in EFFORTS, "Claude queue tails require explicit effort")
            if role != "worker":
                require(entry is entries[-1] and
                        sum(models.get(e.model, {}).get("runtime") == "claude-code" for e in entries) == 1,
                        "a Claude queue tail must be the single last candidate")
        elif identity["runtime"] == "opencode":
            # An OpenCode effort is passed as a model variant (`model#effort`);
            # parse_queues already limited it to a known effort name.
            pass
        else:
            require(entry.effort is not None, "native queues require effort")
        matches = [r for r in routes if r.enabled and r.transport == "agent" and
                   r.runtime == identity["runtime"] and r.model == identity["id"] and
                   r.effort == entry.effort and r.billing == entry.billing]
        require(bool(matches), "queue route identity or billing is not configured")
        route = sorted(matches, key=lambda r: (r.priority, r.id))[0]
        require(route.billing == "metered" or billing_exclusion(route) is None,
                "queue billing is not supported by the existing adapter")
        require(role != "frontier" or identity["runtime"] != "opencode" or identity["provider"] == "opencode-go",
                "Frontier OpenCode candidates require explicit Go models")
        execution_json = canonical(identity) if identity['runtime'] == 'opencode' and 'execution' in identity else None
        candidates.append(Candidate(entry.model, identity["provider"], route, execution_json))
    # A Go "-free" endpoint is zero-cost unlimited capacity and ranks with the
    # free tier (owner decision 2026-11-17); paid Go, metered and native follow.
    ranks = [queue_rank(c.provider, c.route.billing, c.route.model)
             if c.route.runtime == 'opencode' else 3 for c in candidates]
    require(ranks == sorted(ranks), "queue must keep free before Go, metered and native reserve")
    require(len({c.route.id for c in candidates}) == len(candidates), "duplicate queue route")
    require(len({(c.provider, c.route.runtime, c.route.model) for c in candidates}) == len(candidates),
            "duplicate queue identity")
    if role not in ("worker", "verifier"):
        alias, effort = preset.role(role)
        identity = models[alias]
        selected = (next((c for c in candidates if c.route.runtime in ("codex", "claude-code")), None)
                    if role in ("strong", "frontier") else candidates[0])
        require(selected is not None and selected.alias == alias and
                (identity["runtime"] == "opencode" or selected.route.effort == effort),
                "queue primary must match its existing Critic role")
    return QueuePlan(role, preset.name, preset.source, preset.sha256, registry.sha256, tuple(candidates))


@dataclass(frozen=True)
class Observation:
    attempt_id: str
    queue_run_id: str
    task_sha256: str
    queue_sha256: str
    route: str
    status: str
    refusal_reason: str | None = None
    dispatch: str = "unknown"
    generation_started: bool | None = None
    tool_effects: bool | None = None
    root_reaped: bool | None = None
    cleanup_complete: bool | None = None
    proof_kind: str | None = None
    proof_sha256: str | None = None
    native_turn_complete: bool | None = None

    def __post_init__(self):
        require(type(self.queue_run_id) is str and re.fullmatch(r"[0-9a-f]{32}", self.queue_run_id) is not None,
                "invalid queue run identity")
        require(type(self.task_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", self.task_sha256) is not None,
                "invalid queue task identity")
        require(type(self.attempt_id) is str and
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", self.attempt_id) is not None,
                "invalid queue attempt identity")
        require(type(self.queue_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", self.queue_sha256) is not None,
                "invalid queue identity")
        require(type(self.route) is str and 0 < len(self.route) <= 160, "invalid queue route")
        require(type(self.status) is str and self.status in {"completed", "unavailable", "model-unavailable", "quota", "timeout",
                               "unknown", "invalid-output", "quality-failed", "denied", "auth",
                               "policy", "failed", "cancelled", "cleanup-unknown", "free-limit", "billing-limit",
                               "provider-unavailable", "provider-retry", "input-incomplete"}, "unknown queue status")
        require(self.refusal_reason is None or type(self.refusal_reason) is str and
                self.refusal_reason in {"cli-not-found", "model-unavailable", "free-quota-exhausted",
                                        "subscription-quota-exhausted", "rate-limit", "native-free-tier-limit",
                                        "native-billing-limit", "native-server-error"}, "unknown refusal class")
        require(type(self.dispatch) is str and self.dispatch in {"not-started", "started", "unknown"}, "invalid dispatch evidence")
        for value in (self.generation_started, self.tool_effects, self.root_reaped, self.cleanup_complete, self.native_turn_complete):
            require(value is None or type(value) is bool, "queue evidence must be boolean or unknown")
        require(self.native_turn_complete is None or self.dispatch == 'started' and
                all(v is None for v in (self.refusal_reason, self.generation_started, self.tool_effects,
                                       self.root_reaped, self.cleanup_complete, self.proof_kind, self.proof_sha256)),
                'native turn evidence cannot assert process cleanup or safe fallback')
        require(self.proof_kind is None or type(self.proof_kind) is str and
                self.proof_kind in {"sender-not-dispatched", "provider-rejected-before-effects",
                                    "tool-free-attempt", "readonly-cli-attempt",
                                    "readonly-repository-attempt"},
                "unsupported queue proof")
        require(self.proof_sha256 is None or type(self.proof_sha256) is str and
                re.fullmatch(r"[0-9a-f]{64}", self.proof_sha256) is not None, "invalid queue proof identity")

    def sender_not_dispatched(self):
        return (bool(self.proof_sha256) and self.dispatch == "not-started"
                and self.generation_started is False and self.tool_effects is False
                and self.proof_kind == "sender-not-dispatched"
                and self.root_reaped is not False and self.cleanup_complete is not False)

    def safe_refusal(self, *, billing):
        if self.status not in {"unavailable", "model-unavailable", "quota"} or not self.proof_sha256:
            return False
        if self.status == "quota":
            expected = {"free": "free-quota-exhausted", "subscription": "subscription-quota-exhausted"}.get(billing)
            if expected is None or self.refusal_reason != expected:
                return False
        elif self.refusal_reason not in {"cli-not-found", "model-unavailable"}:
            return False
        if self.generation_started is not False or self.tool_effects is not False:
            return False
        if self.dispatch == "not-started":
            return self.sender_not_dispatched()
        return (self.dispatch == "started" and self.proof_kind == "provider-rejected-before-effects"
                and self.root_reaped is True and self.cleanup_complete is True)

    def safe_tool_free_attempt(self, *, billing):
        """Trust only audited adapter proof; remote generation may still exist."""
        return (billing in ("free", "metered") and self.proof_kind == "tool-free-attempt"
                and bool(self.proof_sha256)
                and (self.status == "timeout" and self.refusal_reason is None
                     or billing == 'free' and self.status == "quota" and self.refusal_reason == "free-quota-exhausted"
                     or billing == 'free' and self.status == 'free-limit' and self.refusal_reason == 'native-free-tier-limit'
                     or billing == 'metered' and self.status == 'billing-limit' and self.refusal_reason == 'native-billing-limit'
                     or self.status == 'provider-unavailable' and self.refusal_reason == 'native-server-error')
                and self.dispatch == "started" and self.tool_effects is False
                and self.root_reaped is True and self.cleanup_complete is True)


class QueueCursor:
    """One in-memory decision cursor, with no adapter, persistence or replay."""
    def __init__(self, plan, *, task_sha256):
        require(type(task_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", task_sha256) is not None,
                "invalid queue task identity")
        self.plan = plan
        self.task_sha256 = task_sha256
        self.run_id = uuid.uuid4().hex
        self.index = 0
        self.observations = []
        self._seen = {}
        self._terminal = False
        self.decision = self._candidate("initial-selection")

    def _candidate(self, reason):
        if self.index == len(self.plan.candidates):
            return {"action": "exhausted", "reason": "queue-exhausted", "route": None}
        route = self.plan.candidates[self.index].route
        candidate = self.plan.candidates[self.index]
        if (route.runtime == 'opencode' and (candidate.alias not in OPENCODE_ALIASES or
                (candidate.provider == 'opencode-go' and candidate.execution_json is not None))):
            if not (qualified_metered(self.plan.candidates[self.index]) or
                    qualified_declared_go(self.plan.candidates[self.index])):
                return {"action": "blocked", "reason": "response-execution-unqualified", "route": route.id}
        if route.billing == "metered" and not qualified_metered(self.plan.candidates[self.index]):
            return {"action": "blocked", "reason": "metered-execution-unqualified", "route": route.id}
        return {"action": "select", "reason": reason, "route": route.id}

    def record(self, observation, *, allow_advance=True, advance_on_invalid_output=False,
               advance_requires_reap=False, advance_after_review_tools=False):
        require(isinstance(observation, Observation), "typed adapter observation required")
        require(observation.queue_run_id == self.run_id and observation.task_sha256 == self.task_sha256,
                "queue observation belongs to another task or invocation")
        require(observation.queue_sha256 == self.plan.sha256, "queue observation target drift")
        prior = self._seen.get(observation.attempt_id)
        if prior is not None:
            require(prior[0] == observation, "conflicting queue observation replay")
            return dict(self.decision)  # An old receipt cannot reselect an earlier candidate.
        require(not self._terminal and self.decision["action"] == "select", "queue is stopped")
        require(observation.route == self.plan.candidates[self.index].route.id, "unexpected queue route")
        route = self.plan.candidates[self.index].route
        retained_turn = (route.runtime == 'codex' and route.transport == 'agent' and route.billing == 'subscription'
                         and observation.native_turn_complete is True and observation.dispatch == 'started')
        self.observations.append(observation)
        if observation.status in {"denied", "auth", "policy"}:
            decision = {"action": "blocked", "reason": observation.status, "route": observation.route}
        elif (route.runtime == "opencode" and route.transport == "agent"
              and observation.dispatch == "started"
              and observation.proof_kind == "readonly-cli-attempt" and observation.status in ("quota", "timeout", "provider-unavailable")
              and observation.tool_effects is False and observation.root_reaped is True
              and observation.cleanup_complete is True and observation.proof_sha256 and allow_advance):
            self.index += 1
            decision = self._candidate("proved-readonly-cli-attempt")
        elif (advance_after_review_tools and allow_advance
              and route.runtime == "opencode" and route.transport == "agent"
              and observation.dispatch == "started"
              and observation.proof_kind == "readonly-repository-attempt"
              and observation.status in ("quota", "free-limit", "billing-limit", "provider-unavailable", "timeout")
              and observation.root_reaped is True and observation.cleanup_complete is True
              and observation.proof_sha256):
            # Owner choice 2026-11-14 for read-only repository reviewers: an
            # exhausted or stalled model after read tools does not end the
            # review. The adapter has already proven retirement and checked
            # that the target and the reviewed checkout are unchanged.
            self.index += 1
            decision = self._candidate("proved-readonly-repository-attempt")
        elif observation.status == "quota" and observation.refusal_reason == "rate-limit":
            decision = {"action": "blocked", "reason": "generic-rate-limit", "route": observation.route}
        elif observation.status == "quality-failed":
            decision = {"action": "assessment-required", "reason": observation.status, "route": observation.route}
        elif (observation.status == 'invalid-output' and observation.dispatch == 'started'
              and (observation.root_reaped is True and observation.cleanup_complete is True or retained_turn)
              and observation.proof_kind is None):
            reaped = observation.root_reaped is True and observation.cleanup_complete is True
            if advance_on_invalid_output and (reaped or not advance_requires_reap):
                # Owner choice 2026-11-11 for the read-only finding verifier:
                # a cleanly retired attempt whose answer failed the contract
                # hands the same frozen task to the next queued candidate.
                self.index += 1
                decision = self._candidate("invalid-output-next-candidate")
            else:
                # A rejected completed answer is a quality/protocol failure. Its
                # positive lifetime proof is not erased and supplies no fallback.
                decision = {'action': 'assessment-required', 'reason': 'invalid-output',
                            'route': observation.route}
        elif (observation.status == "completed" and observation.dispatch == "started"
              and (observation.root_reaped is True and observation.cleanup_complete is True or retained_turn)
              and observation.proof_kind is None):
            decision = {"action": "complete", "reason": 'native-turn-returned-child-retained' if retained_turn else
                        "adapter-result-returned", "route": observation.route}
        elif allow_advance and observation.safe_refusal(billing=self.plan.candidates[self.index].route.billing):
            self.index += 1
            decision = self._candidate("proved-safe-refusal")
        elif allow_advance and observation.safe_tool_free_attempt(billing=self.plan.candidates[self.index].route.billing):
            self.index += 1
            decision = self._candidate("proved-tool-free-attempt")
        elif observation.status in ('timeout', 'cancelled') and observation.sender_not_dispatched():
            # A known local stop is terminal; it supplies no permission to advance.
            decision = {'action': 'blocked', 'reason': observation.status,
                        'route': observation.route}
        elif observation.status == "invalid-output" and observation.sender_not_dispatched():
            # A known input/preparation failure is terminal, not an unknown
            # model request and not permission to select another candidate.
            decision = {"action": "blocked", "reason": "pre-dispatch-invalid-output", "route": observation.route}
        else:
            decision = {"action": "reconciliation-required", "reason": observation.status, "route": observation.route}
        self.decision = decision
        self._terminal = decision["action"] != "select"
        self._seen[observation.attempt_id] = (observation, dict(decision))
        return dict(decision)

    def receipt(self):
        return {"queue_run_id": self.run_id, "task_sha256": self.task_sha256,
                "queue": self.plan.receipt(), "observations": [asdict(o) for o in self.observations],
                "decision": dict(self.decision), "controller_dispatches": 0,
                "served_model": None, "integration_approved": False}


@dataclass(frozen=True)
class DispatchEvidence:
    """Adapter-owned facts. Model output never supplies this envelope."""
    dispatch: str
    refusal_reason: str | None = None
    generation_started: bool | None = None
    tool_effects: bool | None = None
    root_reaped: bool | None = None
    cleanup_complete: bool | None = None
    proof_kind: str | None = None
    proof_sha256: str | None = None
    native_turn_complete: bool | None = None


def sender_stopped(route, status):
    """Typed proof for a local stop before this candidate can be invoked."""
    require(status in ('timeout', 'cancelled'), 'invalid pre-dispatch stop')
    return DispatchEvidence('not-started', generation_started=False, tool_effects=False,
                            proof_kind='sender-not-dispatched',
                            proof_sha256=digest({'route': asdict(route), 'status': status,
                                                 'worker_dispatched': False}))


def sender_unavailable(route, reason="cli-not-found"):
    return DispatchEvidence("not-started", refusal_reason=reason,
                            generation_started=False, tool_effects=False,
                            proof_kind="sender-not-dispatched",
                            proof_sha256=digest({"route": asdict(route), "reason": reason,
                                                 "worker_dispatched": False}))


@dataclass(frozen=True)
class DispatchResult:
    status: str
    result: object
    evidence: DispatchEvidence | None = None


def dispatch_queue(plan, *, task_sha256, invoke, deadline, clock, handoff=None, cancelled=None, verify=None, admission=None,
                   observe_result=None, advance_on_invalid_output=False, advance_requires_reap=False,
                   advance_after_review_tools=False):
    """Bound free attempts; advance only on trusted refusal or tool-free proof."""
    cursor = QueueCursor(plan, task_sha256=task_sha256)
    results = []
    def record_local_stop(candidate, status):
        evidence = sender_stopped(candidate.route, status)
        result = DispatchResult(status, None, evidence)
        if observe_result is not None:
            try:
                observe_result(cursor.index, candidate, result)
            except Exception:
                result = DispatchResult('unknown', {'status':'unknown'})
        facts = asdict(result.evidence) if isinstance(result.evidence, DispatchEvidence) else {}
        cursor.record(Observation(str(uuid.uuid4()), cursor.run_id, task_sha256,
                                  plan.sha256, candidate.route.id, result.status, **facts))
    while cursor.decision["action"] == "select":
        candidate = plan.candidates[cursor.index]
        if cancelled is not None and cancelled():
            record_local_stop(candidate, 'cancelled')
            break
        if clock() >= deadline:
            record_local_stop(candidate, 'timeout')
            break
        if verify is not None:
            try:
                verify()
            except Exception:
                cursor.record(Observation(str(uuid.uuid4()), cursor.run_id, task_sha256,
                                          plan.sha256, candidate.route.id, "unknown"))
                cursor.decision['reason'] = 'target-drift'
                break
        if (cancelled is not None and cancelled()) or clock() >= deadline:
            status = 'cancelled' if cancelled is not None and cancelled() else 'timeout'
            record_local_stop(candidate, status)
            break
        if handoff is not None and handoff(candidate):
            receipt = cursor.receipt()
            receipt.pop('controller_dispatches')
            receipt.update(decision={"action": "handoff-required", "route": candidate.route.id,
                                     "runtime": candidate.route.runtime, "billing": candidate.route.billing,
                                     "model": candidate.route.model, "effort": candidate.route.effort},
                           adapter_invocations=len(results))
            return results, receipt
        attempt_seconds = attempt_envelope_seconds(candidate.route.runtime,
            candidate.route.model, candidate.route.timeout_seconds)
        remaining = deadline - clock()
        if candidate.route.runtime == 'opencode' and remaining < attempt_seconds:
            # A short outer deadline must not silently shorten this attempt.
            record_local_stop(candidate, 'timeout')
            cursor.decision['reason'] = 'whole-queue-budget-insufficient'
            break
        try:
            from contextlib import nullcontext
            from opencode_run import AdmissionStopped
            with admission(candidate, deadline) if admission is not None else nullcontext():
                if admission is not None and verify is not None:
                    verify()
                if cancelled is not None and cancelled():
                    raise AdmissionStopped('cancelled')
                if candidate.route.runtime == 'opencode' and deadline - clock() < attempt_seconds:
                    raise AdmissionStopped('timeout')
                result = invoke(candidate, min(deadline, clock() + attempt_seconds))
                require(isinstance(result, DispatchResult), "invalid queue adapter envelope")
        except AdmissionStopped as error:
            result = DispatchResult(error.status, None, sender_stopped(candidate.route, error.status))
        except Exception:
            result = DispatchResult("failed", None)
        facts = asdict(result.evidence) if isinstance(result.evidence, DispatchEvidence) else {}
        status = "unknown" if result.status == "outcome-unknown" else result.status
        try:
            observation = Observation(str(uuid.uuid4()), cursor.run_id, task_sha256,
                                      plan.sha256, candidate.route.id, status, **facts)
        except (ValueError, TypeError):
            if observe_result is not None:
                result = DispatchResult('invalid-output', {'status': 'invalid-output'})
            observation = Observation(str(uuid.uuid4()), cursor.run_id, task_sha256,
                                      plan.sha256, candidate.route.id, "invalid-output")
        if observe_result is not None:
            try:
                observe_result(cursor.index, candidate, result)
            except Exception:
                # Withhold proof if the original result was not durably observed.
                result = DispatchResult('unknown', {'status': 'unknown'})
                observation = Observation(str(uuid.uuid4()), cursor.run_id, task_sha256,
                                          plan.sha256, candidate.route.id, 'unknown')
        results.append(result)
        cursor.record(observation, allow_advance=(
            (observation.status in {"unavailable", "model-unavailable"}
             and observation.dispatch == "not-started") or observation.status in {
                 "quota", "timeout", "free-limit", "billing-limit", "provider-unavailable"}),
            advance_on_invalid_output=advance_on_invalid_output, advance_requires_reap=advance_requires_reap,
            advance_after_review_tools=advance_after_review_tools)
    receipt = cursor.receipt()
    receipt.pop('controller_dispatches')
    receipt["adapter_invocations"] = len(results)
    return results, receipt
