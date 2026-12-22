"""Pure host-specific planning; importing this module never launches a provider.

A profile selects execution BEFORE a run. It is not a retry/fallback route after
an access refusal. Host tools are invoked by the host, not by a Python subprocess.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import re
from types import MappingProxyType
from typing import Any, Mapping
import uuid

from . import duration_history
from .core import (Assignment, Capability, Config, ContractError, MAX_REVIEW_LENSES, apply_codex_mode, check_waves,
                   effective_codex_mode, risk_effort,
                   Route, Task, agent_prompt, billing_exclusion, canonical, digest,
                   keys, positive, require, strings, text)

ROLES = frozenset({"general", "specialist", "strong", "frontier"})
EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max", "ultra"})
HOST_CAPABILITY_EVIDENCE_MAX_BYTES = 4096
# Largest per-role timeout any layer accepts: 4 hours, shared with the JS drivers.
MAX_TIMEOUT_SECONDS = duration_history.HARD_MAX_SECONDS
DEFAULT_IDLE_SECONDS = 600


def idle_seconds(host: dict) -> int:
    """No-activity window of the liveness watchdog; `host` is the policy's host object."""
    return host.get("liveness", {}).get("idle_seconds", DEFAULT_IDLE_SECONDS)


def role_timeout_resolution(route, profile, role, history=None):
    """(seconds, source) for one role: an explicit task budget, else the static value
    lengthened, never shortened, by the ceiling learned from observed durations.

    The profile owns defaults and explicit task overrides; an explicit `--timeout` is
    exactly what the owner asked for and is never touched by history.
    """
    budget = profile.get("task_timeout_seconds", {}).get(role)
    if budget is not None:
        return budget, duration_history.SOURCE_TASK
    static = min(route.timeout_seconds, profile["role_timeout_seconds"][role])
    if history is None:
        return static, duration_history.SOURCE_STATIC
    return history.apply(static, role, route.id)


def native_route_timeout(config, route, role, history=None, explicit=None):
    """Seconds a native subscription route may run for `role`, as `Runner._native_timeout` decides.

    An explicit task budget (`explicit`, else any `task_timeout_seconds` in a profile of the
    route's runtime) wins; otherwise the route's static value lengthened, never shortened, by
    the ceiling learned from observed durations. `history` may be a snapshot or a zero-argument
    loader; with none given the configured telemetry store is read. Routes that are not native
    subscription routes keep their own value. Used by every native attempt (reviewers,
    corrections, queued verifier candidates) so none keeps a stale static deadline."""
    if route.runtime not in ("codex", "claude-code") or route.billing != "subscription":
        return route.timeout_seconds
    if explicit is not None:
        return explicit
    budgets = {p["task_timeout_seconds"][role] for p in config.host.data()["profiles"].values()
               if p["runtime"] == route.runtime and role in p.get("task_timeout_seconds", {})}
    require(len(budgets) <= 1, "conflicting task role timeouts")
    if budgets:
        return next(iter(budgets))
    if callable(history):
        history = history()
    if history is None:
        history = duration_history.load(config.host.data())
    return history.apply(route.timeout_seconds, role, route.id)[0]


def role_timeout_seconds(route, profile, role, history=None):
    return role_timeout_resolution(route, profile, role, history)[0]


def effort(value: Any) -> str:
    require(type(value) is str and value in EFFORTS, "unknown effort setting")
    return value


def label(value: Any) -> str:
    text(value, "policy label", 80)
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]*", value) is not None, "invalid policy label")
    return value


@dataclass(frozen=True)
class HostPolicy:
    """The canonical JSON snapshot prevents mid-run mutation of nested settings."""
    snapshot: str
    sha256: str

    @classmethod
    def load(cls, value: dict, *, task_scoped: bool = False) -> "HostPolicy":
        keys(value, {"revision", "profiles", "waves", "max_specialists",
                     "specialists", "recheck", "telemetry"}, {"specialist_router", "liveness"})
        if "liveness" in value:
            liveness = keys(value["liveness"], {"idle_seconds"})
            positive(liveness["idle_seconds"], "idle window", MAX_TIMEOUT_SECONDS)
        label(value["revision"])
        require(type(value["profiles"]) is dict and bool(value["profiles"]), "missing host profiles")
        for name, row in value["profiles"].items():
            label(name)
            keys(row, {"execution", "runtime", "max_parallel", "role_routes", "role_effort",
                       "risk_effort", "role_timeout_seconds"}, {"execution_by_route", "task_timeout_seconds"})
            require(task_scoped or "task_timeout_seconds" not in row,
                    "task timeouts cannot be persistent configuration")
            require(row["execution"] in ("host-native", "native-cli"), "unknown execution path")
            label(row["runtime"])
            positive(row["max_parallel"], "host parallelism", 8)
            for field in ("role_routes", "role_effort", "role_timeout_seconds"):
                require(type(row[field]) is dict and set(row[field]) == ROLES, "all roles must be configured")
            for role in ROLES:
                strings(row["role_routes"][role])
                for route in row["role_routes"][role]:
                    require(re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+", route) is not None, "invalid route reference")
                effort(row["role_effort"][role])
                positive(row["role_timeout_seconds"][role], "role timeout", MAX_TIMEOUT_SECONDS)
            budgets = row.get("task_timeout_seconds", {})
            require(type(budgets) is dict and set(budgets) <= ROLES, "invalid task timeout roles")
            for seconds in budgets.values():
                positive(seconds, "task timeout", MAX_TIMEOUT_SECONDS)
            require(type(row["risk_effort"]) is dict, "invalid risk effort overrides")
            for risk, overrides in row["risk_effort"].items():
                require(risk in ("1", "2", "3", "4"), "invalid risk effort key")
                require(type(overrides) is dict and set(overrides) <= ROLES, "invalid role effort overrides")
                for setting in overrides.values():
                    effort(setting)
            modes = row.get("execution_by_route", {})
            require(type(modes) is dict, "invalid route execution overrides")
            selected = {r for candidates in row["role_routes"].values() for r in candidates}
            require(set(modes) <= selected, "execution override has no candidate")
            require(all(v in ("host-native", "native-cli") for v in modes.values()), "unknown execution override")
        require(type(value["waves"]) is dict and set(value["waves"]) == set("01234"), "describe all risks")
        # Owner decision 2026-12-06: the waves are the stateless runner's own (runtime.REVIEW_WAVES).
        from .runtime import REVIEW_WAVES
        for risk, expected in REVIEW_WAVES.items():
            waves = value["waves"][str(risk)]
            require(type(waves) is list and all(type(w) is list and w for w in waves), "invalid waves")
            check_waves(waves, "host.waves")  # first: the owner rule names itself before any table mismatch
            require(waves == [list(w) for w in expected], "wave plan must match the review waves")
        positive(value["max_specialists"], "specialist count", 8)
        require(type(value["specialists"]) is dict and bool(value["specialists"]), "missing specialist catalogue")
        for name, row in value["specialists"].items():
            label(name)
            keys(row, {"lenses", "prompt", "effort"})
            for lens in strings(row["lenses"]):
                label(lens)
            text(row["prompt"], "specialist prompt", 4000)
            if row["effort"] is not None:
                effort(row["effort"])
        if "specialist_router" in value:
            from .specialist_router import SpecialistRouter
            known = {lens for entry in value["specialists"].values() for lens in entry["lenses"]}
            SpecialistRouter.load(value["specialist_router"], allowed_lenses=known)
        recheck = keys(value["recheck"], {"max_changed_files", "max_rounds_per_finding", "require_independent_scope_check",
                                          "max_amendments", "risk_sensitive_patterns"})
        # Owner decision 2026-12-05: no size limit on what a reviewer checks. null means
        # unlimited; a number is still accepted for a deliberately narrowed local config.
        if recheck["max_changed_files"] is not None:
            positive(recheck["max_changed_files"], "recheck file bound", 100_000)
        positive(recheck["max_rounds_per_finding"], "recheck rounds", 5)
        positive(recheck["max_amendments"], "amendment rounds", 5)
        patterns = recheck["risk_sensitive_patterns"]
        require(type(patterns) is list and 0 < len(patterns) <= 32, "risk-sensitive patterns cannot be disabled")
        for pattern in patterns:
            text(pattern, "risk-sensitive pattern", 300)
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ContractError("invalid risk-sensitive pattern") from exc
        require(recheck["require_independent_scope_check"] is True, "scope check cannot be disabled")
        telemetry = keys(value["telemetry"], {"enabled", "retention_days", "max_daily_bytes", "include_payloads"})
        require(type(telemetry["enabled"]) is bool and telemetry["include_payloads"] is False, "payload telemetry is forbidden")
        positive(telemetry["retention_days"], "retention", 3650)
        positive(telemetry["max_daily_bytes"], "daily telemetry bound", 67108864)
        require(telemetry["max_daily_bytes"] >= 8192, "telemetry bound cannot be smaller than an event")
        return cls(canonical(value), digest(value))

    def data(self) -> dict:
        from .core import parse_json
        return parse_json(self.snapshot)


def routed_specialist_task(policy: HostPolicy, task: Task, *,
                           changed_paths: tuple[str, ...] | None = None,
                           semantic_signals: tuple[str, ...] | None = None):
    """Pure pre-planning lens union. Caller proves the exact source path set.

    Pass the Host-verified changed-path tuple and semantic-risk labels; ()
    attests a confirmed-empty channel. Omitted or None evidence fails closed
    whenever a configured rule arms on that channel, so a forgotten Git diff
    can never silently disable routing. Use the returned frozen Task for ALL
    review and fix stages. No tool, model, Git command, permission change or
    automatic call-site activation occurs.
    """
    require(isinstance(policy, HostPolicy) and isinstance(task, Task), "invalid router owner")
    from .specialist_router import SpecialistRouter, route_lenses
    data = policy.data()
    known = {lens for entry in data["specialists"].values() for lens in entry["lenses"]}
    config = data.get("specialist_router", {"schema": 1, "rules": []})
    router = SpecialistRouter.load(config, allowed_lenses=known)
    decision = route_lenses(router, task.lenses, changed_paths=changed_paths,
                            semantic_signals=semantic_signals)
    return replace(task, lenses=decision.lenses), decision


def task_timeouts(policy: HostPolicy, harness: str, values: list[str]) -> HostPolicy:
    """Freeze explicit per-task budgets into the policy, without changing routes."""
    if not values:
        return policy
    data = policy.data()
    require(harness in data["profiles"], "timeout override requires a host profile")
    budgets = {}
    for value in values:
        require(type(value) is str and re.fullmatch(r"[a-z]+=([1-9][0-9]{0,4})", value) is not None,
                "invalid task timeout")
        role, seconds = value.split("=")
        require(role in ROLES and role not in budgets, "unknown or duplicate task timeout role")
        budgets[role] = int(seconds)
        positive(budgets[role], "task timeout", MAX_TIMEOUT_SECONDS)
    data["profiles"][harness]["task_timeout_seconds"] = budgets
    return HostPolicy.load(data, task_scoped=True)


@dataclass(frozen=True)
class HostSupport:
    """Host observation, not a permission grant or a claim inferred from a name.

    Entries are model/effort pairs the actual advertised tool can bind. Empty
    means unavailable, not 'inherit the parent and hope'. A native adapter must
    still read back execution provenance and preserve refusals.
    """
    harness: str
    supported: tuple[tuple[str, str, str], ...]  # execution, model, effort
    fresh_context: bool
    read_only: bool
    max_parallel: int
    evidence_ref: str
    can_observe_terminal: bool = False
    can_cancel: bool = False
    read_only_basis: str = "unreported"

    def __post_init__(self) -> None:
        label(self.harness)
        require(type(self.supported) is tuple and all(type(v) is tuple and len(v) == 3 for v in self.supported), "invalid native support")
        for mode, model, setting in self.supported:
            require(mode in ("host-native", "native-cli"), "unsupported executor")
            text(model, "supported model", 160)
            effort(setting)
        require(type(self.fresh_context) is bool and type(self.read_only) is bool, "invalid host scope")
        positive(self.max_parallel, "observed parallelism", 8)
        text(self.evidence_ref, "host capability evidence", HOST_CAPABILITY_EVIDENCE_MAX_BYTES)
        require(type(self.can_observe_terminal) is bool and type(self.can_cancel) is bool, "invalid native lifecycle capability")
        require(self.read_only_basis in ("unreported", "instruction-scoped", "host-enforced"),
                "unknown native read-only basis")
        require(not self.read_only or self.read_only_basis != "unreported",
                "native read-only scope needs an explicit basis")


@dataclass(frozen=True)
class HostRequest:
    id: str
    wave: int
    role: str
    route: Route | None
    execution: str
    lenses: tuple[str, ...]
    prompt: str
    prompt_sha256: str
    blocked_reason: str | None = None
    template_sha256: str | None = None
    route_timeout_seconds: int | None = None
    role_timeout_seconds: int | None = None


@dataclass(frozen=True)
class HostPlan:
    run_id: str
    config_sha256: str
    policy_sha256: str
    harness: str
    task: Task
    requests: tuple[HostRequest, ...]
    max_parallel: int
    support: HostSupport | None
    exclusions: tuple[tuple[str, str], ...]
    model_registry_sha256: str | None = None
    model_registry_revision: str | None = None

    @property
    def fingerprint(self) -> str:
        return digest(asdict(self))

    def to_dict(self) -> dict:
        return {**asdict(self), "plan_sha256": self.fingerprint,
                "provider_calls": 0, "integration_approved": False}


def host_codex_mode(config: Config, policy: HostPolicy, harness: str, codex_mode: str) -> str:
    """The Codex mode a host plan applies: lean only where this host's Frontier route is a Codex model (and enabled
    in the configuration), balanced otherwise, so a Claude or disabled Frontier is never swapped for Strong."""
    profile = policy.data()["profiles"].get(harness)
    routes = profile["role_routes"]["frontier"] if profile else None
    return effective_codex_mode(config, None, codex_mode, routes)


def plan_host(config: Config, policy: HostPolicy, task: Task, harness: str, *,
              support: HostSupport | None = None, unavailable: tuple[str, ...] = (),
              temporary_lenses: Mapping[str, str] | None = None,
              run_id: str | None = None, roles: tuple[str, ...] | None = None,
              codex_mode: str = "balanced") -> HostPlan:
    """The host review plan. `roles` plans exactly those roles as one wave each, in the given order, instead of the
    risk's own waves (`host.waves`): a checkpoint's optional cheap review and a rechecker's route lookup.
    `codex_mode` is the review mode frozen at wave start: lean swaps the Frontier for Strong."""
    require(len(task.lenses) <= MAX_REVIEW_LENSES, "too-many-review-lenses")
    # The document workflow owns the native decision cadence (references/decision.md).
    require(task.profile != "decision", "decision-profile-requires-decision-native")
    data = policy.data()
    require(harness in data["profiles"], "unknown host profile")
    profile = data["profiles"][harness]
    codex_mode = host_codex_mode(config, policy, harness, codex_mode)
    require(support is None or support.harness == harness, "host capability profile mismatch")
    require(not any(r.enabled and r.runtime == "opencode" and "efficient" in r.tags for r in config.routes),
            "opencode cheap roles require explicit standalone CLI; host-native lifecycle not qualified")
    require(not getattr(config.preset, 'role_queues', ()),
            'configured role queues require the pool driver; native host planning cannot skip candidates')
    routes = {r.id: r for r in config.routes}
    require(set(unavailable) <= routes.keys(), "unknown unavailable route")
    for candidates in profile["role_routes"].values():
        require(set(candidates) <= routes.keys(), "profile references unknown route")
    catalogue = data["specialists"]
    lenses = dict(config.lenses)
    for item in catalogue.values():
        for lens in item["lenses"]:
            lenses.setdefault(lens, item["prompt"])
    additions = dict(temporary_lenses or {})
    require(len(additions) <= 3 and not set(additions) & lenses.keys(), "temporary lenses must be bounded and new")
    for name, prompt in additions.items():
        lenses[label(name)] = text(prompt, "temporary lens", 2000)
    require(set(task.lenses) <= lenses.keys(), "unknown review lens")
    waves = ([[role] for role in roles] if roles is not None else
             [list(apply_codex_mode(wave, codex_mode)) for wave in data["waves"][str(task.risk)]])
    check_waves(waves, "plan")
    require(all(role in ROLES for wave in waves for role in wave), "unknown plan role")
    require("specialist" not in {role for wave in waves for role in wave} or bool(task.lenses),
            "specialists need explicit risk lenses")
    prompt_config = replace(config, lenses=MappingProxyType(lenses))
    run_id = run_id or str(uuid.uuid4())
    require(str(uuid.UUID(run_id)) == run_id, "invalid run identity")
    history = duration_history.load(data)
    requests, exclusions = [], []
    previous_family = task.author_family
    for wave_index, wave in enumerate(waves):
        for role in wave:
            configured_reason = None
            if config.settings is not None:
                from config_routes import role_selection, tail_exclusions
                _, disabled, configured_reason = role_selection(config.settings, 'critic', role)
                exclusions.extend(('critic:' + role + ':' + alias, 'model-disabled') for alias in disabled)
                exclusions.extend(('critic:' + role + ':' + alias, why)
                                  for alias, why in tail_exclusions(config.settings, role))
            # One call per role: the specialist carries every lens of the task (owner decision 2026-12-06, v3).
            groups = (task.lenses,)
            for ordinal, group in enumerate(groups, 1):
                setting = risk_effort(profile, task.risk, role, profile["role_effort"][role])
                focused = [v for v in catalogue.values() if role == "specialist" and set(v["lenses"]) & set(group)]
                settings = {v["effort"] for v in focused if v["effort"] is not None}
                require(len(settings) <= 1, "the specialists for these lenses have conflicting efforts; align their settings")
                if settings:
                    setting = next(iter(settings))
                selected, execution = None, profile["execution"]
                reason = configured_reason or "no-enabled-route"
                for name in (() if configured_reason else profile["role_routes"][role]):
                    route = routes[name]
                    mode = profile.get("execution_by_route", {}).get(name, profile["execution"])
                    rejected = None
                    if not route.enabled:
                        rejected = "disabled-by-config"
                    elif name in unavailable:
                        rejected = "host-observed-unavailable"
                    elif route.transport != "agent" or billing_exclusion(route):
                        rejected = "unsupported-route-contract"
                    elif mode == "host-native" and route.runtime != profile["runtime"]:
                        rejected = "cross-runtime-needs-explicit-executor"
                    elif route.model is None:
                        rejected = "pinned-model-required"
                    elif support is not None and (not support.fresh_context or not support.read_only):
                        rejected = "native-scope-not-proven"
                    elif support is not None and (not support.can_observe_terminal or not support.can_cancel):
                        rejected = "native-lifecycle-unavailable"
                    elif support is not None and (mode, route.model, setting) not in support.supported:
                        rejected = "model-effort-binding-unavailable"
                    if rejected:
                        exclusions.append((name, rejected))
                        reason = rejected
                        continue
                    effective, timeout_source = role_timeout_resolution(route, profile, role, history)
                    selected = replace(route, effort=setting, timeout_seconds=effective)
                    # A learned ceiling raises the effective budget, so the route and role
                    # budgets reported to the host rise with it; min() of the pair stays exact.
                    reported = (effective, effective) if timeout_source == duration_history.SOURCE_HISTORY else (
                        profile.get("task_timeout_seconds", {}).get(role, route.timeout_seconds),
                        profile.get("task_timeout_seconds", {}).get(role, profile["role_timeout_seconds"][role]))
                    execution = mode
                    break
                ident = f"{role}:{ordinal}"
                template_sha256 = digest({"role": role,
                                          "checks": tuple((lens, lenses[lens]) for lens in group),
                                          "focused": tuple((name, catalogue[name]["prompt"])
                                                           for name in sorted(catalogue)
                                                           if role == "specialist" and set(catalogue[name]["lenses"]) & set(group))})
                if selected is None:
                    requests.append(HostRequest(ident, wave_index, role, None, execution, tuple(group), "", digest(""), reason,
                                                template_sha256))
                    continue
                assignment = Assignment(ident, role, selected, tuple(group), True,
                                        "unknown-author" if previous_family is None else
                                        "same-family" if selected.family == previous_family else "different-family",
                                        Capability("unknown" if support is None else "available", "host-plan"))
                prompt = agent_prompt(prompt_config, task, assignment)
                if focused:
                    prompt += "\nFocused checking instructions:\n" + "\n".join(v["prompt"] for v in focused)
                prompt += ("\nReturn findings with concrete evidence. Use targeted search and relevant callers; "
                           "do not enumerate the whole repository without a reason. Do not delegate again.\n")
                requests.append(HostRequest(ident, wave_index, role, selected, execution, tuple(group), prompt, digest(prompt),
                                            template_sha256=template_sha256,
                                            route_timeout_seconds=reported[0], role_timeout_seconds=reported[1]))
                if role in ("strong", "frontier"):
                    previous_family = selected.family
    limit = min(profile["max_parallel"], support.max_parallel) if support else profile["max_parallel"]
    return HostPlan(run_id, config.sha256, policy.sha256, harness, task, tuple(requests), limit,
                    support, tuple(dict.fromkeys(exclusions)),
                    config.model_registry.sha256 if config.model_registry else None,
                    config.model_registry.revision if config.model_registry else None)
