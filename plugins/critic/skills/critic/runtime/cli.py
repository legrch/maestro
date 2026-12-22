"""CLI: inspect by default; explicit run is the only model-launching operation."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import re
import select
import signal
import sys
import threading
import time
import uuid

from .opencode_roles import OpenCodeRoleAdapter
from .adapters import NESTED_REVIEW_MARKER, NativeAdapter, claude_cloud_container
from .artifacts import resolve as resolve_artifact
from .external import ExternalAdapter
from .core import (Capability, Config, ContractError, frontier_is_codex, Target, Task, agent_prompt, billing_exclusion, digest,
                   build_plan, parse_json, planned_roles, require)
from .git_target import Git
from .host_policy import idle_seconds
from .limits import NATIVE_RECORD_BYTES
from .packets import SanitizedGitPacket
from .process import Process
from .repo_label import repo_label
from .route_names import observed_routes
from . import review_ladder, risk_policy
from .review_trigger import (allowed_roles, effective_risk, load_trigger, plan_roles,
                             telemetry as trigger_telemetry)
from .runtime import FIX_THEN_FRESH_RUN, REVIEW_WAVES, WAVE_2_AFTER_FIX, Runner
from .telemetry import JSONLStore, default_store, review_run_summary, review_shape_telemetry, telemetry_event


def project_claude_budget_queues(config):
    """Freeze a self-consistent eligible queue view, preserving source settings."""
    from config_routes import is_claude_identity
    queues = getattr(config.preset, 'role_queues', ())
    filtered = []
    for role, queue in queues:
        eligible = tuple(c for c in queue.candidates if not is_claude_identity(
            runtime=c.route.runtime, provider=c.provider, model_id=c.route.model))
        # An all-blocked queue retains its unavailable carrier and adapter fence.
        filtered.append((role, replace(queue, candidates=eligible) if eligible else queue))
    if tuple(filtered) == queues:
        return config

    def carrier(role, queue):
        return (next((c.route for c in queue.candidates if c.route.runtime in ('codex', 'claude-code')), None)
                if role in ('strong', 'frontier') else queue.candidates[0].route)

    # A promoted carrier may only exist in the independently compiled queue.
    # Normalize its route by ID, including role tags, in both views so metered
    # queue-carrier equality and Runner's role checks see the same object.
    routes = {route.id: route for route in config.routes}
    promoted = {}
    for (role, before), (_, after) in zip(queues, filtered):
        old, new = carrier(role, before), carrier(role, after)
        if new is not None and old != new:
            promoted.setdefault(new.id, []).append(new)
    for route_id, additions in promoted.items():
        instances = ([routes[route_id]] if route_id in routes else []) + [
            candidate.route for _, queue in filtered for candidate in queue.candidates
            if candidate.route.id == route_id]
        require(all((route.runtime, route.transport, route.model, route.effort, route.billing) ==
                    (additions[0].runtime, additions[0].transport, additions[0].model,
                     additions[0].effort, additions[0].billing) for route in instances),
                'projected queue route identity conflict')
        tags = tuple(dict.fromkeys(tag for route in instances for tag in route.tags))
        route = replace(additions[0], tags=tags,
                        timeout_seconds=max(row.timeout_seconds for row in instances))
        routes[route_id] = route
    filtered = [(role, replace(queue, candidates=tuple(
        replace(candidate, route=routes[candidate.route.id]) if candidate.route.id in promoted else candidate
        for candidate in queue.candidates))) for role, queue in filtered]

    # Keep host carrier pins consistent with the projected queues. Preserve
    # profile-specific pins which did not refer to the previous queue carrier.
    host = config.host.data()
    for (role, before), (_, after) in zip(queues, filtered):
        if role in ('verifier', 'worker'):
            continue
        old, new = carrier(role, before), carrier(role, after)
        if old is None or new is None or old.id == new.id:
            continue
        for profile in host['profiles'].values():
            pins = profile['role_routes'][role]
            profile['role_routes'][role] = [new.id if pin == old.id else pin for pin in pins]
            modes = profile.get('execution_by_route', {})
            if old.id in pins and new.id in profile['role_routes'][role]:
                if new.id not in modes and old.runtime == new.runtime and old.id in modes:
                    modes[new.id] = modes[old.id]
                elif (new.id not in modes and profile['execution'] == 'host-native'
                      and new.runtime != profile['runtime']):
                    profile.setdefault('execution_by_route', {})[new.id] = 'native-cli'
                if old.id in modes and not any(old.id in row for row in profile['role_routes'].values()):
                    del modes[old.id]
    from .host_policy import HostPolicy
    projected_host = HostPolicy.load(host, task_scoped=True)
    identity = digest({'config': config.sha256, 'claude_budget_queue_projection':
                       {role: queue.receipt() for role, queue in filtered},
                       'host': projected_host.sha256,
                       'routes': [asdict(route) for route in routes.values()]})
    return replace(config, sha256=identity, host=projected_host, routes=tuple(routes.values()),
                   preset=replace(config.preset, resolved_config_sha256=identity,
                                  role_queues=tuple(filtered)))


def peek_review_mode(task_config, host: str, *, personal: bool = False) -> str | None:
    """Read a task object's effective mode without expanding settings.

    Host selectors win over global ones, matching `_apply_layer` precedence. The personal file (`personal=True`) is
    read through the shared reader and every failure of it stops the run: an unmigrated `config.json` or an
    unreadable file never quietly selects the default route.
    """
    if task_config is None:
        return None
    scripts = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from spine_config import SettingsError, personal_selector, read_object, read_personal
    if personal:
        # The personal file is TOML and may be absent; its read errors are the caller's to report.
        try:
            loaded = read_personal(Path(task_config), optional=True)
            return personal_selector(loaded, host) if loaded is not None else None
        except SettingsError as error:
            raise ContractError(f"personal settings unusable: {error}") from None
    if isinstance(task_config, (str, Path)):
        try:
            loaded = read_object(Path(task_config))
        except SettingsError:
            return None
    else:
        loaded = task_config
    if type(loaded) is not dict:
        return None
    hosts = loaded.get("hosts")
    if type(hosts) is dict:
        overlay = hosts.get(host)
        if type(overlay) is dict:
            if type(overlay.get("preset")) is str:
                return overlay["preset"]
            nested = overlay.get("critic")
            if type(nested) is dict and type(nested.get("mode")) is str:
                return nested["mode"]
    if type(loaded.get("preset")) is str:
        return loaded["preset"]
    critic = loaded.get("critic")
    if type(critic) is dict and type(critic.get("mode")) is str:
        return critic["mode"]
    return None


def native_runtime_for_mode(mode: str | None, native_runtime: str | None, *,
                            host: str = "codex") -> str | None:
    """Admit the native runtime a review mode needs when one is not already set.

    An old alias resolves through the calling host.
    native keeps the caller's host runtime; claude/codex require that family.
    open keeps packet queues and does not imply a native-only selection.
    """
    if mode is None:
        return native_runtime
    scripts = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from spine_config import SettingsError, canonical_review_mode
    try:
        resolved = canonical_review_mode(mode, host)
    except SettingsError:
        resolved = mode
    if resolved == "native":
        return native_runtime or host
    if resolved == "open":
        return native_runtime
    if resolved not in ("claude", "codex"):
        return native_runtime
    expected = "claude-code" if resolved == "claude" else "codex"
    if native_runtime is None:
        return expected
    require(native_runtime == expected, "review mode requires its matching native runtime")
    return native_runtime


def cadence_telemetry(plan, trigger, modes: dict | None) -> dict:
    """Profile, frozen modes, planned wave roles and lean skips for `run-started` (budget.cadence_fields)."""
    from .budget import cadence_fields
    modes = modes or {}
    try:
        policy = risk_policy.load()
    except Exception:
        policy = None
    roles = [phase.role for phase in plan.phases if phase.agents or phase.external]
    return cadence_fields(policy, risk=plan.task.risk, profile=plan.task.profile, roles=roles,
                          claude_mode=modes.get('claude_mode'), codex_mode=modes.get('codex_mode'),
                          checkpoint=trigger is not None and trigger.phase == 'checkpoint',
                          requested=modes.get('with_fable', False))


def start_cli_report(store: JSONLStore, config: Config, plan, run_id: str, *, self_checks_passed: bool,
                     trigger=None, repo: str | None = None, freeze=None,
                     integration_target_count: int | None = None, modes: dict | None = None) -> str:
    """Maintain and bind loaded provenance before the standalone runner starts."""
    warnings = set()
    from .provenance import run_provenance
    if hasattr(store, "maintain"):
        try:
            maintenance = store.maintain()
            if maintenance not in ("maintained", "not-due", "disabled"):
                warnings.add(maintenance)
        except Exception:
            warnings.add("retention-failed")
    try:
        provenance = run_provenance(plan.model_registry_sha256)
    except Exception:
        provenance = {}
        warnings.add("provenance-unavailable")
    try:
        outcome = store.append(telemetry_event('run-started', run_id=run_id,
            harness='standalone-cli', config_sha256=config.sha256,
            plan_sha256=plan.fingerprint, target_sha256=plan.task.fingerprint,
            risk=plan.task.risk, **provenance, **cadence_telemetry(plan, trigger, modes),
            **(config.preset.telemetry() if config.preset is not None else {}),
            **({"review_mode": config.settings.data().get("preset")}
               if getattr(config, "settings", None) is not None and config.settings.data().get("preset") else {}),
            **(trigger_telemetry(trigger) if trigger is not None else {}),
            **({'repo': repo} if repo is not None else {}),
            **({'freeze': freeze} if freeze is not None else {}),
            **({'integration_target_count': integration_target_count} if integration_target_count is not None else {}),
            status='running' if self_checks_passed else 'blocked'))
        if outcome not in ('written', 'disabled'):
            warnings.add(outcome)
    except Exception:
        warnings.add('telemetry-unavailable')
    return ','.join(sorted(warnings))


def record_cli_report(store: JSONLStore, config: Config, plan, report, *, repo: str | None = None,
                      run_phase: str | None = None, queue_attempts=()) -> str:
    """Project a standalone CLI report into the same metadata-only journal.

    Run start is recorded separately before execution. Attempt summaries follow
    the in-memory run; their durations come from the runner, not journal time.
    """
    warnings = set()
    common = dict(run_id=report.run_id, harness='standalone-cli',
                  config_sha256=config.sha256, plan_sha256=report.plan_fingerprint,
                  target_sha256=report.target_fingerprint, risk=plan.task.risk)

    def emit(event, **fields):
        try:
            outcome = store.append(telemetry_event(event, **common, **fields))
            if outcome not in ('written', 'disabled'):
                warnings.add(outcome)
        except Exception:
            warnings.add('telemetry-unavailable')

    def emit_summary(route, **fields):
        outcome = review_run_summary(store, route, **fields)
        if outcome not in ('written', 'disabled'):
            warnings.add(outcome)

    routes = {route.id: route for route in config.routes}
    for _, queue in getattr(config.preset, 'role_queues', ()):
        for candidate in queue.candidates:
            routes.setdefault(candidate.route.id, candidate.route)
    # The wave number is the tier's wave (REVIEW_WAVES), not the phase position.
    wave_of = {role: i for i, group in enumerate(REVIEW_WAVES.get(plan.task.risk, ()))
               for role in group}
    assignments = {a.id: (a, wave_of.get(phase.role, phase_index)) for phase_index, phase in
                   enumerate(plan.phases) for a in (*phase.agents, *phase.external)}
    # A queued assignment returns its final selected attempt to the review ladder.
    # Include earlier actual invocations once, without counting the selected one twice.
    selected_ids = {attempt.invocation_id for attempt in report.attempts}
    active_assignments = {attempt.assignment_id for attempt in report.attempts
                          if not attempt.detail.startswith('dedup:')}
    observed = [attempt for attempt in queue_attempts if attempt.invocation_id not in selected_ids
                and attempt.assignment_id in active_assignments]
    observed.extend(report.attempts)
    for attempt in observed:
        assignment, wave = assignments[attempt.assignment_id]
        if attempt.detail.startswith('dedup:'):
            # No model call happened: count the avoided review, not a run.
            emit_summary(routes.get(attempt.route), role=attempt.role, harness='standalone-cli',
                               risk=plan.task.risk, requested_effort=attempt.effort,
                               requested_model=attempt.requested_model or attempt.route,
                               status='skipped', dedup=attempt.detail.split(';')[0][len('dedup:'):],
                               phase=run_phase, repo=repo)
            continue
        meta = dict(attempt_id=attempt.invocation_id, role=attempt.role,
                    route=attempt.route, execution='standalone-cli', wave=wave,
                    requested_model=attempt.requested_model,
                    requested_effort=attempt.effort, lenses=list(assignment.lenses),
                    template_sha256=digest({'role': attempt.role,
                                            'focus': config.roles[attempt.role].focus,
                                            'lenses': assignment.lenses}),
                    assessment_kind='initial')
        if attempt.prompt_sha256:
            meta['prompt_sha256'] = attempt.prompt_sha256
        emit('attempt-started', **meta, status='running')
        normalized = {'quota': ('unavailable', 'quota'),
                      'free-limit': ('unavailable', 'quota'),
                      'billing-limit': ('unavailable', 'quota'),
                      'provider-unavailable': ('unavailable', 'model-unavailable'),
                      'provider-retry': ('failed', 'other'),
                      'policy': ('denied', 'permission'),
                      'input-incomplete': ('invalid-output', 'protocol'),
                      'auth': ('denied', 'auth'),
                      'model-unavailable': ('unavailable', 'model-unavailable'),
                      'cleanup-unknown': ('outcome-unknown', 'other')}
        status, reason = normalized.get(attempt.status, (attempt.status, 'none'))
        if status == 'timeout': reason = 'timeout'
        if status == 'denied' and reason == 'none': reason = 'permission'
        if status == 'invalid-output': reason = 'protocol'
        if status == 'cancelled': reason = 'cancelled'
        counts = {s: sum(f['severity'] == s for f in attempt.review.findings)
                  if attempt.review else 0 for s in ('P0', 'P1', 'P2', 'P3')}
        usage = dict(attempt.usage or ())
        if 'cost_microusd' in usage:
            # The CLI computes it from list prices (its costBasis is "list"); it is a
            # rate-card estimate, not what a subscription actually charged.
            usage['cost_basis'] = 'rate-card'
        emit('attempt-finished', **meta, **usage, status=status, reason=reason,
             actual_model=attempt.actual_model, actual_effort=None,
             identity_evidence='request-bound' if status == 'completed' else 'unreported',
             verdict=attempt.review.verdict if attempt.review else None,
             severity_counts=counts, **review_shape_telemetry(attempt.review),
             limitations_count=len(attempt.review.limitations) if attempt.review else 0,
             duration_ms=max(0, round(attempt.duration_seconds * 1000)))
        emit_summary(routes.get(attempt.route), role=attempt.role, harness='standalone-cli',
                           risk=plan.task.risk, requested_effort=attempt.effort,
                           requested_model=attempt.requested_model or attempt.route,
                           actual_model=attempt.actual_model, status=status,
                           verdict=attempt.review.verdict if attempt.review else None,
                           severity_counts=counts if attempt.review else None,
                           duration_ms=max(0, round(attempt.duration_seconds * 1000)),
                           input_tokens=usage.get('input_tokens'),
                           cached_input_tokens=usage.get('cached_input_tokens'),
                           output_tokens=usage.get('output_tokens'),
                           cost_microusd=usage.get('cost_microusd'),
                           cost_basis=usage.get('cost_basis'),
                           phase=run_phase, repo=repo)
    # The cadence audit counts waves that ran and a repeated wave; rechecks are separate bounded runs.
    ran = {assignments[a.assignment_id][1] for a in observed if not a.detail.startswith('dedup:')}
    emit('run-finished', status=report.status,
         duration_ms=max(0, round(report.duration_seconds * 1000)),
         waves=len(ran), rechecks=0, repeat_waves=1 if report.status == 'repeat-wave' else 0)
    return ','.join(sorted(warnings))


def bounded_native_report(config: Config, task: Task, telemetry_dir, invoke, *, assessment_kind='initial',
                          repo: str | None = None) -> dict:
    """Observe one bounded call in the existing payload-free journal."""
    ident, started = str(uuid.uuid4()), time.monotonic()
    warnings = set()
    common = dict(run_id=ident, harness='standalone-advisory' if assessment_kind == 'initial' else 'standalone-correction', config_sha256=config.sha256,
                  target_sha256=task.fingerprint, risk=task.risk)
    try:
        store = JSONLStore(telemetry_dir) if telemetry_dir else default_store(config.host.data()['telemetry'])
    except Exception:
        store = None
        warnings.add('telemetry-unavailable')
    if hasattr(store, 'maintain'):
        try:
            maintenance = store.maintain()
            if maintenance not in ('maintained', 'not-due', 'disabled'):
                warnings.add(maintenance)
        except Exception:
            warnings.add('retention-failed')

    def emit(event, **fields):
        try:
            if store is None or store.append(telemetry_event(event, **common, **fields)) not in ('written', 'disabled'):
                warnings.add('telemetry-unavailable')
        except Exception:
            warnings.add('telemetry-unavailable')

    fields, route_used = {}, {}

    def on_start(assignment):
        route = route_used['route'] = assignment.route
        fields.update(attempt_id=str(uuid.uuid4()), role=assignment.role, route=route.id,
                      execution='native-cli', requested_model=route.model, requested_effort=route.effort,
                      assessment_kind=assessment_kind)
        emit('attempt-started', **fields, status='running')

    emit('run-started', status='running', profile=task.profile)
    try:
        result = invoke(on_start)
    except Exception:
        if fields:
            emit('attempt-finished', **fields, status='outcome-unknown', reason='other',
                 duration_ms=round((time.monotonic()-started)*1000))
        emit('run-finished', status='blocked', reason='other', duration_ms=round((time.monotonic()-started)*1000))
        raise
    attempt = result.get('attempt') or result
    if result['provider_calls']:
        review = attempt.get('review')
        native_status = attempt.get('status') if result.get('attempt') else result.get('reason')
        normalized = {'quota': ('unavailable', 'quota'), 'auth': ('denied', 'auth'),
            'model-unavailable': ('unavailable', 'model-unavailable'), 'denied': ('denied', 'permission'),
            'timeout': ('timeout', 'timeout'), 'cancelled': ('cancelled', 'cancelled'),
            'invalid-output': ('invalid-output', 'protocol'), 'cleanup-unknown': ('outcome-unknown', 'other'),
            'native-correction-outcome-unknown': ('outcome-unknown', 'other'),
            'target-changed-during-correction': ('blocked', 'target-changed')}
        status, reason = ('completed', 'none') if review else normalized.get(native_status, ('blocked', 'other'))
        counts = ({s: sum(f['severity'] == s for f in review['findings']) for s in ('P0', 'P1', 'P2', 'P3')}
                  if review else None)
        emit('attempt-finished', **fields, actual_model=attempt.get('actual_model'), status=status, reason=reason,
             verdict=review['verdict'] if review else None,
             **({'severity_counts': counts} if counts is not None else {}),
             **review_shape_telemetry(review),
             limitations_count=len(review['limitations']) if review else None,
             duration_ms=round((time.monotonic()-started)*1000))
        if assessment_kind == 'recheck' and fields:
            condition = result.get('repeat_wave_condition')
            emit('recheck-finished', **fields,
                 status='repeat-wave' if result['status'] == 'repeat-wave' else status,
                 reason=reason,
                 verdict=review['verdict'] if review else None, repeat_wave_condition=condition,
                 duration_ms=round((time.monotonic()-started)*1000))
        if assessment_kind == 'initial' and fields:
            try:  # statistics are observational; they never change the run outcome
                review_run_summary(store, route_used.get('route'), role=fields['role'], harness=common['harness'],
                                   risk=task.risk, requested_effort=fields['requested_effort'],
                                   actual_model=attempt.get('actual_model'), status=status,
                                   verdict=review['verdict'] if review else None, severity_counts=counts,
                                   duration_ms=round((time.monotonic()-started)*1000), repo=repo)
            except Exception:
                warnings.add('telemetry-unavailable')
    emit('run-finished', status='completed' if result['status'] in ('completed', 'correction-complete') else
         ('rework' if result['status'] in ('rework', 'repeat-wave') else 'blocked'), duration_ms=round((time.monotonic()-started)*1000),
         # A recheck counts only when it dispatched: a self-check or preflight refusal ran no reviewer.
         **({'rechecks': 1, 'waves': 0, 'repeat_waves': 1 if result['status'] == 'repeat-wave' else 0}
            if assessment_kind == 'recheck' and result['provider_calls'] else {}))
    if warnings:
        print(json.dumps({'event': 'telemetry-warning', 'status': ','.join(sorted(warnings))}), file=sys.stderr, flush=True)
    return {**result, 'run_id': ident, 'duration_seconds': round(time.monotonic()-started, 6)}


def external_triage(_task, attempts, cancel: threading.Event):
    findings = [
        {"route": attempt.route, "summary": attempt.review.summary,
         "findings": list(attempt.review.findings)}
        for attempt in attempts
        if attempt.review is not None and attempt.review.findings
    ]
    if not findings:
        return "pending"
    print(json.dumps({"event": "external-triage", "findings": findings},
                     ensure_ascii=False, sort_keys=True), file=sys.stderr, flush=True)
    try:
        if not sys.stdin.isatty():
            return "pending"
        print(json.dumps({
            "event": "external-triage-required",
            "instructions": "Enter dismissed only after verifying every finding is a false positive; "
                            "enter confirmed for a real defect. Anything else keeps Frontier blocked.",
            "choices": ["dismissed", "confirmed"],
        }, sort_keys=True), file=sys.stderr, flush=True)
        while not cancel.is_set():
            readable, _, _ = select.select([sys.stdin], [], [], 0.1)
            if cancel.is_set():
                return "pending"
            if not readable:
                continue
            decision = sys.stdin.readline().strip()
            if cancel.is_set():
                return "pending"
            return decision if decision in ("dismissed", "confirmed") else "pending"
    except (AttributeError, OSError, ValueError):
        return "pending"
    return "pending"


class SingleNativeRuntime(argparse.Action):
    """A granted runtime prefix cannot be changed by a later option."""
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error('--native-runtime may be supplied only once')
        setattr(namespace, self.dest, values)


SETTINGS_OPERATIONS = ("run", "plan", "prompts")


def apply_shared_preset_flag(args):
    """Map --preset NAME through shared settings when it is not a file preset."""
    if args.preset not in (None, "configured") and args.mode is None:
        scripts = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from spine_config import SettingsError, is_shared_settings_selector
        from .presets import preset_names, worktree_for_run
        name = args.preset
        # Only an operation that goes on to use the settings reads the personal file for its recipe names; the
        # zero-call operations (risk-policy, validate, inspect) answer as they always did on a bad personal file.
        layers = {} if args.operation in SETTINGS_OPERATIONS else {"use_user": False}
        try:
            shared_selector = (name not in set(preset_names(worktree=worktree_for_run(args.repo)))
                               and is_shared_settings_selector(name, task=args.task_config, **layers))
        except SettingsError as error:
            # The personal file is read here too: an unmigrated or unreadable one stops the run, as everywhere.
            raise ContractError(f"personal settings unusable: {error}") from None
        if shared_selector:
            if args.task_config is None:
                args.task_config = {"schema": 1, "preset": name}
            else:
                # Reuse the CLI mode overlay so an explicit selector wins over
                # selectors inside the task file without losing its definitions.
                args.mode = name
            args.preset = None
    return args


def wave_two_executable(args, trigger, task) -> bool:
    """True when this run can be followed by `--wave 2` (the only executor of wave 2 besides the host bridge)."""
    return bool(args.native_runtime is not None and not args.opencode_cli and not args.host_reserve
                and not args.native_cli_reserve and not args.second_family and not args.advisory_model
                and trigger.phase == 'merge-ready' and len(task.targets) == 1
                and isinstance(task.targets[0], Target))


def partial_wave(args) -> bool:
    """A run of only some roles of the plan: a second-family check, or wave 2 alone."""
    return bool(args.second_family or getattr(args, 'wave', None))


def read_prior_findings(stream) -> tuple:
    """The wave-1 hand-off for wave 2: `{"reviewed_head": sha, "findings": [{id,severity,title,file,evidence}]}`.

    Exact keys, bounded, no duplicates. `evidence` is the wave-1 reviewer's own evidence (where it saw the
    defect); `reviewed_head` is the head wave 1 reviewed. Returns (reviewed_head, rows).
    """
    from .corrections import read_input
    try:
        value = parse_json(read_input(stream))  # Strict: duplicate keys are refused, never last-wins.
    except ValueError:
        raise ContractError('prior-findings-must-be-json')
    require(type(value) is dict and set(value) == {'reviewed_head', 'findings'}
            and type(value['reviewed_head']) is str and re.fullmatch('[0-9a-f]{40}', value['reviewed_head']) is not None,
            'prior-findings-need-reviewed-head-and-findings')
    rows = value['findings']
    require(type(rows) is list and len(rows) > 0, 'prior-findings-must-be-a-nonempty-list')
    keys = ('id', 'severity', 'title', 'file', 'evidence')
    clean = []
    for row in rows:
        require(type(row) is dict and set(row) == set(keys)
                and all(type(row[k]) is str for k in row)
                and row['severity'] in ('P0', 'P1') and 0 < len(row['id']) <= 64
                and 0 < len(row['evidence']),
                'prior-findings-row-invalid')
        clean.append({k: row[k] for k in keys})
    require(len({row['id'] for row in clean}) == len(clean), 'prior-findings-duplicate-id')
    return value['reviewed_head'], tuple(clean)


def maybe_enable_opencode_cli(args, peeked_mode=None):
    """OpenCode-first recipes start the OpenCode CLI on a run from either host.

    Claude Cloud stays native-family-only: do not auto-start the OpenCode CLI
    there, or a CostFirst / economy task would skip the cloud entry gate.
    """
    if claude_cloud_container():
        return args
    if (args.operation == "run" and not args.opencode_cli and not args.native_runtime
            and not args.host_reserve and not partial_wave(args)):
        selected = args.mode
        if selected is None and isinstance(args.task_config, dict):
            selected = args.task_config.get("preset")
        if selected is None:
            selected = peeked_mode
        scripts = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from spine_config import is_opencode_first_preset
        if is_opencode_first_preset(selected, getattr(args, "host", "codex")):
            # Same command from Codex and Claude Code: start the OpenCode
            # queue without a nested Codex driver. Native reserves still
            # need a separate host consumer if the queue is exhausted.
            args.opencode_cli = True
    return args


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stateless Critic; no persistent sessions or automatic integration.")
    p.add_argument("operation", choices=("validate", "inspect", "plan", "prompts", "run", "risk-policy"))
    p.add_argument("--native-runtime", action=SingleNativeRuntime, choices=("claude-code", "codex"),
                   help="Select only this native CLI before any auth or model call; no provider substitution.")
    p.add_argument("--owner-requested-claude", action="store_true",
                   help="Attest a current explicit owner request for Claude from Codex; never infer it from a preset or standing grant.")
    p.add_argument("--preset", help="Task-only preset: a Critic file preset, or a shared settings name such as opencode-eco-review.")
    p.add_argument("--opencode-cli", action="store_true", help="Use installed OpenCode CLI with normal settings; native reserves require an explicit consumer.")
    p.add_argument("--native-cli-reserve", action="store_true",
                   help="For an explicitly selected Eco workflow, use this calling host's native CLI as its reserve.")
    p.add_argument("--mode", help="Review mode: native-review, claude-review, codex-review or opencode-review. Short and historical names still load.")
    p.add_argument('--host', choices=('codex','claude-code'),
                   default='claude-code' if os.environ.get('CLAUDECODE') else 'codex')
    p.add_argument('--task-config', type=Path, help='Explicit shared settings for this invocation only.')
    p.add_argument("--host-reserve", action="store_true",
                   help="pool-free-first run only: bind Codex reserve to this caller's JSONL managed-profile host.")
    p.add_argument('--host-reserve-verifier', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--host-reserve-collaboration', action='store_true', help=argparse.SUPPRESS)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    p.add_argument("--repo", action="append", default=[], help="Repository root; repeat for multi-repo review.")
    p.add_argument("--base", action="append", default=[], help="Matching base ref; repeat in repository order.")
    p.add_argument("--head", action="append", default=[], help="Matching head ref; default is current HEAD.")
    p.add_argument("--artifact", action="append", default=[], help="Document/decision file; pinned by content hash.")
    p.add_argument("--profile", choices=("code", "ready", "gitlab-mr", "document", "decision"))
    p.add_argument("--unavailable-route", action="append", default=[], help="Current host observation, not persisted.")
    p.add_argument("--exhausted-route", action="append", default=[], help="Known exhausted quota in the current task.")
    p.add_argument("--risk", type=int, choices=range(5))
    p.add_argument("--intent", help="Task intent, never a source diff.")
    p.add_argument("--risk-basis")
    p.add_argument("--with-fable", action="store_true",
                   help="Attest an explicit owner request for the blind second review.")
    p.add_argument("--second-family", action="store_true",
                   help="Run only the Frontier stage as the other model family's check of an R4 target.")
    p.add_argument("--risk-trigger", action="append", default=[],
                   help="Consequence trigger from risk-policy.json; repeat. Sets the minimum --risk.")
    p.add_argument("--lens", action="append", default=[])
    p.add_argument("--external-trigger", action="append", default=[])
    p.add_argument("--author-family")
    p.add_argument("--new-candidate", metavar="OWNER_DECISION",
                   help="A full run on a head that descends from a reviewed one: state the owner's redesign that makes it a new candidate.")
    p.add_argument("--self-checks-passed", action="store_true",
                   help="Host attests self-review and required tests; not a fabricated CI result.")
    p.add_argument('--telemetry-dir', type=Path, help='Dedicated private metadata journal root for the standalone run.')
    p.add_argument('--wave', type=int, choices=(2,),
                   help='R4 only: run just wave 2 (a fresh Frontier) on the head the host fixed after wave 1.')
    p.add_argument('--prior-findings-stdin', action='store_true',
                   help='With --wave 2 (required): read the wave-1 hand-off from stdin as JSON '
                        '{"reviewed_head": SHA, "findings": [{id,severity,title,file,evidence}]}; the Frontier '
                        'must return resolved_finding_ids for it.')
    p.add_argument('--check-stdin', action='store_true',
                   help='Read one bounded tier-rechecker fix/challenge packet from stdin; never resumes a review or accepts a full gate.')
    p.add_argument('--post-merge-audit', action='store_true',
                   help='Explicit post-merge audit: bypass the pre-dispatch merge guard for a landed target.')
    p.add_argument('--advisory-model', choices=('opus',),
                   help='One explicitly owner-selected Opus opinion; never replaces required review. Requires --native-runtime claude-code.')
    p.add_argument('--verify-findings', action='store_true',
                   help='Native run: opt in to the independent verifier call that merges P0/P1/P2 findings and decides '
                        'fix, accept or drop. It is off by default (risk-policy.json verifier.default).')
    p.add_argument('--no-verify-findings', action='store_true',
                   help='Native run: never run the finding verifier, even when the policy default or --verify-findings asks for it.')
    p.add_argument('--with-advisor', action='store_true',
                   help='Run: attach a read-only, non-gating DeepSeek advisor receipt (merge-ready/feature-final only).')
    p.add_argument('--phase', choices=('checkpoint', 'merge-ready', 'feature-final'), default='merge-ready',
                   help='Review phase; checkpoint may only use one cheap optional review.')
    p.add_argument('--optional-review', action='store_true', help='Checkpoint only: allow at most one general review.')
    p.add_argument('--expect-base', help='Fail if the resolved base commit differs from this SHA; never rebases.')
    p.add_argument('--timeout', action='append', default=[], metavar='ROLE=SECONDS',
                   help='Freeze a per-task native or repository-agent role budget (1..14400 seconds); packet attempt caps stay unchanged.')
    p.add_argument('--packet-context', action='append', default=[], metavar='JSON',
                   help='Explicit head source: {"path":...}, optionally first_line and last_line; at most 32 excerpts.')
    p.add_argument('--feature-id', help='Feature-final only: stable feature identifier.')
    p.add_argument('--feature-pr', type=int, action='append', default=[],
                   help='Feature-final only: associated PR number; repeatable.')
    return p


def filter_core_plan(plan, trigger):
    """Compatibility export for the canonical phase policy."""
    from .review_trigger import filter_core_plan as canonical_filter
    return canonical_filter(plan, trigger)


def merge_guard_report(config: Config, plan, task: Task, git, telemetry_dir,
                       repo: str | None = None) -> dict | None:
    """Pre-dispatch guard: a target confirmed merged/closed/superseded is not
    reviewed again. Not an acceptance; exit status 3, provider_calls 0."""
    from .merge_guard import task_verdict
    try:
        verdict = task_verdict(task, git=git)
    except Exception:
        verdict = None
    if verdict is None:
        return None
    try:
        store = JSONLStore(telemetry_dir) if telemetry_dir else default_store(config.host.data()['telemetry'])
        for phase in plan.phases:
            for assignment in phase.agents:
                route = assignment.route
                review_run_summary(store, route, role=assignment.role, harness='standalone-cli',
                                   risk=task.risk, requested_effort=route.effort, status='skipped',
                                   dedup=verdict.reason, repo=repo)
    except Exception:
        pass
    return {'status': 'skipped-already-merged', 'reason': verdict.reason, 'evidence': verdict.evidence,
            'preset': config.preset.receipt() if config.preset is not None else None,
            'pr_number': verdict.pr_number, 'provider_calls': 0, 'target_sha256': task.fingerprint,
            'integration_approved': False,
            'next': 'Not reviewed and not accepted. Use --post-merge-audit for an explicit audit of landed code.'}


def inferred_critic_family(args, peeked_mode) -> str | None:
    """The one native runtime a shared configuration's Critic roles select, or None.

    Evaluated before any admission gate so every gate sees the final runtime.
    The caller skips it when --native-runtime or --mode chose the runtime. It
    never applies when a saved family mode or another consumer already chose
    how the run executes, and it resolves settings for the
    calling host exactly as the later configured path does.
    """
    canonical_config = Path(__file__).resolve().parents[1] / "config.json"
    if (args.advisory_model or args.native_cli_reserve
            or args.opencode_cli or args.host_reserve or partial_wave(args)
            or args.operation not in ('run', 'plan', 'prompts')
            or args.config.resolve() != canonical_config
            or not (args.preset == 'configured' or args.task_config and args.preset is None or peeked_mode)):
        return None
    scripts = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from spine_config import SettingsError, canonical_review_mode, critic_family
    from config_routes import critic_settings
    from .presets import worktree_for_run

    def family_mode(name):
        try:
            return canonical_review_mode(name, args.host) in ('claude', 'codex')
        except SettingsError:
            return False
    if peeked_mode and family_mode(peeked_mode):
        return None  # A saved family mode keeps its own runtime constraint.
    try:
        data = critic_settings(root=Path(__file__).resolve().parents[3], host=args.host,
                               task=args.task_config, worktree=worktree_for_run(args.repo)).data()
    except Exception:
        return None  # The configured path below reports the actual error.
    selected = data.get('preset')
    if type(selected) is str and family_mode(selected):
        return None
    family = critic_family(data)
    # The calling host's own family keeps its existing driver and admission path.
    return family if family != args.host else None


def require_decision_routes(config, plan, policy=None, codex_mode="balanced") -> None:
    """Even an explicitly selected decision executor must use the shared ladder's model."""
    if plan.task.risk == 0:
        return
    runtime = "codex"
    if policy is None:
        decision_policy = risk_policy.load()
        role = "frontier" if plan.task.risk >= risk_policy.FRONTIER_FROM_RISK and codex_mode != "lean" else "strong"
        pin = decision_policy["decision_routes"][role]
    else:
        reviewer = review_ladder.tier(policy, plan.task.risk, codex_mode)
        role, pin = reviewer["role"], reviewer["route"]
        runtime = "claude-code" if review_ladder.family(reviewer) == "claude" else "codex"
    registry = config.model_registry
    if registry is not None:
        model = registry.data()["models"][pin.split("/", 1)[1]]["id"]
    else:
        model = next((route.model for route in config.routes if route.id == pin), None)

    def matches(route):
        return (model is not None and route.model == model and route.enabled
                and (route.runtime, route.transport, route.billing) == (runtime, "agent", "subscription"))

    assignments = [a for phase in plan.phases for a in phase.agents]
    if assignments and (len(assignments) != 1 or assignments[0].role != role
                        or not matches(assignments[0].route)):
        raise ContractError("decision-route-must-be-" + role + "-" + pin)
    queue = dict(getattr(config.preset, "role_queues", ())).get(role)
    if queue is not None and (len(queue.candidates) != 1 or not matches(queue.candidates[0].route)):
        raise ContractError("decision-queue-must-be-only-" + pin)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    previous_handlers = {}
    host_reserve = None
    config = task = store = None
    verification_receipt = None
    coverage_metadata_written = False

    def verify_opted_in() -> bool:
        """The finding verifier is off unless `--verify-findings` or the policy default turns it on."""
        from .verification import opted_in
        try:
            return opted_in(args.verify_findings)
        except Exception:
            return args.verify_findings

    ledger_hook: dict = {}

    def output(value, *, stderr=False):
        nonlocal coverage_metadata_written
        if 'record' in ledger_hook and type(value) is dict:
            ledger_hook.pop('record')(value)
        if args.operation == 'run' and 'verification' not in value:
            from .verification import zero_receipt
            reason = ('checkpoint' if args.phase == 'checkpoint' else 'owner-opt-out' if args.no_verify_findings
                      else 'verifier-off-by-default' if not verify_opted_in()
                      else 'targeted-check' if args.check_stdin else 'advisory-only' if args.advisory_model
                      else 'source-already-merged' if value.get('status') == 'skipped-already-merged'
                      else 'review-unavailable' if value.get('status') == 'blocked' else 'backend-unsupported')
            value = {**value, 'verification': verification_receipt if verification_receipt is not None else
                     zero_receipt(reason, mode='unknown', total_findings=0 if reason == 'checkpoint' else None)}
        if (args.operation == 'run' and 'verification' in value and not coverage_metadata_written
                and value.get('detail') != 'nested-critic-run-refused'):
            coverage_metadata_written = True
            try:
                from .verification import record_summaries
                early_config = config or Config.load(parse_json(args.config.read_text(encoding='utf-8')))
                early_store = store if store is not None else (JSONLStore(args.telemetry_dir) if args.telemetry_dir
                                                              else default_store(early_config.host.data()['telemetry']))
                record_summaries(early_store, early_config, task, value['verification'], phase=args.phase,
                                 harness='standalone-advisory' if args.advisory_model else
                                         'standalone-correction' if args.check_stdin else 'standalone-cli')
            except Exception:
                pass  # Observational metadata never changes this zero-call result.
        if args.host_reserve:
            value = {"type": "host-reserve-final", "protocol": host_reserve.protocol if host_reserve is not None
                     else 3 if args.host_reserve_collaboration else 2 if args.host_reserve_verifier else 1, "result": value}
            if host_reserve is not None:
                host_reserve.emit(value)
                return
        stream = sys.stderr if stderr and not args.host_reserve else sys.stdout
        stream.write(json.dumps(value, ensure_ascii=True, **({} if args.host_reserve or stderr else {"indent": 2})) + '\n')
        stream.flush()

    native_consumer_selected = bool(args.mode or args.native_runtime)
    selected_ladder = None
    shared_modes = None
    correction_input = None
    correction_cancel = None
    try:
        if args.check_stdin and args.operation == "run" and args.native_runtime:
            from .corrections import read_input
            require(not sys.stdin.isatty(), 'correction-requires-one-piped-json-packet')
            correction_cancel = threading.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.signal(sig, lambda _sig, _frame: correction_cancel.set())
            correction_input = parse_json(read_input(sys.stdin, cancel=correction_cancel))
        # Shared settings recipes live in configs/defaults.json, not in
        # skills/critic/presets. --preset NAME selects them the same way as
        # --task-config {"schema":1,"preset":NAME}. File presets keep the old path.
        shared_ladder = (
            args.operation in ("run", "plan", "prompts") and args.risk in range(1, 5)
            and (args.repo or args.profile == "decision")
            and args.profile in (None, "code", "ready", "gitlab-mr", "decision")
            and args.phase != "checkpoint" and not any((args.preset, args.task_config, args.host_reserve,
                args.second_family, args.wave, args.opencode_cli, args.native_cli_reserve, args.with_advisor,
                args.advisory_model))
            and (args.check_stdin or args.mode in (None, "codex", "codex-review")
                 and args.native_runtime in (None, "codex"))
            and args.config.resolve() == Path(__file__).resolve().parents[1] / "config.json")
        if shared_ladder and args.check_stdin:
            context = correction_input.get("context") if isinstance(correction_input, dict) else None
            shared_ladder = isinstance(context, dict) and context.get("shared_review_ladder") is True
        if shared_ladder:
            initial_trigger = load_trigger(args.phase, args.optional_review, args.feature_id, args.feature_pr)
            ladder_risk = effective_risk(initial_trigger, args.risk)
            policy = risk_policy.load()
            from .budget import freeze_modes as shared_freeze_modes
            if args.check_stdin:
                selected_ladder = review_ladder.frozen(policy, ladder_risk, context.get("origin"))
                shared_modes = {"claude_mode": context.get("claude_mode"), "codex_mode": context.get("codex_mode"),
                                "source": "recorded correction context", "warning": None}
            else:
                selected_ladder = review_ladder.resolve(policy, args.host,
                                                        codex_only=bool(args.mode or args.native_runtime))
                shared_modes = shared_freeze_modes(ladder_risk)
            ladder_mode = shared_modes["codex_mode"] or "balanced"
            reviewer = review_ladder.tier(selected_ladder, ladder_risk, ladder_mode)
            args.task_config = review_ladder.task_settings(selected_ladder, ladder_risk, codex_mode=ladder_mode)
            ladder_family = review_ladder.family(reviewer)
            require(args.mode in (None, ladder_family, ladder_family + "-review"),
                    "review mode requires the recorded reviewer family")
            args.mode = ladder_family
        require(not args.with_fable or (args.operation in ("run", "plan", "prompts") and not args.second_family
                and args.phase != "checkpoint" and not args.check_stdin and not args.advisory_model),
                "blind-fable-requires-a-formal-source-review")
        apply_shared_preset_flag(args)
        require(not (args.task_config is not None and args.preset not in (None, 'configured')
                     and args.mode is None),
                'task settings require the shared configured entrypoint')
        require(not args.host_reserve_verifier or args.host_reserve, 'verifier-protocol-needs-host-reserve')
        require(not args.host_reserve_collaboration or args.host_reserve and args.host_reserve_verifier,
                'collaboration-protocol-needs-host-reserve-verifier')
        if args.native_cli_reserve:
            require(args.operation in ('run', 'plan', 'prompts') and not args.native_runtime
                    and not args.host_reserve and not partial_wave(args) and not args.check_stdin
                    and not args.advisory_model and not args.with_advisor,
                    'native-cli-reserve-conflicts-with-selected-consumer')
            require(not claude_cloud_container(), 'native-cli-reserve-cloud-unqualified')
            args.opencode_cli = True
        # Only a runtime that no flag or selector chose may follow the Critic family.
        runtime_was_chosen = args.native_runtime is not None or bool(args.mode)
        # Family modes must admit their runtime before cloud/host-reserve admission checks.
        peeked_mode = args.mode or peek_review_mode(args.task_config, args.host)
        if peeked_mode is None and args.preset in (None, "configured") and args.operation in SETTINGS_OPERATIONS:
            scripts = str(Path(__file__).resolve().parents[3] / "scripts")
            if scripts not in sys.path:
                sys.path.insert(0, scripts)
            from spine_config import user_path
            peeked_mode = peek_review_mode(user_path(), args.host, personal=True)
        if peeked_mode:
            args.native_runtime = native_runtime_for_mode(peeked_mode, args.native_runtime, host=args.host)
        # When every selected Critic role names one native family, the run follows
        # that family. Settle it here, before any gate reads the runtime.
        runtime_inferred = False
        if not runtime_was_chosen:
            family = inferred_critic_family(args, peeked_mode)
            if family is not None:
                args.native_runtime, runtime_inferred = family, True
        reserve_mode = peeked_mode
        if reserve_mode:
            scripts = str(Path(__file__).resolve().parents[3] / "scripts")
            if scripts not in sys.path:
                sys.path.insert(0, scripts)
            from spine_config import SettingsError, canonical_review_mode
            try:
                reserve_mode = canonical_review_mode(reserve_mode, args.host)
            except SettingsError:
                pass
        if args.host_reserve and (args.host != 'codex' or args.operation != 'run'
                                 or (args.preset not in ('pool-free-first', 'configured') and reserve_mode != 'open')
                                 or args.native_runtime or args.check_stdin or args.advisory_model
                                 or args.with_advisor or args.config.resolve() !=
                                 Path(__file__).resolve().parents[1] / 'config.json'):
            raise ContractError('host-reserve-requires-canonical-pool-free-first-run')
        if args.operation == "run" and NESTED_REVIEW_MARKER in os.environ:
            # A native reviewer is a leaf: it never starts another review run.
            raise ContractError("nested-critic-run-refused")
        if args.operation == "risk-policy":
            policy = risk_policy.load()
            value = risk_policy.summary(policy)
            if args.risk_trigger:
                value = {"classification": risk_policy.classify(policy, args.risk_trigger).data(policy),
                         "provider_calls": 0}
            output(value)
            return 0
        trigger = load_trigger(args.phase, args.optional_review, args.feature_id, args.feature_pr)
        if args.profile == "decision" and (args.second_family or trigger.phase == "checkpoint"):
            raise ContractError("decision-review-is-a-whole-run")
        if args.profile == "decision" and args.operation == "run" and os.environ.get("CODEX_THREAD_ID"):
            raise ContractError("codex-host-decision-requires-decision-native")
        # One Codex call and no other model: no DeepSeek advisor, no Opus advisory pass.
        if args.profile == "decision" and (args.with_advisor or args.advisory_model):
            raise ContractError("decision-review-has-no-advisor")
        # A decision has one reviewer and the owner decides; the automatic finding verifier never runs
        # on it (references/decision.md).
        if args.profile == "decision":
            args.no_verify_findings = True
        if args.operation == "run" and trigger.phase == "checkpoint" and not trigger.optional_review:
            output({"status": "checkpoint-l0", "provider_calls": 0, "phase": "checkpoint",
                    "next": "Run self-check and relevant tests; formal Critic gate runs at merge-ready."})
            return 0
        maybe_enable_opencode_cli(args, peeked_mode)
        if args.opencode_cli:
            require(not args.native_runtime and not args.host_reserve and not partial_wave(args),
                    'opencode-cli-conflicts-with-native-runtime')
        if args.operation == 'run' and claude_cloud_container():
            require((args.native_runtime == 'claude-code' or args.opencode_cli) and not args.second_family and not args.with_advisor,
                    'claude-cloud-requires-native-family-only')
        canonical_config = Path(__file__).resolve().parents[1] / "config.json"
        if args.native_cli_reserve:
            require(args.config.resolve() == canonical_config, 'native-cli-reserve-requires-canonical-config')
        if args.native_runtime and args.config.resolve() != canonical_config:
            raise ContractError("trusted-native-runtime-requires-canonical-config")
        if args.check_stdin and (args.operation != 'run' or args.native_runtime is None):
            raise ContractError('correction-requires-explicit-native-runtime-run')
        if args.prior_findings_stdin and not args.wave:
            raise ContractError('prior-findings-need-wave-2')
        if args.wave and (args.operation != 'run' or args.native_runtime is None or args.risk is None
                          or args.risk < 4 or args.check_stdin or args.second_family or args.advisory_model
                          or args.with_advisor or trigger.phase != 'merge-ready'):
            raise ContractError('wave-2-requires-an-R4-native-run')
        if args.wave and not args.prior_findings_stdin:
            # Wave 2 reviews the fixed head against the wave-1 list. Without it nothing can be resolved.
            raise ContractError('wave-2-needs-prior-findings-stdin')
        if args.advisory_model and (args.operation != 'run' or args.native_runtime != 'claude-code' or args.check_stdin):
            raise ContractError('advisory-requires-explicit-claude-run-without-correction')
        if args.with_advisor and (args.operation != 'run'
                                  or trigger.phase not in ('merge-ready', 'feature-final')):
            raise ContractError('advisor-requires-a-formal-run')
        from .presets import worktree_for_run
        if args.mode:
            mode_task = {"schema": 1, "preset": args.mode}
            if args.task_config:
                scripts = str(Path(__file__).resolve().parents[3] / "scripts")
                if scripts not in sys.path:
                    sys.path.insert(0, scripts)
                from spine_config import SettingsError, read_object
                try:
                    loaded = (copy.deepcopy(args.task_config) if type(args.task_config) is dict
                              else read_object(Path(args.task_config)))
                except SettingsError as exc:
                    raise ContractError(str(exc)) from None
                require(type(loaded) is dict, "task configuration must be an object")
                mode_task = {**loaded, "preset": args.mode}
                # The explicit CLI selection supersedes every lower-priority
                # mode selector, while direct role/model pins remain intact.
                hosts = mode_task.get("hosts")
                overlays = [mode_task, *(hosts.values() if type(hosts) is dict else ())]
                for overlay in overlays:
                    if type(overlay) is not dict:
                        continue
                    if overlay is not mode_task:
                        overlay.pop("preset", None)
                    critic = overlay.get("critic")
                    if type(critic) is dict:
                        critic = {k: v for k, v in critic.items() if k != "mode"}
                        if critic:
                            overlay["critic"] = critic
                        else:
                            overlay.pop("critic", None)
            args.task_config = mode_task
        shared = (args.config.resolve() == canonical_config
                  and args.operation in ('run','plan','prompts')
                  and (args.preset == 'configured' or args.task_config and args.preset is None
                       or args.mode or peeked_mode
                       or args.native_runtime and args.preset is None
                       and not args.advisory_model))
        if args.task_config and not shared:
            raise ContractError('task settings require the shared configured entrypoint')
        if shared:
            # Mode selectors keep the calling host for settings. A bare
            # --native-runtime still expands that family's host defaults.
            settings_host = (args.host if (args.mode or peeked_mode or runtime_inferred)
                             else (args.native_runtime or args.host))
            config = Config.configured(args.config, host=settings_host, task_config=args.task_config,
                                       worktree=worktree_for_run(args.repo))
            # Task/private mode selectors must admit the same runtime --mode would.
            if args.native_runtime is None and config.settings is not None:
                selected = config.settings.data().get("preset")
                if type(selected) is str:
                    args.native_runtime = native_runtime_for_mode(selected, None, host=settings_host)
                workflow = config.settings.data().get('workflow')
                if type(workflow) is dict and args.operation in ('run', 'plan', 'prompts'):
                    require(args.config.resolve() == canonical_config,
                            'workflow-consumer-requires-canonical-config')
                    if workflow['eco']:
                        require(not args.native_runtime and not args.host_reserve and not partial_wave(args)
                                and not args.check_stdin and not args.advisory_model and not args.with_advisor,
                                'native-cli-reserve-conflicts-with-selected-consumer')
                        require(not claude_cloud_container(), 'native-cli-reserve-cloud-unqualified')
                        args.native_cli_reserve = True
                        args.opencode_cli = True
                    elif not args.native_cli_reserve:
                        require(not args.opencode_cli and not args.host_reserve,
                                'native-workflow-conflicts-with-selected-consumer')
                        args.native_runtime = settings_host
            if args.native_runtime:
                # Explicit native CLI execution can use shared family settings;
                # cloud never acquires packet or other-host queue authority.
                from config_routes import role_selection
                for role in ('general','specialist','strong','frontier','advisor'):
                    selected, _, reason = role_selection(config.settings, 'critic', role)
                    if reason:
                        continue  # Disabled choices stay blocked by build_plan.
                    runtime = (None if 'queue' in selected else
                               config.model_registry.data()['models'][selected['model']]['runtime'])
                    if runtime != args.native_runtime:
                        raise ContractError(
                            'explicit-native-configured-requires-single-family-selections: '
                            f"{role} selects {'a queue' if runtime is None else selected['model'] + ' (' + runtime + ')'}"
                            f" but this run uses {args.native_runtime}")
        else:
            config = Config.read(args.config, worktree=worktree_for_run(args.repo), preset=args.preset,
                                 allow_role_queues=bool(args.preset and not args.native_runtime and
                                                        args.operation in ('run', 'plan', 'prompts')))
        scripts = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from config_routes import codex_caller, route_is_claude_identity
        if args.native_cli_reserve:
            require(shared and config.settings is not None and
                    config.settings.data().get('workflow', {}).get('eco') is True,
                    'native-cli-reserve-requires-explicit-eco-workflow')
            require(not (args.host == 'claude-code' and codex_caller(args.host)),
                    'native-cli-reserve-requires-calling-host')
            for role in ('general', 'specialist', 'strong', 'frontier', 'advisor', 'verifier'):
                if role not in config.settings.data()['critic']:
                    continue
                selection = config.settings.selection('critic', role)
                entries = selection.get('queue', [selection])
                models = config.settings.data()['models']
                require(all(models[entry['model']]['runtime'] in ('opencode', args.host) for entry in entries),
                        'native-cli-reserve-conflicts-with-foreign-native-pin')
        conserve_claude = codex_caller(args.host) and not args.owner_requested_claude
        require(not (conserve_claude and args.native_runtime == "claude-code"),
                "claude-from-codex-requires-explicit-owner-request")
        if shared_ladder:
            config = review_ladder.with_tier_effort(config, ladder_risk, reviewer)
        if args.timeout:
            # Corrections repeat the original frozen budgets; prepare() still
            # rejects any changed policy fingerprint before auth or generation.
            require(args.operation in ('run', 'plan', 'prompts')
                    and not args.advisory_model, 'task timeouts require a review run or plan')
            from .host_policy import task_timeouts
            policy = task_timeouts(config.host, args.native_runtime or args.host, args.timeout)
            identity = digest({'config': config.sha256, 'task_timeout_policy': policy.sha256})
            config = replace(config, host=policy, sha256=identity,
                             preset=replace(config.preset, resolved_config_sha256=identity)
                             if config.preset is not None else None)
        if args.packet_context:
            require(args.operation in ('run', 'plan', 'prompts') and len(args.repo) == 1
                    and not args.artifact and args.phase != 'feature-final' and not args.check_stdin
                    and not args.advisory_model, 'packet context requires one new Git review target')
            from agent_transport.response_packet import contexts
            try:
                selected_context = contexts([parse_json(value) for value in args.packet_context])
            except ValueError as error:
                raise ContractError(str(error)) from None
            identity = digest({'config': config.sha256, 'packet_context': [asdict(c) for c in selected_context]})
            config = replace(config, packet_context=selected_context, sha256=identity,
                             preset=replace(config.preset, resolved_config_sha256=identity)
                             if config.preset is not None else None)
        queue_plans = dict(getattr(config.preset, 'role_queues', ()))
        if conserve_claude and queue_plans:
            config = project_claude_budget_queues(config)
            queue_plans = dict(config.preset.role_queues)
        if shared and args.operation == 'run':
            for queue in queue_plans.values():
                native = [c.route for c in queue.candidates if c.route.runtime in ('codex','claude-code')]
                require(len(native) <= 2, 'configured queues support at most two native reserves')
                claude = [index for index, c in enumerate(queue.candidates) if c.route.runtime == 'claude-code']
                # The Claude Code host consumes its own tail natively, after
                # every OpenCode and Codex candidate; no other host can.
                require(not claude or args.host == 'claude-code' and not args.host_reserve,
                        'configured Claude queue tails require the Claude Code host consumer')
                require(claude in ([], [len(queue.candidates) - 1]),
                        'a configured Claude queue tail must be the single last candidate')
                # A Claude Code cloud container is not a qualified tail consumer.
                require(not claude or not claude_cloud_container(),
                        'claude-cloud-queue-tail-unqualified')
        if shared and not args.native_runtime and args.operation == 'run' and not args.host_reserve and not args.opencode_cli and args.host == 'codex':
            raise ContractError('configured Codex runs require the native host driver; no nested Codex CLI')
        if queue_plans and (args.unavailable_route or args.exhausted_route):
            raise ContractError('role queues require adapter-owned availability proof; observation overrides are unsupported')
        if args.operation == "validate":
            print(json.dumps({"status": "valid", "config_sha256": config.sha256,
                              "preset": config.preset.receipt() if config.preset is not None else None,
                              "routes": len(config.routes), "provider_calls": 0}, sort_keys=True))
            return 0
        overrides = {name: Capability("unavailable", "current-host-observation")
                     for name in observed_routes(args.unavailable_route, config.routes)}
        overrides.update({name: Capability("unknown", "current-host-quota-observation", "exhausted")
                          for name in observed_routes(args.exhausted_route, config.routes)})
        if not set(overrides) <= {route.id for route in config.routes}:
            raise ContractError("observation names an unknown route")
        # Claude tail routes the Claude Code host's queues consume. A route a
        # non-queued role pins keeps that role's ordinary admission.
        queue_owned = set()
        if shared and args.host == 'claude-code' and queue_plans:
            pinned = {rid for role, rids in config.host.data()['profiles'][args.host]['role_routes'].items()
                      if role not in queue_plans for rid in rids}
            queue_owned = {c.route.id for p in queue_plans.values() for c in p.candidates
                           if c.route.runtime == 'claude-code'} - pinned
        # Only direct selections on the authorized calling host bypass the
        # standalone Claude guard; queue and cross-host rules stay separate.
        direct_host_reserve = set()
        if args.native_cli_reserve and args.host == 'claude-code':
            settings_data = config.settings.data()
            for role in ('general', 'specialist', 'strong', 'frontier', 'advisor', 'verifier'):
                if role not in settings_data['critic']:
                    continue
                selection = config.settings.selection('critic', role)
                if 'queue' in selection:
                    continue
                identity = settings_data['models'][selection['model']]
                if identity['runtime'] != args.host:
                    continue
                direct_host_reserve.update(route.id for route in config.routes
                    if route.enabled and route.transport == 'agent' and route.runtime == args.host
                    and route.billing == 'subscription' and route.model == identity['id'])
        if args.native_runtime:
            # A calling host selects the other vendor's CLI (Codex -> Claude,
            # Claude -> Codex) without nesting its own runtime. Scope admission
            # before capability or login probes.
            overrides.update({route.id: Capability("unavailable", "outside-selected-native-runtime")
                              for route in config.routes
                              if route.runtime != args.native_runtime or route.transport != "agent"})
        else:
            # Ordinary standalone callers retain their original routing. The
            # trusted native permission contract must be selected explicitly.
            # A configured Claude tail stays a real candidate owned by its
            # queue's native consumer; other Claude routes keep the old rule.
            overrides.update({route.id: Capability("unavailable", "explicit-native-runtime-required")
                              for route in config.routes
                              if route.runtime == "claude-code" and route.id not in queue_owned
                              and route.id not in direct_host_reserve})
        if conserve_claude:
            overrides.update({route.id: Capability("unavailable", "claude-budget-reserved-on-codex")
                              for route in config.routes if route_is_claude_identity(route, config.model_registry)})
        if args.native_cli_reserve:
            overrides.update({route.id: Capability('unavailable', 'outside-native-cli-reserve-host')
                              for route in config.routes
                              if route.runtime in ('codex', 'claude-code') and route.runtime != args.host})
        if args.operation == "inspect":
            adapters = {name: NativeAdapter(name) for name in ("codex", "claude-code")}
            adapters["opencode"] = OpenCodeRoleAdapter(registry=config.model_registry)
            adapters.update({name: ExternalAdapter(name) for name in ("gemini", "cursor")})
            rows = []
            for route in config.routes:
                adapter = adapters.get(route.runtime)
                capability = (adapter.capability(route) if route.enabled and adapter and route.id not in overrides
                              else Capability("unavailable", "disabled-or-adapter-not-registered"))
                rows.append({"route": asdict(route), "capability": asdict(overrides.get(route.id, capability))})
            print(json.dumps({"routes": rows, "provider_calls": 0}, indent=2))
            return 0
        if ((not args.repo and not args.artifact) or len(args.repo) != len(args.base)
                or (args.head and len(args.head) != len(args.repo))):
            raise ContractError("provide matching --repo/--base and optional --head arguments")
        if args.risk is None or not args.intent or not args.risk_basis:
            raise ContractError("--risk, --intent and --risk-basis are required")
        if args.second_family and (args.operation != "run" or args.native_runtime is None
                                   or args.check_stdin or args.advisory_model or args.risk < 4
                                   or trigger.phase != "merge-ready"):
            raise ContractError("second-family-requires-an-R4-native-run")
        risk_basis, classification = args.risk_basis, None
        # A correction repeats the original --risk-trigger list so its task basis matches the context.
        if not args.check_stdin or args.risk_trigger:
            classification = risk_policy.classify(risk_policy.load(), args.risk_trigger)
            risk_basis = risk_policy.enforce(args.risk, args.risk_trigger, args.risk_basis)
        git = Git()
        repo_name = repo_label(args.repo[0]) if args.repo else None
        targets = tuple(git.resolve(path, base, head) for path, base, head in
                        zip(args.repo, args.base, args.head or ["HEAD"] * len(args.repo)))
        targets += tuple(resolve_artifact(path) for path in args.artifact)
        task = Task(targets, args.intent, effective_risk(trigger, args.risk), risk_basis,
                    tuple(args.lens), tuple(args.external_trigger), args.author_family,
                    args.profile or ("code" if args.repo else "document"))
        integration_count = None
        live_targets = targets
        live_pr_rows, github = [], None
        if trigger.phase == "feature-final":
            from .feature_tree import github_slug, integration_targets
            primary = next((t for t in targets if isinstance(t, Target)), None)
            require(primary is not None, "feature-final needs a git checkout target")
            github = github_slug(git, primary.repo)
            integration = integration_targets(git, primary, github, trigger.feature_prs, metadata_sink=live_pr_rows)
            task = replace(task, targets=tuple(dict.fromkeys((*integration, *targets))))
            targets = task.targets
            integration_count = len(integration)
        from .merge_freeze import (capture_task as freeze_capture, expect_base,
                                   required as freeze_required, telemetry as freeze_telemetry,
                                   verify_task as freeze_verify)
        if args.expect_base is not None:
            primary = next((t for t in targets if isinstance(t, Target)), None)
            if primary is not None:
                expect_base(primary, args.expect_base)
        from .merge_freeze import capture_live, verify_live
        live_anchors = capture_live(live_targets, github=github, rows=live_pr_rows)
        freezes = freeze_capture(git, task) if freeze_required(trigger.phase) else ()
        freeze_receipt = freeze_telemetry(freezes) if freezes else None
        # Reject invalid policy inputs before any runtime/login inspection. A
        # typo in a lens must not launch a native auth command first.
        # The review modes are frozen here, once, for the whole run (and its rechecks, by `critic.py close`).
        from .budget import fable_obligation, freeze_modes, review_note
        modes = {**shared_modes, "shared_review_ladder": True} if shared_ladder else freeze_modes(task.risk)
        modes["with_fable"] = args.with_fable
        roles_for_plan = plan_roles(trigger, task.risk)
        if modes["codex_mode"] == "lean" and not frontier_is_codex(config, overrides):
            # The Codex mode swaps a Codex Frontier (Astra) for Strong. Where the Frontier is Opus (a Claude
            # runtime, the Claude second-family check) it has nothing to swap, so the run freezes balanced there:
            # Strong on that ladder is Opus at a lower effort, never a stand-in for it.
            modes = {**modes, "codex_mode": "balanced"}
        codex_mode = modes["codex_mode"] or "balanced"
        desired_plan = build_plan(config, task, overrides, roles=roles_for_plan, codex_mode=codex_mode)
        if task.profile == "decision" and not args.check_stdin:
            require_decision_routes(config, desired_plan, selected_ladder, codex_mode)
        if args.advisory_model:
            from .advisory import run as run_advisory
            cancel = threading.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.signal(sig, lambda _sig, _frame: cancel.set())
            adapter = NativeAdapter('claude-code',
                process=Process(limit=config.limits['max_output_bytes'], cancel=cancel), ordinary=True)
            result = bounded_native_report(config, task, args.telemetry_dir,
                lambda observe: run_advisory(config, task, adapter, model=args.advisory_model,
                                     git=git, self_checks_passed=args.self_checks_passed, overrides=overrides, on_start=observe),
                repo=repo_name)
            output(result)
            return 0 if result['status'] == 'completed' else 2
        if args.check_stdin:
            from .corrections import read_input, run as run_correction
            if correction_cancel is None:
                require(not sys.stdin.isatty(), 'correction-requires-one-piped-json-packet')
                correction_cancel = threading.Event()
                for sig in (signal.SIGINT, signal.SIGTERM):
                    previous_handlers[sig] = signal.signal(sig, lambda _sig, _frame: correction_cancel.set())
                correction_input = parse_json(read_input(sys.stdin, cancel=correction_cancel))
            value = correction_input
            process = Process(limit=config.limits['max_output_bytes'], cancel=correction_cancel)
            adapter = NativeAdapter(args.native_runtime, process=process, ordinary=True,
                                    idle_seconds=idle_seconds(config.host.data()))
            result = bounded_native_report(config, task, args.telemetry_dir,
                lambda observe: run_correction(config, task, value, args.native_runtime, adapter,
                                       git=git, overrides=overrides, self_checks_passed=args.self_checks_passed, on_start=observe),
                assessment_kind='adjudication' if type(value) is dict and value.get('operation') == 'challenge' else 'recheck',
                repo=repo_name)
            output(result)
            return 0 if result['status'] == 'correction-complete' else 2
        from . import one_review as review_ledger
        ledger_targets = [t for t in task.targets if isinstance(t, Target)] if review_ledger.guarded(
            operation=args.operation, prior_findings=bool(args.prior_findings_stdin), phase=args.phase,
            post_merge_audit=bool(args.post_merge_audit)) else []
        for target in ledger_targets:
            prior = review_ledger.prior_review(target.repo, target.base, target.head, task.risk)
            if prior is not None and not args.new_candidate:
                output({'status': 'blocked', 'reason': review_ledger.REFUSAL, 'provider_calls': 0,
                        'prior_review': prior,
                        'next': 'Close the findings by outcome; send only a fixed P0 to one delta check '
                                '(--check-stdin operation: fix with the original correction context), then critic.py close. '
                                'A new full review needs an owner redesign: --new-candidate "<the decision>".'})
                return 2
        ledger_hook['record'] = lambda value: [review_ledger.record(
            t.repo, t.base, t.head, risk=task.risk, run_id=value.get('run_id'), new_candidate=args.new_candidate)
            for t in ledger_targets] if review_ledger.complete_review(value) else None
        prior_findings, prior_head = (), None
        if args.prior_findings_stdin:
            # Like a correction packet, the wave-2 list is read and validated before any provider probe.
            if sys.stdin.isatty():
                raise ContractError('prior-findings-need-one-piped-json-list')
            prior_head, prior_findings = read_prior_findings(sys.stdin)
            primary = task.targets[0]
            require(len(task.targets) == 1 and isinstance(primary, Target), 'prior-findings-need-one-git-target')
            try:
                git.run(primary.repo, 'merge-base', '--is-ancestor', prior_head, primary.head)
            except ContractError:  # a non-zero exit: not an ancestor, or an unknown object
                raise ContractError('prior-findings-reviewed-head-is-not-an-ancestor-of-the-head') from None
        if args.wave and len(REVIEW_WAVES.get(task.risk, ())) < args.wave:
            # v3: every tier is one wave, so the wave-2 operation is kept in the code but nothing reaches it.
            raise ContractError('wave-2-has-no-second-wave-in-the-default-ladder')
        if args.operation == "run" and not args.post_merge_audit and args.repo:
            skipped = merge_guard_report(config, desired_plan, task, git, args.telemetry_dir, repo_name)
            if skipped is not None:
                output(skipped)
                return 3
        cancel = threading.Event()
        if args.operation == "run":
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.signal(sig, lambda _sig, _frame: cancel.set())
        process = Process(limit=config.limits["max_output_bytes"], cancel=cancel)
        ordinary_runtime = args.native_runtime if not shared_ladder or native_consumer_selected else None
        adapters = {name: NativeAdapter(name, process=process, ordinary=name == ordinary_runtime or
                                       args.native_cli_reserve and name == args.host,
                                       idle_seconds=idle_seconds(config.host.data()))
                    for name in ("codex", "claude-code") if not (args.host_reserve and name == 'codex')
                    and (not args.native_cli_reserve or name == args.host)}
        if args.opencode_cli:
            require(not args.native_runtime and not args.host_reserve, 'opencode-cli-conflicts-with-native-runtime')
            from .opencode_roles import UnavailableNativeReserve
            claude_tail = args.host == 'claude-code' and any(
                c.route.runtime == 'claude-code' for queue in queue_plans.values() for c in queue.candidates)
            if args.native_cli_reserve:
                adapters = {name: adapters[name] if name == args.host else UnavailableNativeReserve()
                            for name in ('codex', 'claude-code')}
            elif claude_tail:
                # The real Codex adapter serves only a Codex reserve directly
                # before a Claude tail; every other Codex use stays unavailable.
                from .opencode_roles import TailScopedNative
                adapters = {'codex': TailScopedNative(adapters['codex'], UnavailableNativeReserve()),
                            'claude-code': adapters['claude-code']}
            else:
                adapters = {name: UnavailableNativeReserve() for name in ('codex', 'claude-code')}
        if args.host_reserve:
            from .host_reserve import HostReserveAdapter, native_bindings, verifier_bindings
            if len(task.targets) != 1 or not isinstance(task.targets[0], Target):
                from .verification import zero_receipt
                output({'status': 'blocked', 'reason': 'host-reserve-target-unsupported', 'provider_calls': 0,
                        'verification': zero_receipt('backend-unsupported')})
                return 2
            host_reserve = HostReserveAdapter(expected=native_bindings(config, None if task.profile == "decision" else task.risk), task=task, cancel=cancel,
                                              limit=NATIVE_RECORD_BYTES,
                                              verifier_expected=verifier_bindings(config) if args.host_reserve_verifier else None,
                                              collaboration=args.host_reserve_collaboration)
            adapters['codex'] = host_reserve
        adapters["opencode"] = OpenCodeRoleAdapter(process=process, registry=config.model_registry,
                                                  response_only=config.settings is not None,
                                                  settings_sha256=config.settings.sha256 if config.settings is not None else None,
                                                  context=config.packet_context,
                                                  repository_review=args.opencode_cli and not bool(config.packet_context),
                                                  # An explicit --timeout ROLE=N outranks the risk-scaled
                                                  # repository-review total; it never shortens one.
                                                  explicit_review_seconds=dict(
                                                      config.host.data()['profiles'][args.native_runtime or args.host]
                                                      .get('task_timeout_seconds', {}))
                                                  if args.timeout else None,
                                                  policy=config.settings.data().get("opencodePolicy") if config.settings is not None else None)
        if conserve_claude:
            from .opencode_roles import ClaudeBudgetFence
            adapters['opencode'] = ClaudeBudgetFence(adapters['opencode'], config.model_registry)
        adapters.update({name: ExternalAdapter(name, process=process) for name in ("gemini", "cursor")})
        capabilities = {}
        run_observations = {}
        for route in config.routes:
            adapter = adapters.get(route.runtime)
            billing_reason = billing_exclusion(route)
            if route.id in queue_owned or any(
                    (next((c.route.id for c in p.candidates if c.route.runtime in ('codex','claude-code')), None)
                     if role in ('strong','frontier') else p.candidates[0].route.id) == route.id
                    for role, p in queue_plans.items()):
                capabilities[route.id] = Capability('unknown', 'availability-owned-by-role-queue-adapter')
                continue
            if getattr(config.preset, 'cheap_fallback', None) and route.id == 'codex/luna':
                primaries = [r for r in config.routes if r.enabled and r.runtime == 'opencode' and 'efficient' in r.tags]
                proof = [adapters['opencode'].capability(r) for r in primaries]
                if not proof or not all(c.status == 'unavailable' and c.detail == 'opencode-cli-not-found' for c in proof):
                    capabilities[route.id] = Capability('unavailable', 'luna-fallback-not-proven-safe-before-dispatch')
                    continue
            if route.id in overrides:
                capabilities[route.id] = overrides[route.id]
            elif not route.enabled:
                capabilities[route.id] = Capability("unavailable", "disabled-by-config")
            elif billing_reason:
                capabilities[route.id] = Capability("unavailable", billing_reason)
            elif (adapter and args.operation == "run" and args.self_checks_passed
                  and route.transport == "agent"
                  and any(set(config.roles[role].tags) <= set(route.tags)
                          for role in planned_roles(config, task, roles_for_plan, codex_mode))):
                if route.runtime not in run_observations:
                    run_observations[route.runtime] = adapter.preflight(route, task, time.monotonic() + 8)
                capabilities[route.id] = run_observations[route.runtime]
            elif adapter:
                capabilities[route.id] = adapter.capability(route)
            else:
                capabilities[route.id] = Capability("unavailable", "runtime-adapter-not-registered")
        # Offline planning shows desired policy independently of local login.
        # Actual run selection uses live adapter observations instead.
        capabilities.update(overrides)
        plan = (build_plan(config, task, capabilities, roles=roles_for_plan, codex_mode=codex_mode)
                if args.operation == "run" else desired_plan)
        if args.operation == "run":
            plan = filter_core_plan(plan, trigger)
        if args.operation == "plan":
            print(json.dumps({"plan": plan.to_dict(), "capabilities": {k: asdict(v) for k, v in capabilities.items()},
                              **({"fable_required": review_ladder.fable_required(risk_policy.load(), task.risk, claude_mode=modes["claude_mode"] or "balanced",
                                                                                 requested=args.with_fable)}
                                 if shared_ladder else {}),
                              **({'execution_consumer': {'opencode': 'cli', 'native_reserve': args.host}} if args.native_cli_reserve else {}),
                              **({'task_timeouts': config.host.data()['profiles'][args.native_runtime or args.host]
                                  ['task_timeout_seconds']} if args.timeout else {}),
                              "provider_calls": 0}, ensure_ascii=False, indent=2))
            return 0
        if args.operation == "prompts":
            requests = [{"assignment": asdict(a), "prompt": agent_prompt(config, task, a)}
                        for phase in plan.phases for a in phase.agents]
            print(json.dumps({"agent_requests": requests, "external": "prepared lazily only by a qualified packet adapter",
                              **({'execution_consumer': {'opencode': 'cli', 'native_reserve': args.host}} if args.native_cli_reserve else {}),
                              **({'task_timeouts': config.host.data()['profiles'][args.native_runtime or args.host]
                                  ['task_timeout_seconds']} if args.timeout else {}),
                              "provider_calls": 0}, ensure_ascii=False, indent=2))
            return 0
        def event(row: dict) -> None:
            if args.host_reserve:
                host_reserve.emit({'type': 'host-reserve-event', 'protocol': host_reserve.protocol, 'event': row})
            else:
                print(json.dumps(row, sort_keys=True), file=sys.stderr, flush=True)

        def triage(task, attempts):
            if args.host_reserve:
                return 'pending'  # stdin belongs exclusively to the protocol reader.
            return external_triage(task, attempts, cancel)

        def verify_target(candidate, *, deadline=None):
            if trigger.phase == "feature-final":
                verify_live(git, live_anchors, deadline=deadline)
            verify = git.verify_feature if trigger.phase == "feature-final" else git.verify
            verify(candidate, **({"deadline": deadline} if deadline is not None else {}))
        if os.environ.get('CLAUDECODE') and not args.native_runtime and args.host != 'codex':
            # Only once the run is admitted, beside its other stderr events: the
            # Claude-host profile without the flag reviews with Codex routes.
            print(json.dumps({'event': 'host-notice', 'status': 'claude-host-without-native-runtime',
                              'next': 'add --native-runtime claude-code to review with the Claude ladder'}),
                  file=sys.stderr, flush=True)
        # No same-family quota fallback: one subscription pool serves every model of
        # a family, so an exhausted pool blocks the stage instead of escalating it.
        runner = Runner(config, adapters, verify_target=verify_target, event=event, trigger=trigger,
                        codex_mode=codex_mode,
                        external_triage=triage,
                        freeze_verify=(lambda: (verify_target(task), freeze_verify(git, freezes, task))) if freezes else None,
                        packet_builder=SanitizedGitPacket(Path(__file__).resolve().parents[1] /
                                                          "scripts" / "sanitize-evidence.py", process=process))
        run_id = str(uuid.uuid4())
        warnings = set()
        store = None
        try:
            policy = config.host
            store = JSONLStore(args.telemetry_dir) if args.telemetry_dir else default_store(policy.data()['telemetry'])
            warning = start_cli_report(store, config, plan, run_id, self_checks_passed=args.self_checks_passed,
                                       trigger=trigger, repo=repo_name, freeze=freeze_receipt,
                                       integration_target_count=integration_count, modes=modes)
            if warning:
                warnings.add(warning)
        except Exception:
            warnings.add('telemetry-unavailable')
        wave_roles = frozenset(REVIEW_WAVES[task.risk][args.wave - 1]) if args.wave else None
        report = runner.run(plan, self_checks_passed=args.self_checks_passed, run_id=run_id,
                            **({'only_roles': frozenset(("frontier",))} if args.second_family
                               else {'only_roles': wave_roles} if wave_roles else {}),
                            **({'prior_findings': prior_findings, 'prior_head': prior_head}
                               if args.prior_findings_stdin else {}))
        if report.reason == WAVE_2_AFTER_FIX and not wave_two_executable(args, trigger, task):
            # Only a single-target native merge-ready run has the wave-2 operation. Any other R4 consumer is told
            # the path it can actually run.
            report = replace(report, reason=FIX_THEN_FRESH_RUN)
        policy_receipt, own_report = None, report
        if classification is not None:
            policy_receipt = risk_policy.route_receipt(risk_policy.load(), classification, task.risk, report,
                                                       second_family=args.second_family,
                                                       wave_two=bool(args.wave),
                                                       runtime=args.native_runtime)
            # Fail closed at the top level and in telemetry; keep the family's own verdict
            # beside it, and build correction contexts from that verdict.
            if report.status == "review-complete" and policy_receipt["gate"] == "pending":
                report = replace(report, status="policy-pending",
                                 reason="second-family-route-not-run" if args.second_family else "required-route-not-run")
            elif report.status == "review-complete" and args.wave:
                # Wave 2 alone is not an R4 review: it closes the gate only beside the wave-1 report.
                report = replace(report, status="wave-2-complete",
                                 reason=("wave-2-host-decides-p2" if report.reason == "review-complete-host-decides-p2"
                                         else "wave-2-closes-the-gate-only-with-the-wave-1-report"))
            elif report.status == "review-complete" and args.second_family:
                # Evidence for another run, never an R4 pass: its own status and exit code.
                report = replace(report, status="second-family-complete",
                                 reason=("evidence-host-decides-p2" if report.reason == "review-complete-host-decides-p2"
                                         else "evidence-only-not-a-gate"))
        try:
            if store is not None:
                warning = record_cli_report(store, config, plan, report, repo=repo_name, run_phase=trigger.phase,
                                            queue_attempts=runner.queue_attempts)
                if warning:
                    warnings.add(warning)
        except Exception:
            warnings.add('telemetry-unavailable')
        if warnings:
            event({'event': 'telemetry-warning', 'status': ','.join(sorted(warnings))})
        advisor_receipt = None
        if args.with_advisor:
            from .advisor_deepseek import ADVISOR_ALIAS, run as run_advisor
            if cancel.is_set():
                advisor_receipt = {'status': 'cancelled', 'gate': False,
                                   'reason': 'advisor-cancelled-before-dispatch',
                                   'model': ADVISOR_ALIAS, 'worker_dispatched': False}
            else:
                advisor_receipt = run_advisor(task, cancel=cancel,
                                              process=Process(limit=config.limits['max_output_bytes'], cancel=cancel,
                                                              terminate_grace=1.0))
        verification_receipt = None
        # A repeat-wave report is not reviewed further: the verifier would spend calls closure ignores.
        verification_ran = args.operation == 'run' and own_report.status != 'repeat-wave'
        verifier_on = verify_opted_in() and not args.no_verify_findings
        legacy_verification = (args.native_runtime and verifier_on and not args.second_family
                               and trigger.phase != 'checkpoint')
        if verification_ran:
            from .verification import family_runtime, run as run_verification
            try:
                # Strong may be the other family under claude or codex modes.
                verifier_runtime = family_runtime(config, args.native_runtime or args.host)
                verifier_adapter = adapters.get(verifier_runtime)
                verifier_queue = dict(getattr(config.preset, 'role_queues', ())).get('verifier')
                if verifier_queue is not None:
                    from .queued_verifier import QueuedVerifier
                    verifier_adapter = QueuedVerifier(verifier_queue, adapters,
                                                     host=config.settings.host if config.settings is not None else None)
                verification_receipt = run_verification(
                    config, plan, task, own_report, verifier_runtime, verifier_adapter,
                    risk_policy.load().get("verifier", {}), self_checks_passed=args.self_checks_passed,
                    verify_target=verify_target, overrides=overrides, phase=trigger.phase,
                    enabled=verifier_on, cancelled=cancel.is_set(),
                    off_reason='owner-opt-out' if args.no_verify_findings else 'verifier-off-by-default')
            except Exception:
                # A verifier fault never changes the gate and never reads as acceptance.
                verification_receipt = {'mode': 'deciding', 'affects_status': False, 'status': 'failed',
                                        'reason': 'verifier-unavailable', 'clusters': []}
            if verification_receipt is not None:
                event({'event': 'finding-verification', 'status': verification_receipt['status'],
                       **({'counts': verification_receipt['counts']} if 'counts' in verification_receipt else {})})
                if store is not None:
                    from .verification import record_summaries
                    coverage_metadata_written = True
                    record_summaries(store, config, task, verification_receipt, repo=repo_name, phase=trigger.phase,
                                     harness='standalone-cli', run_id=own_report.run_id)
        from .corrections import amend_context, contexts
        from .verification import closure as verifier_closure
        # A repeat-wave run spends no verifier call but still reports its closure state.
        closure_receipt = (verifier_closure(own_report, verification_receipt)
                           if verification_ran or own_report.status == 'repeat-wave' else None)
        if closure_receipt is not None and args.wave:
            closure_receipt['scope'] = 'wave-2'  # Never the whole R4 review: it needs the wave-1 report beside it.
        recheck = None
        if closure_receipt and closure_receipt['decided_by'] == 'verifier':
            # Findings of a batch that did not complete have no decision: keep every lane for them.
            if closure_receipt['recheck_is_complete']:
                recheck = frozenset(row['assignment_id'] for row in closure_receipt['recheck'])
        context_omissions = []
        # A checkpoint or an optional second-family run is not gate evidence: it offers no recheck context.
        partial_evidence = args.second_family or trigger.phase == 'checkpoint'
        correction_contexts = ([] if partial_evidence else
                               contexts(config, plan, own_report, args.native_runtime, recheck, context_omissions,
                                        modes=modes))
        # Optional: no gate requires an amendment recheck any more (only a P0 fix gets a delta check, closure.py).
        amend = (amend_context(config, plan, own_report, args.native_runtime, modes=modes)
                 if not partial_evidence else None)
        # What the frozen review modes took out of this review, so the host sees a skipped Frontier or Fable.
        cadence = cadence_telemetry(plan, trigger, modes)
        try:
            owed_policy = (selected_ladder if shared_ladder
                           else review_ladder.resolve(risk_policy.load(), args.host))
        except Exception:
            owed_policy = None
        # The Fable obligation of THIS run, from its frozen Claude mode: the host reads it here, never from a later
        # `critic.py budget` read of review settings that may have changed since.
        fable_required = fable_obligation(owed_policy, risk=task.risk, claude_mode=modes['claude_mode'],
                                          checkpoint=trigger is not None and trigger.phase == 'checkpoint', requested=args.with_fable)
        output({**report.to_dict(),
                # What `critic.py close` matches to the reviewed base and head.
                'targets': [{'repo': t.repo, 'base': t.base, 'head': t.head} for t in task.targets
                            if isinstance(t, Target)],
                'fable_required': fable_required,
                **({'fable_binding': {k: owed_policy['review_ladder']['fable'][k] for k in ('route', 'effort')}}
                   if fable_required and owed_policy else {}),
                **({'risk_policy': policy_receipt} if policy_receipt else {}),
                'review_modes': {'claude': modes['claude_mode'], 'codex': modes['codex_mode'],
                                 'source': modes['source'], 'warning': modes['warning']},
                **{k: cadence[k] for k in ('frontier_skipped', 'fable_skipped') if k in cadence},
                **({'review_note': review_note(cadence, task.risk)} if review_note(cadence, task.risk) else {}),
                **({'execution_consumer': {'opencode': 'cli', 'native_reserve': args.host}}
                   if args.native_cli_reserve else {}),
                **({'verdict': {k: own_report.to_dict().get(k) for k in ('status', 'reason')}}
                   if policy_receipt else {}),
                'correction_contexts': correction_contexts,
                **({'amend_context': amend} if amend is not None else {}),
                **({'correction_context_omissions': context_omissions} if context_omissions else {}),
                          'preset': config.preset.receipt() if config.preset is not None else None,
                          **({'packet_context': [asdict(c) for c in config.packet_context]}
                             if config.packet_context else {}),
                          **({'task_timeouts': config.host.data()['profiles'][args.native_runtime or args.host]
                              ['task_timeout_seconds']} if args.timeout else {}),
                          **({'freeze': freeze_receipt} if freeze_receipt is not None else {}),
                          **({'integration_target_count': integration_count} if integration_count is not None else {}),
                          **({'advisor': advisor_receipt} if advisor_receipt is not None else {}),
                          **({'verification': verification_receipt} if verification_receipt is not None else {}),
                          **({'finding_closure': closure_receipt} if closure_receipt is not None else {}),
                          **({'closure': closure_receipt} if closure_receipt is not None and legacy_verification else {}),
                          **({'role_queues': [runner.queue_receipts[k] for k in sorted(runner.queue_receipts)]}
                             if runner.queue_receipts else {})})
        if report.status == "second-family-complete":
            return 4
        if report.status == "wave-2-complete":
            return 5
        return 0 if report.status == "review-complete" else 2
    except (ContractError, OSError, UnicodeError) as exc:
        detail = str(exc) if isinstance(exc, ContractError) else "local-input-unavailable"
        if args.host_reserve:
            output({"status": "blocked", "detail": detail, "integration_approved": False})
        else:
            output({"status": "blocked", "detail": detail}, stderr=True)
        return 2
    finally:
        if host_reserve is not None:
            host_reserve.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
