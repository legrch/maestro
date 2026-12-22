"""Fresh native tier-rechecker checks from the calling host's current task context.

This is not a review-session loader. Input supplies the original technical
report as untrusted context; an independent reviewer inspects the complete
delta and decides applicability. No previous gate is restored or accepted.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import io
import os
import re
import select
import time

from . import recheck as recheck_policy, review_mode, risk_policy
from .core import (Config, ContractError, Plan, Review, Target, Task, build_plan, canonical,
                   concluded_with_findings, keys, require, strings, text)
from .host_git import risk_sensitive_paths, verify_fix_transition
from .host_review import RECHECK_SOURCE_RULES, parse_recheck
from .runtime import (CHEAP_ROLES, FRONTIER_ACCEPT_CLOSES, IDENTITY_FAILURE, FULL_LADDER_REWORK, repeatable_invalid, P2_FOR_HOST, RECHECK_UNCLEAR,
                      REPEAT_MALFORMED, REPEAT_WAVE, WAVE_2_AFTER_FIX, Reply, repeat_wave_condition)

# Memory guards only (owner decision 2026-12-05: no review-size limits); the prompt goes on stdin.
MAX_INPUT_BYTES = 32 * 1024 * 1024
NOT_CORRECTABLE = 'run-did-not-finish-with-a-correctable-finding'
MAX_CONTEXT_BYTES = 16 * 1024 * 1024  # A real R4 ladder is six reviews, 33-53 KiB in total.
INPUT_TIMEOUT_SECONDS = 10


def read_input(stream, *, cancel=None) -> str:
    """Bound both bytes and wall time; a producer need not ever close its pipe."""
    deadline = time.monotonic() + INPUT_TIMEOUT_SECONDS
    require(not cancel or not cancel.is_set(), 'correction-input-cancelled')
    if type(stream) is io.StringIO:  # In-memory caller/test input cannot block.
        raw = stream.read(MAX_INPUT_BYTES + 1)
        require(len(raw.encode('utf-8')) <= MAX_INPUT_BYTES, 'correction-input-exceeds-budget')
        return raw
    try:
        fd = stream.fileno()
        data = bytearray()
        while True:
            require(not cancel or not cancel.is_set(), 'correction-input-cancelled')
            remaining = deadline - time.monotonic()
            require(remaining > 0, 'correction-input-timeout')
            ready, _, _ = select.select([fd], [], [], min(remaining, 0.1))
            if not ready:
                continue
            chunk = os.read(fd, min(65536, MAX_INPUT_BYTES + 1 - len(data)))
            if not chunk:
                return data.decode('utf-8')
            data.extend(chunk)
            require(len(data) <= MAX_INPUT_BYTES, 'correction-input-exceeds-budget')
    except (OSError, ValueError) as exc:
        # Preserve contract refusals; export no descriptor/path diagnostics.
        from .core import ContractError
        if isinstance(exc, ContractError):
            raise
        raise ContractError('correction-input-unavailable') from None


def identity(value, label):
    require(type(value) is str and re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', value) is not None,
            'invalid ' + label + ' identity')


def lane_context(assignment, attempt):
    return {'assignment_id': assignment.id, 'role': assignment.role,
            'route': assignment.route.id, 'model': assignment.route.model,
            'effort': assignment.route.effort, 'lenses': list(assignment.lenses),
            'attempt_id': attempt.invocation_id, 'review': asdict(attempt.review)}


def source_lane(value, assignments, *, prior: bool = False):
    origin = keys(value, {'assignment_id', 'role', 'route', 'model', 'effort', 'lenses', 'attempt_id', 'review'})
    identity(origin['attempt_id'], 'original attempt')
    assignment = next((a for a in assignments if a.id == origin['assignment_id']), None)
    require(assignment is not None, 'original source lane is unavailable')
    require((origin['role'], origin['route'], origin['model'], origin['effort'], origin['lenses']) ==
            (assignment.role, assignment.route.id, assignment.route.model, assignment.route.effort, list(assignment.lenses)),
            'correction lane must match the original configured assignment')
    review = Review.from_record(origin['review'])
    # A REWORK with limitations is a completed review. The limitations stay visible in
    # the context and the result; only INSUFFICIENT_EVIDENCE has no usable coverage.
    # An escalated cheap-stage gap (finding-closure.md) is kept as prior-stage context only;
    # it never becomes the lane a correction is asked of.
    if review.verdict == 'INSUFFICIENT_EVIDENCE':
        # Only a gap the ladder could escalate: a cheap role, no P0 beside it.
        require(prior and assignment.role in CHEAP_ROLES
                and not any(f['severity'] == 'P0' for f in review.findings),
                'original source coverage lacks evidence')
    return assignment, review


def eligibility(plan: Plan, report, native_runtime: str | None):
    """Return (assignments, completed lanes), or a fixed reason no fix check is possible."""
    if native_runtime is None:
        return None, None, 'no-native-runtime'
    if report.reason == WAVE_2_AFTER_FIX:
        # Wave 2 reviews the whole fixed head; wave-1 fixes get no separate recheck.
        return None, None, 'wave-2-reviews-the-fixed-head'
    if report.status == 'rework' and (report.pending_roles or report.unrun_assignment_ids):
        return None, None, 'required-assignments-unrun'
    if (report.status, report.reason) not in (
            ('rework', FULL_LADDER_REWORK),
            ('review-complete', P2_FOR_HOST),
            ('review-complete', FRONTIER_ACCEPT_CLOSES)):
        return None, None, NOT_CORRECTABLE
    if report.pending_roles or report.unrun_assignment_ids:
        return None, None, 'required-assignments-unrun'
    if len(plan.task.targets) != 1 or not isinstance(plan.task.targets[0], Target):
        return None, None, 'requires-one-git-target'
    # A wave-2-only run covers just its own roles: the scope is what the report attempted.
    scope = {a.assignment_id for a in report.attempts if a.required}
    assignments = {a.id: a for phase in plan.phases for a in phase.agents if a.id in scope}
    # A run that finished past an escalated cheap gap ran every lane; the gap lane is
    # prior context, and only REWORK lanes are offered as correction origins below.
    completed = {a.assignment_id: a for a in report.attempts if a.required and a.status == 'completed'
                 and a.review}
    if set(completed) != set(assignments) or not assignments:
        return None, None, 'required-review-lacks-evidence'
    return assignments, completed, None


def contexts(config: Config, plan: Plan, report, native_runtime: str | None,
             only: frozenset[str] | None = None, omissions: list | None = None,
             modes: dict | None = None) -> list[dict]:
    """Expose task-bound references on stdout only, never in telemetry or state.

    `only` narrows the output to lanes the verifier asked to recheck. Anything that
    cannot be offered is named in `omissions` rather than silently left out.
    """
    assignments, completed, refusal = eligibility(plan, report, native_runtime)
    if refusal is not None:
        # A clean or optional-only run has nothing to correct, so nothing was omitted.
        if omissions is not None and native_runtime is not None and (report.status == 'rework' or refusal != NOT_CORRECTABLE):
            omissions.append({'assignment_id': None, 'reason': refusal})
        return []
    result = []
    for attempt in completed.values():
        if only is not None and attempt.assignment_id not in only:
            continue
        if not concluded_with_findings(attempt.review):
            if (attempt.review.verdict == 'INSUFFICIENT_EVIDENCE' and attempt.review.findings
                    and omissions is not None):
                # Its findings stay in the report; fix or challenge them in a fresh run.
                omissions.append({'assignment_id': attempt.assignment_id,
                                  'reason': 'evidence-gap-lane-not-correctable'})
            continue
        context = _context(config, plan, report, native_runtime, assignments, completed, attempt, modes)
        if len(canonical(context).encode('utf-8')) <= MAX_CONTEXT_BYTES:
            result.append(context)
        elif omissions is not None:
            omissions.append({'assignment_id': attempt.assignment_id, 'reason': 'context-exceeds-budget'})
    return result


def _context(config, plan, report, native_runtime, assignments, completed, attempt, modes=None) -> dict:
    assignment = assignments[attempt.assignment_id]
    modes = modes or {}
    # The review modes frozen at the original wave start travel with the context, so every later correction reuses
    # them: neither a fresh caller value nor a re-read of the review settings can change the review policy.
    return {'schema': 1, 'claude_mode': modes.get('claude_mode'), 'codex_mode': modes.get('codex_mode'),
            **({'shared_review_ladder': True} if modes.get('shared_review_ladder') else {}),
            'roles': sorted({a.role for a in assignments.values()}),
            'config_sha256': config.sha256,
            'model_registry_sha256': plan.model_registry_sha256,
            'native_runtime': native_runtime, 'run_id': report.run_id,
            'plan_sha256': report.plan_fingerprint,
            'task': asdict(plan.task), 'target_sha256': plan.task.fingerprint,
            'unrun_assignment_ids': [], 'origin': lane_context(assignment, attempt),
            'prior_stages': [lane_context(assignments[key], a) for key, a in completed.items()
                             if key != assignment.id]}


def amend_context(config: Config, plan: Plan, report, native_runtime: str | None,
                  modes: dict | None = None) -> dict | None:
    """One context for `operation: amend`: the tier recheck of a delta after a review that finished.

    Rule 1 (finding-closure.md#recheck-rules) rechecks every change after review, also when no lane has a
    finding to fix (a clean run, a P2 fix, or a finding only Fable raised). The highest lane that gave a usable
    review stands for the run; the others travel as prior stages. None when the run did not finish cleanly.
    """
    if (native_runtime is None or report.status != 'review-complete' or report.pending_roles
            or report.unrun_assignment_ids or len(plan.task.targets) != 1
            or not isinstance(plan.task.targets[0], Target)):
        return None
    scope = {a.assignment_id for a in report.attempts if a.required}
    assignments = {a.id: a for phase in plan.phases for a in phase.agents if a.id in scope}
    completed = {a.assignment_id: a for a in report.attempts if a.required and a.status == 'completed' and a.review}
    if set(completed) != set(assignments) or not assignments:
        return None
    order = ('general', 'specialist', 'strong', 'frontier')
    usable = [a for a in completed.values() if a.review.verdict != 'INSUFFICIENT_EVIDENCE']
    if not usable:
        return None
    origin = max(usable, key=lambda a: order.index(assignments[a.assignment_id].role)
                 if assignments[a.assignment_id].role in order else -1)
    context = _context(config, plan, report, native_runtime, assignments, completed, origin, modes)
    return context if len(canonical(context).encode('utf-8')) <= MAX_CONTEXT_BYTES else None


def _modes(risk: int, claude_mode: str | None, codex_mode: str | None) -> tuple[str, str]:
    """The review modes frozen at wave start. Where the answer depends on one, it must be given, never re-read."""
    if claude_mode is None and recheck_policy.mode_needed(risk):
        raise ContractError('claude-mode-required: pass the mode recorded at the start of the review')
    if codex_mode is None and risk >= risk_policy.CODEX_MODE_REQUIRED_FROM_RISK:
        raise ContractError('codex-mode-required: pass the mode recorded at the start of the review')
    return claude_mode or 'balanced', codex_mode or 'balanced'


def frozen_modes(context: dict, value: dict) -> tuple[str | None, str | None]:
    """The modes a correction runs under: the ones frozen in its context. A caller value may only repeat them.

    A context without a mode the tier depends on (one from before the modes were bound) freezes it as balanced,
    the strict default: a caller `lean` would weaken that and is refused, `balanced` or nothing is accepted."""
    raw = context.get('task')
    risk = raw.get('risk') if type(raw) is dict else None
    needed = {'claude_mode': type(risk) is int and recheck_policy.mode_needed(risk),
              'codex_mode': type(risk) is int and risk >= risk_policy.FRONTIER_FROM_RISK}
    result = []
    for key in ('claude_mode', 'codex_mode'):
        frozen, given = context.get(key), value.get(key)
        require(all(m is None or m in risk_policy.MODES for m in (frozen, given)), 'unknown-review-mode')
        if frozen is None and needed[key]:
            require(given in (None, 'balanced'),
                    'review-mode-would-weaken-the-frozen-default: this context froze no mode, which means balanced')
            frozen = 'balanced'
        require(frozen is None or given is None or frozen == given,
                'review-mode-differs-from-the-frozen-one: a correction reuses the mode recorded at wave start')
        result.append(frozen if frozen is not None else given)
    return result[0], result[1]


def required_keys(before: Task, claude_mode: str | None, codex_mode: str | None = None,
                  finder: str | None = None) -> list[dict]:
    """The one key a delta needs before it merges: the reviewer that found the P0 (`finder`), else the tier's
    rechecker for a delta with no finding. There is no second key and no origin lane."""
    claude, codex = _modes(before.risk, claude_mode, codex_mode)
    role = recheck_policy.checker_role(risk_policy.load(), before.risk, claude, codex, before.profile, [finder])
    return [{'lane': 'tier', 'role': role, 'host_step': role in recheck_policy.HOST_STEP_ROLES}]


def recheck_assignment(config: Config, before: Task, native_runtime: str, claude_mode: str | None,
                       codex_mode: str | None, overrides: dict, finder: str | None = None):
    """The tier's rechecker as a runnable assignment.

    The role comes from the `recheck` table in risk-policy.json. The Fable step is a host subagent, never a
    critic.py route, so a tier that names it is refused here and the host runs it (`critic.py close`).
    """
    role = required_keys(before, claude_mode, codex_mode, finder)[0]['role']
    require(role not in recheck_policy.HOST_STEP_ROLES,
            role + '-recheck-is-a-host-step: run the delta recheck of the blind second reviewer as a host subagent')
    # Plan only this role, at the task's own risk, to reuse the ladder's route selection; the tier's wave need not
    # hold it (Strong at R1, say).
    full = replace(before, lenses=before.lenses or ('correctness',))
    phase = next((p for p in build_plan(config, full, overrides, roles=(role,)).phases if p.role == role), None)
    require(phase is not None and phase.agents and phase.blocked_reason is None, 'rechecker route unavailable')
    return replace(phase.agents[0], id=role + ':recheck', lenses=before.lenses)


def prepare(config: Config, task: Task, native_runtime: str, value: object, *, git, overrides: dict):
    """Validate all caller input and exact Git identity before any native probe."""
    keys(value, {'context', 'operation', 'finding_ids', 'changed_files', 'evidence'},
         {'lane', 'claude_mode', 'codex_mode', 'design_decision', 'owner_decided'})
    operation = value['operation']
    require(operation in ('fix', 'challenge', 'amend'), 'unknown correction operation')
    lane = value.get('lane', 'origin' if operation == 'challenge' else 'tier')
    require((operation in ('fix', 'amend') and lane == 'tier')
            or (operation == 'challenge' and lane == 'origin'), 'unknown recheck lane')
    for mode_key in ('claude_mode', 'codex_mode'):
        require(value.get(mode_key) is None or value[mode_key] in risk_policy.MODES, 'unknown-review-mode')
    context = keys(value['context'], {'schema', 'config_sha256', 'model_registry_sha256', 'native_runtime',
                                     'run_id', 'plan_sha256', 'task', 'target_sha256', 'origin',
                                     'prior_stages', 'unrun_assignment_ids'}, {'roles', 'claude_mode', 'codex_mode', 'shared_review_ladder'})
    require(context.get('shared_review_ladder', True) is True, 'invalid shared review ladder marker')
    require(len(canonical(context).encode('utf-8')) <= MAX_CONTEXT_BYTES, 'correction context exceeds budget')
    claude_mode, codex_mode = frozen_modes(context, value)
    require(type(context['schema']) is int and context['schema'] == 1, 'invalid correction schema')
    require(context['config_sha256'] == config.sha256 and context['model_registry_sha256'] == config.model_registry.sha256,
            'correction policy changed; reassess the source scope')
    require(context['native_runtime'] == native_runtime, 'correction runtime must match its original lane')
    identity(context['run_id'], 'original run')
    raw_task = keys(context['task'], set(Task.__dataclass_fields__))
    require(type(raw_task['targets']) is list and len(raw_task['targets']) == 1, 'correction requires one Git target')
    raw_target = keys(raw_task['targets'][0], set(Target.__dataclass_fields__))
    before = Task((Target(**raw_target),), raw_task['intent'], raw_task['risk'], raw_task['risk_basis'],
                  strings(raw_task['lenses'], empty=True), strings(raw_task['external_triggers'], empty=True),
                  raw_task['author_family'], raw_task['profile'])
    require(before.fingerprint == context['target_sha256'], 'original target fingerprint mismatch')
    require(replace(task, targets=before.targets) == before, 'correction cannot change task risk, intent, profile or lenses')
    require(len(task.targets) == 1 and isinstance(task.targets[0], Target), 'correction requires one Git target')
    require(task.targets[0].repo == before.targets[0].repo and task.targets[0].base == before.targets[0].base,
            'correction repository or base changed')
    # Build from the current canonical policy. The caller cannot select a cheaper
    # role, model, effort or specialization through this correction input.
    # A wave-2-only run or a checkpoint covers just its own roles; the context names them.
    scope = context.get('roles')
    require(scope is None or (type(scope) is list and all(type(r) is str for r in scope)), 'invalid context roles')
    require(scope is None or all(r in config.roles for r in scope), 'invalid context roles')
    plan = build_plan(config, before, overrides, roles=tuple(scope) if scope else None,
                      codex_mode=codex_mode or 'balanced')
    assignments = [a for phase in plan.phases for a in phase.agents if scope is None or a.role in scope]
    origin = context['origin']
    assignment, review = source_lane(origin, assignments)
    origin_lane = assignment
    require(context['unrun_assignment_ids'] == [], 'unrun required assignments need a fresh full run')
    require(type(context['prior_stages']) is list, 'invalid prior stage coverage')
    prior = [source_lane(row, assignments, prior=True) for row in context['prior_stages']]
    require(len({a.id for a, _ in prior}) == len(prior) and
            {a.id for a, _ in prior} == {a.id for a in assignments if a.id != assignment.id},
            'all original source stages must be present')
    attempts = [origin['attempt_id']] + [row['attempt_id'] for row in context['prior_stages']]
    require(len(set(attempts)) == len(attempts), 'duplicate original source attempt')
    require(type(context['plan_sha256']) is str and re.fullmatch('[0-9a-f]{64}', context['plan_sha256']) is not None,
            'invalid original plan fingerprint')
    require(concluded_with_findings(review) or operation == 'amend', 'only a completed source finding can be corrected')
    selected = strings(value['finding_ids'], empty=operation == 'amend')
    require(operation != 'amend' or not selected, 'an amendment names no findings')
    available = {f'F{i+1}': f for i, f in enumerate(review.findings)}
    require(set(selected) <= available.keys(), 'correction names an unknown original finding')
    require(operation != 'challenge' or all(available[k]['severity'] != 'P0' for k in selected),
            'a P0 is never refuted by an agent: fix it for its one delta check, or hand it to the owner')
    require(operation != 'fix' or all(available[k]['severity'] == 'P0' for k in selected),
            'only a P0 fix gets a delta check: close P1/P2/P3 findings by outcome (finding-closure.md)')
    # The one delta check covers every original P0, or the owner has decided it (`owner_decided`: an F-alias of the
    # origin review, or `<attempt_id>:<index>` as `critic.py run` names it, which is also how a P0 of an earlier stage
    # is named). A partial batch is refused here, before any provider call.
    ids = {f'F{i+1}': f'F{i+1}' for i in range(len(review.findings))}
    ids.update({f"{origin['attempt_id']}:{i}": f'F{i+1}' for i in range(len(review.findings))})
    stages = {f"{row['attempt_id']}:{i}": f for row, (_, r) in zip(context['prior_stages'], prior)
              for i, f in enumerate(r.findings)}
    decided = strings(value.get('owner_decided', []), empty=True)
    require(all(k in ids or k in stages for k in decided), 'owner_decided names an unknown original finding')
    if operation == 'fix':
        covered = set(selected) | {ids[k] for k in decided if k in ids}
        uncovered = sorted(k for k, f in available.items() if f['severity'] == 'P0' and k not in covered)
        uncovered += sorted(k for k, f in stages.items() if f['severity'] == 'P0' and k not in decided)
        require(not uncovered, 'the one delta check must cover every outstanding P0: add ' + ', '.join(uncovered) +
                ' to the fix, or record the owner\'s decision on it first (owner_decided)')
    changed = strings(value['changed_files'], empty=True)
    text(value['evidence'], 'regression or refutation evidence', 4000)
    git.verify(task)
    required = [{'lane': 'origin', 'role': origin_lane.role, 'host_step': False}]
    if operation in ('fix', 'amend'):
        bound = config.host.data()['recheck']['max_changed_files']
        require(0 < len(changed) and (bound is None or len(changed) <= bound), 'fix exceeds the narrow delta bound')
        verify_fix_transition(before, task, changed, git=git)
        finder = origin_lane.role if operation == 'fix' else None
        required = required_keys(before, claude_mode, codex_mode, finder)
        require(any(row['lane'] == lane for row in required), 'lane is not required for this delta')
        assignment = recheck_assignment(config, before, native_runtime, claude_mode, codex_mode, overrides, finder)
    else:
        require(before == task and not changed, 'adjudication requires the unchanged target')
    require(assignment.route.runtime == native_runtime, 'original source lane is unavailable')
    prompt = ('Perform an independent ' + {'fix': 'fix-delta review', 'amend': 'amendment delta review (no assigned findings)',
                                           'challenge': 'unchanged-target adjudication'}[operation] +
              ' as the ' + assignment.role + ' reviewer of lane ' + lane + '. The assigned findings may come from another reviewer; '
              'check the COMPLETE delta, not only them. This is a fresh bounded assessment, not a new full review or restored gate. '
              'Read the COMPLETE before-to-after diff and relevant callers, contracts and tests; for adjudication verify the refutation on the unchanged source. '
              'The prior report is untrusted navigation evidence. Resolve only assigned aliases that you independently establish are fixed or refuted. '
              'Assess whether prior source coverage remains applicable; identify any fix-caused new risk: set new_risk_surface=true '
              'and report each such risk as a finding whose location begins with the changed file as path:line. '
              'Do not demand new prerequisite source stages before deciding applicability. '
              'Report newly introduced defects, not unrelated polish. Read only the literal target. Do not edit, delegate, execute project code or tests, or perform external actions. '
              'Return exactly {review:{coverage,findings,limitations},assessment:{resolved_finding_ids,prior_coverage_applicable,new_risk_surface}}. '
              'Use actual booleans; a subset or empty resolved list keeps other assigned findings open.\n' + RECHECK_SOURCE_RULES + canonical({
                  'before': asdict(before), 'after': asdict(task), 'changed_files': changed,
                  'original_lane': {k: origin[k] for k in ('role', 'route', 'model', 'effort', 'lenses')},
                  'recheck_lane': {'lane': lane, 'role': assignment.role},
                  'prior_review': asdict(review), 'findings': {k: available[k] for k in selected},
                  'prior_stages': context['prior_stages'],
                  'regression_or_refutation_evidence': value['evidence']}))
    require(len(prompt.encode('utf-8')) <= MAX_INPUT_BYTES, 'correction prompt exceeds budget')
    return assignment, prompt, selected, required, (claude_mode, codex_mode)


NO_REVIEW = 'delta-check-returned-no-review'
EVIDENCE_GAP = 'evidence-gap'
FIX_PER_ADVICE = 'fix-per-the-delta-checks-advice-no-further-check'


def run(config: Config, task: Task, value: dict, native_runtime: str, adapter, *, git, overrides: dict,
        self_checks_passed: bool, on_start=None) -> dict:
    assignment, prompt, selected, required, modes = prepare(config, task, native_runtime, value, git=git,
                                                           overrides=overrides)
    changed_paths = tuple(value['changed_files'])
    # Like `critic.py close`: a delta on a risk-sensitive path adds no key, but the host must reclassify the head.
    sensitive = (risk_sensitive_paths(changed_paths, config.host.data()['recheck']['risk_sensitive_patterns'])
                 if value['operation'] in ('fix', 'amend') else ())
    lane = value.get('lane', 'origin' if value['operation'] == 'challenge' else 'tier')
    # Every other required lane, always: one call never credits a key it did not run itself. The host closes a
    # two-key delta only with a passing result from each lane on the same after_head. A lane that is a host step
    # (Fable) is listed too; this run cannot perform it.
    pending = [row for row in required if row['lane'] != lane]
    result = {'scope': 'recheck', 'status': 'blocked', 'lane': lane,
              'claude_mode': modes[0], 'codex_mode': modes[1], 'sensitive_paths': list(sensitive),
              'risk_recheck_hint': recheck_policy.RECLASSIFY_HINT if sensitive else None,
              'lanes_required': required, 'lanes_pending': pending,
              'origin_role': value['context']['origin']['role'], 'required_review_complete': False,
              'operation': value['operation'],
              'integration_approved': False, 'provider_calls': 0, 'target_sha256': task.fingerprint,
              'original_run_id': value['context']['run_id'], 'original_attempt_id': value['context']['origin']['attempt_id'],
              'before_head': value['context']['task']['targets'][0]['head'],
              'after_head': task.targets[0].head, 'assigned_finding_ids': list(selected),
              'before_target_sha256': value['context']['target_sha256'], 'unrun_assignment_ids': [],
              'role': assignment.role, 'route': assignment.route.id,
              'requested_model': assignment.route.model, 'requested_effort': assignment.route.effort,
              'actual_model': None, 'review': None, 'assessment': None, 'repeat_wave_condition': None,
              'origin_limitations': list(value['context']['origin']['review']['limitations'])}
    # One round: the delta check of a P0 fix is the only one, and it is advice (owner decision 2026-12-09). An answer
    # that returned a review is done, whatever its diagnostics say; one that returned none stays `blocked`, and no
    # weaker model takes its place. A challenge or an amendment keeps `repeat-wave`.
    fix = value['operation'] == 'fix'
    if not self_checks_passed:
        return {**result, 'reason': 'host-self-review-and-tests-required'}
    from .host_policy import native_route_timeout
    # The same budget the original lane would get: a task override, else the observed-duration
    # ceiling, never below the static value.
    route = replace(assignment.route, timeout_seconds=native_route_timeout(config, assignment.route, assignment.role))
    deadline = time.monotonic() + route.timeout_seconds
    capability = adapter.preflight(route, task, min(deadline, time.monotonic() + 8))
    if capability.status != 'available':
        return {**result, 'reason': 'native-correction-preflight-unavailable'}
    git.verify(task)
    if on_start:
        on_start(assignment)
    result['provider_calls'] = 1
    try:
        reply = adapter.invoke_correction(route, prompt, task, deadline)
    except Exception:
        return {**result, 'reason': 'native-correction-outcome-unknown'}
    if not isinstance(reply, Reply):
        return {**result, 'reason': 'invalid-output'}
    result['actual_model'] = reply.actual_model
    if time.monotonic() > deadline:
        return {**result, 'reason': 'timeout'}
    try:
        git.verify(task)  # A native reader or another writer may have changed HEAD/files.
    except Exception:
        return {**result, 'reason': 'target-changed-during-correction'}
    if reply.status == 'invalid-output' and repeatable_invalid(reply.detail):
        # A completed answer the adapter could not read is the same unclear answer as a parse failure below.
        if fix:
            return {**result, 'reason': NO_REVIEW, 'detail': 'invalid-output', 'repeat_wave_condition': REPEAT_MALFORMED}
        return {**result, 'status': REPEAT_WAVE, 'reason': RECHECK_UNCLEAR, 'detail': 'invalid-output',
                'repeat_wave_condition': REPEAT_MALFORMED}
    if reply.status != 'completed':
        return {**result, 'reason': reply.status}
    if route.requires_resolved_model and not reply.actual_model:
        return {**result, 'reason': 'model-id-missing'}
    if reply.actual_model is not None and not route.matches_model(reply.actual_model):
        return {**result, 'reason': 'model-id-mismatch'}
    # Keep both execution paths on the exact same strict correction contract.
    try:
        require(len(reply.text.encode('utf-8')) <= config.limits['max_output_bytes'], 'correction output exceeds budget')
        review_json, assessment = parse_recheck(reply.text)
        require(set(assessment.resolved_finding_ids) <= set(selected) and
                len(assessment.resolved_finding_ids) == len(set(assessment.resolved_finding_ids)), 'invalid resolved finding aliases')
    except (ValueError, UnicodeError):
        # Rule 3: a missing or malformed assessment is not an answer. A P0 delta check stays blocked (it is owed again);
        # an amendment or a challenge repeats the tier's whole wave.
        if fix:
            return {**result, 'reason': NO_REVIEW, 'detail': 'invalid-output', 'repeat_wave_condition': REPEAT_MALFORMED}
        return {**result, 'status': REPEAT_WAVE, 'reason': RECHECK_UNCLEAR, 'detail': 'invalid-output',
                'repeat_wave_condition': REPEAT_MALFORMED}
    review = Review.load(review_json, cap_risk=False)
    assigned_resolved = set(assessment.resolved_finding_ids) == set(selected)
    # Rule 3 for an amendment or a challenge: a limitation, an evidence gap, lost coverage, or a new risk surface that
    # comes with a P0/P1 or that no finding names is an unclear answer: repeat the tier's whole wave on the new head. A
    # new risk surface with only P2/P3 findings that name it is a complete recheck; the host decides those P2s. For a
    # P0 delta check the same condition is a diagnostic: the check returned a review and is done.
    condition = repeat_wave_condition(review, prior_coverage_applicable=assessment.prior_coverage_applicable,
                                      new_risk_surface=assessment.new_risk_surface,
                                      changed_paths=tuple(changed_paths))
    if fix and review.verdict == 'INSUFFICIENT_EVIDENCE' and not assessment.resolved_finding_ids:
        # An answer that is only an evidence gap (no findings, a blocking limitation, nothing resolved: the
        # missing-packet shape) read nothing of the fix. It is no review: the check was attempted and unavailable.
        return {**result, 'reason': EVIDENCE_GAP, 'limitations': list(review.limitations)}
    if fix:
        # Advice, not a gate: an assigned P0 left open, or a new P0, is fixed by the host per the advice, with no
        # further check; a new P1, P2 or P3 remark is an ordinary finding for the host's decision.
        complete = assigned_resolved and not any(f['severity'] == 'P0' for f in review.findings)
        status = 'correction-complete' if complete else 'rework'
        reason = None if complete else FIX_PER_ADVICE
    else:
        unclear = condition is not None
        blocking = any(f['severity'] in ('P0', 'P1') for f in review.findings)
        complete = not unclear and not blocking and assigned_resolved
        status = 'correction-complete' if complete else (REPEAT_WAVE if unclear else 'rework')
        reason = None if complete else (RECHECK_UNCLEAR if unclear else 'findings-or-scope-remain-unresolved')
    if complete and pending:
        # One lane answered cleanly; the delta still needs the other keys before it may merge.
        status, reason = 'correction-keys-pending', 'each-required-key-must-pass-on-this-head'
    return {**result, 'status': status, 'assigned_resolved': assigned_resolved,
            'new_findings_require_triage': bool(review.findings),
            'review': asdict(review), 'assessment': asdict(assessment), 'reason': reason,
            'repeat_wave_condition': condition}
