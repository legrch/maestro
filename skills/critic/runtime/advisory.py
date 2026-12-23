"""One explicitly owner-selected opinion, never cumulative gate coverage."""
from dataclasses import asdict
import time

from .core import Assignment, agent_prompt, require
from .runtime import Runner


def run(config, task, adapter, *, model: str, git, self_checks_passed: bool, overrides=None, on_start=None) -> dict:
    require(model == 'opus', 'unsupported owner-selected advisory model')
    routes = [r for r in config.routes if r.enabled and r.runtime == 'claude-code'
              and r.transport == 'agent' and r.billing == 'subscription' and r.model == model]
    require(len(routes) == 1, 'owner-selected advisory route is unavailable')
    route = routes[0]
    result = {'scope': 'owner-selected-advisory', 'status': 'blocked', 'required_review_complete': False,
              'integration_approved': False, 'provider_calls': 0, 'target_sha256': task.fingerprint, 'attempt': None}
    if not self_checks_passed:
        return {**result, 'reason': 'host-self-review-and-tests-required'}
    if route.id in (overrides or {}) and overrides[route.id].status != 'available':
        return {**result, 'reason': 'owner-selected-advisory-route-unavailable'}
    git.verify(task)
    deadline = time.monotonic() + route.timeout_seconds
    capability = adapter.preflight(route, task, min(deadline, time.monotonic() + 8))
    if capability.status != 'available':
        return {**result, 'reason': 'advisory-preflight-unavailable'}
    git.verify(task)
    assignment = Assignment('advisory:1', 'frontier', route, task.lenses, False, 'owner-selected', capability)
    prompt = ('This is an explicitly owner-selected advisory consultation, NOT an initial Frontier gate. '
              'No prerequisite stage admission is asserted or required for this opinion. '
              'It cannot replace required source review, approve integration, or authorize actions. '
              'Study the exact change and its surrounding contracts. Challenge unnecessary complexity, '
              'missing failure cases and ways to reduce elapsed time while preserving quality. '
              'Do not edit, delegate, run project code/tests or perform external actions.\n' +
              agent_prompt(config, task, assignment))
    runner = Runner(config, {'claude-code': adapter}, verify_target=git.verify)
    if on_start:
        on_start(assignment)
    attempt = runner._attempt(task, assignment, prompt, deadline)
    try:
        git.verify(task)
    except Exception:
        return {**result, 'reason': 'target-changed-during-advisory', 'provider_calls': 1,
                'attempt': asdict(attempt)}
    return {**result, 'status': 'completed' if attempt.status == 'completed' and attempt.review else 'blocked',
            'reason': attempt.detail or None, 'provider_calls': 1, 'attempt': asdict(attempt)}
