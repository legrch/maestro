"""Fresh finding-verifier calls through one frozen, explicitly selected queue."""
from dataclasses import replace
import time

from .core import Capability
from .runtime import Reply
from .adapters import preflight_unavailable
from .role_queues import DispatchResult, dispatch_queue, sender_unavailable
from .runtime import claude_tail_admitted, precedes_claude_tail
from .git_target import Git


class QueuedVerifier:
    def __init__(self, queue, adapters, *, host=None):
        self.queue = queue
        self.adapters = adapters
        # A Claude tail runs only through the Claude Code host's own consumer.
        self.host = host
        self.selected_route = None
        self.receipt = None
        # Set by the verification runner: returns a contract-failure reason for
        # a completed reply, or None when the reply parses.
        self.validate_reply = None

    def preflight(self, route, task, deadline):
        # Individual adapters perform their own preflight at the actual attempt.
        return Capability('available', 'explicit-frozen-verifier-queue')

    preflight_verification = preflight

    def invoke_verification(self, route, prompt, task, deadline):
        replies = []

        def invoke(candidate, expires):
            adapter = self.adapters.get(candidate.route.runtime)
            self.selected_route = candidate.route
            before_tail = precedes_claude_tail(self.queue, candidate)
            if candidate.route.runtime == 'claude-code' and not claude_tail_admitted(self.host):
                reply = Reply('policy', detail='claude-queue-tail-requires-claude-code-host')
            elif adapter is None:
                reply = Reply('unavailable', detail='verifier-runtime-unavailable')
            elif candidate.route.runtime == 'opencode':
                invoke_frozen = getattr(adapter,'invoke_verification_frozen',None) or adapter.invoke_frozen
                reply = invoke_frozen(candidate.route, prompt, task, expires, adapter.registry.sha256)
            else:
                tail_preflight = getattr(adapter, 'preflight_before_tail', None) if before_tail else None
                if callable(tail_preflight):
                    capability = tail_preflight(candidate.route, task, expires)
                else:
                    capability = adapter.preflight_verification(candidate.route, task, expires) if hasattr(adapter, 'preflight_verification') else adapter.preflight(candidate.route, task, expires)
                tail_invoke = getattr(adapter, 'invoke_verification_before_tail', None) if before_tail else None
                if capability.status == 'available':
                    reply = (tail_invoke or adapter.invoke_verification)(candidate.route, prompt, task, expires)
                else:
                    reply = Reply(capability.status, detail=capability.detail)
                    observed = getattr(adapter, 'preflight_observation', None)
                    if callable(tail_invoke) and (capability.detail == 'native-cli-not-found' or
                                                  isinstance(observed, Reply) and preflight_unavailable(observed)):
                        # Proven pre-dispatch unavailability of the Codex reserve
                        # hands the frozen task to the Claude tail.
                        reply = Reply('unavailable', detail='native-preflight-unavailable;' + capability.detail[:3900],
                                      queue_evidence=sender_unavailable(candidate.route, 'model-unavailable'),
                                      model_dispatched=False)
            if reply.status == 'completed' and self.validate_reply is not None:
                problem = self.validate_reply(reply, candidate.route)
                if problem is not None:
                    reply = Reply('invalid-output', detail=problem, queue_evidence=reply.queue_evidence,
                                  process_observation=reply.process_observation)
            replies.append(reply)
            return DispatchResult(reply.status, None, reply.queue_evidence)

        run_state = getattr(self.adapters.get('opencode'), 'run_state', None)
        _, self.receipt = dispatch_queue(self.queue, task_sha256=task.fingerprint,
                                        invoke=invoke, deadline=deadline, clock=time.monotonic,
                                        admission=run_state.admit if run_state is not None else None,
                                        verify=lambda: Git().verify(task, deadline=deadline),
                                        advance_on_invalid_output=True)
        if self.receipt['decision']['action'] == 'complete' and replies:
            route = self.selected_route
            self.receipt['served'] = {'route': route.id, 'family': route.family,
                                      'requested_model': route.model, 'actual_model': replies[-1].actual_model,
                                      'host': self.host,
                                      'same_family_as_host': {'claude-code': 'anthropic', 'codex': 'openai'}
                                      .get(self.host) == route.family, 'protected_role': True}
            return replies[-1]
        reason = 'verifier-queue-' + str(self.receipt['decision']['reason'])
        from .verification import reply_lifetime_unresolved
        for reply in reversed(replies):
            if reply_lifetime_unresolved(reply) is not None:
                # The queue stopped, but a candidate left its process lifetime or cleanup open:
                # that evidence is the outcome, never a generic failure that lets another verifier start.
                return replace(reply, detail=(reason + ';' + reply.detail)[:4096])
        last = replies[-1] if replies else None
        if self.receipt['adapter_invocations'] != len(replies):
            # A dispatched candidate left no reply (its adapter raised after dispatch, so the queue
            # recorded a failed attempt with unknown evidence): an earlier candidate's clean answer
            # must not hide that open attempt.
            return Reply('outcome-unknown', detail=(reason + ';queue-attempt-unresolved')[:4096])
        if self._ended_cleanly(replies):
            # A clean content failure or timeout is that batch's own problem: report it as it is, so
            # the remaining batches may still run, instead of a generic failure that stops them.
            return replace(last, detail=(reason + ';' + last.detail)[:4096])
        # Anything else the queue stopped for (target drift, a failed dispatch, a denial, an unknown
        # outcome, or a reason not listed here) stops the verifier and carries the queue's own reason.
        return Reply('failed', detail=reason)

    def _ended_cleanly(self, replies) -> bool:
        """True only for the two terminal states whose last reply is the whole outcome.

        An allowlist on the queue's own terminal decision, never inferred from counts: (1) plain
        exhaustion of every candidate after clean, retired invalid-output replies, and (2) a clean
        timeout of the last attempt that the queue itself stopped on. Every candidate the queue
        reached must also have produced exactly one observation and one reply."""
        from .verification import reply_lifetime_unresolved
        receipt = self.receipt
        decision, observed = receipt['decision'], receipt['observations']
        if not replies or len(observed) != len(replies) or receipt['adapter_invocations'] != len(replies):
            return False
        last = replies[-1]
        if reply_lifetime_unresolved(last, require_proof=True) is not None:
            return False
        if any(reply_lifetime_unresolved(reply, require_proof=True) is not None or reply.status != 'invalid-output'
               for reply in replies[:-1]):
            return False
        if (decision.get('action') == 'exhausted' and decision.get('reason') == 'queue-exhausted'
                and last.status == 'invalid-output'):
            return True
        return (decision.get('action') == 'reconciliation-required' and decision.get('reason') == 'timeout'
                and last.status == 'timeout' and observed[-1]['status'] == 'timeout'
                and observed[-1]['dispatch'] == 'started')
