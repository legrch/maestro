"""One-run, in-memory bridge between Critic policy and the calling host's tools.

The host owns native spawn/wait/close calls. This process owns only policy state,
strict result parsing and metadata telemetry. Standard input is a live pipe, not
a receipt or a resumable session; closing it loses the run state.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import re
import sys
import termios
import tty

from .core import Config, ContractError, Review, Task, digest, parse_json, require
from .control_response import Responses, wire
from .git_target import Git
from .host_git import verify_fix_transition
from .host_policy import HostPolicy, HostSupport
from .host_review import FixEvidence, HostOutcome, HostReview, RecheckAssessment, parse_recheck
from .telemetry import JSONLStore
from .review_trigger import effective_risk, load_trigger
from .repo_label import repo_label
from .audit_capture import AuditCapture
from .cloud_native import CloudBinding, SURFACE as CLOUD_SURFACE
from .limits import NATIVE_RECORD_BYTES

# Up to three original bounded terminal strings plus framing; per-result limits stay strict.
# JSON escaping can expand each native string by six bytes per input byte. A memory guard for one
# stdin line, far above any real frame.
MAX_LINE = 3 * NATIVE_RECORD_BYTES * 6 + 100_000
MAX_CLOUD_CALLS = 1024
MAX_CLOUD_STOP_CALLS = 128
# One original Cloud listing carries every child's final, each up to NATIVE_RECORD_BYTES. It travels
# in parts of at most 1 MB (paging); the total is a memory guard. host_cloud_driver.js repeats it.
MAX_CLOUD_LISTING_BYTES = 256_000_000
MAX_CLOUD_LISTING_PARTS = 256
# The native driver reads one JSON response with max_output_tokens=12000.
# A byte ceiling is conservative for its byte-based tokenizer. Leave margin
# for the issuance event counters and the clock sampled after admission.
MAX_CONTEXT_RESPONSE_BYTES = 12000
CONTEXT_RESPONSE_MARGIN = 128


def _support(value: object) -> HostSupport:
    require(type(value) is dict and set(value) == set(HostSupport.__dataclass_fields__),
            "invalid host capability object")
    row = dict(value)
    require(type(row["supported"]) is list and all(type(item) is list and len(item) == 3
            for item in row["supported"]), "invalid supported selections")
    row["supported"] = tuple(tuple(item) for item in row["supported"])
    return HostSupport(**row)


def _issued(job, now: float) -> dict:
    request = job.request
    route = request.route
    require(route is not None, "missing issued route")
    return {"attempt_id": job.attempt_id, "run_id": job.run_id, "plan_sha256": job.plan_sha256,
            "target_sha256": job.target_sha256, "deadline": job.deadline,
            "issued_at": job.issued_at, "deadline_origin": "request-issued",
            "remaining_seconds": max(0, job.deadline-now),
            "route_timeout_seconds": request.route_timeout_seconds,
            "role_timeout_seconds": request.role_timeout_seconds,
            "request_id": request.id, "role": request.role, "wave": request.wave,
            "lenses": request.lenses, "prompt": request.prompt,
            "model": route.model, "effort": route.effort,
            "timeout_seconds": route.timeout_seconds,
            "execution": request.execution, "route": route.id,
            "assessment_kind": "finding-verifier" if request.id.startswith("verifier:") else HostReview._assessment_kind(request.id)}


def _close_state(receipt):
    require(type(receipt) is dict and set(receipt) == {'previous_status'}, 'invalid native close receipt')
    state = receipt['previous_status']
    require(state in ('running', 'pending_init', 'shutdown', 'interrupted') if type(state) is str else
            type(state) is dict and (set(state) == {'completed'} and type(state['completed']) in (str, type(None))
            or set(state) == {'errored'} and type(state['errored']) is str), 'unsupported native close acknowledgement')
    return state


TIMING_SUMMARY_DROPPED = frozenset(("closure", "coverage_chain", "dedup", "pending_requests", "preset"))


def timing_summary(summary: dict) -> dict:
    """The part of a review summary a timing sample needs: scalars, identity and counts."""
    result = {k: v for k, v in summary.items() if k not in TIMING_SUMMARY_DROPPED}
    closure = summary.get("closure")
    if isinstance(closure, dict):
        result["closure"] = {"revision": closure.get("revision"), "rounds": closure.get("rounds"),
                             "pending_findings_count": len(closure.get("pending_findings", ()))}
    if "pending_requests" in summary:
        result["pending_requests_count"] = len(summary["pending_requests"])
    handoff = summary.get("fable_handoff")
    if isinstance(handoff, dict):
        # The delta rows carry finding titles, evidence and file names; a timing sample needs only the count.
        result["fable_handoff"] = {**{k: v for k, v in handoff.items() if k != "delta_rechecks"},
                                   "delta_rechecks_count": len(handoff.get("delta_rechecks", ()))}
    result["timing_sample"] = True
    return result


class Session:
    def __init__(self, args, config: Config, policy: HostPolicy):
        self.args, self.config, self.policy = args, config, policy
        self.trigger = load_trigger(getattr(args, "phase", "merge-ready"),
                                    getattr(args, "optional_review", False),
                                    getattr(args, "feature_id", None),
                                    getattr(args, "feature_pr", []))
        self.repo = repo_label(args.repo[0]) if args.repo else None
        self.git = Git()
        self.review: HostReview | None = None
        self.spawned: dict[str, str] = {}
        self.bindings: dict[str, str] = {}
        # Child identity and observation identity are distinct after a lost
        # spawn receipt. Preserve the original unknown observation verbatim;
        # the recovered child resolves that same logical attempt, not a retry.
        self.observation_refs: dict[str, str] = {}
        self.terminal_states: dict[str, str] = {}
        self.result_terminals: set[str] = set()
        self.startup_aborted = False
        self._batch_observed_at = None
        self.cloud: CloudBinding | None = None
        self.cloud_calls: dict[str, tuple[str, dict]] = {}
        self.cloud_stop_calls: dict[str, tuple[str, dict]] = {}
        self.cloud_rejected_through = 0
        self.cloud_listing: dict | None = None
        self.audit = AuditCapture(getattr(args, "audit_dir", None))
        self._freezes: tuple = ()
        self._freeze_receipt = None
        self._frozen_target: str | None = None
        self._correction_freezes: dict[str, tuple] = {}
        self._live_anchors: dict[str, object] = {}
        self.closed_children = set()
        self.close_receipts = {}
        self.verifier_jobs, self.verifier_results, self.verifier_batches = {}, {}, {}
        self.verifier_done, self.verifier_sent = set(), set()
        # One verifier call per batch of findings; receipts and open rows of the current finding set.
        self.verifier_batch_receipts, self.verifier_batch_rows, self.verifier_finished = [], [[]], False
        self.verifier_prepared = None
        self.verifier_waiting, self.verifier_native_refs = set(), set()
        self.verifier_submitted = {}
        self.verifier_current = self.verifier_key = None
        self.verifier_stopped = False
        self.verifier_protocol, self.verifier_checks = False, False
        self.verifier_cancel_times = {}
        self.verifier_metadata = set()
        self.responses = Responses()
        self.response_protocol = False
        self.response_failed = False
        self.close_requested = False
        from .verification import zero_receipt, frozen_policy
        from .risk_policy import load as load_risk_policy
        self.verifier_policy = frozen_policy(config, load_risk_policy().get('verifier', {}))
        self.verification = zero_receipt('source-not-complete')

    def wire_response(self, answer):
        if not self.response_protocol:
            return answer
        try:
            return self.responses.encode(answer)
        except ContractError as error:
            self.response_failed = True
            return {'error':str(error), 'original_controller_retained':True}

    def _jobs(self):
        return {**self.review.issued, **self.verifier_jobs}

    def _results(self):
        return {**self.review.results, **self.verifier_results}

    def _submit(self, observed, *, recheck=None, observed_at=None):
        if observed.attempt_id not in self.verifier_jobs:
            return self.review.submit(observed, recheck=recheck, observed_at=observed_at)
        from .host_review import AcceptedOutcome, admit_result
        job = self.verifier_jobs[observed.attempt_id]
        prior = self.verifier_results.get(observed.attempt_id)
        submitted = digest({'outcome':asdict(observed), 'recheck':asdict(recheck) if recheck else None})
        status, reason, _, replay = admit_result(job, observed, submitted=submitted,
            previous=prior, previous_digest=self.verifier_submitted.get(observed.attempt_id),
            native_refs=self.verifier_native_refs | self.review._native_refs,
            cancel_at=self.verifier_cancel_times.get(observed.attempt_id), clock=self.review.clock,
            observed_at=observed_at, has_recheck=recheck is not None)
        if replay:
            return prior
        result = AcceptedOutcome(job, observed, status, None, reason)
        self.verifier_results[observed.attempt_id] = result
        self.verifier_submitted[observed.attempt_id] = submitted
        self.verifier_native_refs.add(observed.native_ref)
        return result

    def _finding_report(self):
        from types import SimpleNamespace
        review = self.review
        attempts = tuple(SimpleNamespace(assignment_id=result.issued.request.id,
            role=result.issued.request.role, route=result.issued.request.route.id,
            target_fingerprint=result.issued.target_sha256, status=result.status,
            review=result.review, detail=result.reason)
            for result in review.results.values())
        plan = SimpleNamespace(phases=(SimpleNamespace(agents=tuple(SimpleNamespace(id=job.request.id)
            for job in review.issued.values()), external=()),))
        raw = review.summary()
        return plan, SimpleNamespace(status=raw['status'], attempts=attempts,
            pending_roles=tuple(request.role for request in review.plan.requests if request.id in raw['pending_requests']),
            unrun_assignment_ids=tuple(raw['pending_requests']),
            unresolved_wave_1_ids=review.unresolved_wave_one_ids())

    def _finding_stage(self):
        """One purpose-tagged batch at a time for each new original finding set; no source gate mutation."""
        from . import verification
        from .host_policy import HostRequest
        review = self.review
        raw = review.summary()
        if review._closed or self.verifier_prepared is not None:
            return
        if raw['active_attempts'] or raw['status'] in ('ready', 'running', 'repeat-wave'):
            return
        plan, report = self._finding_report()
        key = digest({'target': review.task.fingerprint, 'attempts': [
            [a.assignment_id, a.status, a.target_fingerprint, None if a.review is None else digest({'verdict': a.review.verdict, 'findings': a.review.findings, 'limitations': a.review.limitations})]
            for a in report.attempts if a.review is not None and a.review.findings]})
        if key == self.verifier_key:
            self._finish_verifier()
            # Later batches of the same finding set follow once the current call is retired.
            if (self.verifier_finished or self.verifier_prepared is not None
                    or self.verifier_current and self.verifier_current not in self.verifier_done):
                return
        else:
            # A pending original verifier owns its lifetime even if the source changes.
            if self.verifier_current and self.verifier_current not in self.verifier_done:
                return
            self.verifier_key = key
            claims, details, optional, not_sent = verification.select(report, plan, review.task, self.verifier_policy)
            size = verification.batch_size(self.verifier_policy)
            self.verifier_batch_receipts, self.verifier_finished = [], False
            self.verifier_batch_rows = [verification.open_rows(chunk, details)
                                        for chunk in verification.split_batches(claims, size, details, review.task)] or [[]]
            if self.verifier_stopped:
                self.verification = verification.zero_receipt('verifier-execution-stopped',
                    mode=self.verifier_policy.get('mode', 'advisory'), findings=len(claims),
                    total_findings=len(claims)+len(not_sent), not_sent=not_sent, p3_optional=optional)
                self.verifier_finished = True
                self._verifier_metadata(self.verification, plan, report)
                return
        retired = all(attempt in self.closed_children for attempt in self.spawned
                      if attempt in review.issued)
        while not self.verifier_finished:
            index = len(self.verifier_batch_receipts)
            batch = verification.prepare(self.config, plan, review.task, report, self.args.harness, self.verifier_policy,
                self_checks_passed=self.verifier_checks, phase=self.trigger.phase,
                enabled=(verification.opted_in(getattr(self.args, 'verify_findings', False), self.verifier_policy)
                         and not getattr(self.args, 'no_verify_findings', False)),
                off_reason='owner-opt-out' if getattr(self.args, 'no_verify_findings', False) else 'verifier-off-by-default',
                backend_supported=self.verifier_protocol and self.cloud is None,
                source_retired=retired, role_profile=self.policy.data()['profiles'][self.args.harness],
                batch_index=index)
            if isinstance(batch, dict):
                # An active source lifetime is pending, never a permanent skip that
                # could prevent dispatch after the original close is observed.
                if batch.get('reason') == 'source-lifetime-unqualified' and not retired:
                    self.verifier_key = None
                    self.verification = {**batch, 'status':'pending'}
                    return
                self._record_batch(batch, plan, report, scoped=isinstance(batch, verification.BatchFailure))
                continue
            if ('host-native', batch.route.model, batch.route.effort) not in review.support.supported:
                self._record_batch({**json.loads(batch.receipt_json), 'reason':'verifier-route-unavailable'},
                                   plan, report, scoped=False)
                continue
            try:
                self._verify_task(review.task)
                if self._freezes:
                    self._verify_candidate_freeze()
            except ContractError:
                self._record_batch({**json.loads(batch.receipt_json), 'reason':'target-changed-before-verification'},
                                   plan, report, scoped=False)
                continue
            tier = json.loads(batch.receipt_json)['tier']
            request = HostRequest('verifier:1', 0, tier, batch.route, 'host-native', (), batch.prompt,
                                  digest(batch.prompt), route_timeout_seconds=batch.route.timeout_seconds,
                                  role_timeout_seconds=batch.route.timeout_seconds)
            self.verifier_prepared = (batch, plan, report, request)
            self.verification = {**json.loads(batch.receipt_json), 'status':'pending', 'reason':'native-verifier-prepared'}
            return

    def _verifier_merged(self, reason):
        """Receipts so far plus a not-run entry for each batch that never started."""
        from . import verification
        receipts, rows = list(self.verifier_batch_receipts), self.verifier_batch_rows
        for index in range(len(receipts), len(rows)):
            receipts.append(verification.not_run(receipts[0], index, len(rows), reason, len(rows[index])))
        return verification.merge_batches(receipts, rows)

    def _record_batch(self, receipt, plan, report, *, scoped):
        """Keep one batch's outcome; finish the finding set when no batch is left or one stops the rest.

        A failed batch leaves only its own findings open. A failure that would repeat for every
        batch (quota, denial, an unknown outcome, a changed target) stops the remaining ones."""
        from . import verification
        receipts, rows = self.verifier_batch_receipts, self.verifier_batch_rows
        if not receipts and not scoped:
            # Holds for the whole finding set, exactly as it did with a single call.
            final = {k: v for k, v in receipt.items() if k != 'batch'}
            if len(rows) > 1 and 'findings' in final:
                final['findings'] = sum(len(row) for row in rows)
            self.verification, self.verifier_finished = final, True
            self._verifier_metadata(final, plan, report)
            return
        receipts.append(receipt)
        halted = (None if receipt.get('status') == 'completed' or (scoped and verification.continues_after(receipt))
                  else str(receipt.get('reason') or 'verifier-stopped'))
        if halted is None and len(receipts) < len(rows):
            self.verification = {**self._verifier_merged('native-verifier-next-batch'), 'status':'pending',
                                 'reason':'native-verifier-next-batch'}
            return
        self.verification = self._verifier_merged('after-batch-failure:' + halted if halted else 'verifier-stopped')
        self.verifier_finished = True
        self._verifier_metadata(self.verification, plan, report)

    def _issue_verifier(self):
        from .host_review import IssuedReview
        import uuid
        if self.verifier_prepared is None:
            return ()
        batch, plan, report, request = self.verifier_prepared
        try:
            self._verify_task(batch.task)
            if self._freezes:
                self._verify_candidate_freeze()
        except ContractError:
            self.verifier_prepared = None
            self._record_batch({**json.loads(batch.receipt_json), 'reason':'target-changed-before-verification'},
                               plan, report, scoped=False)
            return ()
        now = self.review.clock()
        job = IssuedReview(str(uuid.uuid4()), self.review.plan.run_id, self.review.plan.fingerprint,
                           batch.task.fingerprint, request, now+batch.route.timeout_seconds, now)
        if not self._stage_context_fits(job):
            self.verifier_prepared = None
            self._record_batch({**json.loads(batch.receipt_json), 'reason':'verifier-context-exceeds-budget'},
                               plan, report, scoped=True)
            return ()
        self.verifier_prepared = None
        self.verifier_jobs[job.attempt_id] = job
        self.verifier_batches[job.attempt_id] = (batch, plan, report)
        self.verifier_current = job.attempt_id
        self.verifier_sent.add(job.attempt_id)
        self.verification = {**json.loads(batch.receipt_json), 'status':'pending', 'reason':'native-verifier-pending'}
        return (job,)

    def _finish_verifier(self):
        from . import verification
        from .runtime import Reply
        from .role_queues import DispatchEvidence
        attempt = self.verifier_current
        if not attempt or attempt in self.verifier_done or attempt not in self.verifier_results:
            return
        result = self.verifier_results[attempt]
        batch, plan, report = self.verifier_batches[attempt]
        coverage = json.loads(batch.receipt_json)
        if result.status == 'denied':
            self.verifier_stopped = True
        if not result.observed.terminal_confirmed:
            self.verification = {**coverage, 'reason':'verifier-execution-unresolved',
                'status':'pending' if attempt in self.verifier_waiting else 'failed',
                'provider_calls':None, 'generation_dispatches':1 if attempt in self.spawned else None,
                'sent_findings':len(batch.request.claims) if attempt in self.spawned else None, 'adapter_calls':1}
            return
        if attempt in self.spawned and attempt not in self.closed_children:
            if result.status != 'completed':
                self.verification = {**coverage, 'reason':'verifier-lifetime-unqualified', 'status':'failed',
                    'provider_calls':None, 'generation_dispatches':1,
                    'sent_findings':len(batch.request.claims), 'adapter_calls':1}
            return
        observed = result.observed
        dispatched = True if attempt in self.spawned else None if result.status == 'outcome-unknown' else False
        reply = Reply(result.status, observed.review_json, actual_model=observed.actual_model,
            model_dispatched=dispatched, queue_evidence=DispatchEvidence('started',
                root_reaped=observed.terminal_confirmed, cleanup_complete=attempt in self.closed_children)
                if dispatched else None)
        job = self.verifier_jobs[attempt]
        completed = verification.complete(batch, reply,
            duration_seconds=max(0, self.review.clock()-job.issued_at), verify_target=self._verify_task,
            deadline=job.deadline,
            clock=self.review.clock)
        self.verifier_done.add(attempt)
        # A finished batch keeps its frozen request but no longer holds its source caches or the
        # review report: nothing reads them again, and every batch of a long run would otherwise stay alive.
        self.verifier_batches[attempt] = (replace(batch, reader=None, changed=None), None, None)
        self._record_batch(completed, plan, report, scoped=True)

    def _verifier_metadata(self, receipt, plan, report):
        from .verification import record_summaries
        if receipt.get('status') == 'pending':
            return
        # Metadata only; repeated status reads cannot invent additional runs.
        key = (self.verifier_key, receipt.get('status'), receipt.get('reason'))
        if key in self.verifier_metadata:
            return
        self.verifier_metadata.add(key)
        try:
            record_summaries(self.review.store, self.config, self.review.task, receipt,
                             phase=self.trigger.phase, harness=self.args.harness)
        except Exception:
            pass

    def _finding_response(self, answer, timing=False):
        if self.review is None or not isinstance(answer, dict) or 'summary' not in answer:
            return answer
        self._finding_stage()
        if timing:
            # A timing sample is polled every wait and carries a fresh `remaining_seconds`, so no
            # two samples are alike. The driver reads only the budgets and the identity and
            # telemetry fields of its summary: counts replace the lists that grow with a review.
            return {**answer, 'summary': timing_summary(answer['summary'])}
        from .verification import closure
        plan, report = self._finding_report()
        answer['summary']['verification'] = self.verification
        answer['summary']['finding_closure'] = closure(report, self.verification)
        answer['verification_pending'] = bool(self.verifier_prepared is not None or
            self.verifier_current and self.verifier_current not in self.verifier_done)
        answer['verification_unresolved'] = bool(answer['verification_pending'] and self.verification.get('status') == 'failed')
        return answer

    def _prepare_correction_freeze(self, task: Task) -> tuple:
        """Prepare evidence without accepting a fix or changing the active freeze."""
        if not self._freezes:
            return ()
        from .merge_freeze import capture_task, verify, verify_task
        for frozen in self._freezes:
            # An explicit correction moves HEAD, never the reviewed Git objects.
            verify(self.git, frozen)
        if self.review is not None and self.review.task.fingerprint in self._live_anchors:
            from .core import Target
            prior = self._live_anchors[self.review.task.fingerprint]
            self._live_anchors[task.fingerprint] = replace(prior, roots=tuple(t for t in task.targets if isinstance(t, Target)))
        prepared = capture_task(self.git, task)
        verify_task(self.git, prepared, task)
        return prepared

    def _verify_candidate_freeze(self) -> None:
        from .merge_freeze import telemetry, verify_task
        require(self.review is not None, "run is not initialized")
        task = self.review.task
        from .merge_freeze import verify_live
        if self.trigger.phase == "feature-final":
            verify_live(self.git, self._live_anchors[task.fingerprint])
        if task.fingerprint != self._frozen_target:
            # Only controller-validated corrections with a complete independent
            # applicability chain may advance the freeze. HEAD alone grants none.
            cursor = self._frozen_target
            for link in self.review.summary()["coverage_chain"]:
                if link["from_target"] == cursor:
                    cursor = link["target"]
            require(cursor == task.fingerprint and task.fingerprint in self._correction_freezes,
                    "target-drift")
            prepared = self._correction_freezes[task.fingerprint]
            verify_task(self.git, prepared, task)
            self._freezes = prepared
            self._freeze_receipt = telemetry(prepared)
            self._frozen_target = task.fingerprint
        verify_task(self.git, self._freezes, task)

    def _stage_context_fits(self, job) -> bool:
        require(self.review is not None, "run is not initialized")
        response = {"issued": [_issued(job, self.review.clock())],
                    "summary": self.review.summary()}
        return self._response_fits(response)

    def _response_fits(self, response) -> bool:
        # Under the response protocol a response larger than one frame is paged through
        # response-read/response-ack, so only the Session cache limits it. Without the protocol the
        # whole response must fit one frame, as before.
        if self.response_protocol:
            return self.responses.fits(response)
        wire = json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return len(wire) <= MAX_CONTEXT_RESPONSE_BYTES - CONTEXT_RESPONSE_MARGIN

    def _transport_response_fits(self, jobs: tuple) -> bool:
        require(self.review is not None, "run is not initialized")
        now = self.review.clock()
        response = {"issued": [_issued(job, now) for job in jobs],
                    "summary": self.review.summary()}
        return self._response_fits(response)

    def _merge_guard(self, task: Task):
        from .merge_guard import task_verdict
        return task_verdict(task, git=self.git)

    def _task(self, heads: list[str]) -> Task:
        from dataclasses import asdict, replace
        from .core import Target
        from .feature_tree import github_slug, integration_targets
        from .merge_freeze import expect_base
        args = self.args
        targets = tuple(self.git.resolve(repo, base, head) for repo, base, head in
                        zip(args.repo, args.base, heads))
        task = Task(targets, args.intent, effective_risk(self.trigger, args.risk), args.risk_basis,
                    tuple(args.lens), profile=args.profile)
        original_targets = targets
        live_pr_rows, github = [], None
        if self.trigger.phase == "feature-final":
            primary = next((t for t in targets if isinstance(t, Target)), None)
            require(primary is not None, "feature-final needs a git checkout target")
            github = github_slug(self.git, primary.repo)
            integration = integration_targets(self.git, primary, github, self.trigger.feature_prs, metadata_sink=live_pr_rows)
            task = replace(task, targets=tuple(dict.fromkeys((*integration, *targets))))
        if getattr(args, "expect_base", None) is not None:
            primary = next((t for t in task.targets if isinstance(t, Target)), None)
            if primary is not None:
                expect_base(primary, args.expect_base)
        from .merge_freeze import capture_live
        self._live_anchors[task.fingerprint] = capture_live(original_targets, github=github, rows=live_pr_rows)
        return task

    def _verify_task(self, task, *, deadline=None):
        from .merge_freeze import verify_live
        if self.trigger.phase == "feature-final":
            verify_live(self.git, self._live_anchors[task.fingerprint], deadline=deadline)
        verify = self.git.verify_feature if self.trigger.phase == "feature-final" else self.git.verify
        verify(task, **({"deadline": deadline} if deadline is not None else {}))

    @staticmethod
    def _completed_review(job, output: str) -> tuple[str, RecheckAssessment | None]:
        if not job.request.id.startswith(("recheck:", "challenge:")):
            Review.load(output)
            return output, None
        return parse_recheck(output)

    def command(self, row: dict) -> dict:
        if type(row) is dict and row.get('operation') in ('response-read', 'response-ack'):
            require(self.response_protocol, 'bounded response capability is missing')
            return self.responses.command(row)
        # Cloud's outer tools and this foreground pipe are separate calls. A
        # response can arrive after an ACK was lost. Correlate and replay the
        # ORIGINAL reducer operation in memory; never issue ready twice or
        # interpret a delayed response as a different command's admission.
        if type(row) is dict and row.get("operation") == "cloud-call":
            require(set(row) == {"operation", "call_id", "command"}
                    and type(row["call_id"]) is str
                    and re.fullmatch(r"cloud-[1-9][0-9]{0,6}", row["call_id"])
                    and type(row["command"]) is dict
                    and row["command"].get("operation") != "cloud-call",
                    "invalid correlated Cloud command")
            inner, ident = row["command"], row["call_id"]
            require(self.cloud is not None or (inner.get("operation") == "init"
                    and inner.get("native_surface") == CLOUD_SURFACE), "Cloud frame requires Cloud surface")
            fingerprint = digest(inner)
            previous = self.cloud_calls.get(ident) or self.cloud_stop_calls.get(ident)
            if previous is not None:
                expected, reply = previous
                require(expected == fingerprint, "Cloud call identity conflict")
                return {"call_id": ident, "response": reply}
            number = int(ident.split("-")[1])
            exhausted = {"call_id": ident, "response": {"error": "Cloud call history bound"}}
            if number <= self.cloud_rejected_through:
                return exhausted
            cache = self.cloud_calls
            if len(cache) >= MAX_CLOUD_CALLS:
                operation, attempt = inner.get("operation"), inner.get("attempt_id")
                stopping = (self.cloud is not None and type(attempt) is str and attempt in self.cloud.intents
                    and type(operation) is str and (operation in {"spawned", "reconcile-spawn", "dispatch-unknown", "cancel-requested"}
                    or operation == "observe" and inner.get("native_source") == "interrupt-agent"))
                if not stopping or len(self.cloud_stop_calls) >= MAX_CLOUD_STOP_CALLS:
                    self.cloud_rejected_through = max(self.cloud_rejected_through, number)
                    return exhausted
                cache = self.cloud_stop_calls
            try:
                reply = self.command(inner)
            except ContractError as error:
                reply = {"error": str(error)}
            cache[ident] = fingerprint, reply
            return {"call_id": ident, "response": reply}
        if self.cloud is not None and type(row) is dict and "native_result_ref" in row:
            listing = self.cloud_listing
            require(row.get("operation") == "observe-many"
                    and set(row) == {"operation", "observations", "native_result_ref"}
                    and listing is not None and row["native_result_ref"] == listing["id"]
                    and listing["value"] is not None, "unknown or incomplete original Cloud listing")
            row = {"operation": "observe-many", "observations": row["observations"],
                   "native_result": listing["value"]}
        if (self.cloud is not None and type(row) is dict and row.get("operation") == "observe"
                and self.review is not None and self._batch_observed_at is None):
            # Match the existing batch receive-time contract before any
            # optional observer processes the direct Cloud receipt.
            self._batch_observed_at = self.review.clock()
            try:
                return self.audit.call(self, row, self._command)
            finally:
                self._batch_observed_at = None
        return self._finding_response(self.audit.call(self, row, self._command),
                                      timing=type(row) is dict and row.get("operation") == "timing")

    def _command(self, row: dict) -> dict:
        require(type(row) is dict and type(row.get("operation")) is str, "invalid host command")
        op = row["operation"]
        require(not self.startup_aborted, "startup already aborted")
        if op == "abort-start":
            require(set(row) == {"operation"} and not self.spawned
                    and (self.review is None or not self.review.issued),
                    "cannot abort startup after issuance")
            if self.review is not None:
                self.review.close()
            self.startup_aborted = True
            return {"status": "startup-aborted"}
        if op == "observe-many":
            observations = row.get("observations")
            shared = self.cloud is not None and "native_result" in row
            # A batch is every lane that can finish together, so it may never be smaller than the plan's parallelism.
            limit = max(3, self.review.plan.max_parallel if self.review is not None else 3)
            require(set(row) == ({"operation", "observations", "native_result"} if shared else {"operation", "observations"})
                    and type(observations) is list and 0 < len(observations) <= limit
                    and all(type(item) is dict and item.get("operation") == "observe"
                            and type(item.get("attempt_id")) is str for item in observations)
                    and len({item["attempt_id"] for item in observations}) == len(observations),
                    "invalid native observation batch")
            if shared:
                require(all(set(item) == {"operation", "attempt_id"} for item in observations),
                        "shared Cloud observation cannot override original receipt")
                observations = [{**item, "native_result": row["native_result"]} for item in observations]
            require(self.review is not None and all(item["attempt_id"] in self.spawned
                    for item in observations), "unregistered native observation batch")
            require(self._batch_observed_at is None, "nested native observation batch")
            self._batch_observed_at = self.review.clock()
            observed = {}
            try:
                for item in observations:
                    answer = self.command(item)
                    observed[item["attempt_id"]] = {key: value for key, value in answer.items()
                                                   if key != "summary"}
            finally:
                self._batch_observed_at = None
            return {"observed": observed, "summary": self.review.summary()}
        if op == "init":
            require(self.review is None, "run already initialized")
            require(type(row.get("self_checks_passed")) is bool, "host check evidence required")
            support = _support(row.get("support"))
            require(row.get('finding_verifier_protocol') in (None, 1), 'unsupported finding verifier protocol')
            response_protocol = row.get('control_response_protocol')
            require(response_protocol is None or type(response_protocol) is int and response_protocol == 1,
                    'unsupported control response protocol')
            self.response_protocol = response_protocol == 1
            self.verifier_protocol = row.get('finding_verifier_protocol') == 1 and self.response_protocol
            self.verifier_checks = row['self_checks_passed']
            surface = row.get("native_surface", "codex-multi-agent-v1")
            require(surface in ("codex-multi-agent-v1", CLOUD_SURFACE), "unsupported native tool surface")
            if surface == CLOUD_SURFACE:
                require(self.args.harness == "codex" and support.read_only_basis == "instruction-scoped",
                        "Cloud permission boundary is instruction-scoped")
                self.cloud = CloudBinding(row.get("native_parent"))
            packet_transport = getattr(self.args, "packet_transport", False)
            require(type(packet_transport) is bool and
                    (not packet_transport or getattr(self.args, "audit_dir", None) is not None),
                    "packet transport requires an explicit private audit directory")
            task = self._task(self.args.head or ["HEAD"] * len(self.args.repo))
            from .merge_freeze import (capture_task as freeze_capture, required as freeze_required,
                                       telemetry as freeze_telemetry)
            verify = self._verify_task
            verify(task)
            self._freezes = freeze_capture(self.git, task) if freeze_required(self.trigger.phase) else ()
            self._freeze_receipt = freeze_telemetry(self._freezes) if self._freezes else None
            self._frozen_target = task.fingerprint if self._freezes else None
            settings = self.policy.data()["telemetry"]
            store = JSONLStore(self.args.telemetry_dir, enabled=settings["enabled"],
                               max_daily_bytes=settings["max_daily_bytes"],
                               retention_days=settings["retention_days"]) if self.args.telemetry_dir else None
            require(row.get("followup_root") is None, "automatic project follow-ups were removed")
            self.review = HostReview(self.config, self.policy, task, self.args.harness,
                                     support=support, verify_target=verify,
                                     verify_transition=verify_fix_transition,
                                     verify_descent=self.git.verify_descent,
                                     self_checks_passed=row["self_checks_passed"],
                                     store=store,
                                     unavailable=tuple(self.args.unavailable_route),
                                     stage_context_fits=self._stage_context_fits,
                                     paged_responses=self.response_protocol,
                                     request_transport=self.audit.prepare_request if packet_transport else None,
                                     transport_fits=self._transport_response_fits if packet_transport else None,
                                     merge_guard=None if getattr(self.args, "post_merge_audit", False)
                                     else self._merge_guard,
                                     trigger=self.trigger, repo=self.repo,
                                     claude_mode=getattr(self.args, "shared_modes", {}).get("claude_mode"),
                                     codex_mode=getattr(self.args, "shared_modes", {}).get("codex_mode"),
                                     with_fable=getattr(self.args, "with_fable", False),
                                     freeze=self._freeze_receipt,
                                     freeze_verify=self._verify_candidate_freeze if self._freezes else None)
            if self._freeze_receipt is not None and getattr(self.review, "_emit", None):
                # Surface freeze on the already-emitted run-started if the store supports amend; otherwise
                # attach to summary via session field consumed below.
                pass
            reply = {"control_response_protocol":1 if self.response_protocol else None,
                     "finding_verifier_protocol": 1 if self.verifier_protocol else None, "status": "initialized", "plan_sha256": self.review.plan.fingerprint,
                    "config_sha256": self.config.sha256, "policy_sha256": self.policy.sha256,
                    "max_parallel": self.review.plan.max_parallel,
                    "waves": [{"id": r.id, "wave": r.wave, "role": r.role,
                               "blocked_reason": r.blocked_reason} for r in self.review.plan.requests],
                    "summary": self.review.summary()}
            if self._freeze_receipt is not None:
                reply["freeze"] = self._freeze_receipt
            if self.trigger.phase == "feature-final":
                reply["integration_target_count"] = len(self.review.task.targets)
            return reply
        review = self.review
        require(review is not None, "run is not initialized")
        if self.cloud is not None:
            stopping = op in ("status", "timing", "spawned", "reconcile-spawn", "dispatch-unknown", "cancel-requested") or (
                op == "observe" and row.get("native_source") == "interrupt-agent")
            require(not self.cloud.conflicts or stopping, "conflicting Cloud terminal evidence")
            if op in ("cloud-listing-open", "cloud-listing-part", "cloud-listing-seal"):
                ident = row.get("listing_id")
                require(type(ident) is str and re.fullmatch(r"listing-[1-9][0-9]{0,6}", ident),
                        "invalid Cloud listing identity")
                current = self.cloud_listing
                if op == "cloud-listing-open":
                    require(set(row) == {"operation", "listing_id"}, "invalid Cloud listing open")
                    if current is None or ident != current["id"]:
                        require(current is None or (current["value"] is not None
                                and int(ident.split("-")[1]) > int(current["id"].split("-")[1])),
                                "original Cloud listing is still pending or stale")
                        self.cloud_listing = {"id": ident, "chunks": [], "bytes": 0, "value": None}
                    return {"status": "listing-open", "listing_id": ident}
                require(current is not None and ident == current["id"], "unknown original Cloud listing")
                if op == "cloud-listing-part":
                    index, chunk = row.get("index"), row.get("chunk")
                    require(set(row) == {"operation", "listing_id", "index", "chunk"}
                            and current["value"] is None and type(index) is int
                            and 0 <= index < MAX_CLOUD_LISTING_PARTS
                            and type(chunk) is str and bool(chunk), "invalid Cloud listing part")
                    try:
                        size = len(chunk.encode("utf-8"))
                    except UnicodeError:
                        raise ContractError("invalid Cloud listing UTF8") from None
                    require(size <= 4_000_000 and index <= len(current["chunks"]),
                            "Cloud listing part bound or order")
                    if index < len(current["chunks"]):
                        require(current["chunks"][index] == chunk, "conflicting Cloud listing part")
                    else:
                        require(current["bytes"] + size <= MAX_CLOUD_LISTING_BYTES, "Cloud listing byte bound")
                        current["chunks"].append(chunk)
                        current["bytes"] += size
                    return {"status": "listing-part", "listing_id": ident, "index": index}
                require(set(row) == {"operation", "listing_id"}, "invalid Cloud listing seal")
                if current["value"] is None:
                    try:
                        receipt = json.loads("".join(current["chunks"]))
                    except (ValueError, RecursionError):
                        raise ContractError("invalid Cloud listing JSON") from None
                    self.cloud.listing(receipt)
                    current["value"], current["chunks"] = receipt, None
                return {"status": "listing-sealed", "listing_id": ident, "bytes": current["bytes"]}
            if op == "cloud-prepare":
                attempt = row.get("attempt_id")
                require(type(attempt) is str and attempt in self._jobs()
                        and attempt not in self._results() and attempt not in self.spawned,
                        "Cloud prepare needs an unlaunched issued review")
                job = self._jobs()[attempt]
                require(review.clock() < job.deadline, "Cloud deadline expired before dispatch")
                self.cloud.prepare(job, row.get("reservation"), row.get("native_arguments"))
                return {"status": "prepared", "attempt_id": attempt,
                        "remaining_seconds": max(0, job.deadline-review.clock())}
            if op in ("fix", "challenge", "amend", "wave2"):
                require(not self.cloud.intents, "Cloud recheck needs qualified native lifecycle")
            if op in ("observe-notification", "observe-close", "retired"):
                require(False, "local Codex lifecycle receipt is not Cloud evidence")
        if op == 'retired':
            attempt = row.get('attempt_id')
            require(attempt in self.spawned, 'unknown retired child')
            job = self._jobs()[attempt]
            require(row.get('run_id') == job.run_id and row.get('plan_sha256') == job.plan_sha256
                    and row.get('target_sha256') == job.target_sha256 and row.get('native_ref') == self.spawned[attempt],
                    'retired child binding mismatch')
            receipt = row.get('native_result')
            state = _close_state(receipt)
            result = self._results().get(attempt)
            require(result is not None and result.observed.terminal_confirmed, 'original terminal is missing')
            if type(state) is str and state in ('running', 'pending_init'):
                require(self.close_receipts.get(attempt) == digest(receipt), 'original close acknowledgement is missing')
            require(type(state) is str or attempt not in self.result_terminals
                    or digest(state) == self.terminal_states.get(attempt), 'conflicting retirement evidence')
            self.closed_children.add(attempt)
            self._finish_verifier()
            return {'status':'retired', 'summary':review.summary()}
        if op == "ready":
            require(not self.response_failed, "original response transport requires reconciliation")
            if review._closed:
                return {"issued":[], "summary":review.summary()}
            if self.verifier_current and self.verifier_current not in self.verifier_done:
                return {"issued":[], "summary":review.summary()}
            jobs = review.ready()
            if not jobs:
                self._finding_stage()
                jobs = self._issue_verifier()
            now = review.clock()
            return {"issued": [_issued(job, now) for job in jobs], "summary": review.summary()}
        if op == "timing":
            attempts = row.get("attempt_ids")
            require(type(attempts) is list and all(type(a) is str and a in self._jobs() for a in attempts),
                    "unknown timing attempt")
            now = review.clock()
            return {"remaining_seconds": {a:max(0, self._jobs()[a].deadline-now) for a in attempts},
                    "deadline_origin":"request-issued", "summary":review.summary()}
        if op in ("cancel-requested", "observe-close", "observe-notification"):
            attempt = row.get("attempt_id")
            require(type(attempt) is str and attempt in self.spawned, "native child was not recorded")
            job = self._jobs()[attempt]
            require(row.get("run_id") == job.run_id and row.get("plan_sha256") == job.plan_sha256
                    and row.get("target_sha256") == job.target_sha256
                    and row.get("native_ref") == self.spawned[attempt],
                    "close observation belongs to another invocation or child")
            if op == "cancel-requested":
                if self.cloud is not None and attempt in self.cloud.terminals:
                    return {"status": "terminal-already-observed", "summary": review.summary()}
                if attempt in self.verifier_jobs:
                    self.verifier_cancel_times.setdefault(attempt, review.clock())
                else:
                    review.cancel_requested(attempt)
                return {"status":"cancellation-requested", "summary":review.summary()}
            if op == "observe-notification":
                notification = row.get("native_notification")
                require(type(notification) is dict and set(notification) == {"agent_path", "status"}
                        and notification["agent_path"] == self.spawned[attempt],
                        "notification belongs to another native child")
                state = notification["status"]
                require(state in ("shutdown", "interrupted") if type(state) is str else
                        type(state) is dict and (set(state) == {"completed"} or set(state) == {"errored"}),
                        "notification is not a supported terminal state")
                return self.command({"operation":"observe", "attempt_id":attempt,
                                     "native_result":{"status":{self.spawned[attempt]:state}, "timed_out":False}})
            receipt = row.get("native_result")
            state = _close_state(receipt)
            prior = self._results().get(attempt)
            terminal = prior is not None and prior.observed.terminal_confirmed
            require(terminal or attempt in review._cancel_times or attempt in self.verifier_cancel_times,
                    "close needs the recorded stop request or original terminal")
            fingerprint = digest(receipt)
            require(attempt not in self.close_receipts or self.close_receipts[attempt] == fingerprint,
                    'conflicting original close acknowledgement')
            if terminal:
                require(type(state) is str or attempt not in self.result_terminals
                        or digest(state) == self.terminal_states.get(attempt), 'conflicting original close terminal')
                answer = {'status':prior.status, 'reason':prior.reason,
                    'verdict':prior.review.verdict if prior.review else None,
                    'terminal_confirmed':True, 'summary':review.summary()}
            else:
                # A genuine PRE-request running status acknowledges the stop;
                # it never invents a terminal. A later bound wait/notification
                # supplies that independent fact through the same observation path.
                answer = self.command({"operation":"observe", "attempt_id":attempt,
                    "native_result":{"status":{self.spawned[attempt]:state}, "timed_out":False}})
            self.close_receipts[attempt] = fingerprint
            return {**answer, 'close_acknowledged':True}
        if op in ("spawned", "reconcile-spawn"):
            attempt = row.get("attempt_id")
            require(type(attempt) is str and attempt in self._jobs(), "unknown attempt")
            job = self._jobs()[attempt]
            recovering = op == "reconcile-spawn"
            if recovering:
                # Only the trusted calling host may forward the ORIGINAL tool
                # receipt after correlating it with the original invocation.
                # These anchors reject accidental cross-run receipt reuse;
                # they are not a provider signature or an agent lookup API.
                require(row.get("run_id") == job.run_id
                        and row.get("plan_sha256") == job.plan_sha256
                        and row.get("target_sha256") == job.target_sha256,
                        "recovered receipt belongs to another invocation")
            receipt = row.get("native_result")
            binding = row.get("binding")
            require(type(binding) is dict and set(binding) == {"model", "effort", "kind"},
                    "native binding evidence required")
            route = self._jobs()[attempt].request.route
            require(route is not None and binding["model"] == route.model
                    and binding["effort"] == route.effort
                    and binding["kind"] in ("explicit-selector", "loaded-profile"),
                    "native binding differs from selected route")
            if self.cloud is not None:
                require(binding["kind"] == "explicit-selector", "Cloud has no qualified loaded profiles")
                ref = self.cloud.spawned(attempt, receipt)
            else:
                require(type(receipt) is dict and type(receipt.get("agent_id")) is str
                        and bool(receipt["agent_id"]), "native spawn receipt missing agent id")
                ref = receipt["agent_id"]
            if attempt in self.spawned:
                require(self.spawned[attempt] == ref
                        and self.bindings[attempt] == binding["kind"],
                        "attempt already dispatched with different binding")
                require(not recovering or self.observation_refs.get(attempt) == "dispatch:" + attempt,
                        "attempt was not an unresolved dispatch")
                return {"status": "spawned", "attempt_id": attempt, "native_ref": ref,
                        "role": job.request.role,
                        "remaining_seconds": max(0, job.deadline - review.clock())}
            observation_ref = ref
            if recovering:
                previous = self._results().get(attempt)
                require(previous is not None and previous.status == "outcome-unknown"
                        and not previous.observed.terminal_confirmed
                        and previous.observed.native_ref == "dispatch:" + attempt,
                        "recovery needs the original unresolved dispatch")
                observation_ref = previous.observed.native_ref
            else:
                require(attempt not in self._results(), "attempt already resolved")
            require(ref not in self.spawned.values(), "native child used by another attempt")
            self.spawned[attempt] = ref
            self.bindings[attempt] = binding["kind"]
            self.observation_refs[attempt] = observation_ref
            if attempt not in self.verifier_jobs:
                review.dispatched(attempt)
            return {"status": "spawned", "attempt_id": attempt, "native_ref": ref,
                    "role": job.request.role,
                    "remaining_seconds": max(0, job.deadline - review.clock())}
        if op == "admission-failure":
            attempt = row.get("attempt_id")
            require(type(attempt) is str and attempt in self._jobs() and attempt not in self.spawned,
                    "admission failure needs an unlaunched attempt")
            status = row.get("status")
            require(status in ("denied", "unavailable", "failed", "timeout", "cancelled"), "invalid admission status")
            job = self._jobs()[attempt]
            result = self._submit(HostOutcome(attempt, job.plan_sha256, job.target_sha256,
                                               status, "admission:" + attempt, True))
            return {"status": result.status, "reason": result.reason, "summary": review.summary()}
        if op == "dispatch-unknown":
            attempt = row.get("attempt_id")
            require(type(attempt) is str and attempt in self._jobs() and attempt not in self.spawned,
                    "dispatch uncertainty needs an unregistered attempt")
            job = self._jobs()[attempt]
            result = self._submit(HostOutcome(attempt, job.plan_sha256, job.target_sha256,
                                               "outcome-unknown", "dispatch:" + attempt, False))
            return {"status": result.status, "reason": result.reason, "summary": review.summary()}
        if op == "observe":
            attempt = row.get("attempt_id")
            require(type(attempt) is str and attempt in self.spawned, "native child was not recorded")
            ref = self.spawned[attempt]
            receipt = row.get("native_result")
            if self.cloud is not None:
                source = row.get("native_source", "list-agents")
                if source == "interrupt-agent":
                    require((attempt in review._cancel_times or attempt in self.verifier_cancel_times), "Cloud interrupt needs recorded cancellation")
                state = self.cloud.observe(attempt, receipt, source=source)
                if state is None:
                    previous = review.results[attempt]
                    return {"status": previous.status, "reason": previous.reason,
                            "verdict": previous.review.verdict if previous.review else None,
                            "terminal_confirmed": previous.observed.terminal_confirmed,
                            "terminal_evidence_basis": "retained-original-result",
                            "native_context": "unknown", "capacity": "held",
                            "summary": review.summary()}
                timed_out = False
            else:
                require(type(receipt) is dict and type(receipt.get("timed_out")) is bool
                        and type(receipt.get("status")) is dict, "invalid native wait receipt")
                empty_timeout = receipt["timed_out"] and not receipt["status"]
                require(empty_timeout or (ref in receipt["status"] and len(receipt["status"]) == 1),
                        "wait receipt belongs to another child")
                state = "running" if empty_timeout else receipt["status"][ref]
                timed_out = receipt["timed_out"]
            answered = True
            if type(state) is dict and set(state) == {"completed"} and type(state["completed"]) is str:
                require(not timed_out, "terminal completion cannot be a wait timeout")
                status, terminal, output = "completed", True, state["completed"]
            elif type(state) is dict and set(state) == {"completed"} and state["completed"] is None:
                require(not timed_out, "terminal completion cannot be a wait timeout")
                status, terminal, output, answered = "invalid-output", True, "", False
            elif type(state) is dict and set(state) == {"errored"} and type(state["errored"]) is str:
                require(not timed_out, "terminal error cannot be a wait timeout")
                status, terminal, output = "failed", True, ""
            elif state in ("interrupted", "shutdown"):
                require(not timed_out, "terminal stop cannot be a wait timeout")
                status, terminal, output = "cancelled", True, ""
            elif state in ("pending_init", "running", "not_found"):
                status, terminal, output = "outcome-unknown", False, ""
            else:
                raise ContractError("unrecognized native terminal state")
            job = self._jobs()[attempt]
            if terminal and state == "shutdown" and attempt in self.result_terminals:
                # A result remains immutable when the child subsequently
                # shuts down. This is lifecycle evidence, not a new review.
                result = self._results()[attempt]
                require(result.observed.terminal_confirmed, "result was not terminal")
                return {"status":result.status, "reason":result.reason,
                        "verdict":result.review.verdict if result.review else None,
                        "terminal_confirmed":True, "lifecycle_status":"shutdown",
                        "remaining_seconds":max(0, job.deadline-review.clock()),
                        "summary":review.summary()}
            assessment = None
            if terminal and status == "completed" and attempt not in self.verifier_jobs:
                try:
                    output, assessment = self._completed_review(job, output)
                except (ContractError, TypeError, ValueError):
                    status, output = "invalid-output", ""
            terminal_fingerprint = digest(state) if terminal else None
            require(not terminal or attempt not in self.terminal_states
                    or self.terminal_states[attempt] == terminal_fingerprint,
                    "conflicting native terminal evidence")
            if attempt in self.verifier_jobs:
                if state in ("pending_init", "running"):
                    self.verifier_waiting.add(attempt)
                else:
                    self.verifier_waiting.discard(attempt)
            observed = HostOutcome(attempt, job.plan_sha256, job.target_sha256, status,
                                   self.observation_refs.get(attempt, ref),
                                   terminal, identity_evidence="request-bound" if status == "completed"
                                   and attempt in self.bindings else "unreported",
                                   review_json=output, answered=answered)
            result = self._submit(observed, recheck=assessment, observed_at=self._batch_observed_at)
            if terminal:
                self.terminal_states[attempt] = terminal_fingerprint
                if type(state) is dict and (set(state) == {"completed"} or set(state) == {"errored"}):
                    self.result_terminals.add(attempt)
            return {"status": result.status, "reason": result.reason,
                    "verdict": result.review.verdict if result.review else None,
                    "terminal_confirmed": result.observed.terminal_confirmed,
                    "remaining_seconds": max(0, job.deadline-review.clock()),
                    "summary": review.summary()}
        if op == "fix":
            require(len(review.task.targets) == 1, "fix requires one Git target")
            head = row.get("head")
            changed = row.get("changed_files")
            findings = row.get("finding_ids")
            require(type(head) is str and type(changed) is list and type(findings) is list
                    and all(type(x) is str for x in changed + findings), "invalid fix evidence")
            new_target = self.git.resolve(review.task.targets[0].repo, review.task.targets[0].base, head)
            task = replace(review.task, targets=(new_target,))
            require("efficient_recheck" not in row and "risk_basis" not in row,
                    "recheck lane is determined by origin, not a caller override")
            evidence = FixEvidence(tuple(changed), tuple(findings), row.get("regression_evidence"))
            prepared = self._prepare_correction_freeze(task)
            before = set(review.issued)
            job = review.start_fix(task, evidence)
            self._correction_freezes[task.fingerprint] = prepared
            # Every key of the delta runs in parallel: `issued` is the first lane, `issued_more` the others.
            now = review.clock()
            if job is None:  # Balanced R4: Fable is the rechecker, so no native lane runs (fable_handoff).
                return {"issued": None, "issued_more": [], "summary": review.summary()}
            more = [j for a, j in review.issued.items() if a not in before and j is not job]
            return {"issued": _issued(job, now),
                    "issued_more": [_issued(j, now) for j in more], "summary": review.summary()}
        if op == "wave2":
            require(set(row) == {"operation", "head", "changed_files", "finding_ids", "regression_evidence"},
                    "invalid wave-2 evidence")
            require(len(review.task.targets) == 1, "wave 2 requires one Git target")
            head, changed, findings = row["head"], row["changed_files"], row["finding_ids"]
            require(type(head) is str and type(changed) is list and type(findings) is list
                    and all(type(x) is str for x in changed + findings), "invalid wave-2 evidence")
            new_target = self.git.resolve(review.task.targets[0].repo, review.task.targets[0].base, head)
            task = replace(review.task, targets=(new_target,))
            prepared = self._prepare_correction_freeze(task)
            job = review.start_wave_two(task, FixEvidence(tuple(changed), tuple(findings), row["regression_evidence"]))
            self._correction_freezes[task.fingerprint] = prepared
            return {"issued": _issued(job, review.clock()), "summary": review.summary()}
        if op == "amend":
            require(set(row) == {"operation", "head", "changed_files", "regression_evidence"},
                    "invalid amendment evidence")
            require(len(review.task.targets) == 1, "amendment requires one Git target")
            head, changed = row["head"], row["changed_files"]
            require(type(head) is str and type(changed) is list and all(type(x) is str for x in changed),
                    "invalid amendment evidence")
            new_target = self.git.resolve(review.task.targets[0].repo, review.task.targets[0].base, head)
            task = replace(review.task, targets=(new_target,))
            prepared = self._prepare_correction_freeze(task)
            jobs = review.start_amendment(task, tuple(changed), row["regression_evidence"])
            self._correction_freezes[task.fingerprint] = prepared
            now = review.clock()
            return {"issued": [_issued(job, now) for job in jobs], "summary": review.summary()}
        if op == "host-step":
            # Fable is a Claude Code subagent that this Codex host cannot launch. A self-attested report from the
            # conductor would read as a second family's review, so no step is accepted: summary.fable_handoff
            # says what the merge still owes, to a Claude Code session (references/fable-code-review.md#codex-hosts).
            require(False, "a Codex host cannot launch or report the blind second review; a Claude Code session runs that step "
                           "(see summary.fable_handoff)")
        if op == "dispose":
            require("receipt" not in row, "closure does not consume project-task receipts")
            decision = review.dispose(row.get("finding_id"), row.get("action"),
                                      scope=row.get("scope"), rationale=row.get("rationale"),
                                      evidence=row.get("evidence"),
                                      expected_action=row.get("expected_action"),
                                      followup=row.get("followup"))
            return {"status": "disposed", "decision": decision, "summary": review.summary()}
        if op == "challenge":
            ids = row.get("finding_ids")
            require(type(ids) is list and all(type(x) is str for x in ids), "invalid challenge findings")
            job = review.start_challenge(tuple(ids), row.get("evidence"))
            return {"issued": _issued(job, review.clock()), "summary": review.summary()}
        if op == "triage":
            review.triage(row.get("finding_id"), row.get("disposition"),
                          canonical_finding_id=row.get("canonical_finding_id"))
            return {"status": "recorded", "summary": review.summary()}
        if op == "status":
            return {"summary": review.summary(report=True), "findings": review.findings(),
                    **({"native_lifecycle": self.cloud.lifecycle()} if self.cloud is not None else {})}
        if op == "close":
            require(not self.responses.pending and not self.response_failed, "complete original response evidence before close")
            require(not any(attempt not in self.verifier_done for attempt in self.verifier_jobs),
                    'cannot close while an issued verifier remains unresolved or unretired')
            if self.verifier_prepared is not None:
                batch, plan, report, _ = self.verifier_prepared
                self.verifier_prepared = None
                self._record_batch({**json.loads(batch.receipt_json), 'reason':'verifier-cancelled-before-issue'},
                                   plan, report, scoped=False)
            if self.verifier_batch_receipts and not self.verifier_finished:
                # Between batches: the remaining ones are never dispatched and stay with the host.
                self.verification = self._verifier_merged('verifier-cancelled-before-issue')
                self.verifier_finished = True
                self._verifier_metadata(self.verification, None, None)
            require(self.cloud is None or not self.cloud.intents,
                    "Cloud native retirement unobservable; retain original contexts and reservations")
            self.close_requested = True
            return {"summary": review.close()}
        raise ContractError("unknown host operation")


def serve(args, config: Config, policy: HostPolicy) -> int:
    require(args.harness and args.repo and len(args.repo) == len(args.base)
            and (not args.head or len(args.head) == len(args.repo))
            and args.risk is not None and args.intent and args.risk_basis,
            "host serve requires the same bounded target selectors as plan")
    session = Session(args, config, policy)
    fd = sys.stdin.fileno()
    saved_tty = termios.tcgetattr(fd) if sys.stdin.isatty() else None
    try:
        # Codex exec PTYs otherwise cap one canonical input line. Native final
        # reviews routinely exceed that cap; the review bytes stay in this pipe.
        # TCSANOW applies cbreak without discarding input already buffered by
        # the PTY, unlike the TCSAFLUSH default.
        if saved_tty is not None:
            tty.setcbreak(fd, termios.TCSANOW)
        # One-key post-setup notice so the calling driver never sends init to a
        # process whose PTY framing is not ready yet. This is a readiness frame,
        # not Session.command's `ready` (which issues reviewer requests). Cloud
        # keeps its own surface notice; the local host-native path uses
        # host_ready and must be independent of --cloud-ready.
        if getattr(args, "cloud_ready", False):
            sys.stdout.write(json.dumps({"cloud_ready": CLOUD_SURFACE}) + "\n")
        else:
            from .startup_observer import capture
            identity = capture()
            notice = {"host_ready": True}
            if identity is not None:
                notice["process_identity"] = identity
            sys.stdout.write(json.dumps(notice) + "\n")
        sys.stdout.flush()
        for raw in sys.stdin.buffer:
            row = None
            if len(raw) > MAX_LINE:
                response = {"error": "host-command-too-large"}
            else:
                try:
                    row = parse_json(raw.decode("utf-8"))
                    response = session.command(row)
                except (ContractError, OSError, ValueError, TypeError, UnicodeError) as exc:
                    response = {"error": str(exc) if isinstance(exc, ContractError) else "host-operation-failed"}
            response = session.wire_response(response)
            sys.stdout.write((wire(response) if session.response_protocol else
                              json.dumps(response, ensure_ascii=False, separators=(",", ":"))) + "\n")
            sys.stdout.flush()
            if session.startup_aborted or (session.close_requested and not session.responses.pending
                    and not session.response_failed and session.review is not None and session.review._closed):
                break
    finally:
        session.audit.release()
        if saved_tty is not None:
            termios.tcsetattr(fd, termios.TCSANOW, saved_tty)
    return 0
