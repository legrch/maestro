"""Host-native review coordination held ONLY in the current host's memory.

The caller dispatches returned requests with its actual native tools. No CLI,
RPC endpoint, credentials, hidden daemon, permission widening or provider retry
exists here. Serializing a summary does not make it an importable resume token.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import time
from typing import Callable
import uuid

from .core import Config, ContractError, Review, Target, Task, canonical, concluded_with_findings, digest, require, text
from .host_policy import HostPlan, HostPolicy, HostRequest, HostSupport, host_codex_mode, plan_host
from .telemetry import JSONLStore, default_store, review_run_summary, review_shape_telemetry, telemetry_event
from .closure import POLICY_REVISION, Disposition, assess, closes, disposition
from .stage_context import STAGE_CONTEXT_INSTRUCTIONS, STAGE_CONTEXT_VERSION, stage_context_prompt
from .review_ledger import COMPLETE, INSUFFICIENT, IN_FLIGHT, REWORK, UNKNOWN, ReviewLedger, repo_identity, review_key, state_for
from .git_target import Git
from .host_git import risk_sensitive_paths
from . import budget, recheck as recheck_policy, review_ladder, risk_policy
from .limits import NATIVE_RECORD_BYTES
from .runtime import RECHECK_UNCLEAR, REPEAT_MALFORMED, repeat_wave_condition, repeatable_invalid, wave_two_prompt
from .review_trigger import Trigger, effective_risk, filter_requests, plan_roles, telemetry as trigger_telemetry

RECHECK_SOURCE_RULES = (
    "For Git targets, bind every read to the literal repo path in targets or after.targets, including "
    "hidden path components. First verify git -C <exact repo> rev-parse --show-toplevel and "
    "rev-parse HEAD against the current target. Keep that root as workdir or use absolute paths; "
    "never reconstruct it or substitute another checkout. Before-target and historical evidence "
    "describe their original snapshot, not the current HEAD.\n"
    "This is source review, not CI or release acceptance. Host runs tests; your nonexecution "
    "is not a limitation. Missing source/contracts or an unverifiable material guarantee still "
    "require a limitation naming the missing evidence. There is no verdict field. Each finding has exactly "
    "id,severity,location,title,failure,type,scope,fix (fix: what to change and where; "
    "type: Bug, Security, Design, API, Data, Perf, Reliability, Tests, Infra or Style/Docs, one main type; "
    "scope: in-diff, adjacent or risk); the review has exactly coverage, findings and limitations. "
    "If the chosen design itself is wrong, report it as a P0 (P1 when a revert undoes the harm) whose fix gives the "
    "complete alternative design: what to build instead and how, enough to implement without another review. "
    "A P0 or P1 without a concrete fix is not a finding. The ids in review.findings number that review's own findings "
    "F1, F2, ... in order; the assigned findings of the prior review are named only in "
    "assessment.resolved_finding_ids. A limitation is {gap, blocks: true or false}; blocks is true only when "
    "the gap could hide a P0 or P1. `scope` is read against the original PR base, not against this fix: "
    "a defect the fix adds or leaves in place is in-diff or adjacent unless the original base already had it unchanged "
    "and the PR does not cause or amplify it (then risk, never P3). "
    "A newly noticed issue alone does not establish new risk surface: name the "
    "fix-caused invalidation of prior assumptions. Baseline issues are not automatically new "
    "risk; actual newly exposed or amplified risks still require expanded review.\n"
)

FAILURES = frozenset({"denied", "unavailable", "failed", "invalid-output", "timeout", "cancelled", "outcome-unknown"})
REASON = {"denied": "permission", "unavailable": "capability", "invalid-output": "protocol",
          "timeout": "timeout", "cancelled": "cancelled", "failed": "other", "outcome-unknown": "other"}


# No file-count limit (owner decision 2026-12-05). A path list that would not fit the native
# prompt bound is replaced by its count and digest; the reviewer enumerates the exact set from
# the before/after commits itself, so a large delta never turns into a hidden size limit.
# The inline threshold is a context-economy choice, not a limit: a longer list still reaches the
# reviewer, as its count and digest. It must stay well below the prompt bound it protects.
CHANGED_FILES_INLINE_BYTES = 256_000
NATIVE_PROMPT_BYTES = NATIVE_RECORD_BYTES


def changed_files_evidence(files: tuple[str, ...], *, compact=False):
    if not compact and len(canonical(list(files)).encode("utf-8")) <= CHANGED_FILES_INLINE_BYTES:
        return files
    # Enumerated exactly as host_git verifies it (NUL-delimited, renames as delete + add), and
    # hashed as core.digest does, so the reviewer can reproduce both the set and its digest.
    return {"count": len(files), "sha256_of_sorted_paths": digest(sorted(files)),
            "enumerate": "git diff --no-renames --name-only -z <before head> <after head> in each "
                         "target repository; the host already verified this exact set against Git",
            "digest_encoding": "sha256 of the sorted paths as a compact UTF-8 JSON array "
                               "(separators ',' and ':', non-ASCII kept as UTF-8)"}


def fit_native_prompt(build, files: tuple[str, ...]) -> str:
    """Build a delta prompt; if the inline path list is what overflows, pass it compactly."""
    prompt = build(changed_files_evidence(files))
    if len(prompt.encode("utf-8")) > NATIVE_PROMPT_BYTES:
        prompt = build(changed_files_evidence(files, compact=True))
    require(len(prompt.encode("utf-8")) <= NATIVE_PROMPT_BYTES, "delta evidence exceeds native output bound")
    return prompt


@dataclass(frozen=True)
class IssuedReview:
    attempt_id: str
    run_id: str
    plan_sha256: str
    target_sha256: str
    request: HostRequest
    deadline: float
    issued_at: float


@dataclass(frozen=True)
class HostOutcome:
    """Construct only from a real terminal tool result, never a model's claims.

    request-bound identity is allowed ONLY when the host proves it accepted and
    honoured explicit model/effort selectors. It never means prompt-only naming.
    """
    attempt_id: str
    plan_sha256: str
    target_sha256: str
    status: str
    native_ref: str
    terminal_confirmed: bool
    actual_model: str | None = None
    actual_effort: str | None = None
    identity_evidence: str = "unreported"
    review_json: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    # False when the native turn finished without any final answer (a null completion). No answer is an
    # unavailable reviewer, which blocks; an answer that cannot be read is the only thing that repeats a wave.
    answered: bool = True

    def __post_init__(self) -> None:
        require(self.status == "completed" or self.status in FAILURES, "unknown host outcome")
        require(type(self.terminal_confirmed) is bool, "invalid terminal evidence")
        require(self.identity_evidence in ("host-reported", "request-bound", "unreported"), "unknown identity evidence")
        text(self.native_ref, "native reference", 300)
        require(type(self.review_json) is str and len(self.review_json.encode("utf-8")) <= NATIVE_RECORD_BYTES, "invalid host output")
        for value in (self.actual_model, self.actual_effort):
            if value is not None:
                text(value, "actual runtime selection", 160)
        for number in (self.input_tokens, self.output_tokens):
            require(number is None or (type(number) is int and 0 <= number <= 10**12), "invalid reported usage")


@dataclass(frozen=True)
class FixEvidence:
    changed_files: tuple[str, ...]
    finding_ids: tuple[str, ...]
    regression_evidence: str
    classification: str = "narrow"


@dataclass(frozen=True)
class RecheckAssessment:
    resolved_finding_ids: tuple[str, ...]
    prior_coverage_applicable: bool
    new_risk_surface: bool


def parse_recheck(output: str) -> tuple[str, RecheckAssessment]:
    """One strict correction contract for host-native and native CLI checks."""
    from .core import parse_json
    value = parse_json(output)
    require(type(value) is dict and set(value) == {'review', 'assessment'}, 'recheck needs review and assessment')
    assessment = value['assessment']
    require(type(assessment) is dict and set(assessment) == set(RecheckAssessment.__dataclass_fields__),
            'invalid recheck assessment')
    require(type(assessment['resolved_finding_ids']) is list
            and all(type(x) is str for x in assessment['resolved_finding_ids']), 'invalid resolved findings')
    require(type(assessment['prior_coverage_applicable']) is bool and type(assessment['new_risk_surface']) is bool,
            'invalid recheck scope')
    require(type(value['review']) is dict, 'invalid recheck review')
    review_json = canonical(value['review'])
    Review.load(review_json, cap_risk=False)
    return review_json, RecheckAssessment(tuple(assessment['resolved_finding_ids']),
                                         assessment['prior_coverage_applicable'], assessment['new_risk_surface'])


@dataclass
class PendingFix:
    evidence: FixEvidence
    requests: tuple[HostRequest, ...]
    finding_ids: dict[str, tuple[str, ...]]
    carried_requests: tuple[str, ...]
    completed: dict[str, str]
    resolved: set[str]
    source_target_sha256: str
    # What each recheck lane resolved: a finding given to several lanes closes only if all of them resolve it.
    answers: dict[str, set] = field(default_factory=dict)
    # Roles of carried_requests that this batch stands for once every lane answered (wave 2 covers the plan).
    covers: tuple[str, ...] = ()


@dataclass(frozen=True)
class AcceptedOutcome:
    issued: IssuedReview
    observed: HostOutcome
    status: str
    review: Review | None
    reason: str


def admit_result(job: IssuedReview, outcome: HostOutcome, *, submitted: str,
                 previous: AcceptedOutcome | None, previous_digest: str | None,
                 native_refs: set[str], cancel_at: float | None, clock: Callable[[], float],
                 observed_at: float | None = None, has_recheck=False) -> tuple[str, str, float, bool]:
    """Pure shared admission; purpose-specific parsing/storage stays with its owner."""
    require(isinstance(outcome, HostOutcome), "expected host outcome")
    if previous is not None:
        if previous_digest == submitted:
            return previous.status, previous.reason, 0.0, True
        require(not previous.observed.terminal_confirmed and outcome.terminal_confirmed
                and outcome.native_ref == previous.observed.native_ref, "conflicting result replay")
    if not outcome.terminal_confirmed:
        require(not has_recheck, "recheck needs terminal evidence")
    require(outcome.plan_sha256 == job.plan_sha256 and outcome.target_sha256 == job.target_sha256,
            "host result belongs to another plan or target")
    require(outcome.native_ref not in native_refs or previous is not None,
            "one native result cannot fill multiple roles")
    now = clock()
    require(observed_at is None or (type(observed_at) in (int, float)
            and job.issued_at <= observed_at <= now), "invalid controller observation time")
    observed_at = now if observed_at is None else observed_at
    status, reason = outcome.status, REASON.get(outcome.status, "none")
    if not outcome.terminal_confirmed:
        status, reason = "outcome-unknown", "native-terminal-unconfirmed"
    elif cancel_at is not None:
        status = "timeout" if cancel_at >= job.deadline else "cancelled"
        reason = REASON[status]
    elif status in ("completed", "invalid-output") and observed_at > job.deadline:
        # The deadline decides first, whatever the bridge made of the answer: a past-deadline answer that could
        # not be parsed is as late as one that could (never an "unclear answer" that repeats the wave).
        status, reason = "timeout", "late-native-result"
    elif status == "completed":
        route = job.request.route
        require(route is not None, "result for a missing route")
        if outcome.identity_evidence == "unreported":
            status, reason = "invalid-output", "native-selection-unverified"
        elif route.requires_resolved_model and not outcome.actual_model:
            status, reason = "invalid-output", "native-selection-missing"
        elif ((outcome.actual_model is not None and not route.matches_model(outcome.actual_model))
              or (outcome.actual_effort is not None and outcome.actual_effort != route.effort)):
            status, reason = "invalid-output", "native-selection-mismatch"
        elif outcome.identity_evidence == "host-reported" and (outcome.actual_model is None or outcome.actual_effort is None):
            status, reason = "invalid-output", "native-selection-missing"
    return status, reason, observed_at, False


class HostReview:
    """One fresh run, parallel cheap wave, guarded delta rechecks, no disk resume.

    Permission refusals are terminal for this run. start_fix is not available to
    retry a denied/unknown outcome. It handles actual review findings only.
    """
    def __init__(self, config: Config, policy: HostPolicy, task: Task, harness: str, *,
                 support: HostSupport, verify_target: Callable[[Task], None],
                 verify_transition: Callable[[Task, Task, tuple[str, ...]], None],
                 self_checks_passed: bool, store: JSONLStore | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 unavailable: tuple[str, ...] = (), temporary_lenses: dict[str, str] | None = None,
                 stage_context_fits: Callable[[IssuedReview], bool] | None = None,
                 request_transport: Callable | None = None,
                 transport_fits: Callable[[tuple[IssuedReview, ...]], bool] | None = None,
                 ledger: ReviewLedger | None = None,
                 merge_guard: Callable[[Task], object] | None = None,
                 repo_identity: Callable[[str], str] = repo_identity,
                 trigger: Trigger | None = None, repo: str | None = None,
                 freeze: dict | None = None,
                 freeze_verify: Callable[[], None] | None = None,
                 paged_responses: bool = False, claude_mode: str | None = None, codex_mode: str | None = None,
                 verify_descent: Callable[[Task], None] | None = None, with_fable: bool = False):
        require(claude_mode is None or claude_mode in risk_policy.MODES, "unknown-review-mode")
        require(codex_mode is None or codex_mode in risk_policy.MODES, "unknown-review-mode")
        require(type(self_checks_passed) is bool, "host checks need explicit evidence")
        # True when the bridge pages any response larger than one 12000-byte frame, so a prompt is
        # no longer limited to what one inline frame can carry (control_response.py).
        require(type(paged_responses) is bool, "paged_responses must be a boolean")
        self.paged_responses = paged_responses
        if trigger is not None:
            task = replace(task, risk=effective_risk(trigger, task.risk))
        require(isinstance(support, HostSupport), "observed host capability evidence required")
        self.config, self.policy, self.task, self.harness, self.support = config, policy, task, harness, support
        self.verify_target, self.verify_transition, self.clock = verify_target, verify_transition, clock
        self.verify_descent = verify_descent  # the one proof that a moved head is the author's fix
        self.unavailable, self.temporary_lenses = unavailable, dict(temporary_lenses or {})
        self.stage_context_fits = stage_context_fits
        self.request_transport, self.transport_fits = request_transport, transport_fits
        # Both review modes are frozen for the run together, before the plan, from one read of the review settings
        # (budget.freeze_modes, the snapshot the stateless route uses): a change of the settings during planning can
        # never pair a Claude mode with a Codex mode the owner did not set. Lean Codex swaps the R3 and R4 Frontier for Strong.
        snapshot = None
        if ((claude_mode is None and task.risk >= risk_policy.MODES_FROM_RISK)
                or (codex_mode is None and task.risk >= risk_policy.FRONTIER_FROM_RISK)):
            snapshot = budget.freeze_modes(task.risk)
        self._claude_mode = claude_mode if claude_mode is not None else (snapshot or {}).get("claude_mode")
        self._codex_mode = codex_mode if codex_mode is not None else (snapshot or {}).get("codex_mode")
        self._mode_source = ("given at run start" if claude_mode is not None else
                             snapshot["source"] if snapshot and self._claude_mode is not None else f"not read (risk below {risk_policy.MODES_FROM_RISK})")
        self._codex_source = ("given at run start" if codex_mode is not None else
                              snapshot["source"] if snapshot and self._codex_mode is not None else f"not read (risk below {risk_policy.FRONTIER_FROM_RISK})")
        # The Codex mode swaps a Codex Frontier only: a Claude or disabled Frontier keeps its role, so lean freezes as
        # balanced there (and a disabled one blocks the plan) rather than swapped for Strong.
        if self._codex_mode == "lean":
            self._codex_mode = host_codex_mode(config, policy, harness, "lean")
        warning = (snapshot or {}).get("warning")
        self._mode_warning = warning if claude_mode is None else None
        self._codex_warning = warning if codex_mode is None else None
        self.plan = plan_host(config, policy, task, harness, support=support, unavailable=unavailable,
                              temporary_lenses=self.temporary_lenses,
                              roles=None if trigger is None else plan_roles(trigger, task.risk),
                              codex_mode=self.codex_mode())
        self._trigger = trigger
        self._with_fable = with_fable
        # The risk policy is read once, with the mode: summary(), close() and the recheck lanes never reload it from
        # disk. An unreadable policy fails closed (the gate stays pending and Fable is owed).
        try:
            self._risk_policy: dict | None = review_ladder.resolve(risk_policy.load(), harness)
        except (OSError, ValueError, KeyError, TypeError, ContractError):
            self._risk_policy = None
        self._repo = repo
        self._freeze_verify = freeze_verify
        if trigger is not None and trigger.phase == "checkpoint":
            self.plan = replace(self.plan, requests=filter_requests(trigger, self.plan.requests))
        self.store = store
        self.started_at = clock()
        self.issued: dict[str, IssuedReview] = {}
        self.results: dict[str, AcceptedOutcome] = {}
        # Source-scope evidence only; every finding is still assessed separately.
        self.covered: set[str] = set()
        self._submitted: dict[str, str] = {}
        self._native_refs: set[str] = set()
        self._warnings: set[str] = set()
        self._dispatch_times: dict[str, float] = {}
        self._cancel_times: dict[str, float] = {}
        self._expected_events = self._written_events = self._disabled_events = 0
        self._setup_status = "unavailable"
        if self.store is None:
            try:
                self.store = default_store(policy.data()["telemetry"])
            except Exception:
                self._warnings.add("telemetry-unavailable")
        self._blocked = None if self_checks_passed else "host-checks-missing"
        self._terminal_logged = False
        self._closed = False
        self._closed_status: str | None = None
        self._closed_reason: str | None = None
        self._pending_fix: PendingFix | None = None
        self._repeat_wave: str | None = None
        self._repeat_condition: str | None = None  # Which part of rule 3 fired (`repeat_wave_condition`).
        self._rechecks: set[str] = set()  # attempt ids of finished rechecks, for the run-finished audit counts
        self._repeat_waves = 0
        # Fable is a Claude Code subagent that a Codex host cannot launch (fable-code-review.md#codex-hosts):
        # it is never a lane of this run. summary()["fable_handoff"] states what the merge still owes it.
        self._risk_paths: set[str] = set()
        self._wave_two = False
        self._fable_deltas: list[dict] = []  # Deltas handed to Fable as the tier rechecker (balanced R4).
        self._wave_two_ids: tuple[str, ...] = ()  # the findings `wave2` handed to the wave-2 Frontier
        self._fix_rounds: dict[str, int] = {}
        self._coverage_chain: list[dict] = []
        self._decisions: dict[str, Disposition] = {}
        self._decision_targets: dict[str, str] = {}
        self._resolved_findings: set[str] = set()
        # Findings the host fixed at a balanced R4 delta: the native gate no longer blocks on them, but no
        # independent check has resolved them. They stay here until a Fable delta result clears them (outside this run).
        self._awaiting_fable: dict[str, dict] = {}
        self._pending_challenge: tuple[tuple[str, ...], HostRequest] | None = None
        self._challenge_rounds: dict[str, int] = {}
        self._aliases: dict[str, dict[str, str]] = {}
        self._closure_rounds = 0
        self._current_heads: dict[str, str] = {}  # verified at close: the head the merge is on
        self._target_moved = False  # the head moved after the review (fixes): `critic.py close` reads the delta
        self._delta_checks: set[str] = set()  # attempts of the one P0 delta check: advice, its gaps never gate
        self._p0_checks = 0  # the one delta check a P0 fix gets; nothing else goes back to a reviewer
        self._advised: set[str] = set()  # original P0s the delta check did not confirm: the host fixes them again
        self._followup_ok: set[str] = set()  # of those (and the check's own P0s), the ones a verified `followup` fixed
        # What `critic.py close` reads from this run: the reviewed targets, and the one P0 delta check (its assignment,
        # then its answer). The host adds only decisions keyed by finding id.
        self._reviewed_targets = [{"repo": t.repo, "base": t.base, "head": t.head}
                                  for t in task.targets if isinstance(t, Target)]
        self._p0_check: dict | None = None
        # The target an amendment or an adjudication read, by request id: provenance for `critic.py close`.
        self._request_targets: dict[str, dict] = {}
        self._recheck_serial = 0
        # Dedup state for this live controller only; never persisted or resumed.
        self.ledger = ledger if ledger is not None else ReviewLedger()
        self._identity_cache: dict[str, str] = {}
        self._repo_identity = repo_identity
        self._key_scope: dict[str, object] = {}
        self._amendment_requests: set[str] = set()
        self._amendments = 0
        self._owned_keys: dict[str, str] = {}
        self._joined: dict[str, str] = {}
        self._dedup_hits: list[dict] = []
        self._reused_findings: dict[str, list] = {}
        self._skipped = None
        from .provenance import run_provenance
        if hasattr(self.store, "maintain"):
            try:
                maintenance = self.store.maintain()
                if maintenance not in ("maintained", "not-due", "disabled"):
                    self._warnings.add(maintenance)
            except Exception:
                self._warnings.add("retention-failed")
        try:
            provenance = run_provenance(self.plan.model_registry_sha256)
        except Exception:
            provenance = {}
            self._warnings.add("provenance-unavailable")
        preset = self.config.preset.telemetry() if self.config.preset is not None else {}
        review_mode = {}
        settings = getattr(self.config, "settings", None)
        if settings is not None and settings.data().get("preset"):
            review_mode = {"review_mode": settings.data()["preset"]}
        # The modes are frozen here, before the first event, so the audit reads what the run actually used.
        claude_now = self.mode() if self.task.risk >= risk_policy.MODES_FROM_RISK else self._claude_mode
        codex_now = self.codex_mode() if self.task.risk >= risk_policy.FRONTIER_FROM_RISK else self._codex_mode
        cadence = budget.cadence_fields(self._risk_policy, risk=self.task.risk, profile=self.task.profile,
                                        roles=[r.role for r in self.plan.requests], claude_mode=claude_now,
                                        codex_mode=codex_now,
                                        checkpoint=trigger is not None and trigger.phase == "checkpoint",
                                        requested=self._with_fable)
        self._emit("run-started", **provenance, **preset, **review_mode, **cadence,
                   **(trigger_telemetry(trigger) if trigger is not None else {}),
                   **({"repo": repo} if repo is not None else {}),
                   **({"freeze": freeze} if freeze is not None else {}),
                   status="running" if self_checks_passed else "blocked")
        if merge_guard is not None and self_checks_passed:
            try:
                self._skipped = merge_guard(task)
            except Exception:
                self._skipped = None
                self._warnings.add("merge-guard-unavailable")
            if self._skipped is not None:
                # No model call at all: every planned request is an avoided review.
                for request in self.plan.requests:
                    self._record_dedup(request, self._skipped.reason)

    def _emit(self, event: str, **fields) -> None:
        self._expected_events += 1
        if self.store is None:
            return
        try:
            row = telemetry_event(event, run_id=self.plan.run_id, harness=self.harness,
                                  config_sha256=self.config.sha256, policy_sha256=self.policy.sha256,
                                  plan_sha256=self.plan.fingerprint, target_sha256=self.task.fingerprint,
                                  risk=self.task.risk, **fields)
            status = self.store.append(row)
            if event == "run-started":
                self._setup_status = status
            self._written_events += status in ("written", "retention-failed")
            self._disabled_events += status == "disabled"
            if status not in ("written", "disabled"):
                self._warnings.add(status)
        except Exception:
            self._warnings.add("telemetry-unavailable")

    def dispatched(self, attempt_id: str) -> None:
        """Acknowledgement observed by the bridge, never provider start time."""
        require(attempt_id in self.issued, "unknown dispatch attempt")
        if attempt_id not in self._dispatch_times:
            self._dispatch_times[attempt_id] = self.clock()
            job = self.issued[attempt_id]
            self._emit("attempt-dispatched", attempt_id=attempt_id,
                       issue_to_dispatch_ms=max(0, round((self._dispatch_times[attempt_id]-job.issued_at)*1000)),
                       status="running")

    def cancel_requested(self, attempt_id: str) -> None:
        """A stop request freezes acceptance but supplies no terminal evidence."""
        require(attempt_id in self.issued, "unknown cancellation attempt")
        if attempt_id in self._cancel_times:
            return
        require(attempt_id not in self.results or not self.results[attempt_id].observed.terminal_confirmed,
                "cannot cancel a terminal attempt")
        self._cancel_times[attempt_id] = self.clock()
        self._emit("attempt-cancel-requested", attempt_id=attempt_id, status="running")

    # ---- review dedup (one live controller; never a persistent database) ----
    def _identity(self, repo: str) -> str:
        if repo not in self._identity_cache:
            self._identity_cache[repo] = self._repo_identity(repo)
        return self._identity_cache[repo]

    def _request_key(self, request: HostRequest) -> str:
        """Key of the frozen assignment, before per-issuance context enrichment."""
        kind = "amendment" if request.id in self._amendment_requests else self._assessment_kind(request.id)
        route = request.route
        return review_key(task=self.task, role=request.role, lenses=request.lenses, assessment_kind=kind,
                          model=route.model if route else None, effort=route.effort if route else None,
                          template_sha256=request.template_sha256,
                          policy_revision=digest({"closure": POLICY_REVISION, "policy": self.policy.sha256,
                                                  "config": self.config.sha256}),
                          assessment_scope=self._key_scope.get(request.id), identity=self._identity)

    def _record_dedup(self, request: HostRequest, reason: str) -> None:
        self._dedup_hits.append({"request_id": request.id, "role": request.role, "reason": reason})
        route = request.route
        review_run_summary(self.store, route, role=request.role, harness=self.harness, risk=self.task.risk,
                           requested_effort=route.effort if route else None, status="skipped", dedup=reason,
                           phase=(self._trigger.phase if self._trigger is not None else None),
                           assessment_kind=self._assessment_kind(request.id), repo=self._repo)

    def _admit(self, request: HostRequest, attempt: str) -> bool:
        """Single flight: True only for the one owner allowed to call a model."""
        key = self._request_key(request)
        claim = self.ledger.claim(key, attempt)
        if claim.action == "dispatch":
            self._owned_keys[attempt] = key
            return True
        self._record_dedup(request, claim.reason)
        if claim.action == "join":
            self._joined[request.id] = key
        else:
            self._apply_entry(request.id, claim.entry)
        return False

    def _held(self, candidates) -> bool:
        """Before issuing anything: an UNKNOWN/INSUFFICIENT key blocks the whole wave."""
        for request in candidates:
            if any(job.request.id == request.id for job in self.issued.values()):
                continue
            entry = self.ledger.get(self._request_key(request))
            if entry is not None and entry.state in (UNKNOWN, INSUFFICIENT):
                self._record_dedup(request, "held-unknown" if entry.state == UNKNOWN else "held-insufficient")
                self._apply_entry(request.id, entry)
                return True
        return False

    def _release(self, attempt: str) -> None:
        key = self._owned_keys.pop(attempt, None)
        if key is not None:
            self.ledger.settle(key, attempt, None)

    def _apply_entry(self, request_id: str, entry) -> None:
        """Project another owner's settled outcome. Never upgrades to ACCEPT."""
        if entry.state == COMPLETE:
            self.covered.add(request_id)
        elif entry.state == REWORK:
            if entry.owner not in self.results:
                self._reused_findings[request_id] = [dict(f) for f in entry.findings]
        elif entry.state == UNKNOWN:
            self._blocked = self._blocked or "dedup-unknown-needs-reconciliation"
        elif entry.state == INSUFFICIENT:
            self._blocked = self._blocked or "dedup-insufficient-evidence"

    def _resolve_joined(self) -> None:
        for request_id, key in list(self._joined.items()):
            entry = self.ledger.get(key)
            if entry is None:
                # The owner failed definitively and released the key: this run
                # has no evidence for the request. Fail closed, no silent rerun.
                del self._joined[request_id]
                self._blocked = self._blocked or "dedup-owner-failed"
            elif entry.state != IN_FLIGHT:
                del self._joined[request_id]
                self._apply_entry(request_id, entry)

    def _settle(self, attempt: str, status: str, terminal: bool, review) -> None:
        key = self._owned_keys.get(attempt)
        if key is None:
            return
        state = state_for(status, terminal, review)
        self.ledger.settle(key, attempt, state, findings=tuple(review.findings) if review else (),
                           verdict=review.verdict if review else None, review=review)
        if state is None:
            del self._owned_keys[attempt]

    def _active(self) -> list[IssuedReview]:
        return [job for ident, job in self.issued.items() if ident not in self.results
                or not self.results[ident].observed.terminal_confirmed]

    def _failure(self) -> str | None:
        if self._blocked:
            return self._blocked
        for result in self.results.values():
            if result.observed.terminal_confirmed and result.status != "completed":
                if (self._repeat_wave and self._repeatable(result)
                        and result.issued.request.id.startswith(("recheck:", "challenge:"))):
                    continue  # An unreadable recheck answer repeats the wave; it is not a lost reviewer.
                return result.reason
        return None

    @staticmethod
    def _repeatable(result: AcceptedOutcome) -> bool:
        """Rule 3 with the stateless classifier (runtime.repeatable_invalid): only a completed answer that could
        not be read (review or assessment) repeats the wave. A wrong or unreported model, or no answer, blocks."""
        phase = "model-validation" if str(result.reason).startswith("native-selection") else "review-validation"
        return result.status == "invalid-output" and result.observed.answered and repeatable_invalid(f"phase={phase};reason={result.reason}")

    def codex_mode(self) -> str:
        """The Codex review mode, frozen at construction with the Claude mode (see `__init__`). Below R3 it is not
        read, and unusable review settings froze balanced: never a silent cheaper budget."""
        return self._codex_mode or "balanced"

    def mode(self) -> str:
        """The Claude review mode, frozen at construction with the Codex mode. Below R3 it is not read (and Fable is owed only from R4), and
        unusable review settings froze balanced: never a silent cheaper budget."""
        return self._claude_mode or "balanced"

    def _frontier_skipped(self) -> dict:
        """Say plainly when the lean Codex mode took the Frontier out of an R3 or R4 review (and Fable with it at R4)."""
        if not budget.frontier_skipped(self.task.risk, self.codex_mode()):
            return {}
        if self._trigger is not None and self._trigger.phase == "checkpoint":
            return {}  # A checkpoint plans one cheap review whichever mode is set: no tier reviewer was swapped.
        planned = {request.role for request in self.plan.requests}
        # Word the note from the plan: Strong is named only where this plan actually runs it.
        note = (budget.lean_note(self.task.risk, not self._fable_required()) if "strong" in planned
                else budget.NOTE_CODEX_LEAN_UNPLANNED.format(risk=self.task.risk))
        return {"frontier_skipped": "codex-lean", "review_note": note}

    def _owed_reason(self) -> str | None:
        """A review-complete whose Fable step is still owed must not read as a complete gate to status+reason."""
        return "native-gate-closed-fable-owed" if self.status() == "review-complete" and self._fable_required() else None

    def _fable_handoff(self) -> dict:
        """What the merge still owes Fable, from risk, the frozen mode and the checkpoint flag only.

        A Codex host cannot launch Fable (fable-code-review.md#codex-hosts), so it is never a lane of this run and
        `review-complete` means only that the native gate closed. The record is derived, never from whether a
        native review was issued, reused or joined, so no dedup path can drop it.
        """
        risk = self.task.risk
        checkpoint = self._trigger is not None and self._trigger.phase == "checkpoint"
        mode = self.mode()
        required = self._fable_required()
        if checkpoint:
            reason = "checkpoint: L0 plus at most one cheap review, the blind second review is never required"
        elif self._with_fable:
            reason = "owner requested the blind second review of these heads"
        elif risk < 4:
            reason = "risk below R4: no automatic blind second review"
        elif not required:
            reason = f"Claude mode {mode} at R{risk}: blind second review not required"
        else:
            reason = (f"Claude mode {mode} at R{risk}: a Claude Code session owes the blind second review of these heads "
                      "and, for a P0 that it found, its delta check (`critic.py close`), before merge")
        binding = dict(zip(("route", "effort"), risk_policy.BLIND_REVIEW_BINDING))
        if self._risk_policy is not None:
            configured = self._risk_policy["review_ladder"]["fable"]
            binding = {key: configured[key] for key in binding}
        return {"required": required, "claude_mode": mode, "risk": risk, "reason": reason,
                "binding": binding,
                "delta_rechecks": [dict(row) for row in self._fable_deltas],
                "target_sha256": self.task.fingerprint,
                # After a verified fix the review's own head is stale: name the head the merge is on.
                "heads": [{"repo": t.repo, "base": t.base,
                           "head": self._current_heads.get(t.repo, t.head) if self._target_moved else t.head}
                          for t in self.task.targets if isinstance(t, Target)]}

    def _fable_required(self) -> bool:
        return budget.fable_obligation(self._risk_policy, risk=self.task.risk, claude_mode=self.mode(),
                                       checkpoint=self._trigger is not None and self._trigger.phase == "checkpoint",
                                       requested=self._with_fable)

    def ready(self, *, max_issue: int | None = None) -> tuple[IssuedReview, ...]:
        """Reserve each request once. Host dispatch failure must be submitted too."""
        return self._ready(max_issue=max_issue)

    def _ready(self, *, max_issue: int | None = None) -> tuple[IssuedReview, ...]:
        if self._skipped is not None or self._closed or self._repeat_wave:
            return ()
        if not self.issued:
            self.mode()  # Freeze the Claude review mode at wave start.
        self._resolve_joined()
        if self._failure():
            return ()
        if self._pending_fix:
            candidates = self._pending_fix.requests
        elif self._pending_challenge:
            candidates = (self._pending_challenge[1],)
        else:
            # A recheck or amendment lane shares its role's wave index, but it is not a wave of the plan: its open
            # P0/P1 holds back every LATER wave (the R4 wave 2 runs only through the wave2 operation).
            stopped = [r.issued.request.wave if self._assessment_kind(r.issued.request.id) == "initial" else 0
                       for r in self.results.values() if self._assessment(r) in ("rework", "missing-evidence")]
            if self._reused_findings:
                return ()
            pending = [r for r in self.plan.requests if r.id not in self._satisfied()]
            if not pending:
                return ()
            first = min(r.wave for r in pending)
            # A finding never stops the rest of its own wave; only a LATER wave waits for the host's fix.
            if stopped and first > min(stopped):
                return ()
            candidates = tuple(r for r in pending if r.wave == first and r.id not in self._joined)
        slots = self.plan.max_parallel - len(self._active())
        if max_issue is not None:
            require(type(max_issue) is int and 0 < max_issue <= self.plan.max_parallel,
                    "invalid issuance bound")
            slots = min(slots, max_issue)
        jobs = []
        try:
            self.verify_target(self.task)
        except Exception:
            self._blocked = "target-changed"
            return ()
        if (self._freeze_verify is not None
                and any(r.role in ("strong", "frontier")
                        and self._assessment_kind(r.id) == "initial" for r in candidates)):
            try:
                self._freeze_verify()
            except Exception:
                self._blocked = "target-drift"
                return ()
        if self._held(candidates):
            return ()
        if self.request_transport is not None:
            # The transport method stays byte-identical (portable audit). Dedup
            # is applied around it: hits are removed before preparation and
            # each actually issued job then owns its review key.
            remaining = []
            for request in candidates:
                if any(job.request.id == request.id for job in self.issued.values()):
                    continue
                entry = self.ledger.get(self._request_key(request))
                if entry is None:
                    remaining.append(request)
                    continue
                self._admit(request, str(uuid.uuid4()))
            if self._failure():
                return ()
            jobs = self._ready_transported(tuple(remaining), slots) if remaining else ()
            planned = {request.id: request for request in remaining}
            for job in jobs:
                require(self._admit(planned[job.request.id], job.attempt_id), "review key changed during issuance")
            if not jobs and len(remaining) < len(candidates) and not self._failure():
                return self.ready(max_issue=max_issue)
            return jobs
        deduplicated = False
        for request in candidates:
            if slots <= 0:
                break
            if any(job.request.id == request.id for job in self.issued.values()):
                continue
            planned = request
            if request.blocked_reason or request.route is None:
                self._blocked = request.blocked_reason or "route-unavailable"
                break
            original_request = self._with_stage_admission(request)
            request = original_request
            request = self._with_prior_stage_context(request)
            attempt = str(uuid.uuid4())
            issued_at = self.clock()
            job = IssuedReview(attempt, self.plan.run_id, self.plan.fingerprint, self.task.fingerprint,
                               request, issued_at + request.route.timeout_seconds, issued_at)
            self.issued[attempt] = job
            # The bridge measures its complete prospective response, including
            # dispositions and coverage metadata, before any dispatch or event.
            if (request is not original_request and self.stage_context_fits is not None
                    and not self.stage_context_fits(job)):
                request = original_request
                job = replace(job, request=request)
                self.issued[attempt] = job
            if (request.role in ("strong", "frontier") and self._assessment_kind(request.id) == "initial"
                    and self.stage_context_fits is not None
                    and not self.stage_context_fits(job)):
                del self.issued[attempt]
                self._blocked = "stage-admission-too-large"
                break
            if not self._admit(planned, attempt):
                del self.issued[attempt]
                deduplicated = True
                continue
            jobs.append(job)
            slots -= 1
            self._emit("attempt-started", attempt_id=attempt, role=request.role,
                       route=request.route.id, execution=request.execution,
                       requested_model=request.route.model, requested_effort=request.route.effort,
                       wave=request.wave, lenses=list(request.lenses), prompt_sha256=request.prompt_sha256,
                       template_sha256=request.template_sha256,
                       assessment_kind=self._assessment_kind(request.id),
                       timeout_seconds=request.route.timeout_seconds,
                       route_timeout_seconds=request.route_timeout_seconds,
                       role_timeout_seconds=request.role_timeout_seconds,
                       timeout_source=self._timeout_source(request),
                       status="running")
        if deduplicated and not jobs and not self._failure():
            # Reused coverage may unlock the next wave without any model call.
            return self.ready(max_issue=max_issue)
        return tuple(jobs)

    def _timeout_source(self, request) -> str:
        """Which rule set the issued timeout: an explicit task budget, a learned ceiling, or the static cap."""
        profile = self.policy.data()["profiles"][self.harness]
        if profile.get("task_timeout_seconds", {}).get(request.role) is not None:
            return "task"
        configured = next((r.timeout_seconds for r in self.config.routes if r.id == request.route.id), None)
        static = min(configured, profile["role_timeout_seconds"][request.role]) if configured is not None else None
        return "history" if static is not None and request.route.timeout_seconds > static else "static"

    def _ready_transported(self, candidates, slots: int) -> tuple[IssuedReview, ...]:
        """Materialize a bounded wave before deadlines; never import old state.

        Packet I/O is admission, not reviewer execution. If any preparation or
        response-bound check fails, no request is emitted or dispatched.
        """
        prepared = []
        try:
            for original in candidates:
                if len(prepared) >= slots:
                    break
                if any(job.request.id == original.id for job in self.issued.values()):
                    continue
                if original.blocked_reason or original.route is None:
                    self._blocked = original.blocked_reason or "route-unavailable"
                    return ()
                logical = self._with_prior_stage_context(self._with_stage_admission(original))
                attempt = str(uuid.uuid4())
                request = self.request_transport(logical, attempt, self.plan, self.task)
                require(isinstance(request, HostRequest) and type(request.prompt) is str
                        and len(request.prompt.encode("utf-8")) <= 8000
                        and request.prompt_sha256 == digest(request.prompt), "invalid request transport")
                require(replace(request, prompt=logical.prompt, prompt_sha256=logical.prompt_sha256,
                                template_sha256=logical.template_sha256) == logical,
                        "transport changed the review assignment")
                prepared.append((attempt, request))
            if not prepared:
                return ()
        except Exception:
            self._blocked = "request-transport-unavailable"
            return ()
        try:
            self.verify_target(self.task)
        except Exception:
            self._blocked = "target-changed"
            return ()
        issued_at = self.clock()
        jobs = tuple(IssuedReview(attempt, self.plan.run_id, self.plan.fingerprint, self.task.fingerprint,
                                  request, issued_at + request.route.timeout_seconds, issued_at)
                     for attempt, request in prepared)
        self.issued.update({job.attempt_id: job for job in jobs})
        try:
            require(self.transport_fits is not None and self.transport_fits(jobs),
                    "transport response exceeds bound")
        except Exception:
            for job in jobs:
                del self.issued[job.attempt_id]
            self._blocked = "request-transport-response-too-large"
            return ()
        for job in jobs:
            request, route = job.request, job.request.route
            self._emit("attempt-started", attempt_id=job.attempt_id, role=request.role,
                       route=route.id, execution=request.execution,
                       requested_model=route.model, requested_effort=route.effort,
                       wave=request.wave, lenses=list(request.lenses), prompt_sha256=request.prompt_sha256,
                       template_sha256=request.template_sha256,
                       assessment_kind=self._assessment_kind(request.id),
                       timeout_seconds=route.timeout_seconds,
                       route_timeout_seconds=request.route_timeout_seconds,
                       role_timeout_seconds=request.role_timeout_seconds, status="running")
        return jobs

    def submit(self, outcome: HostOutcome, *, recheck: RecheckAssessment | None = None,
               observed_at: float | None = None) -> AcceptedOutcome:
        require(isinstance(outcome, HostOutcome), "expected host outcome")
        require(outcome.attempt_id in self.issued, "unknown or unissued review")
        submitted = digest({"outcome": asdict(outcome), "recheck": asdict(recheck) if recheck else None})
        previous = self.results.get(outcome.attempt_id)
        job = self.issued[outcome.attempt_id]
        status, reason, observed_at, replay = admit_result(job, outcome, submitted=submitted,
            previous=previous, previous_digest=self._submitted.get(outcome.attempt_id),
            native_refs=self._native_refs, cancel_at=self._cancel_times.get(outcome.attempt_id),
            clock=self.clock, observed_at=observed_at, has_recheck=recheck is not None)
        if replay:
            return previous
        review = None
        if status == 'completed':
            try:
                review = Review.load(outcome.review_json, cap_risk=recheck is None)
            except ContractError:
                status, reason = "invalid-output", "review-contract"
        try:
            self.verify_target(self.task)
        except Exception:
            self._blocked = "target-changed"
        result = AcceptedOutcome(job, outcome, status, review, reason)
        self._submitted[outcome.attempt_id] = submitted
        self._native_refs.add(outcome.native_ref)
        self.results[outcome.attempt_id] = result
        self._settle(outcome.attempt_id, status, outcome.terminal_confirmed, review)
        counts = {s: sum(f["severity"] == s for f in review.findings) if review else 0 for s in ("P0", "P1", "P2", "P3")}
        route = job.request.route
        self._emit("attempt-finished", attempt_id=job.attempt_id, role=job.request.role,
                   route=route.id, execution=job.request.execution, wave=job.request.wave,
                   requested_model=route.model, requested_effort=route.effort,
                   actual_model=outcome.actual_model if outcome.actual_model is not None
                   and route.matches_model(outcome.actual_model) else None,
                   actual_effort=outcome.actual_effort if outcome.actual_effort == route.effort else None,
                   identity_evidence=outcome.identity_evidence, status=status, reason=REASON.get(status, "none"),
                   verdict=review.verdict if review else None, severity_counts=counts,
                   **review_shape_telemetry(review),
                   limitations_count=len(review.limitations) if review else 0,
                   duration_ms=max(0, round((observed_at - job.issued_at)*1000)),
                   issue_to_dispatch_ms=max(0, round((self._dispatch_times[job.attempt_id]-job.issued_at)*1000))
                   if job.attempt_id in self._dispatch_times else None,
                   dispatch_to_observation_ms=max(0, round((observed_at-self._dispatch_times[job.attempt_id])*1000))
                   if job.attempt_id in self._dispatch_times else None,
                   drain_ms=max(0, round((observed_at-self._cancel_times[job.attempt_id])*1000))
                   if outcome.terminal_confirmed and job.attempt_id in self._cancel_times else None,
                   model_duration_ms=None, timeout_seconds=route.timeout_seconds,
                   route_timeout_seconds=job.request.route_timeout_seconds,
                   role_timeout_seconds=job.request.role_timeout_seconds,
                   input_tokens=outcome.input_tokens, output_tokens=outcome.output_tokens,
                   prompt_sha256=job.request.prompt_sha256, template_sha256=job.request.template_sha256,
                   assessment_kind=self._assessment_kind(job.request.id),
                   lenses=list(job.request.lenses))
        if self._assessment_kind(job.request.id) == "initial":
            # Unified per-model statistics; rechecks would double-count findings.
            review_run_summary(self.store, route, role=job.request.role, harness=self.harness,
                               risk=self.task.risk, requested_effort=route.effort,
                               phase=(self._trigger.phase if self._trigger is not None else None),
                               actual_model=outcome.actual_model if outcome.actual_model is not None
                               and route.matches_model(outcome.actual_model) else None,
                               status=status, verdict=review.verdict if review else None,
                               severity_counts=counts if review else None,
                               duration_ms=max(0, round((observed_at - job.issued_at)*1000)),
                               input_tokens=outcome.input_tokens, output_tokens=outcome.output_tokens,
                               repo=self._repo)
        if self._blocked:
            self._finish_event()
            return result
        if self._pending_fix and job.request.id in self._pending_fix.finding_ids and outcome.terminal_confirmed:
            batch = self._pending_fix
            resolved = self._checked_assessment(job.request.id, recheck, batch.finding_ids[job.request.id])
            delta_check = job.request.id not in self._amendment_requests and not self._wave_two
            if status != "completed" and not self._repeatable(result):
                # A rechecker that could not answer (or answered as the wrong model) blocks the merge; no other
                # model takes its place.
                self._blocked = "delta-recheck-missing-evidence"
                if delta_check:
                    self._record_check(job, review, set(), False, reason=status)
            elif delta_check and (status != "completed" or review is None or recheck is None or resolved is None
                                  or (review.verdict == "INSUFFICIENT_EVIDENCE" and not resolved)):
                # The one P0 delta check returned no review: it is still owed, and no weaker model stands in. A review
                # that is only an evidence gap (no findings, a blocking limitation, nothing resolved, e.g. the
                # missing-packet answer) read nothing of the fix: it is no review either.
                self._blocked = "delta-recheck-missing-evidence"
                gap = status == "completed" and review is not None and review.verdict == "INSUFFICIENT_EVIDENCE"
                self._record_check(job, review, set(), False, reason="evidence-gap" if gap else "no-review-returned",
                                   diagnostics={"limitations": list(review.limitations)} if review is not None else None)
                self._rechecks.add(job.attempt_id)
                self._emit("recheck-finished", attempt_id=job.attempt_id, role=job.request.role, status="completed",
                           reason="missing-evidence", verdict=review.verdict if review else None,
                           repeat_wave_condition=REPEAT_MALFORMED)
            elif not delta_check and self._unclear(status, review, recheck, resolved, batch.evidence.changed_files, job):
                pass  # An unclear amendment or wave-2 answer repeats the tier's wave.
            else:
                # Keep every assigned finding linked to this checked target. A
                # later fixed label still requires the accepted coverage chain.
                diagnostics = None
                if delta_check:
                    # The delta check is advice (finding-closure.md): a review that came back is done, whatever its
                    # diagnostics say. They are kept beside it and gate nothing.
                    diagnostics = {"repeat_wave_condition": repeat_wave_condition(
                        review, prior_coverage_applicable=recheck.prior_coverage_applicable,
                        new_risk_surface=recheck.new_risk_surface, changed_paths=batch.evidence.changed_files),
                        "prior_coverage_applicable": recheck.prior_coverage_applicable,
                        "new_risk_surface": recheck.new_risk_surface,
                        "limitations": list(review.limitations)}
                    self._delta_checks.add(job.attempt_id)
                    self._advised.update(i for i in batch.finding_ids[job.request.id] if i not in resolved)
                for finding_id in batch.finding_ids[job.request.id]:
                    self._emit("recheck-finished", attempt_id=job.attempt_id,
                               recheck_of=finding_id, status="completed", role=job.request.role,
                               verdict=review.verdict, evidence_sha256=digest(batch.evidence.regression_evidence),
                               repeat_wave_condition=diagnostics["repeat_wave_condition"] if diagnostics else None)
                self._rechecks.add(job.attempt_id)
                self._record_check(job, review, resolved, True, diagnostics)
                self._lane_answered(job.request.id, job.attempt_id, resolved)
        elif self._pending_challenge and job.request.id == self._pending_challenge[1].id and outcome.terminal_confirmed:
            ids, _ = self._pending_challenge
            resolved = self._checked_assessment(job.request.id, recheck, ids)
            if status != "completed" and not self._repeatable(result):
                self._blocked = "adjudication-missing-evidence"
            elif self._unclear(status, review, recheck, resolved, (), job):
                pass  # An unchanged target has no changed file that could name a new risk surface.
            else:
                # Defence in depth: start_challenge refuses a P0, and an answer never closes one.
                self._resolved_findings.update(i for i in resolved if self.findings()[i]["severity"] != "P0")
                self._pending_challenge = None
                self._emit("adjudication-finished", attempt_id=job.attempt_id,
                           evidence_sha256=digest(sorted(resolved)), status="completed", verdict=review.verdict)
        if status == "completed" and review and not review.limitations and review.verdict != "INSUFFICIENT_EVIDENCE":
            self.covered.add(job.request.id)
        self._finish_event()
        return result

    def _unclear(self, status, review, recheck, resolved, changed_paths, job=None) -> bool:
        """Whether one amendment, wave-2 or challenge answer is unclear; if so it sets the repeat state: the tier's
        wave repeats. (The one P0 delta check never gets here: it is advice, and a review that came back is done.)

        A missing or malformed field repeats it. So does a limitation, a lost-coverage answer, or a new risk surface
        with a P0/P1 or without a finding that names it. A new risk surface with only P2/P3 findings that name it is
        a complete recheck: the host decides those P2s.
        """
        if status != "completed" or review is None or recheck is None or resolved is None:
            condition = REPEAT_MALFORMED
        else:
            condition = repeat_wave_condition(review, prior_coverage_applicable=recheck.prior_coverage_applicable,
                                              new_risk_surface=recheck.new_risk_surface, changed_paths=changed_paths)
        if condition is None:
            return False
        self._repeat_wave, self._repeat_condition = RECHECK_UNCLEAR, condition
        self._repeat_waves += 1
        if job is not None:
            self._rechecks.add(job.attempt_id)
            self._emit("recheck-finished", attempt_id=job.attempt_id, role=job.request.role, status="repeat-wave",
                       reason="missing-evidence", verdict=review.verdict if review else None,
                       repeat_wave_condition=condition)
        return True

    def _lane_answered(self, lane: str, attempt: str, resolved: set[str]) -> None:
        """One recheck lane (a native request or a Fable step) answered cleanly. When every lane has, close the batch."""
        batch = self._pending_fix
        batch.completed[lane] = attempt
        batch.answers[lane] = set(resolved)
        if len(batch.completed) < len(batch.finding_ids):
            return
        # Applicability bridges source coverage, NOT the truth/closure of other findings. A partial fix
        # remains open without rerunning stages. A finding handed to several lanes closes only when every
        # one of them resolved it.
        every = {i for ids in batch.finding_ids.values() for i in ids}
        batch.resolved.update(i for i in every if all(
            i in batch.answers[r] for r, ids in batch.finding_ids.items() if i in ids))
        self.covered.update(batch.carried_requests)
        self.covered.update(batch.covers)
        self._resolved_findings.update(batch.resolved)
        self._coverage_chain.append({"target": self.task.fingerprint,
            "from_target": batch.source_target_sha256,
            "delta_attempts": list(batch.completed.values()),
            "resolves": sorted(batch.resolved), "carried_requests": batch.carried_requests})
        self._pending_fix = None

    def findings(self) -> dict[str, dict]:
        return {f"{attempt}:{i}": dict(finding) for attempt, result in self.results.items()
                if result.review for i, finding in enumerate(result.review.findings)}

    def triage(self, finding_id: str, disposition: str, *, canonical_finding_id: str | None = None) -> None:
        require(finding_id in self.findings(), "unknown finding")
        require(disposition in ("confirmed", "false-positive", "duplicate", "unresolved", "fixed"), "unknown disposition")
        require(disposition != "duplicate" or (canonical_finding_id is not None and canonical_finding_id != finding_id),
                "a duplicate needs a distinct canonical finding")
        if disposition == "fixed":
            require(any(finding_id in row["resolves"] for row in self._coverage_chain), "fix has no accepted independent recheck")
        if canonical_finding_id is not None:
            require(canonical_finding_id in self.findings(), "unknown canonical finding")
        fields = {"finding_id": finding_id, "attempt_id": finding_id.rsplit(":", 1)[0], "disposition": disposition}
        if canonical_finding_id:
            fields["canonical_finding_id"] = canonical_finding_id
        # Metadata is observational. Triage never changes a verdict/covered set.
        self._emit("finding-triaged", **fields)

    @staticmethod
    def _assessment_kind(request_id: str) -> str:
        return "adjudication" if request_id.startswith("challenge:") else ("recheck" if request_id.startswith("recheck:") else "initial")

    def _assessment(self, result: AcceptedOutcome) -> str:
        if result.status != "completed" or result.review is None:
            return "missing-evidence"
        review = result.review
        if result.issued.attempt_id in self._delta_checks:
            # The delta check is advice: its readable findings are the host's to decide, and an evidence gap it names
            # is a diagnostic, not a block of its own.
            review = replace(review, limitations=())
        ids = tuple(f"{result.issued.attempt_id}:{i}" for i in range(len(review.findings)))
        # Findings awaiting Fable no longer block the native gate, though nothing has resolved them independently.
        return assess(review, ids, self._applicable_decisions(),
                      self._resolved_findings | set(self._awaiting_fable) | self._host_closed_p0())

    def _satisfied(self) -> set[str]:
        """Source stages already inspected; finding decisions are checked separately."""
        return set(self.covered)

    def _applicable_decisions(self) -> dict[str, Disposition]:
        """Every recorded outcome. One round: a host decision is final, and a later head never reopens it."""
        return dict(self._decisions)

    def _open_findings(self) -> dict[str, dict]:
        """P0/P1 without a closing outcome and P2 without any outcome; a P3 never blocks.

        A P0 `fixed` stays open until its single delta check confirms the fix; `escalate` closes nothing.
        """
        result = {}
        decisions = self._applicable_decisions()
        for ident, finding in self.findings().items():
            decision = decisions.get(ident)
            if ident in self._resolved_findings or ident in self._awaiting_fable or ident in self._host_closed_p0():
                continue
            severity = finding["severity"]
            if severity == "P3":
                continue
            if decision and (closes(severity, decision.action) if severity != "P2" else True):
                continue
            result[ident] = finding
        return result

    def _host_closed_p0(self) -> set[str]:
        """P0 findings the host closed by `fixed` without a further check: one the delta check itself found, and one
        it did not confirm, each only once its disposition names a `followup` commit that Git verified (a later fix
        on the line after the check's head that changes something). A `fixed` outcome alone, or a commit the
        disposition does not name, closes neither (Git verifies the named commit's position and that it is not empty,
        not that it touches the finding)."""
        return {i for i in self._followup_ok if (d := self._decisions.get(i)) is not None and d.action == "fixed"}

    def _escalated_p0(self) -> list[str]:
        """Open P0 findings the host wants to refute or accept instead of fixing (outcome `escalate`): the owner's."""
        return sorted(ident for ident, finding in self._open_findings().items()
                      if finding["severity"] == "P0" and (decision := self._decisions.get(ident)) is not None
                      and decision.action == "escalate")

    def unresolved_wave_one_ids(self) -> tuple[str, ...]:
        """The findings `wave2` handed to the wave-2 Frontier that it has not (yet) listed as resolved.

        They stay open blockers whatever the Frontier found itself (finding-closure.md#recheck-rules), so no verifier
        may close them. Nothing is derived from lane wave indexes or attempt ids: the set is exactly what `wave2`
        assigned, minus what an independent check resolved. While wave 2 is still running its findings are still
        open, so they are returned too; the closure then never reads as clean, and the run's own status
        (`running`, then `rework` or `review-complete`) stays the authority on whether wave 2 has answered.
        """
        return tuple(sorted(i for i in self._wave_two_ids if i not in self._resolved_findings))

    def _wave_two_started(self) -> bool:
        """The full-source wave 2 ran or was started by `wave2`; a recheck lane that shares its wave index does not count."""
        return self._wave_two or any(j.request.wave >= 1 and self._assessment_kind(j.request.id) == "initial"
                                     for j in self.issued.values())

    def _can_decide(self, *, verify_current: bool = True) -> None:
        require(not self._closed and not self._failure() and not self._active() and not self._repeat_wave
                and self._pending_fix is None and self._pending_challenge is None,
                "cannot decide while native work is active, unresolved, closed or failed")
        if verify_current:
            self.verify_target(self.task)

    def verification_request(self, finding_ids: tuple[str, ...]):
        """Freeze original Host evidence for a bounded advisory batch; issue nothing.

        The raw source-review UTF-8 bytes supply the source hash. This is neither
        a verifier dispatch grant nor a new disposition or native result.
        """
        from hashlib import sha256
        from .finding_verification import MAX_FINDINGS, OriginalFinding, VerificationRequest
        self._can_decide()
        require(type(finding_ids) is tuple and 0 < len(finding_ids) <= MAX_FINDINGS
                and all(type(value) is str for value in finding_ids)
                and len(set(finding_ids)) == len(finding_ids),
                "invalid-verification-selection")
        findings = self.findings()
        require(set(finding_ids) <= findings.keys(), "unknown-verification-finding")
        target = self.task.fingerprint
        originals = []
        for ident in finding_ids:
            require(ident not in self._resolved_findings, "verification-finding-already-resolved")
            source = self.results.get(ident.rsplit(":", 1)[0])
            require(source is not None and source.status == "completed"
                    and source.observed.terminal_confirmed and source.review is not None
                    and not source.review.limitations and concluded_with_findings(source.review),
                    "verification-source-unavailable")
            require(source.issued.target_sha256 == target, "verification-source-target-mismatch")
            originals.append(OriginalFinding(ident,
                sha256(source.observed.review_json.encode("utf-8")).hexdigest(),
                source.issued.request.role, source.issued.request.lenses,
                findings[ident]["severity"]))
        return VerificationRequest(target, tuple(originals))

    def observe_verification(self, raw: str, *, expected):
        """Validate advisory data against this live Host; never settle or close it.

        Returned text remains untrusted evidence. No ledger, disposition, raw
        verdict, coverage, lifecycle or telemetry field is updated here. Native
        verifier provenance/retirement and semantic evidence are NOT attested.
        """
        from .finding_verification import VerificationRequest, parse_finding_verification
        require(isinstance(expected, VerificationRequest), "verification-request-required")
        current = self.verification_request(tuple(row.finding_id for row in expected.findings))
        require(expected == current, "verification-source-mismatch")
        return parse_finding_verification(raw, expected=current)

    def dispose(self, finding_id: str, action: str, *, scope: str, rationale: str,
                evidence: str, expected_action: str | None = None, followup: str | None = None) -> dict:
        """The host records its outcome for one finding (closure.py has the table by severity).

        The author usually records it after fixing, so the head may have moved since the review; the exact-head
        gate is `critic.py close`, not this call. `rationale` is the reason, `evidence` the reference: the test
        that fails before a fix, the backlog link, or the owner's words. A P0 the delta check did not confirm, and a P0
        it found, close only through `followup`: the commit that fixed it again after the check (verified against Git).
        """
        self._can_decide(verify_current=False)
        require(type(finding_id) is str and finding_id in self.findings(), "unknown finding")
        source = self.results[finding_id.rsplit(":", 1)[0]]
        delta_check = source.issued.attempt_id in self._delta_checks  # its findings stay decidable
        require(source.status == "completed" and source.review is not None
                and (delta_check or (not source.review.limitations
                                     and source.review.verdict != "INSUFFICIENT_EVIDENCE")),
                "source evidence gap is not a disposition")
        require(finding_id not in self._resolved_findings, "finding already independently closed")
        decision = disposition(self.findings()[finding_id], action, scope, rationale, evidence, finding_id, followup)
        if followup is not None:
            require(finding_id in self._advised or (delta_check and self.findings()[finding_id]["severity"] == "P0"),
                    "followup names the commit that fixed again a P0 the delta check did not confirm or found itself")
            problem = self._followup_problem(followup)
            require(problem is None, "followup refused: " + str(problem))
        require(self.findings()[finding_id]["severity"] != "P2" or action == "fixed"
                or all(request.id in self.covered for request in self.plan.requests),
                "final P2 decisions require all planned source stages")
        prior = self._decisions.get(finding_id)
        require(prior is None or prior == decision or expected_action == prior.action,
                "disposition conflict; supply the observed expected_action")
        require(prior == decision or expected_action is None or (prior is not None and expected_action == prior.action),
                "stale disposition update")
        previous_target = self._decision_targets.get(finding_id)
        if followup is not None:
            self._followup_ok.add(finding_id)  # verified above: fixed again per the check's advice, no further check
        else:
            self._followup_ok.discard(finding_id)
        self._decisions[finding_id] = decision
        self._decision_targets[finding_id] = self.task.fingerprint
        if prior != decision or previous_target != self.task.fingerprint:
            self._emit("finding-disposed", finding_id=finding_id,
                       attempt_id=source.issued.attempt_id, disposition=action,
                       evidence_sha256=digest(asdict(decision)))
        return {"finding_id": finding_id, "action": action}

    def _followup_problem(self, followup: str) -> str | None:
        """The same rule `critic.py close` applies (recheck.followup_problem), against the repository's current head."""
        after = (self._p0_check or {}).get("after_head")
        if after is None:
            return "no delta check has run"
        try:
            git, repo = Git(), self._target_row()["repo"]
            final = recheck_policy.commit(git, repo, "HEAD")
            return recheck_policy.followup_problem(git, repo, recheck_policy.commit(git, repo, after), final, followup)
        except Exception:
            return "the repository cannot be read"

    def _checked_assessment(self, request_id: str, value: RecheckAssessment | None,
                            expected: tuple[str, ...]) -> set[str] | None:
        if not isinstance(value, RecheckAssessment):
            return None
        ids = value.resolved_finding_ids
        if (type(ids) is not tuple or not all(type(x) is str for x in ids)
                or len(set(ids)) != len(ids) or type(value.prior_coverage_applicable) is not bool
                or type(value.new_risk_surface) is not bool):
            return None
        aliases = self._aliases.get(request_id, {})
        if ids and all(x in aliases for x in ids):
            ids = tuple(aliases[x] for x in ids)
        # An exact subset means NOT_RESOLVED for the rest, not a protocol failure.
        # Mixed aliases/full IDs, unknown IDs and truncated IDs never close anything.
        return set(ids) if set(ids) <= set(expected) else None

    @staticmethod
    def _lane(request: HostRequest) -> tuple:
        return (request.role, request.route.id, request.route.model, request.route.effort,
                request.execution, request.lenses)

    def _recheck_groups(self, new_task: Task, ids: tuple[str, ...]) -> dict[str, tuple[HostRequest, list[str]]]:
        """The native lane that checks a post-review change: role -> (request, finding ids).

        The checker reads the WHOLE delta; a risk-sensitive path adds no key (the host reclassifies the risk on the
        merge head). It is the reviewer that found the P0 (the strongest, when several did), chosen by the one
        `checker_role` that `critic.py close` and the stateless correction also use. Only a P0 that Fable found goes
        to Fable, a Claude Code host step this Codex host cannot launch: no native lane is required (the result is
        empty) and the delta recheck is owed through `fable_handoff`. The lean Claude mode keeps the native rechecker of the lean table. A checkpoint is L0 plus
        at most one cheap review: its corrections stay inside the checkpoint's own cheap lane and never reach a tier
        rechecker.
        """
        lenses = new_task.lenses or ("correctness",)
        if self._trigger is not None and self._trigger.phase == "checkpoint":
            roles = tuple(dict.fromkeys(r.role for r in self.plan.requests))
            require(roles, "a checkpoint correction is L0: self-check and targeted tests, no reviewer")
        else:
            require(self._risk_policy is not None, "risk-policy-unavailable")
            # The same selection `critic.py close` and the stateless correction use: the reviewer that found the P0.
            finders = [self.results[i.rsplit(":", 1)[0]].issued.request.role for i in ids]
            role = recheck_policy.checker_role(self._risk_policy, new_task.risk, self.mode(), self.codex_mode(),
                                               new_task.profile, finders)
            if role in recheck_policy.HOST_STEP_ROLES:
                return {}
            roles = (role,)
        # Plan exactly the rechecker roles to reuse the ladder's route selection; a role outside the tier's own
        # wave (Strong at R1, say) is still planned. Use the fallback lens the stateless rechecker uses when the
        # task has none.
        full = plan_host(self.config, self.policy, replace(new_task, lenses=lenses), self.harness,
                         support=self.support, unavailable=self.unavailable,
                         temporary_lenses=self.temporary_lenses, run_id=self.plan.run_id, roles=roles,
                         codex_mode=self.codex_mode())
        groups: dict[str, tuple[HostRequest, list[str]]] = {}
        for role in roles:
            source = next((r for r in full.requests if r.role == role), None)
            require(source is not None and source.route is not None and not source.blocked_reason,
                    role + "-rechecker-unavailable")
            groups[role] = (replace(source, lenses=lenses), list(ids))
        return groups

    def _hand_off_delta(self, old_task: Task, new_task: Task, new_plan, changed_files, ids, carried) -> None:
        """Balanced R4: Fable is the rechecker, so no native lane runs on this delta.

        The run moves to the new head and carries its coverage. The findings the host fixed no longer block the
        native gate, but they are NOT independently resolved: they stay in `closure.awaiting_fable` (and
        `triage fixed` refuses them) until a Fable delta result clears them, and `fable_handoff.delta_rechecks`
        lists the delta with readable finding records. A Codex host cannot launch or report Fable, so this record
        is a debt, never a pass.
        """
        self.task, self.plan = new_task, new_plan
        self.covered.clear()
        self.covered.update(carried)
        self._note_sensitive_paths(changed_files)
        known = self.findings()
        records = [{"id": key, "severity": known[key]["severity"], "title": known[key]["title"],
                    "evidence": str(known[key].get("evidence", ""))[:300]} for key in sorted(ids) if key in known]
        self._awaiting_fable.update({row["id"]: row for row in records})
        self._fable_deltas.append({"from_head": [t.head for t in old_task.targets if isinstance(t, Target)],
                                   "to_head": [t.head for t in new_task.targets if isinstance(t, Target)],
                                   "changed_files": sorted(changed_files), "findings": records})
        self._coverage_chain.append({"target": self.task.fingerprint, "from_target": old_task.fingerprint,
                                     "delta_attempts": [], "resolves": [], "awaiting_fable": sorted(ids),
                                     "carried_requests": list(carried), "handoff": "fable-delta-recheck-owed"})

    def start_challenge(self, finding_ids: tuple[str, ...], evidence: str) -> IssuedReview:
        """Adjudicate a disputed finding on the SAME HEAD, without an appeasement commit."""
        self._can_decide()
        require(not any(self._assessment(r) == "missing-evidence" for r in self.results.values()),
                "material missing source evidence needs its own resolution")
        require(type(finding_ids) is tuple and 0 < len(finding_ids)
                and len(set(finding_ids)) == len(finding_ids)
                and all(x in self._open_findings() for x in finding_ids), "invalid challenge findings")
        # An agent never refutes a P0 or accepts its risk (owner decision 2026-12-08): it is fixed, or it is the
        # owner's. This runs before any job, round counter or plan change.
        require(all(self.findings()[x]["severity"] != "P0" for x in finding_ids),
                "a P0 is never refuted by an agent: fix it for its one delta check, or hand it to the owner")
        text(evidence, "host refutation evidence", 4000)
        require(all(self._challenge_rounds.get(x, 0) < 1 for x in finding_ids),
                "same finding already adjudicated; no reviewer shopping")
        sources = [self.results[x.rsplit(":", 1)[0]].issued.request for x in finding_ids]
        require(len({self._lane(r) for r in sources}) == 1,
                "batch refutations by original lane, not by highest severity")
        source = sources[0]
        ident = f"challenge:{len(self._challenge_rounds)+1}"
        aliases = {f"F{i+1}": key for i, key in enumerate(sorted(finding_ids))}
        prompt = ("Independently adjudicate the host's refutation on the unchanged source target. "
                  "Read the relevant source, callers, tests and stated contract yourself. Host claims are not proof. "
                  "Resolve an alias ONLY if the reported failure is demonstrably false, not because it is inconvenient. "
                  "Do not waive a valid defect or missing evidence. Do not edit or execute project code. "
                  "Return exactly {review:{coverage,findings,limitations},assessment:{resolved_finding_ids,"
                  "prior_coverage_applicable,new_risk_surface}}. Boolean fields must be booleans. "
                  "Use strict Review semantics. Unresolved original findings must not appear in resolved_finding_ids. "
                  "Do not add unrelated polishing requests.\n" + RECHECK_SOURCE_RULES + canonical({
                      "targets": [asdict(t) for t in self.task.targets], "intent": self.task.intent,
                      "findings": {a: self.findings()[i] for a, i in aliases.items()}, "refutation": evidence}))
        req = replace(source, id=ident, prompt=prompt, prompt_sha256=digest(prompt),
                      template_sha256=digest({"role": "adjudication", "version": 2, "lenses": source.lenses,
                                              "source_rules": digest(RECHECK_SOURCE_RULES)}))
        self._aliases[ident] = aliases
        self._key_scope[ident] = {"findings": sorted(canonical(self.findings()[i]) for i in finding_ids),
                                  "refutation_sha256": digest(evidence)}
        self._pending_challenge = (finding_ids, req)
        self._request_targets[ident] = self._target_row()
        for key in finding_ids:
            self._challenge_rounds[key] = self._challenge_rounds.get(key, 0) + 1
        jobs = self.ready()
        require(len(jobs) == 1, "adjudication could not be issued")
        return jobs[0]

    def start_fix(self, new_task: Task, evidence: FixEvidence) -> IssuedReview | None:
        """Recheck selected fixes by their original lanes against the COMPLETE delta.

        verify_transition proves repo/base identity, descendant HEADs and the exact
        changed-file set. No filename heuristic establishes behavioral independence.
        Remaining lanes are returned by ready(); no role is silently upgraded or downgraded.
        """
        self._can_decide(verify_current=False)
        require(isinstance(evidence, FixEvidence), "invalid fix evidence")
        require(not any(self._assessment(r) == "missing-evidence" for r in self.results.values()),
                "missing evidence cannot be covered by a fix-only review")
        require(evidence.classification == "narrow", "material fixes need affected-area replanning")
        require(type(evidence.changed_files) is tuple and all(type(x) is str for x in evidence.changed_files)
                and 0 < len(evidence.changed_files)
                and (self.policy.data()["recheck"]["max_changed_files"] is None
                     or len(evidence.changed_files) <= self.policy.data()["recheck"]["max_changed_files"]),
                "fix scope exceeds delta budget")
        require(len(set(evidence.changed_files)) == len(evidence.changed_files), "duplicate changed files")
        text(evidence.regression_evidence, "regression evidence", 4000)
        require(new_task.fingerprint != self.task.fingerprint and replace(new_task, targets=self.task.targets) == self.task,
                "risk, lenses, intent and profile must not change during a narrow recheck")
        require(all(isinstance(t, Target) for t in self.task.targets + new_task.targets), "artifact changes require fresh assessment")
        self.verify_target(new_task)
        self.verify_transition(self.task, new_task, evidence.changed_files)
        outstanding = self._open_findings()
        selected = evidence.finding_ids
        require(type(selected) is tuple and all(type(x) is str for x in selected)
                and 0 < len(selected) and len(set(selected)) == len(selected)
                and set(selected) <= set(outstanding), "fix must name known open findings exactly once")
        # One round: only the fix of a P0 goes back to a reviewer, once. P1/P2/P3 fixes are closed by the host.
        require(all(outstanding[i]["severity"] == "P0" for i in selected),
                "only a P0 fix gets a delta check: close P1/P2/P3 findings with dispose")
        require(self._p0_checks < 1 and all(self._fix_rounds.get(i, 0) < 1 for i in selected),
                "a P0 gets one delta check; one it did not confirm is fixed again per its advice, with no further check")
        # The one check covers every outstanding original P0, or the owner has decided the rest: a partial batch is
        # refused before anything is dispatched, so no P0 is left without its check.
        escalated = set(self._escalated_p0())
        uncovered = sorted(i for i, f in outstanding.items()
                           if f["severity"] == "P0" and i not in escalated and i not in selected)
        require(not uncovered,
                "the one delta check must cover every outstanding P0: add " + ", ".join(uncovered)
                + " to the fix, or record the owner's decision on it first")
        # Unreachable in v3: every tier plans one wave, so no request has `wave >= 1` and this guard never fires. It
        # stays with the wave-2 code. Where it did fire, every wave-1 P0/P1 is fixed together and reviewed by wave 2 on
        # the fixed head, never by a separate recheck, and no other fix may run first: a recheck lane's wave index is
        # not "wave 2 started".
        require(not (self.task.risk == 4 and any(r.wave >= 1 for r in self.plan.requests)
                     and not self._wave_two_started()
                     and any(f["severity"] in ("P0", "P1") for f in outstanding.values())),
                "wave-1 P0/P1 findings are fixed together and reviewed by wave 2: use the wave2 operation")
        limit = self.policy.data()["recheck"]["max_rounds_per_finding"]
        require(self._closure_rounds < limit * max(1, len(self.plan.requests)),
                "closure budget exhausted; reassess scope, never auto-accept")
        require(all(self._fix_rounds.get(i, 0) < limit for i in selected),
                "finding needs host adjudication")
        require(not self._wave_unissued(), "collect the whole wave before editing: some of its lanes are not issued")
        grouped = self._recheck_groups(new_task, selected)
        old_task = self.task
        carried = tuple(sorted(self.covered))
        new_plan = self._replan(new_task)
        if not grouped:
            self._hand_off_delta(old_task, new_task, new_plan, evidence.changed_files, selected, carried)
            self._closure_rounds += 1
            self._p0_checks += 1
            self._p0_check = self._check_assignment(old_task, new_task, "fable", selected)
            for ident in selected:
                self._fix_rounds[ident] = self._fix_rounds.get(ident, 0) + 1
            return None
        requests, request_findings, alias_maps = [], {}, {}
        for source, ids in grouped.values():
            request_id = f"recheck:{self._recheck_serial+len(requests)+1}"
            aliases = {f"F{i+1}": ident for i, ident in enumerate(ids)}
            prompt = fit_native_prompt(lambda changed_view: ("Perform an independent fix-delta review as the " + source.role + " rechecker, not a new full review. "
                "The assigned findings may come from another reviewer; read the COMPLETE delta, not only them. "
                "Read the COMPLETE before-to-after Git diff and affected callers/contracts/tests. "
                "The host's changed-file list and narrow label are not proof of safe scope. "
                "Decide whether each assigned finding is actually resolved and whether prior coverage "
                "still applies, including interactions and dependencies outside changed lines. "
                "Prior host dispositions are historical context, not proof or waivers for this new target. "
                "Do not reopen unrelated unchanged code or planned later work. Report a concrete newly "
                "introduced defect even if it was not assigned. If the delta changes a material assumption, "
                "set prior_coverage_applicable=false or new_risk_surface=true and explain the affected area in a finding whose location begins with the changed file as path:line; "
                "do not demand a whole ladder replay without cause. Do not edit or execute project code. "
                "Return exactly {review:{coverage,findings,limitations},assessment:{resolved_finding_ids,"
                "prior_coverage_applicable,new_risk_surface}}. Use strict Review semantics. `review` reports "
                "new defects/evidence gaps; `assessment` lists ONLY the assigned aliases actually resolved. "
                "An empty/subset resolved list leaves other findings open even with review ACCEPT. "
                "Use boolean true/false, no duplicate, mixed or abbreviated IDs. Never declare a "
                "true issue resolved merely because it is shippable.\n" + RECHECK_SOURCE_RULES + canonical({
                    "before": [asdict(t) for t in old_task.targets], "after": [asdict(t) for t in new_task.targets],
                    "intent": self.task.intent, "changed_files": changed_view,
                    "findings": {alias: outstanding[ident] for alias, ident in aliases.items()},
                    "prior_stages": [self._stage_evidence(r) for r in self.results.values()
                        if r.issued.request.id in self.covered],
                    "coverage_chain": self._coverage_chain,
                    "regression_evidence": evidence.regression_evidence})), evidence.changed_files)
            requests.append(replace(source, id=request_id, prompt=prompt, prompt_sha256=digest(prompt),
                template_sha256=digest({"role": "recheck", "version": 3, "lenses": source.lenses,
                                       "source_rules": digest(RECHECK_SOURCE_RULES)})))
            request_findings[request_id], alias_maps[request_id] = tuple(ids), aliases
            # Key content, never attempt-derived finding IDs.
            self._key_scope[request_id] = {"before": [asdict(t) for t in old_task.targets],
                                           "changed_files": sorted(evidence.changed_files),
                                           "findings": sorted(canonical(outstanding[i]) for i in ids),
                                           "regression_evidence_sha256": digest(evidence.regression_evidence)}
        self.task, self.plan = new_task, new_plan
        self.covered.clear()
        self._note_sensitive_paths(evidence.changed_files)
        self._aliases.update(alias_maps)
        self._pending_fix = PendingFix(evidence, tuple(requests), request_findings, carried, {}, set(),
                                       old_task.fingerprint)
        self._closure_rounds += 1
        self._p0_checks += 1
        self._p0_check = self._check_assignment(old_task, new_task, requests[0].role, selected)
        self._recheck_serial += len(requests)
        for ident in selected:
            self._fix_rounds[ident] = self._fix_rounds.get(ident, 0) + 1
        # Parallel keys: every native lane is issued now (all are in `self.issued`), none waits for another.
        jobs = self.ready()
        require(jobs, "recheck could not be issued")
        return jobs[0]

    def _replan(self, new_task: Task):
        """The plan for a corrected head. A checkpoint keeps its own filtered requests: a correction never widens it."""
        plan = plan_host(self.config, self.policy, new_task, self.harness, support=self.support,
                         unavailable=self.unavailable, temporary_lenses=self.temporary_lenses, run_id=self.plan.run_id,
                         roles=None if self._trigger is None else plan_roles(self._trigger, new_task.risk),
                         codex_mode=self.codex_mode())
        if self._trigger is not None and self._trigger.phase == "checkpoint":
            plan = replace(plan, requests=filter_requests(self._trigger, plan.requests))
        return plan

    def _note_sensitive_paths(self, changed_files) -> None:
        """Remember the risk-sensitive paths a correction touched; summary() asks the host to reclassify the head."""
        self._risk_paths.update(risk_sensitive_paths(tuple(changed_files),
                                self.policy.data()["recheck"]["risk_sensitive_patterns"]))

    def start_amendment(self, new_task: Task, changed_files: tuple[str, ...], regression_evidence: str) -> tuple[IssuedReview, ...]:
        """Rechecker delta check of a change made AFTER a clean ACCEPT (P2/P3 fixes included).

        Unlike start_fix there is no prior finding to resolve. Preconditions:
        every planned source stage is covered on the current HEAD with nothing
        open; one Git target; the new HEAD descends from it with the exact
        declared delta; no file-count limit (owner decision 2026-12-05). The tier's rechecker reviews the
        complete delta (a risk-sensitive path adds no key: the host reclassifies the risk); coverage is carried only
        if every check says prior coverage still applies with no new risk surface; any other answer
        repeats the wave. New findings stay open as usual.
        """
        self._can_decide(verify_current=False)
        require(self.status() == "review-complete"
                and not self._open_findings() and all(r.id in self.covered for r in self.plan.requests),
                "amendment needs a completed review with no open findings")
        require(not any(self._assessment(r) == "missing-evidence" for r in self.results.values()),
                "missing evidence cannot be covered by an amendment")
        limits = self.policy.data()["recheck"]
        require(self._amendments < limits["max_amendments"], "amendment budget exhausted; start a fresh review")
        require(type(changed_files) is tuple and all(type(x) is str for x in changed_files)
                and 0 < len(changed_files)
                and (limits["max_changed_files"] is None or len(changed_files) <= limits["max_changed_files"]),
                "amendment exceeds delta budget")
        require(len(set(changed_files)) == len(changed_files), "duplicate changed files")
        text(regression_evidence, "regression evidence", 4000)
        require(new_task.fingerprint != self.task.fingerprint and replace(new_task, targets=self.task.targets) == self.task,
                "risk, lenses, intent and profile must not change during an amendment")
        require(len(self.task.targets) == len(new_task.targets) == 1
                and all(isinstance(t, Target) for t in self.task.targets + new_task.targets),
                "multi-target or artifact amendments require a fresh full review")
        self.verify_target(new_task)
        self.verify_transition(self.task, new_task, changed_files)
        lanes = self._recheck_groups(new_task, ())
        old_task = self.task
        carried = tuple(sorted(self.covered))
        new_plan = self._replan(new_task)
        if not lanes:  # Fable rechecks at balanced R4; a checkpoint refuses inside _recheck_groups.
            self._hand_off_delta(old_task, new_task, new_plan, changed_files, (), carried)
            self._amendments += 1
            return ()
        requests, request_findings = [], {}
        for source, ids in lanes.values():
            request_id = f"recheck:{self._recheck_serial+len(requests)+1}"
            prompt = fit_native_prompt(lambda changed_view: ("Perform an independent AMENDMENT delta review as the " + source.role + " rechecker, not a new full review. "
                "The previous HEAD was already reviewed and accepted. Read the COMPLETE before-to-after "
                "Git diff and affected callers/contracts/tests. The host's changed-file list is not proof of safe scope. "
                "Decide whether prior coverage still applies, including interactions and dependencies outside changed "
                "lines. Report any concrete newly introduced defect. If the delta changes a material assumption, set "
                "prior_coverage_applicable=false or new_risk_surface=true and explain the affected area in a finding whose location begins with the changed file as path:line. There are no "
                "assigned findings: resolved_finding_ids must be empty. Do not edit or execute project code. "
                "Return exactly {review:{coverage,findings,limitations},assessment:{resolved_finding_ids,"
                "prior_coverage_applicable,new_risk_surface}}. Use strict Review semantics and boolean true/false.\n"
                + RECHECK_SOURCE_RULES + canonical({
                    "before": [asdict(t) for t in old_task.targets], "after": [asdict(t) for t in new_task.targets],
                    "intent": self.task.intent, "changed_files": changed_view,
                    "prior_stages": [self._stage_evidence(r) for r in self.results.values()
                        if r.issued.request.id in self.covered],
                    "coverage_chain": self._coverage_chain,
                    "regression_evidence": regression_evidence})), changed_files)
            requests.append(replace(source, id=request_id, prompt=prompt, prompt_sha256=digest(prompt),
                template_sha256=digest({"role": "amendment", "version": 1, "lenses": source.lenses,
                                       "source_rules": digest(RECHECK_SOURCE_RULES)})))
            request_findings[request_id] = ()
            self._amendment_requests.add(request_id)
            self._key_scope[request_id] = {"before": [asdict(t) for t in old_task.targets],
                                           "changed_files": sorted(changed_files),
                                           "regression_evidence_sha256": digest(regression_evidence)}
        self.task, self.plan = new_task, new_plan
        for request in requests:
            self._request_targets[request.id] = self._target_row()
        self.covered.clear()
        self._note_sensitive_paths(changed_files)
        self._pending_fix = PendingFix(FixEvidence(changed_files, (), regression_evidence, "amendment"),
                                       tuple(requests), request_findings, carried, {}, set(), old_task.fingerprint)
        self._amendments += 1
        self._recheck_serial += len(requests)
        jobs = self.ready()
        require(jobs, "amendment checks could not be issued")
        return jobs

    def start_wave_two(self, new_task: Task, evidence: FixEvidence) -> IssuedReview:
        """R4: the host fixed every wave-1 P0/P1; run wave 2 (a fresh Frontier) on the fixed head.

        Wave-1 fixes get no separate recheck. The Frontier reads the whole target, is told which wave-1
        P0/P1 were fixed, and must return `resolved_finding_ids`; whatever it leaves out stays open.
        An unclear answer repeats the wave (rule 3). Wave-1 coverage stays: the fixed head is reviewed
        by the wave-2 Frontier, whose ACCEPT closes the gate. Beside it runs the blind Fable review of the
        fixed head (a pending host step) unless the frozen Claude mode skips it.
        """
        self._can_decide(verify_current=False)
        require(self.task.risk == 4, "wave 2 exists only at R4")
        require(not self._wave_unissued(), "collect the whole of wave 1 before editing: some lanes are not issued")
        require(isinstance(evidence, FixEvidence), "invalid fix evidence")
        require(not any(self._assessment(r) == "missing-evidence" for r in self.results.values()),
                "missing evidence needs its own resolution before wave 2")
        text(evidence.regression_evidence, "regression evidence", 4000)
        require(type(evidence.changed_files) is tuple and all(type(x) is str for x in evidence.changed_files)
                and 0 < len(evidence.changed_files) and len(set(evidence.changed_files)) == len(evidence.changed_files),
                "invalid changed files")
        require(new_task.fingerprint != self.task.fingerprint and replace(new_task, targets=self.task.targets) == self.task,
                "risk, lenses, intent and profile must not change between waves")
        require(len(self.task.targets) == len(new_task.targets) == 1
                and all(isinstance(t, Target) for t in self.task.targets + new_task.targets),
                "wave 2 needs one Git target")
        wave_two = [r for r in self.plan.requests if r.wave == 1]
        wave_one = [r for r in self.plan.requests if r.wave == 0]
        require(wave_two and wave_one and all(r.id in self.covered for r in wave_one)
                and not self._wave_two_started(),
                "wave 2 follows a finished wave 1 and has not started")
        blockers = {k: f for k, f in self._open_findings().items() if f["severity"] in ("P0", "P1")}
        require(blockers and set(evidence.finding_ids) == set(blockers) and len(set(evidence.finding_ids)) == len(evidence.finding_ids),
                "name every open wave-1 P0/P1 finding exactly once; the host fixes all before wave 2")
        self.verify_target(new_task)
        self.verify_transition(self.task, new_task, evidence.changed_files)
        old_task, carried = self.task, tuple(sorted(self.covered))
        new_plan = self._replan(new_task)
        aliases = {f"F{i+1}": ident for i, ident in enumerate(sorted(blockers))}
        # Each row carries the reviewer's evidence (where it saw the defect) and the payload names the head wave 1
        # reviewed, so the Frontier can read exactly what the host changed since.
        rows = tuple({"id": alias, "severity": blockers[ident]["severity"], "title": blockers[ident]["title"],
                      "evidence": blockers[ident]["evidence"]} for alias, ident in aliases.items())
        requests, request_findings, covers = [], {}, []
        for source in (r for r in new_plan.requests if r.wave == 1):
            require(source.route is not None and not source.blocked_reason, "wave-2-frontier-unavailable")
            request_id = f"recheck:{self._recheck_serial+len(requests)+1}"
            prompt = fit_native_prompt(lambda changed_view: wave_two_prompt(source.prompt, rows, old_task.targets[0].head) + "\n" + RECHECK_SOURCE_RULES
                                       + canonical({"changed_files": changed_view,
                                                    "regression_evidence": evidence.regression_evidence}),
                                       evidence.changed_files)
            requests.append(replace(source, id=request_id, prompt=prompt, prompt_sha256=digest(prompt),
                template_sha256=digest({"role": "wave-2", "version": 1, "lenses": source.lenses,
                                        "source_rules": digest(RECHECK_SOURCE_RULES)})))
            request_findings[request_id] = tuple(aliases.values())
            covers.append(source.id)
            self._aliases[request_id] = aliases
            self._key_scope[request_id] = {"before": [asdict(t) for t in old_task.targets],
                                           "changed_files": sorted(evidence.changed_files),
                                           "findings": sorted(canonical(blockers[i]) for i in aliases.values()),
                                           "regression_evidence_sha256": digest(evidence.regression_evidence)}
        self._note_sensitive_paths(evidence.changed_files)
        self.task, self.plan = new_task, new_plan
        self._wave_two = True
        self._wave_two_ids = tuple(sorted(aliases.values()))
        self._pending_fix = PendingFix(evidence, tuple(requests), request_findings, carried, {}, set(),
                                       old_task.fingerprint, covers=tuple(covers))
        self._closure_rounds += 1
        self._recheck_serial += len(requests)
        for ident in aliases.values():
            self._fix_rounds[ident] = self._fix_rounds.get(ident, 0) + 1
        jobs = self.ready(max_issue=1)
        require(len(jobs) == 1, "wave 2 could not be issued")
        return jobs[0]

    def _wave_unissued(self) -> bool:
        """A wave some of whose lanes ran while a sibling lane was not issued yet: the host must not edit mid-wave."""
        settled = {job.request.id for job in self.issued.values()} | self.covered | set(self._reused_findings) | set(self._joined)
        waves = {r.issued.request.wave for r in self.results.values()
                 if self._assessment_kind(r.issued.request.id) == "initial"}
        return any(r.wave in waves and r.id not in settled for r in self.plan.requests)

    def _with_stage_admission(self, request: HostRequest) -> HostRequest:
        """Small reducer facts that survive omission of optional reviewer prose."""
        if request.role not in ("strong", "frontier") or self._assessment_kind(request.id) != "initial":
            return request
        prerequisites = [{"request": r.id, "role": r.role, "covered": r.id in self.covered}
                         for r in self.plan.requests if r.wave < request.wave]
        if not prerequisites:
            return request  # A wave-1 lane runs beside its peers and is blind: nothing to admit.
        packet = {"current_target": self.task.fingerprint, "prerequisites": prerequisites,
                  "accepted_delta_count": len(self._coverage_chain),
                  "coverage_chain_sha256": digest(self._coverage_chain)}
        instruction = ("\n\nSTAGE ADMISSION\n"
                       "Reducer-owned current-target coverage, not reviewer verdicts or acceptance authority. "
                       "Covered prerequisites include independently accepted delta bridges when needed. "
                       "A covered prerequisite with P2/P3 findings stays covered with those findings open. "
                       "Omitted optional history does not erase these prerequisites. "
                       "Independently review the full current target and report concrete new defects.\n")
        prompt = request.prompt + instruction + canonical(packet)
        return replace(request, prompt=prompt, prompt_sha256=digest(prompt),
                       template_sha256=digest({"base_template": request.template_sha256,
                                              "stage_admission_instructions": instruction}))

    def _with_prior_stage_context(self, request: HostRequest) -> HostRequest:
        """Enrich later source requests at issuance, never the frozen plan.

        The cheap parallel wave stays blind to peers. Fix/challenge requests
        already own a dedicated evidence packet and are left unchanged.
        This changes no gate, route, role, target or coverage applicability.
        """
        if request.role not in ("strong", "frontier") or self._assessment_kind(request.id) != "initial":
            return request
        earlier = sorted((result for result in self.results.values()
                          if result.issued.request.id in self.covered
                          and result.issued.request.wave < request.wave
                          and result.status == "completed" and result.observed.terminal_confirmed
                          and result.review is not None and not result.review.limitations
                          and result.review.verdict != "INSUFFICIENT_EVIDENCE"),
                         key=lambda result: (result.issued.request.id, result.issued.attempt_id))
        prompt = stage_context_prompt(request.prompt, self.task.fingerprint,
                                      [self._stage_evidence(result) for result in earlier],
                                      self._coverage_chain,
                                      inline_transport=self.request_transport is None and not self.paged_responses)
        if prompt == request.prompt:
            return request
        return replace(request, prompt=prompt, prompt_sha256=digest(prompt),
                       template_sha256=digest({"base_template": request.template_sha256,
                                               "stage_context_version": STAGE_CONTEXT_VERSION,
                                               "stage_context_instructions": STAGE_CONTEXT_INSTRUCTIONS}))

    def _stage_evidence(self, result: AcceptedOutcome) -> dict:
        """Small, source-bound evidence packet; raw reviews remain immutable."""
        ids = tuple(f"{result.issued.attempt_id}:{i}" for i in range(len(result.review.findings)))
        return {"request_id": result.issued.request.id, "role": result.issued.request.role,
                "lenses": result.issued.request.lenses, "target": result.issued.target_sha256,
                "verdict": result.review.verdict, "summary": result.review.summary,
                "findings": {key: dict(finding) for key, finding in zip(ids, result.review.findings)},
                "dispositions": {key: asdict(self._decisions[key]) for key in ids if key in self._decisions},
                "disposition_targets": {key: self._decision_targets[key] for key in ids
                                        if key in self._decision_targets},
                "independently_resolved": [key for key in ids if key in self._resolved_findings]}

    def status(self) -> str:
        if self._closed_status is not None:
            return self._closed_status
        if self._skipped is not None:
            return "skipped-already-merged"
        if (self._trigger is not None and self._trigger.phase == "checkpoint"
                and not self.plan.requests):
            return "checkpoint-l0"
        self._resolve_joined()
        if self._failure():
            return "blocked"
        if self._active() or self._joined:
            return "running"
        if self._repeat_wave:
            return "repeat-wave"
        if self._pending_fix:
            # Remaining delta checks, not a new builder fix.
            issued = {job.request.id for job in self.issued.values()}
            return "ready" if any(r.id not in issued for r in self._pending_fix.requests) else "rework"
        if self._pending_challenge:
            return "rework"
        assessments = [self._assessment(r) for r in self.results.values()]
        if "missing-evidence" in assessments:
            return "blocked"
        # The host collects the whole wave before it edits: a finding never stops the rest of its own wave.
        if self._wave_unissued():
            return "ready"
        if self._escalated_p0():
            return "owner-escalation"
        if "rework" in assessments or self._reused_findings:
            return "rework"
        if not all(r.id in self._satisfied() for r in self.plan.requests):
            return "ready"
        return "needs-triage" if "needs-triage" in assessments else "review-complete"

    def close(self) -> dict:
        """Host explicitly ends this in-memory run without authorizing a retry."""
        require(not self._active(), "cannot claim a terminal run while native outcomes remain unknown")
        if self._closed_status is None:
            try:
                self.verify_target(self.task)
            except Exception:
                # The author fixes findings after the review, so the head normally moves. Only a verified Git
                # descendant on a clean tree counts as that: the exact-head gate is `critic.py close`, which reads
                # the heads and the delta from Git. An artifact, a dirty tree, another line of history, a repository
                # that cannot be read or an unexpected verifier error still blocks.
                if self._moved_by_fix():
                    self._target_moved = True
                else:
                    self._blocked = "final-evidence-changed"
            current = self.status()
            self._closed_status = (current if current in ("review-complete", "blocked", "skipped-already-merged",
                                                          "repeat-wave", "owner-escalation")
                                   else "cancelled")
            self._closed_reason = "closed-before-complete" if self._closed_status == "cancelled" else None
        self._closed = True
        if not self._terminal_logged:
            self._emit("run-finished", status=self._gated_status(), reason=self._run_reason(),
                       duration_ms=max(0, round((self.clock()-self.started_at)*1000)), **self._audit_counts())
            self._terminal_logged = True
        return self.summary(report=True)

    @staticmethod
    def _check_assignment(old_task: Task, new_task: Task, role: str, assigned) -> dict:
        heads = lambda task: next((t.head for t in task.targets if isinstance(t, Target)), None)
        return {"scope": "recheck", "operation": "fix", "role": role, "before_head": heads(old_task),
                "after_head": heads(new_task), "assigned_finding_ids": sorted(assigned), "answered": False,
                "pending": True, "resolved": [], "findings": []}

    def _target_row(self) -> dict:
        """The one Git target the run reads now, as `critic.py close` names it."""
        return next({"repo": t.repo, "base": t.base, "head": t.head} for t in self.task.targets if isinstance(t, Target))

    def _record_check(self, job, review, resolved, answered: bool, diagnostics: dict | None = None,
                      reason: str | None = None) -> None:
        """Keep the one P0 delta check's own answer: what it resolved and what it found beside that. A check that
        could not run or returned no review is recorded as such (`answered` false, no longer pending, with its reason):
        `critic.py close` reads it as unavailable and blocks, instead of asking for it to be dispatched again."""
        if self._p0_check is None or job.request.id in self._amendment_requests:
            return
        self._p0_check.update(role=job.request.role, answered=answered, pending=False, resolved=sorted(resolved) if answered else [],
                              findings=[dict(f) for f in review.findings] if review is not None else [],
                              diagnostics=dict(diagnostics or {}), reason=None if answered else reason)

    def delta_check(self) -> dict | None:
        """The report of the one P0 delta check for `critic.py close --delta-report`, or None before a P0 fix."""
        return None if self._p0_check is None else dict(self._p0_check)

    def original_report(self) -> dict:
        """Every completed review of the run as `critic.py close --report` reads them, with the reviews' provenance.

        The initial reviews, and the native amendments and adjudications, whose findings (a P0 included) are real
        findings of the run: each keeps its attempt id and the target it read. The one P0 delta check is not here;
        it is the `delta_check` report, so its answer is counted once.
        """
        reviews, targets = [], list(self._reviewed_targets)
        for result in sorted(self.results.values(), key=lambda r: (r.issued.request.id, r.issued.attempt_id)):
            request = result.issued.request.id
            kind = ("amendment" if request in self._amendment_requests else
                    {"initial": "initial", "adjudication": "adjudication"}.get(self._assessment_kind(request)))
            if kind is None or result.review is None or result.status != "completed":
                continue
            attempt = result.issued.attempt_id
            row = {"attempt_id": attempt, "role": result.issued.request.role, "kind": kind,
                   "limitations": list(result.review.limitations),
                   "findings": [{"id": f"{attempt}:{i}", "severity": f["severity"], "title": f["title"],
                                 **{k: f[k] for k in ("type", "scope", "reported_severity") if f.get(k) is not None}}
                                for i, f in enumerate(result.review.findings)]}
            if kind != "initial" and request in self._request_targets:
                row["target"] = dict(self._request_targets[request])
                if row["target"] not in targets:
                    targets.append(row["target"])
            reviews.append(row)
        done = {r.issued.request.id for r in self.results.values()
                if r.status == "completed" and r.review is not None and self._assessment_kind(r.issued.request.id) == "initial"}
        incomplete = [r.id for r in self.plan.requests if self._assessment_kind(r.id) == "initial" and r.id not in done]
        # The repository identity travels with each target: the review worktree may be gone when `close` runs.
        targets = [dict(t, identity=self._identity(t["repo"])) for t in targets]
        return {"targets": targets, "reviews": reviews,
                "run": {"incomplete": incomplete, "fable_owed": self._fable_required()}}

    def _moved_by_fix(self) -> bool:
        if self.verify_descent is None:
            return False
        try:
            heads = self.verify_descent(self.task)
        except Exception:
            return False
        self._current_heads = dict(heads) if type(heads) is dict else {}
        return True

    def _audit_counts(self) -> dict:
        """What the cadence audit counts at run end: waves that ran, rechecks that answered, repeated waves."""
        return {"waves": len({job.request.wave for job in self.issued.values()
                              if self._assessment_kind(job.request.id) == "initial"}),
                "rechecks": len(self._rechecks), "repeat_waves": self._repeat_waves}

    def _run_reason(self) -> str:
        """Allowlisted cause only; never persist reviewer or host error text."""
        if self._skipped is not None:
            return "already-merged"
        if self._blocked in ("target-changed", "final-evidence-changed"):
            return "target-changed"
        if self._blocked in ("stage-admission-too-large", "request-transport-response-too-large",
                             "delta-assessment-invalid", "adjudication-assessment-invalid"):
            return "protocol"
        # Corrective-review blockers describe missing coverage, not its cause.
        # Preserve a concrete terminal failure before classifying source gaps.
        for result in self.results.values():
            if result.observed.terminal_confirmed and result.status != "completed":
                return REASON.get(result.status, "other")
        if self._repeat_wave:
            return "missing-evidence"
        if self._blocked in ("host-checks-missing", "delta-recheck-missing-evidence",
                             "adjudication-missing-evidence", "review-scope-expanded",
                             "dedup-insufficient-evidence"):
            return "missing-evidence"
        if any(self._assessment(r) == "missing-evidence" for r in self.results.values()):
            return "missing-evidence"
        if self._blocked:
            return "capability" if self._blocked.endswith("unavailable") else "other"
        if self.status() == "review-complete" and self._fable_required():
            return "native-gate-closed-fable-owed"
        return {"review-complete":"none", "cancelled":"cancelled", "rework":"findings",
                "needs-triage":"findings", "owner-escalation":"findings"}.get(self.status(), "other")

    def _finish_event(self) -> None:
        status = self.status()
        # Completion is final only at close: the host can still choose an
        # optional fix on this live candidate. Do not log a misleading early pass.
        if status in ("blocked", "repeat-wave") and not self._active() and not self._terminal_logged:
            self._emit("run-finished", status=status, reason=self._run_reason(),
                       duration_ms=max(0, round((self.clock()-self.started_at)*1000)), **self._audit_counts())
            self._terminal_logged = True

    def summary(self, report: bool = False) -> dict:
        """The run summary. `report=True` adds what `critic.py close` reads (`closure.original_report` and
        `closure.delta_check`); the status and close operations ask for it, the per-step replies do not carry it."""
        self._finish_event()
        return self._risk_policy_gate(self._summary(report))

    def _risk_policy_gate(self, value: dict) -> dict:
        """Apply any configured required routes after the ladder; keep the run's own verdict beside it."""
        missing, required, reason = self._policy_missing()
        value["risk_policy"] = {"risk": self.task.risk, "required_routes": list(required), "missing_routes": missing,
                                "gate": "pending" if missing else "routes-complete"}
        value["verdict"] = {"status": value["status"], "reason": value["reason"]}
        if missing and value["status"] == "review-complete":
            value["status"], value["reason"] = "policy-pending", reason
        if missing:
            value["risk_policy"]["next"] = "Required routes did not complete: " + ", ".join(missing)
        return value

    def _gated_status(self) -> str:
        status = self.status()
        return "policy-pending" if status == "review-complete" and self._policy_missing()[0] else status

    def _policy_missing(self):
        """Fail closed: an unreadable policy leaves the R4 gate pending, never complete."""
        if self._risk_policy is None:
            return ["risk-policy-unavailable"], [], "risk-policy-unavailable"
        required = self._risk_policy.get("required_routes", {}).get(str(self.task.risk), [])
        ran = {r.issued.request.route.id for r in self.results.values()
               if r.status == "completed" and r.issued.request.route is not None}
        return [route for route in required if route not in ran], required, "required-route-not-run"

    def _summary(self, report: bool = False) -> dict:
        return {"run_id": self.plan.run_id, "plan_sha256": self.plan.fingerprint, "status": self.status(),
                "preset": self.config.preset.receipt() if self.config.preset is not None else None,
                "reason": self._closed_reason or (self._skipped.reason if self._skipped is not None else None)
                or self._failure() or self._repeat_wave or self._owed_reason(), "target_sha256": self.task.fingerprint,
                "fable_handoff": self._fable_handoff(), "target_moved": self._target_moved,
                "review_mode": {"claude": self._claude_mode or "balanced", "source": self._mode_source,
                                "warning": self._mode_warning, "codex": self._codex_mode or "balanced",
                                "codex_source": self._codex_source, "codex_warning": self._codex_warning},
                **self._frontier_skipped(),
                "risk_recheck_hint": ({"paths": sorted(self._risk_paths),
                                       "hint": "A correction touched risk-sensitive paths: reclassify the merge head "
                                               "under risk-policy.json (a higher tier means that tier's waves apply)."}
                                      if self._risk_paths else None),
                "pending_requests": [r.id for r in self.plan.requests if r.id not in self._satisfied()],
                "closure": {"revision": POLICY_REVISION, "rounds": self._closure_rounds,
                            **({"original_report": self.original_report(), "delta_check": self.delta_check()}
                               if report else {}),
                            "pending_findings": sorted(self._open_findings()),
                            "optional_findings": [k for k, f in self.findings().items()
                                if f["severity"] == "P3" and k not in self._resolved_findings
                                and k not in self._awaiting_fable and (k not in self._decisions or self._decisions[k].action == "dropped")],
                            "backlog_p2": [k for k, d in self._applicable_decisions().items()
                                           if d.action == "backlog" and self.findings()[k]["severity"] == "P2"
                                           and k not in self._resolved_findings],
                            "owner_escalation": self._escalated_p0(),
                            "creates_tasks": False,
                            "dispositions": {k: asdict(v) for k, v in self._decisions.items()},
                            "disposition_targets": dict(self._decision_targets),
                            "independently_resolved": sorted(self._resolved_findings),
                            "awaiting_fable": [dict(row) for _, row in sorted(self._awaiting_fable.items())]},
                "active_attempts": [r.attempt_id for r in self._active()],
                "coverage_chain": self._coverage_chain, "telemetry_warnings": sorted(self._warnings),
                "telemetry": {"destination": str(self.store.root) if hasattr(self.store, "root") else None,
                              "setup_status": self._setup_status,
                              "expected_events": self._expected_events,
                              "written_events": self._written_events,
                              "disabled_events": self._disabled_events,
                              "missing_events": self._expected_events-self._written_events-self._disabled_events},
                "dedup": {"hits": [dict(row) for row in self._dedup_hits],
                          "joined_requests": sorted(self._joined),
                          "reused_findings": {k: list(v) for k, v in self._reused_findings.items()},
                          "amendments": self._amendments},
                "merge_guard": None if self._skipped is None else {
                    "state": self._skipped.state, "evidence": self._skipped.evidence,
                    "pr_number": self._skipped.pr_number, "reason": self._skipped.reason},
                "repeat_wave_condition": self._repeat_condition if self._repeat_wave else None,
                "integration_approved": False, "execution_owner": "calling-host"}
