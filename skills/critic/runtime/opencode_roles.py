"""Cheap-role adapters; paid native API execution is confined to frozen packet queues."""
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
from dataclasses import asdict

from .core import (exception_site, Capability, ContractError, FINDING_FIELDS, Review, ReviewContractError,
                   parse_json, require, text as checked_text)
from .limits import NATIVE_RECORD_BYTES
from .process import Process
from .runtime import Reply
from .role_queues import DispatchEvidence, sender_unavailable, sender_stopped

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from config_routes import admitted_models, route_is_claude_identity
from spine_config import default_registry
from opencode_policy import (generation_seconds, PACKET_PREPARATION_SECONDS,
                             TARGET_VERIFICATION_SECONDS)
WORKER = Path(__file__).resolve().parents[2] / 'maestro/scripts/opencode-worker.py'
# A memory guard, not a limit on a review: the repository-review report may be as large as the
# shared record bound. Must equal RESPONSE_LIMIT in maestro/scripts/opencode-worker.py.
RESPONSE_LIMIT = NATIVE_RECORD_BYTES
EXPLICIT_ROLE_TAGS = {'general': 'efficient', 'specialist': 'efficient', 'strong': 'strong', 'frontier': 'frontier'}


def repository_response_parts(data):
    """Unwrap one final stopped message without choosing its role contract."""
    bundle = parse_json(data.decode('utf-8'))
    if (type(bundle) is not dict or set(bundle) != {'schema','final_text','assistant_text'}
            or type(bundle['schema']) is not int or bundle['schema'] != 1
            or type(bundle['final_text']) is not str or type(bundle['assistant_text']) is not list
            or any(type(t) is not str for t in bundle['assistant_text'])):
        raise ValueError('invalid repository review envelope')
    prior = [t for t in bundle['assistant_text'] if t.strip()]
    final = bundle['final_text'].strip()
    # A raw JSON report can itself quote Markdown fences in an evidence string.
    # Recognize that complete object before interpreting any fence as markup.
    try:
        parse_json(final)
    except ValueError:
        pass
    else:
        return final, prior
    # Normal agents may introduce a Markdown report in the same final step.
    # Admit exactly one complete JSON fence, retaining all surrounding text.
    if '```' in final:
        match = re.fullmatch(r'(?P<before>(?:(?!```).)*?)```(?:json)?[ \t]*\r?\n(?P<body>.*?)\r?\n```(?P<after>(?:(?!```).)*)',final,re.S)
        if match is None:
            raise ValueError('ambiguous repository review fences')
        final = match['body']
        prior.extend(t.strip() for t in (match['before'],match['after']) if t.strip())
    return final, prior


def repository_review_text(data):
    """Use the final stopped assistant step; retain earlier commentary visibly."""
    final, prior = repository_response_parts(data)
    value = parse_json(final)
    # Preserve the observed optional delta explanation inside the canonical
    # failure. No arbitrary fields, findings or commentary are discarded.
    if type(value) is dict and type(value.get('findings')) is list:
        for finding in value['findings']:
            if (type(finding) is dict and set(finding) == FINDING_FIELDS | {'rationale_delta'}
                    and type(finding['failure']) is str and type(finding['rationale_delta']) is str):
                finding['failure'] += '\n\nDelta explanation: ' + finding.pop('rationale_delta')
    report = Review.load(json.dumps(value,ensure_ascii=False)).to_wire()
    for text in prior:
        try:
            Review.load(text)
        except ValueError:
            continue
        raise ValueError('multiple repository review reports')
    if prior:
        report['coverage'] += '\n\nAssistant commentary preceding the final report:\n' + '\n\n'.join(prior)
    encoded = json.dumps(report,ensure_ascii=False).encode('utf-8')
    if len(encoded) > RESPONSE_LIMIT:
        raise ValueError('repository review report exceeds limit')
    Review.load(encoded.decode('utf-8'))
    return encoded


def repository_verification_text(data):
    """Keep the verifier's decision schema; its caller validates target/citations."""
    final, prior = repository_response_parts(data)
    value = parse_json(final)
    if prior:
        for text in prior:
            try:
                previous = parse_json(text)
            except ValueError:
                continue
            if type(previous) is dict and ('clusters' in previous or 'verdict' in previous):
                raise ValueError('multiple repository verification reports')
        if (type(value) is not dict or type(value.get('clusters')) is not list or not value['clusters']
                or type(value['clusters'][0]) is not dict or type(value['clusters'][0].get('reason')) is not str):
            raise ValueError('invalid repository verification commentary destination')
        value['clusters'][0]['reason'] += '\n\nAssistant commentary preceding the final decision:\n' + '\n\n'.join(prior)
        if len(value['clusters'][0]['reason'].encode('utf-8')) > 4000:
            raise ValueError('repository verification reason exceeds limit')
    encoded = json.dumps(value,ensure_ascii=False).encode('utf-8')
    if not 0 < len(encoded) <= RESPONSE_LIMIT:
        raise ValueError('repository verification report exceeds limit')
    return encoded


FINALIZED_LIMITATION = ('Finalized at the soft time budget with tools off: coverage was truncated '
                        'after {steps} model steps; unread changed code may hold further defects.')


def finalized_review(data, facts):
    """Tag a finalized review; only reported defects (P0-P2) may satisfy a stage.

    An answer without a P0-P2 finding (clean or P3-only) from a truncated review
    is recorded but never closes the stage (decision review 2026-11-16).
    """
    value = parse_json(data.decode('utf-8'))
    steps = (facts.get('finalize') or {}).get('steps_before')
    steps = steps if type(steps) is int and steps >= 0 else 0
    findings = value.get('findings') if type(value) is dict else None
    reported = [f for f in findings or () if type(f) is dict and f.get('severity') in ('P0', 'P1', 'P2')]
    # Reported defects decide: a truncated reviewer's P0-P2 findings must not be lost.
    satisfied = bool(reported)
    # The verdict is derived from the findings (a P0/P1 means REWORK). The truncation gap blocks only beside a
    # P0/P1; beside P2 findings it is a noted gap, so the review stays an ACCEPT that carries them and satisfies
    # the stage, instead of ending the run as an evidence gap.
    blocking = any(f['severity'] in ('P0', 'P1') for f in Review.load(data.decode('utf-8')).findings)
    if satisfied:
        value['limitations'] = list(value.get('limitations') or []) + [
            {'gap': FINALIZED_LIMITATION.format(steps=steps), 'blocks': blocking}]
        encoded = json.dumps(value, ensure_ascii=False).encode('utf-8')
        verdict = Review.load(encoded.decode('utf-8')).verdict
        if len(encoded) > RESPONSE_LIMIT:
            raise ValueError('repository review report exceeds limit')
        data = encoded
    else:
        verdict = Review.load(data.decode('utf-8')).verdict
    detail = ('finalized=true;coverage=truncated;finalized_verdict=' + verdict
              + ';stage_satisfied=' + str(satisfied).lower()
              + ';finalized_findings=' + str(len(findings or ())))
    return data, detail, satisfied


def salvage_finalized(data, facts):
    """Keep the P0-P2 findings of a finalized answer that broke the report contract.

    A truncated, tools-off answer can add stray fields. Its well-formed P0-P2 findings
    become a review with the truncation limitation (REWORK when a P0/P1 is among them,
    otherwise an evidence gap that still carries them); anything else returns None
    (a failed finalize). The caller reads the verdict from the review it gets back, not from this function.
    """
    try:
        final, _ = repository_response_parts(data)
        value = parse_json(final)
    except (ValueError, UnicodeError):
        return None
    if type(value) is not dict or type(value.get('findings')) is not list:
        return None
    fields = sorted(FINDING_FIELDS - {'id'})

    def valid(finding):
        """One finding passes when a review holding only it loads: a malformed P2 never costs a valid P0."""
        if type(finding) is not dict or finding.get('severity') not in ('P0', 'P1', 'P2') or not set(finding) >= set(fields):
            return False
        probe = {'coverage': 'probe',
                 'findings': [{'id': 'F1', **{k: finding[k] for k in fields}}], 'limitations': []}
        try:
            Review.load(json.dumps(probe, ensure_ascii=False))
        except (ValueError, UnicodeError, TypeError):
            return False
        return True

    kept = [f for f in value['findings'] if valid(f)]
    if not kept:
        return None

    def claims_blocker(finding):
        """A finding that failed validation may still have been a P0/P1; only a clear P2/P3 is safe to drop."""
        return not (type(finding) is dict and finding.get('severity') in ('P2', 'P3'))

    def readable(value):
        """A carried text is only as good as `Review.load` finds it: the final load fails on any other."""
        try:
            checked_text(value, 'carried text', NATIVE_RECORD_BYTES)
            return True
        except ContractError:
            return False

    def named(position, finding):
        label = finding.get('id') if type(finding) is dict and type(finding.get('id')) is str else ''
        title = finding.get('title') if type(finding) is dict and type(finding.get('title')) is str else ''
        if not (readable(label.strip()[:40] or 'x') and readable(title.strip()[:120] or 'x')):
            return '#%d' % position
        return ('#%d %s %s' % (position, label.strip()[:40], title.strip()[:120])).strip()

    # A dropped finding must never lower the stage: the answer's own blocking limitations stay, and a dropped
    # P0/P1 becomes a blocking gap of its own, so the review cannot end as an ACCEPT without it.
    carried, seen, unreadable = [], set(), False
    declared = value.get('limitations', [])
    if type(declared) is not list:
        unreadable = True
    for item in declared if type(declared) is list else ():
        if (type(item) is dict and set(item) == {'gap', 'blocks'} and readable(item['gap'])
                and type(item['blocks']) is bool):
            if item['gap'] not in seen:
                seen.add(item['gap'])
                carried.append({'gap': item['gap'], 'blocks': item['blocks']})
        else:
            unreadable = True
    names = [named(i, f) for i, f in enumerate(value['findings'], start=1) if not valid(f) and claims_blocker(f)]
    carried += [{'gap': 'a reported P0/P1 could not be validated: ' + name, 'blocks': True} for name in dict.fromkeys(names)]
    if unreadable:
        # A limitation that does not parse may have been a blocker; keep the stage blocked rather than guess.
        carried.append({'gap': 'a reported limitation could not be validated', 'blocks': True})
    findings = [{'id': 'F%d' % index, **{k: f[k] for k in fields}} for index, f in enumerate(kept, start=1)]
    coverage = value.get('coverage') if type(value.get('coverage')) is str and value['coverage'].strip() else 'Finalized review'
    steps = (facts.get('finalize') or {}).get('steps_before')
    report = {'coverage': coverage, 'findings': findings,
              'limitations': carried + [{'gap': FINALIZED_LIMITATION.format(steps=steps if type(steps) is int else 0),
                                         'blocks': False}]}
    encoded = json.dumps(report, ensure_ascii=False)
    try:
        loaded = Review.load(encoded)
        # The truncation gap blocks only beside a P0/P1 (after the host's own severity rules).
        if any(f['severity'] in ('P0', 'P1') for f in loaded.findings):
            report['limitations'][-1]['blocks'] = True
            encoded = json.dumps(report, ensure_ascii=False)
            Review.load(encoded)
    except (ValueError, UnicodeError):
        return None
    if len(encoded.encode('utf-8')) > RESPONSE_LIMIT:
        return None  # The memory guard fails explicitly; a salvage never trims findings to fit.
    return encoded.encode('utf-8')


def attempt_detail(result, visible, sanitation, repository, response_contract, hybrid_state):
    """Short, fixed-vocabulary attempt facts; never model text or diagnostics."""
    from .core import digest
    detail = ('instruction-read-only-cli;visibility=' + sanitation['state'] + ';packet_sha256=' + digest(visible.hex())
              + ';served_model=unknown;phase=provider-attempt')
    facts = result.result if type(result.result) is dict else None
    if facts is None:
        return detail
    if facts.get('quota_scope') in ('model', 'pool', 'unknown'):
        detail += ';quota_scope=' + facts['quota_scope']
    detail += ';review_access=' + ('repository' if repository else 'packet')
    if repository:
        detail += ';response_contract=' + response_contract
    session_id = facts.get('session_id')
    if isinstance(session_id, str) and re.fullmatch(r'ses_[A-Za-z0-9_]{1,196}', session_id):
        detail += ';session_id=' + session_id
    names = facts.get('tool_names')
    if isinstance(names, list) and all(isinstance(n, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,80}', n) for n in names):
        detail += ';tool_names=' + ','.join(names)
    for key in ('stream_valid', 'tool_events_observed', 'step_budget_reached', 'variant_unavailable',
                'partial_tail_dropped'):
        if type(facts.get(key)) is bool:
            detail += ';' + key + '=' + str(facts[key]).lower()
    if hybrid_state is not None:
        detail += ';review_input=' + hybrid_state
    if isinstance(facts.get('variant'), str) and re.fullmatch(r'[a-z]{1,16}', facts['variant']):
        detail += ';variant=' + facts['variant']
    for key in ('events_observed', 'steps_observed'):
        if type(facts.get(key)) is int:
            detail += ';' + key + '=' + str(facts[key])
    if type(facts.get('first_event_seconds')) in (int, float):
        detail += ';first_event_seconds=' + str(facts['first_event_seconds'])
    if facts.get('stop_reason') in ('first-event', 'inactivity', 'step-silence', 'generation-budget', 'soft-budget'):
        detail += ';stop_reason=' + facts['stop_reason']
    budget = facts.get('review_budget')
    if type(budget) is dict and type(budget.get('generation_seconds')) is int:
        detail += ';review_budget_seconds=' + str(budget['generation_seconds'])
        if type(budget.get('soft_seconds')) is int:
            detail += ';soft_budget_seconds=' + str(budget['soft_seconds'])
    finalize = facts.get('finalize')
    if type(finalize) is dict:
        detail += ';finalize_status=' + (finalize.get('status') if finalize.get('status') in (
            'completed', 'timeout', 'failed', 'denied', 'cancelled', 'cleanup-unknown', 'output-limit') else 'other')
        detail += ';finalize_answered=' + str(finalize.get('answered') is True).lower()
        if type(finalize.get('seconds')) in (int, float):
            detail += ';finalize_seconds=' + str(finalize['seconds'])
    if result.status == 'failed':
        for key in ('reason', 'phase', 'native_status'):
            value = facts.get(key)
            if type(value) is str and re.fullmatch(r'[a-z0-9-]{1,80}', value):
                detail += ';startup_' + key + '=' + value
        for key in ('provider_dispatched', 'root_reaped', 'cleanup_complete'):
            value = facts.get(key)
            if type(value) is bool:
                detail += ';startup_' + key + '=' + str(value).lower()
    return detail


class ReviewBundleError(ContractError):
    """Fixed public category only; never include a model response or exception text."""
    CODES = frozenset({'bundle-invalid', 'review-json-invalid', 'accept-extra-text'})

    def __init__(self, code):
        if code not in self.CODES:
            raise ValueError('unknown review bundle error')
        self.code = code
        super().__init__('opencode-' + code)


def report_packet(prompt, report_path):
    """Source stays read-only; one task-owned report is the sole write exception."""
    return (prompt + "\n\nOpenCode report protocol (overrides output instructions and permits only this report write):\n"
            "Do not edit source or run project code. The sole permitted write is the report file at "
            + json.dumps(str(report_path)) + ". Write exactly one strict JSON object following the "
            "review contract there, without Markdown, prose, duplicate keys or additional fields. "
            "Put every finding in that report. Your final assistant text must be exactly "
            "REVIEW_JSON_WRITTEN. Do not announce progress or put findings in chat.\n")


def decode_review_bundle(raw):
    """Preserve all text and fail closed on any conversational ACCEPT ambiguity."""
    try:
        bundle = parse_json(raw)
    except (ValueError, UnicodeError):
        raise ReviewBundleError('bundle-invalid') from None
    if (type(bundle) is not dict or set(bundle) != {'schema', 'review_json', 'assistant_text'}
            or type(bundle['schema']) is not int or bundle['schema'] != 2
            or type(bundle['review_json']) is not str or type(bundle['assistant_text']) is not list
            or any(type(t) is not str for t in bundle['assistant_text'])):
        raise ReviewBundleError('bundle-invalid')
    try:
        value = parse_json(bundle['review_json'])  # Unlike Review.load, no Markdown fences.
        review = Review.load(json.dumps(value, ensure_ascii=False))
    except (ValueError, UnicodeError):
        raise ReviewBundleError('review-json-invalid') from None
    texts = bundle['assistant_text']
    # Only a clean ACCEPT (no findings) forbids extra text. An ACCEPT that carries P2/P3 findings, like any
    # review with findings, keeps every assistant text in the summary below, so no conversational finding is hidden.
    clean = review.verdict == 'ACCEPT' and not review.findings
    if clean and any(t.strip() not in ('', 'REVIEW_JSON_WRITTEN') for t in texts):
        raise ReviewBundleError('accept-extra-text')
    if texts and not clean:
        value['coverage'] += '\n\nTransport transcript (all assistant text events):\n' + '\n\n'.join(texts)
    response = json.dumps(value, ensure_ascii=False)
    try:
        Review.load(response)  # Enforce field limits after preserving the transcript, without truncation.
    except (ValueError, UnicodeError):
        raise ReviewBundleError('review-json-invalid') from None
    return response


class UnavailableNativeReserve:
    """Installed OpenCode-only runs never silently start another native harness."""
    def preflight(self, route, task, deadline):
        return Capability('unavailable', 'native-reserve-needs-host-driver')
    preflight_verification = preflight

    def capability(self, route):
        return self.preflight(route, None, None)

    def invoke(self, route, prompt, task, deadline):
        return Reply('unavailable', detail='native-reserve-needs-host-driver',
                     queue_evidence=sender_unavailable(route, 'model-unavailable'), model_dispatched=False)
    invoke_verification = invoke


class TailScopedNative:
    """Under --opencode-cli, a real native adapter only for the step into a Claude tail.

    The Runner and queued verifier call the *_before_tail entries only for a
    Codex reserve immediately before a Claude tail; every other entry answers
    as the unavailable reserve did before tails existed.
    """
    def __init__(self, native, unavailable):
        self.native = native
        self.unavailable = unavailable

    def preflight(self, route, task, deadline):
        return self.unavailable.preflight(route, task, deadline)
    preflight_verification = preflight

    def capability(self, route):
        return self.unavailable.capability(route)

    def invoke(self, route, prompt, task, deadline):
        return self.unavailable.invoke(route, prompt, task, deadline)

    def invoke_verification(self, route, prompt, task, deadline):
        return self.unavailable.invoke_verification(route, prompt, task, deadline)

    def preflight_before_tail(self, route, task, deadline):
        return self.native.preflight(route, task, deadline)

    @property
    def preflight_observation(self):
        return getattr(self.native, 'preflight_observation', None)

    def invoke_before_tail(self, route, prompt, task, deadline):
        return self.native.invoke_before_tail(route, prompt, task, deadline)

    def invoke_verification_before_tail(self, route, prompt, task, deadline):
        return self.native.invoke_verification_before_tail(route, prompt, task, deadline)


class ClaudeBudgetFence:
    """Deny known Claude identities locally, before touching an OpenCode adapter."""
    def __init__(self, adapter, registry):
        self.adapter = adapter
        self.registry = registry

    def __getattr__(self, name):
        method = getattr(self.adapter, name)
        if name == 'invoke_verification':
            def guarded(route, *args, **kwargs):
                return (Reply('policy', detail='claude-budget-reserved-on-codex') if self._blocked(route)
                        else method(route, *args, **kwargs))
            return guarded
        return method

    def _blocked(self, route):
        return route_is_claude_identity(route, self.registry)

    def capability(self, route, **kwargs):
        return (Capability('unavailable', 'claude-budget-reserved-on-codex') if self._blocked(route)
                else self.adapter.capability(route, **kwargs))

    def preflight(self, route, task, deadline):
        return (Capability('unavailable', 'claude-budget-reserved-on-codex') if self._blocked(route)
                else self.adapter.preflight(route, task, deadline))

    preflight_verification = preflight

    def invoke(self, route, prompt, task, deadline):
        return (Reply('policy', detail='claude-budget-reserved-on-codex') if self._blocked(route)
                else self.adapter.invoke(route, prompt, task, deadline))

    def invoke_frozen(self, route, prompt, task, deadline, registry_sha256):
        return (Reply('policy', detail='claude-budget-reserved-on-codex') if self._blocked(route)
                else self.adapter.invoke_frozen(route, prompt, task, deadline, registry_sha256))

    def invoke_verification_frozen(self, route, prompt, task, deadline, registry_sha256):
        return (Reply('policy', detail='claude-budget-reserved-on-codex') if self._blocked(route)
                else self.adapter.invoke_verification_frozen(route, prompt, task, deadline, registry_sha256))


def review_workspaces(task):
    """Every target repository the data policy judges; any Vault target excludes.

    Repository identity is only inspected when the model is a training model.
    """
    return tuple(getattr(target, 'repo', None) for target in task.targets)


class OpenCodeRoleAdapter:
    def __init__(self, *, process=None, resolver=None, registry=None, response_only=False, settings_sha256=None,
                 context=(), policy=None, repository_review=False, explicit_review_seconds=None):
        self.process = process or Process()
        self.resolver = resolver or (lambda: shutil.which(os.environ.get('OCW_OPENCODE_BIN') or 'opencode'))
        self.registry = registry if registry is not None else default_registry()
        self.response_only = response_only
        self.settings_sha256 = settings_sha256
        self.context = tuple(context)
        if type(repository_review) is not bool:
            raise ValueError('repository review selection must be boolean')
        self.repository_review = repository_review
        if explicit_review_seconds is not None and (type(explicit_review_seconds) is not dict or any(
                role not in EXPLICIT_ROLE_TAGS or type(seconds) is not int or not 1 <= seconds <= 86400
                for role, seconds in explicit_review_seconds.items())):
            raise ValueError('explicit review budgets must map Critic roles to bounded seconds')
        self.explicit_review_seconds = dict(explicit_review_seconds or {})
        from opencode_run import OpenCodeRun
        from opencode_policy import training_models
        self.run_state = OpenCodeRun(policy, clock=lambda: time.monotonic(), cancelled=self.process.cancel.is_set if hasattr(self.process, "cancel") else None,
                                     training=training_models(self.registry.data()['models']))
        self.models = admitted_models(self.registry)
        self.paid_models = {model: alias for model, alias in admitted_models(self.registry, paid=True).items()
                            if model not in self.models}

    def _explicit_seconds(self, route):
        """An explicit --timeout ROLE=N for a role this route serves, else None.

        The adapter is shared by every role; queue routes carry their role tags
        (general and specialist share `efficient`), so only those roles apply.
        """
        tags = set(getattr(route, 'tags', ()) or ())
        values = [seconds for role, seconds in self.explicit_review_seconds.items()
                  if EXPLICIT_ROLE_TAGS[role] in tags]
        return max(values) if values else None

    def capability(self, route, *, response_only=None, queued_strong=False):
        response_only = self.response_only if response_only is None else response_only
        admitted = route.model in self.models and route.billing == 'free'
        admitted = admitted or response_only and route.model in self.paid_models and route.billing in ('metered','subscription')
        if not admitted or ('frontier' in route.tags and not route.model.startswith('opencode-go/')) or ('strong' in route.tags and not queued_strong):
            return Capability('unavailable', 'opencode-free-cheap-only')
        if not self.resolver():
            return Capability('unavailable', 'opencode-cli-not-found')
        return Capability('available', ('cli-present-response-request-only' if response_only else 'cli-present-free-request-only')
                          + ';access-and-served-identity-unverified')

    def preflight(self, route, task, deadline):
        return self.capability(route)  # no auth, refresh, provider or model call

    def invoke(self, route, prompt, task, deadline):
        if self.response_only:
            return self._invoke_response(route, prompt, task, deadline, self.registry.sha256)
        return self._invoke(route, prompt, task, deadline)

    def invoke_frozen(self, route, prompt, task, deadline, registry_sha256):
        return self._invoke_response(route, prompt, task, deadline, registry_sha256, queued_strong=True)

    def invoke_verification_frozen(self, route, prompt, task, deadline, registry_sha256):
        return self._invoke_response(route, prompt, task, deadline, registry_sha256,
                                     queued_strong=True,response_contract='verification')

    def _invoke_response(self, route, prompt, task, deadline, registry_sha256, *, queued_strong=False,response_contract='review'):
        """Acquire direct calls too; a dispatcher lease must not be acquired twice."""
        if response_contract not in ('review','verification'):
            raise ValueError('unsupported repository response contract')
        if getattr(self.run_state.local, 'model', None) == route.model:
            return self._invoke_response_admitted(route, prompt, task, deadline, registry_sha256,
                                                  queued_strong=queued_strong,response_contract=response_contract)
        from types import SimpleNamespace
        from opencode_run import AdmissionStopped
        try:
            with self.run_state.admit(SimpleNamespace(route=route), deadline):
                return self._invoke_response_admitted(route, prompt, task, deadline, registry_sha256,
                                                      queued_strong=queued_strong,response_contract=response_contract)
        except AdmissionStopped as error:
            return Reply(error.status, detail='admission-' + error.status,
                         queue_evidence=sender_stopped(route, error.status), model_dispatched=False)

    def _invoke_response_admitted(self, route, prompt, task, deadline, registry_sha256, *, queued_strong=False,response_contract='review'):
        """Frozen queue reviews receive sanitized evidence and read-only instructions."""
        excluded = self.run_state.exclusion(route.model, workspace=review_workspaces(task))
        if excluded:
            return Reply('unavailable', detail=excluded,
                         queue_evidence=sender_unavailable(route, 'model-unavailable'), model_dispatched=False)
        total_deadline = deadline
        if total_deadline - time.monotonic() <= 3:
            return Reply('timeout', detail='deadline-before-dispatch;worker_dispatched=false',
                         queue_evidence=sender_stopped(route, 'timeout'))
        installed_cli = os.environ.get('OCW_OPENCODE_API', 'cli') == 'cli'
        deadline = total_deadline - TARGET_VERIFICATION_SECONDS
        if installed_cli:
            generation_budget = generation_seconds(route.runtime, route.model, route.timeout_seconds)
            if deadline - time.monotonic() < generation_budget:
                return Reply('timeout', detail='whole-attempt-budget-insufficient;worker_dispatched=false',
                             queue_evidence=sender_stopped(route, 'timeout'))
            preparation_deadline = min(deadline - generation_budget,
                                       time.monotonic() + PACKET_PREPARATION_SECONDS)
        else:
            # Explicit legacy v1/v2 qualification retains its separate bounds.
            deadline = min(deadline, time.monotonic() + (60 if route.billing in ('metered', 'subscription') else 30))
            preparation_deadline = deadline
        cap = self.capability(route, response_only=True, queued_strong=queued_strong)
        if cap.status != 'available':
            return Reply('unavailable', detail=cap.detail,
                         queue_evidence=sender_unavailable(route) if cap.detail == 'opencode-cli-not-found' else None)
        if len(task.targets) != 1 or not hasattr(task.targets[0], 'repo'):
            return Reply('unavailable', detail='response-only-single-git-target-required',
                         queue_evidence=sender_unavailable(route, 'model-unavailable'))
        from .git_target import Git
        from .core import digest
        from model_registry import Registry
        sys.path.insert(0, str(WORKER.parent))
        from response_pool import attempt, packet_evidence, PACKET_LIMIT
        from response_startup import startup, StartupLimitation
        from agent_transport.response_packet import PacketUnavailable
        spec = importlib.util.spec_from_file_location('critic_queue_worker', WORKER)
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
        # A document target has no base/head and no repository to browse: it is
        # reviewed tools-off from its verified, scanned text.
        from .core import ArtifactTarget
        artifact_review = isinstance(task.targets[0], ArtifactTarget)
        repository_review = self.repository_review and not artifact_review
        attempt_entered = False
        result = None
        checkout_before = None
        hybrid_state = None
        phase = "packet-preparation"
        try:
            if self.registry.sha256 != registry_sha256:
                return Reply('invalid-output', detail='response-registry-drift')
            git = Git()
            from agent_transport.response_packet import prepare_review_packet
            if installed_cli and repository_review:
                # Diff input: the agent keeps read-only repository tools, and the
                # scanned diff arrives up front so it need not rediscover it turn
                # by turn; it reads only the changed code it needs.
                git.verify(task, deadline=preparation_deadline)
                checkout_before = git.checkout_digest(task.targets[0].repo, deadline=preparation_deadline)
                from agent_transport.response_packet import prepare_hybrid_packet
                target = task.targets[0]
                try:
                    hybrid, omitted = prepare_hybrid_packet(prompt, (target.repo, target.base, target.head),
                        git_executable=git.executable, scan=packet_evidence, process=self.process,
                        deadline=preparation_deadline, packet_limit=PACKET_LIMIT)
                    visible, sanitation = packet_evidence(hybrid, process=self.process,
                                                          deadline=preparation_deadline)
                    hybrid_state = 'attached;omitted=' + str(len(omitted))
                except (PacketUnavailable, ValueError, UnicodeError) as error:
                    observed = getattr(error, 'process_observation', None)
                    if isinstance(error, PacketUnavailable) and (error.status != 'invalid-output' or (
                            observed is not None and not (observed.root_reaped and observed.cleanup_complete))):
                        # Denial, cancellation, timeout and a preparation child
                        # without retirement proof still stop (cleanup-unknown).
                        raise
                    # Attaching evidence is an optimisation: when it cannot be
                    # prepared, keep the earlier prompt-only input. The agent
                    # still reads the frozen checkout with its own tools.
                    visible, sanitation = packet_evidence((prompt + '\n\nNo prepared diff or file text '
                        'is attached; read the exact base-to-head diff and the changed files with your '
                        'read-only tools.').encode('utf-8'), process=self.process, deadline=preparation_deadline)
                    hybrid_state = 'prompt-only'
                git.verify(task, deadline=preparation_deadline)
            elif artifact_review:
                from .artifacts import verify as verify_artifact
                git.verify(task, deadline=preparation_deadline)
                document = verify_artifact(task.targets[0], deadline=preparation_deadline).decode('utf-8')
                visible, sanitation = packet_evidence((prompt + '\n\nDocument under review (' + task.targets[0].path
                    + '):\n' + document).encode('utf-8'), process=self.process, deadline=preparation_deadline)
            else:
                prepared = prepare_review_packet(prompt,
                    [(t.repo, t.base, t.head) for t in task.targets],
                    git_executable=git.executable, scan=packet_evidence,
                    verify=lambda expires: git.verify(task, deadline=expires),
                    process=self.process, deadline=preparation_deadline, packet_limit=PACKET_LIMIT,
                    diff_process=Process, context=self.context)
                visible, sanitation = prepared.content, prepared.sanitation
            alias = {**self.models, **self.paid_models}[route.model]
            identity = self.registry.data()['models'][alias]
            model = {'actual_model': route.model, 'alias': alias, 'provider': identity['provider'], 'cwd': task.targets[0].repo, 'policy': self.run_state.policy,
                     'training_workspaces': list(review_workspaces(task)), 'training': sorted(self.run_state.training)}
            if installed_cli and repository_review:
                from opencode_policy import review_budget
                model['review_access'] = 'repository'
                model['response_contract'] = response_contract
                # Every Critic task carries its risk; anything else gets the widest budget.
                risk = getattr(task, 'risk', 4)
                explicit = self._explicit_seconds(route)
                if explicit is not None:
                    # The owner chose a longer budget for this role (large PR):
                    # honour it, never beyond the generation time this route was granted.
                    explicit = min(explicit, generation_seconds(route.runtime, route.model, route.timeout_seconds))
                budget = review_budget(risk if type(risk) is int and 0 <= risk <= 4 else 4, explicit=explicit)
                model['review_budget'] = budget
                if route.effort is not None:
                    # The route's reasoning effort reaches OpenCode as a model
                    # variant; the capability table is checked in response_cli.
                    model['variant'] = route.effort
            from config_routes import OPENCODE_ALIASES
            if 'execution' in identity and (alias not in OPENCODE_ALIASES or identity['provider'] == 'opencode-go'):
                from config_routes import packet_execution_contract
                model['execution_contract'] = packet_execution_contract(alias, identity,
                    settings_sha256=self.settings_sha256, registry_sha256=registry_sha256)
            excluded = self.run_state.exclusion(route.model, workspace=review_workspaces(task))
            if excluded:
                return Reply('unavailable', detail=excluded,
                             queue_evidence=sender_unavailable(route, 'model-unavailable'), model_dispatched=False)
            attempt_entered = True
            phase = "provider-attempt"
            result, data = attempt(self.resolver(), model, visible, process=self.process, deadline=deadline,
                quota_observed=api.free_quota_observed, startup=startup, route=route)
            validation_error = validation_phase = None
            if installed_cli and repository_review and result.status == 'completed':
                validation_phase = ('repository-verification-validation' if response_contract == 'verification'
                                    else 'repository-report-validation')
                try:
                    data = (repository_verification_text(data) if response_contract == 'verification'
                            else repository_review_text(data))
                except (OSError, ValueError, UnicodeError) as error:
                    # A rejected answer still needs the target and checkout
                    # checks below before its retirement facts may be carried.
                    validation_error = error
            self.run_state.observe(route.model, result)
            # Retirement can consume the attempt cap after a typed quota
            # record. Verify both eligible outcomes within the original total
            # budget, never an expired per-attempt or unbounded deadline.
            phase = "post-target-verification"
            verification_deadline = min(total_deadline, time.monotonic() + 3)
            git.verify(task, deadline=verification_deadline)
            if checkout_before is not None:
                # The reviewer read this checkout with tools. A tracked change,
                # a new untracked file or a newly created ignored path withholds
                # every advance proof; content changes inside ignored paths that
                # already existed are not seen (see Git.checkout_digest).
                require(git.checkout_digest(task.targets[0].repo, deadline=verification_deadline)
                        == checkout_before, 'reviewed checkout changed during the attempt')
            if (validation_error is not None and response_contract == 'review' and type(result.result) is dict
                    and result.result.get('finalized') is True):
                salvaged = salvage_finalized(data, result.result)
                if salvaged is not None:
                    # Its reported defects stand: a REWORK beside a P0/P1, otherwise the evidence gap it carries.
                    data, validation_error = salvaged, None
                    result.result['finalized_detail'] = ('finalized=true;coverage=truncated;finalized_verdict='
                                                         + Review.load(salvaged.decode('utf-8')).verdict
                                                         + ';salvaged=true;stage_satisfied=true')
            if (validation_error is not None and response_contract == 'review' and type(result.result) is dict
                    and result.result.get('finalized') is True):
                # A truncated, tools-off answer that breaks the report contract
                # (prose, bad JSON, a self-contradictory verdict) is a failed
                # finalize: hand the frozen task on, never hold it for assessment.
                return Reply('timeout', detail='finalized=true;coverage=truncated;finalize_rejected=true;'
                                 + attempt_detail(result, visible, sanitation, True, response_contract, hybrid_state),
                             queue_evidence=DispatchEvidence('started', root_reaped=True, cleanup_complete=True,
                                 proof_kind='readonly-repository-attempt', proof_sha256=digest({
                                     'model': route.model, 'status': 'timeout', 'review_access': 'repository',
                                     'finalized': True, 'rejected': True,
                                     'response_sha256': hashlib.sha256(data).hexdigest()})))
            if validation_error is not None:
                phase = validation_phase
                raise validation_error
            if (installed_cli and repository_review and result.status == 'completed'
                    and response_contract == 'review' and type(result.result) is dict
                    and result.result.get('finalized') is True
                    and 'finalized_detail' not in result.result):
                try:
                    data, finalized_detail, satisfied = finalized_review(data, result.result)
                except (ValueError, UnicodeError):
                    # A finalized answer that cannot carry its truncation
                    # limitation is a failed finalize: hand the task on.
                    finalized_detail, satisfied = 'finalized=true;coverage=truncated;finalize_rejected=true', False
                if not satisfied:
                    # A truncated review may report defects but never closes a
                    # stage on ACCEPT, INSUFFICIENT_EVIDENCE or polish alone:
                    # the retired attempt hands the frozen task to the next route.
                    return Reply('timeout', detail=finalized_detail + ';' + attempt_detail(
                                     result, visible, sanitation, repository_review and installed_cli,
                                     response_contract, hybrid_state),
                                 queue_evidence=DispatchEvidence('started', root_reaped=True,
                                     cleanup_complete=True, proof_kind='readonly-repository-attempt',
                                     proof_sha256=digest({'model': route.model, 'status': 'timeout',
                                         'review_access': 'repository', 'finalized': True,
                                         'response_sha256': hashlib.sha256(data).hexdigest()})))
                result.result['finalized_detail'] = finalized_detail
            elif (installed_cli and repository_review and result.status == 'completed'
                    and response_contract == 'review' and type(result.result) is dict
                    and 'finalized_detail' not in result.result
                    and any(type(g) is dict and g.get('blocks') is True
                            for g in parse_json(data.decode('utf-8')).get('limitations') or ())
                    and not any(f.get('severity') in ('P0', 'P1', 'P2')
                                for f in parse_json(data.decode('utf-8')).get('findings') or ())):
                # A cheap reviewer that could not conclude hands the frozen task
                # to the next route (the native reserve last) instead of blocking
                # the whole ladder; its answer stays in the attempt detail.
                return Reply('timeout', detail='insufficient-evidence-handed-on;' + attempt_detail(
                                 result, visible, sanitation, True, response_contract, hybrid_state),
                             queue_evidence=DispatchEvidence('started', root_reaped=True,
                                 cleanup_complete=True, proof_kind='readonly-repository-attempt',
                                 proof_sha256=digest({'model': route.model, 'status': 'timeout',
                                     'review_access': 'repository', 'verdict': 'INSUFFICIENT_EVIDENCE',
                                     'response_sha256': hashlib.sha256(data).hexdigest()})))
        except PacketUnavailable as error:
            if attempt_entered:
                return Reply(error.status, detail='response-attempt-unavailable;provider_dispatched=unknown')
            observation = error.process_observation
            proof = DispatchEvidence('not-started', generation_started=False, tool_effects=False,
                root_reaped=observation.root_reaped if observation is not None else None,
                cleanup_complete=observation.cleanup_complete if observation is not None else None,
                proof_kind='sender-not-dispatched', proof_sha256=digest({
                    'route': route.id, 'task': task.fingerprint, 'status': error.status,
                    'stage': 'bounded-diff-preparation', 'provider_dispatched': False}))
            status = ('cleanup-unknown' if observation is not None
                      and not (observation.root_reaped and observation.cleanup_complete)
                      and error.status not in ('denied', 'cancelled') else error.status)
            return Reply(status, detail=error.reason + ';provider_dispatched=false',
                         queue_evidence=proof, process_observation=error.process_observation)
        except StartupLimitation as error:
            native = error.metadata.get('native_status')
            status = native if native in ('denied', 'cleanup-unknown', 'cancelled') else 'failed'
            dispatched = 'false' if error.metadata.get('provider_dispatched') is False else 'unknown'
            return Reply(status, detail='response-startup-' + error.code + ';provider_dispatched=' + dispatched)
        except (OSError, ValueError, UnicodeError) as error:
            from .process import ProcessObservation
            observation = (result.result.get('process_observation') if result is not None
                           and type(result.result) is dict else None)
            detail = 'response-' + phase + '-unavailable;provider_dispatched=' + ('unknown' if attempt_entered else 'false')
            detail += ';site=' + exception_site(error)
            if isinstance(error, ReviewContractError):
                # Keep the fixed review-contract code, so a self-contradictory verdict is
                # held by the queue like one rejected by the Runner's own Review.load.
                detail += ';phase=review-validation;reason=' + error.code
            elif str(error) == 'multiple repository review reports':
                # Two complete reports are answers, not a broken format: hold them too.
                detail += ';phase=review-validation;reason=multiple-reports'
            return Reply('denied' if isinstance(error, PermissionError) else 'invalid-output',
                detail=detail,
                # A changed target or checkout after the attempt withholds the
                # adapter's proof: the queue must reconcile, never advance.
                queue_evidence=(result.evidence if result is not None
                                and phase != 'post-target-verification' else None),
                process_observation=ProcessObservation(**observation) if observation is not None else None)
        from .process import ProcessObservation
        observation = result.result.get('process_observation') if type(result.result) is dict else None
        detail = attempt_detail(result, visible, sanitation, repository_review and installed_cli,
                                response_contract, hybrid_state)
        if type(result.result) is dict and type(result.result.get('finalized_detail')) is str:
            detail = result.result['finalized_detail'] + ';' + detail
        return Reply(result.status, data.decode('utf-8') if data is not None else '', actual_model=None,
                     detail=detail, queue_evidence=result.evidence,
                     process_observation=ProcessObservation(**observation) if observation is not None else None)

    def _invoke(self, route, prompt, task, deadline, registry_sha256=None):
        unknown = ';role_usage_coverage=unknown;replay=false'
        cap = self.capability(route)
        if cap.status != 'available':
            return Reply('unavailable', detail=cap.detail + ';worker_dispatched=false' + unknown,
                         queue_evidence=sender_unavailable(route) if cap.detail == 'opencode-cli-not-found' else None)
        budget = deadline - time.monotonic()
        if budget <= 3:
            return Reply('timeout', detail='deadline-before-dispatch;worker_dispatched=false' + unknown,
                         queue_evidence=sender_stopped(route, 'timeout'))
        excluded = self.run_state.exclusion(route.model, workspace=review_workspaces(task))
        if excluded:
            # The child worker sees only the first target; judge every target here.
            return Reply('unavailable', detail=excluded + ';worker_dispatched=false' + unknown,
                         queue_evidence=sender_unavailable(route, 'model-unavailable'), model_dispatched=False)
        cwd = str(Path(task.targets[0].repo).resolve())
        with tempfile.TemporaryDirectory(prefix='critic-free-role-') as directory:
            packet = Path(directory) / 'packet.md'
            response_file = Path(directory) / 'response.utf8'
            report_file = Path(directory) / 'review.json'
            packet.write_text(report_packet(prompt, report_file), encoding='utf-8')
            argv = [sys.executable, str(WORKER), '--packet', str(packet), '--dir', cwd,
                    '--model', self.models[route.model], '--total-timeout', str(budget - 3),
                    '--supervised-group', '--telemetry-dir', str(Path(directory) / 'telemetry'),
                    '--response-file', str(response_file), '--review-result-file', str(report_file)]
            if registry_sha256 is not None:
                argv.extend(('--expected-model', route.model, '--expected-registry', registry_sha256))
            # Keep the shared ~/.claude/CLAUDE.md global file out of bounded review roles.
            env = dict(os.environ, PWD=cwd, MAESTRO_WORKER='opencode:' + self.models[route.model],
                       OPENCODE_DISABLE_CLAUDE_CODE_PROMPT='1')
            done = self.process.run(argv, cwd=cwd, data=b'', deadline=deadline, env=env)
            if not done.has_exit_result:
                status = done.status if done.status in ('timeout', 'cancelled', 'cleanup-unknown', 'denied') else 'failed'
                return Reply(status, detail='opencode-outcome-unknown' + unknown)
            stage = 'receipt'
            try:
                receipt = parse_json(done.stdout.decode('utf-8'))
                if (registry_sha256 is not None and type(receipt) is dict and
                        (receipt.get('requested_model') != self.models[route.model] or
                         receipt.get('resolved_model') != route.model)):
                    return Reply('invalid-output', detail='opencode-request-identity-mismatch' + unknown)
                if (done.exit_code == 1 and type(receipt) is dict
                        and receipt.get('status') == 'unavailable'
                        and receipt.get('worker_dispatched') is False
                        and receipt.get('requested_model') == self.models[route.model]
                        and receipt.get('resolved_model') == route.model
                        and receipt.get('outcome') != 'unknown'
                        and receipt.get('cleanup_outcome') != 'unknown'):
                    return Reply('unavailable', detail='opencode-sender-unavailable;worker_dispatched=false' + unknown,
                                 queue_evidence=sender_unavailable(route, 'model-unavailable'))
                if (done.exit_code != 0 or type(receipt) is not dict or receipt.get('status') != 'completed'
                        or type(receipt.get('worker_exit_code')) is not int or receipt['worker_exit_code'] != 0
                        or receipt.get('outcome') == 'unknown' or receipt.get('cleanup_outcome') == 'unknown'):
                    return Reply('failed', detail='opencode-worker-not-completed' + unknown)
                meta = receipt.get('response')
                if (type(meta) is not dict or type(meta.get('schema')) is not int or meta['schema'] not in (1, 2)
                        or meta.get('status') != 'complete'
                        or type(meta.get('text_events')) is not int or meta['text_events'] < 0
                        or (meta['schema'] == 1 and meta['text_events'] != 1)
                        or meta.get('limit_bytes') != RESPONSE_LIMIT
                        or type(meta.get('bytes')) is not int or not 0 < meta['bytes'] <= RESPONSE_LIMIT):
                    return Reply('invalid-output', detail='opencode-response-incomplete' + unknown)
                stage = 'artifact'
                fd = os.open(response_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, 'rb') as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        return Reply('invalid-output', detail='opencode-response-not-regular' + unknown)
                    data = stream.read(RESPONSE_LIMIT + 1)
                if len(data) != meta['bytes'] or hashlib.sha256(data).hexdigest() != meta.get('sha256'):
                    return Reply('invalid-output', detail='opencode-response-identity-mismatch' + unknown)
                stage = 'utf8'
                response = data.decode('utf-8', 'strict')
                if meta['schema'] == 2:
                    stage = 'bundle'
                    bundle = parse_json(response)
                    if type(bundle) is not dict or type(bundle.get('assistant_text')) is not list or len(bundle['assistant_text']) != meta['text_events']:
                        raise ContractError('opencode-text-count-mismatch')
                    response = decode_review_bundle(response)
            except ReviewBundleError as error:
                return Reply('invalid-output', detail='opencode-' + error.code + unknown)
            except UnicodeError:
                return Reply('invalid-output', detail='opencode-utf8-invalid' + unknown)
            except (OSError, ValueError):
                return Reply('invalid-output', detail='opencode-' + stage + '-invalid' + unknown)
        # Existing Runner performs strict Review.load; completed != approval.
        # Registry selection is not a provider-served model attestation.
        return Reply('completed', response, actual_model=None,
                     detail='requested_model=' + route.model + ';served_model=unknown'
                            + ';response_complete=true;response_bytes=' + str(len(data))
                            + ';response_sha256=' + hashlib.sha256(data).hexdigest() + unknown,
                     queue_evidence=DispatchEvidence('started', root_reaped=True, cleanup_complete=True))
