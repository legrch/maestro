"""Host planning, live in-memory reduction, and observational stats.

`critic.py host plan` supplies the calling host with a policy-bound request plan.
`host serve` keeps one HostReview in a live process while the calling host invokes
its own native tools. This CLI never starts a native agent or nested Codex CLI.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .budget import fable_obligation, freeze_modes
from .core import Config, ContractError, MigrationRequiredError, Task, parse_json, require
from .git_target import Git
from .host_policy import HostPolicy, HostSupport, host_codex_mode, plan_host, task_timeouts
from .route_names import observed_routes
from . import review_ladder, risk_policy
from .telemetry import JSONLStore, default_store, read_events, summarize, FILTER_FIELDS


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Host-native Critic planning, in-memory bridge and metadata-only analytics.")
    p.add_argument('operation', choices=('validate', 'plan', 'serve', 'stats', 'retention-preview', 'observe-startup', 'observe-packet', 'resolve-targets'))
    p.add_argument('--process-identity', help='Observe only the original birth identity captured by this bridge or packet process.')
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    p.add_argument('--task-config', type=Path,
                   help='Explicit chat/task settings above personal and shared defaults; frozen once per bridge.')
    p.add_argument('--harness')
    p.add_argument('--timeout', action='append', default=[], metavar='ROLE=SECONDS',
                   help='Task-only role deadline, 1..14400 seconds; replaces both configured caps for this role.')
    p.add_argument('--repo', action='append', default=[])
    p.add_argument('--base', action='append', default=[])
    p.add_argument('--head', action='append', default=[])
    p.add_argument('--risk', type=int, choices=range(5))
    p.add_argument('--profile', choices=('code', 'ready', 'gitlab-mr', 'document', 'decision'), default='code')
    p.add_argument('--intent')
    p.add_argument('--risk-basis')
    p.add_argument('--risk-trigger', action='append', default=[],
                   help='Consequence trigger from risk-policy.json; repeat. Required for plan/serve; sets the minimum --risk.')
    p.add_argument('--lens', action='append', default=[])
    p.add_argument('--with-fable', action='store_true', help='Attest an explicit owner request for the blind second review.')
    p.add_argument('--unavailable-route', action='append', default=[])
    p.add_argument('--capabilities-stdin', action='store_true', help='Read bounded metadata from the calling host, not a native-tool claim invented by this CLI.')
    p.add_argument('--telemetry-dir', type=Path, help='Exact dedicated private telemetry root; serve appends metadata, stats and retention-preview read it.')
    p.add_argument('--telemetry-input', type=Path, action='append', default=[],
                   help='Stats only: exact private journal file; repeat to aggregate stores, deduplicating event IDs.')
    p.add_argument('--group-by', choices=('combined', 'provenance'), default='combined',
                   help='Stats only: split existing groups by immutable run-start provenance.')
    p.add_argument('--stats-filter', action='append', default=[], metavar='FIELD=VALUE',
                   help='Stats only: exact provenance or assessment_kind filter; repeat for intersection.')
    p.add_argument('--since', help='Stats only: inclusive timezone-aware ISO timestamp for observations.')
    p.add_argument('--until', help='Stats only: inclusive timezone-aware ISO cutoff, including provenance.')
    p.add_argument('--audit-dir', type=Path, help='Opt-in existing private directory for bounded reviewer evidence; observational only, never resume or approval.')
    p.add_argument('--packet-transport', action='store_true', help='Explicitly qualified full-assignment file transport; requires --audit-dir and native read qualification.')
    p.add_argument('--verify-findings', action='store_true', help='Opt in to the finding verifier for this invocation; it is off by default (risk-policy.json verifier.default).')
    p.add_argument('--no-verify-findings', action='store_true', help='Never run the finding verifier for this invocation, even when the policy default or --verify-findings asks for it; emit explicit zero-call coverage.')
    p.add_argument('--post-merge-audit', action='store_true', help='Serve only: explicit post-merge audit; bypass the pre-dispatch merge guard.')
    p.add_argument('--cloud-ready', action='store_true', help='Cloud serve only: emit readiness after terminal setup; not native lifecycle evidence.')
    p.add_argument('--phase', choices=('checkpoint', 'merge-ready', 'feature-final'), default='merge-ready',
                   help='Review phase; checkpoint may only use one cheap optional review.')
    p.add_argument('--optional-review', action='store_true', help='Checkpoint only: allow at most one general review.')
    p.add_argument('--feature-id', help='Feature-final only: stable feature identifier.')
    p.add_argument('--feature-pr', type=int, action='append', default=[],
                   help='Feature-final only: associated PR number; repeatable.')
    p.add_argument('--expect-base', help='Formal phases: require resolved tip base to equal this SHA.')
    p.add_argument('--with-advisor', action='store_true',
                   help='Formal phases: attach optional non-gating DeepSeek advisor receipt.')
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.task_config is not None:
            require(args.harness in ('codex', 'claude-code'), 'task settings require an explicit supported harness')
            require(args.operation not in ('observe-startup', 'observe-packet', 'resolve-targets'),
                    'task settings require a configuration operation')
        if args.operation in ('observe-startup', 'observe-packet'):
            from .startup_observer import observe
            require(args.process_identity is not None and len(args.process_identity) <= 1024
                    and not args.repo and args.harness is None, 'startup observation requires only its original identity')
            result = observe(parse_json(args.process_identity))
            if args.operation == 'observe-packet':
                result.update(scope='original-packet-process', retry_authorized=False, review_accepted=False)
            print(json.dumps(result, separators=(',', ':')))
            return 0
        require(args.process_identity is None, 'process identity requires observe-startup')
        if args.operation == 'resolve-targets':
            require(args.repo and len(args.repo) == len(args.base) == len(args.head),
                    'target resolution requires one pinned base/head per repository')
            targets = [Git().resolve(repo, base, head) for repo, base, head in zip(args.repo, args.base, args.head)]
            print(json.dumps({'status':'resolved', 'provider_calls':0,
                              'targets':[{'repo':target.repo, 'base':target.base, 'head':target.head} for target in targets]},
                             separators=(',', ':')))
            return 0
        if args.task_config is not None:
            scripts = str(Path(__file__).resolve().parents[3] / 'scripts')
            if scripts not in sys.path:
                sys.path.insert(0, scripts)
            from spine_config import read_object
            task_config = read_object(args.task_config)
        else:
            task_config = None
        args.shared_ladder = (args.operation in ('plan', 'serve') and args.risk in range(1, 5)
                              and args.config.resolve() == Path(__file__).resolve().parents[1] / 'config.json'
                              and args.profile in ('code', 'ready', 'gitlab-mr') and args.phase != 'checkpoint'
                              and task_config is None)
        require(not args.with_fable or args.operation in ('plan', 'serve') and args.phase != 'checkpoint',
                'blind-fable-requires-a-formal-source-review')
        if args.shared_ladder:
            from .review_trigger import effective_risk, load_trigger
            pending = load_trigger(args.phase, args.optional_review, args.feature_id, args.feature_pr)
            ladder = review_ladder.resolve(risk_policy.load(), args.harness)
            ladder_risk = effective_risk(pending, args.risk)
            args.shared_modes = freeze_modes(ladder_risk)
            mode = args.shared_modes["codex_mode"] or "balanced"
            reviewer = review_ladder.tier(ladder, ladder_risk, mode)
            task_config = review_ladder.task_settings(ladder, ladder_risk, codex_mode=mode)
        # Compare effective settings AFTER task/personal precedence. Different
        # valid legacy selectors matter only if an inherited field disagrees.
        configs = [Config.configured(args.config, host=args.harness, task_config=task_config, worktree=Path(repo))
                   for repo in args.repo or [Path.cwd()]]
        config = configs[0]
        if args.shared_ladder:
            config = review_ladder.with_tier_effort(config, ladder_risk, reviewer)
        args.unavailable_route = observed_routes(args.unavailable_route, config.routes)
        require(all(candidate.settings.data() == config.settings.data()
                    and candidate.settings.legacy_cheap_fallback == config.settings.legacy_cheap_fallback
                    for candidate in configs[1:]), 'reviewed repositories resolve different task settings')
        if args.cloud_ready and (args.operation != 'serve' or args.harness != 'codex'):
            raise ContractError('Cloud readiness requires Codex serve')
        if args.telemetry_input and (args.operation != 'stats' or args.telemetry_dir):
            raise ContractError('telemetry input files require stats without telemetry-dir')
        if args.operation != 'stats' and (args.group_by != 'combined' or args.stats_filter or args.since or args.until):
            raise ContractError('statistics selection requires stats')
        if args.timeout and args.operation not in ('plan', 'serve'):
            raise ContractError('task timeouts require plan or serve')
        policy = task_timeouts(config.host, args.harness, args.timeout)
        if args.operation in ('plan', 'serve') and args.risk is not None:
            args.risk_basis = risk_policy.enforce(args.risk, args.risk_trigger, args.risk_basis)
        if args.profile == 'decision' and args.operation in ('plan', 'serve'):
            print(json.dumps({'status': 'blocked', 'reason': 'decision-profile-requires-decision-native',
                              'detail': 'On Codex use critic.py decision-native; see references/decision.md.',
                              'provider_calls': 0}), file=sys.stderr)
            return 2
        if args.operation == 'serve':
            from .host_serve import serve
            return serve(args, config, policy)
        if args.operation == 'validate':
            print(json.dumps({'status': 'valid', 'config_sha256': config.sha256, 'policy_sha256': policy.sha256,
                              'profiles': sorted(policy.data()['profiles']), 'provider_calls': 0}, sort_keys=True))
            return 0
        if args.operation in ('stats', 'retention-preview'):
            store = JSONLStore(args.telemetry_dir) if args.telemetry_dir else default_store(policy.data()['telemetry'])
            if store.root.is_symlink():
                raise ContractError('telemetry root cannot be a symlink')
            if args.operation == 'retention-preview':
                result = {'candidates': [p.name for p in store.retention_candidates()], 'deleted': 0}
            else:
                diagnostics = {}
                paths = args.telemetry_input or store.journal_paths()
                filters = {}
                for expression in args.stats_filter:
                    key, separator, value = expression.partition('=')
                    if not separator or key not in FILTER_FIELDS or key in filters:
                        raise ContractError('invalid or repeated statistics filter')
                    filters[key] = int(value) if key == 'risk' else value
                result = {**summarize(read_events(paths, diagnostics=diagnostics, include_invalid=True),
                                     group_by=args.group_by, filters=filters,
                                     since=args.since, until=args.until), 'read': diagnostics}
            print(json.dumps({**result, 'provider_calls': 0}, sort_keys=True))
            return 0
        if not args.harness or not args.repo or len(args.repo) != len(args.base) or (args.head and len(args.head) != len(args.repo)):
            raise ContractError('host plan requires --harness and matching repo/base/head arguments')
        if args.risk is None or not args.intent or not args.risk_basis:
            raise ContractError('host plan requires risk, intent and risk basis')
        support = None
        if args.capabilities_stdin:
            raw = sys.stdin.read(65537)
            if len(raw.encode('utf-8')) > 65536:
                raise ContractError('host capability metadata exceeds budget')
            value = parse_json(raw)
            if type(value) is not dict or set(value) != set(HostSupport.__dataclass_fields__):
                raise ContractError('invalid host capability object')
            support = HostSupport(**{**value, 'supported': tuple(tuple(row) for row in value['supported'])})
        git = Git()
        # The offline plan takes the same inputs as the live planner (HostReview): the phase's risk and roles, and the
        # Codex mode (read here, as a live run reads it from R3), so its capability needs match the live route.
        from dataclasses import replace
        from .review_trigger import effective_risk, filter_requests, load_trigger, plan_roles
        trigger = load_trigger(args.phase, args.optional_review, args.feature_id, args.feature_pr)
        task = Task(tuple(git.resolve(repo, base, head) for repo, base, head in
                      zip(args.repo, args.base, args.head or ['HEAD']*len(args.repo))),
                    args.intent, effective_risk(trigger, args.risk), args.risk_basis, tuple(args.lens),
                    profile=args.profile)
        modes = args.shared_modes if args.shared_ladder else freeze_modes(task.risk)
        plan = plan_host(config, policy, task, args.harness, support=support, unavailable=tuple(args.unavailable_route),
                         roles=plan_roles(trigger, task.risk),
                         codex_mode=host_codex_mode(config, policy, args.harness, modes["codex_mode"] or "balanced"))
        if trigger.phase == 'checkpoint':
            plan = replace(plan, requests=filter_requests(trigger, plan.requests))
        print(json.dumps({**plan.to_dict(), 'execution_owner': 'calling-host',
                          'fable_required': fable_obligation(
                              risk_policy.load(), risk=task.risk, checkpoint=trigger.phase == 'checkpoint',
                              claude_mode=modes['claude_mode'],
                              requested=args.with_fable),
                          'capability_evidence_supplied': support is not None,
                          'note': 'A plan is not a spawned agent or accepted review. Keep outcomes in the current host context.'},
                         ensure_ascii=False, indent=2))
        return 0
    except MigrationRequiredError as error:
        # The reader's own bounded message (which file moves where) is the fix the owner needs; the other settings
        # failures stay the generic reason below.
        print(json.dumps({'status': 'blocked', 'reason': 'settings-migration-required', 'detail': str(error),
                          'provider_calls': 0}), file=sys.stderr)
        return 2
    except (ContractError, OSError, ValueError, TypeError, UnicodeError):
        print(json.dumps({'status': 'blocked', 'reason': 'invalid-or-unavailable-host-input', 'provider_calls': 0}), file=sys.stderr)
        return 2


if __name__ == '__main__': sys.exit(main())
