"""Adapt shared selections into existing Critic/worker contracts; no dispatch."""
from __future__ import annotations

from pathlib import Path
import os
import re
import sys

from spine_config import ROOT, Snapshot, SettingsError, resolve
from model_registry import Registry, canonical, digest
from opencode_policy import (GO_ALIASES, HISTORICAL_GO_MODELS, model_allowed, model_eligible,
                             provider_for)

# These are admission capabilities, not model version declarations. New aliases
# require qualification here; changing a catalogue cannot grant another provider.
OPENCODE_ALIASES = {
    "deepseek-flash": ("deepseek", "free"),
    "glm-flash": ("glm", "free"),
    "glm-flash-paid": ("glm", "metered"),
    "deepseek-flash-paid": ("deepseek", "metered"),
    "minimax-free": ("minimax", "free"),
    # Owner-admitted Zen free endpoints (bench 2026-11-17). opencode_policy
    # admits only free Zen endpoints of these families; the four training
    # families carry the registry training flag and are dropped for Vault.
    "beam-free": ("beam", "free"),
    "inkling-free": ("inkling", "free"),
    "flint-free": ("flint", "free"),
    "nemotron-free": ("nemotron", "free"),
    "iceman-free": ("iceman", "free"),
    **{alias: (alias.split("-")[0], "subscription") for alias in GO_ALIASES},
}


def billing(alias, identity):
    if identity["runtime"] in ("codex", "claude-code"):
        return "subscription"
    allowed = OPENCODE_ALIASES.get(alias)
    if identity["provider"] not in ("opencode-zen", "opencode-go") or identity["runtime"] != "opencode" or not model_allowed(identity["id"]):
        raise SettingsError("model has no qualified execution adapter")
    if alias in GO_ALIASES and identity["provider"] != "opencode-go":
        raise SettingsError("model provider and alias disagree")
    if allowed is None or (alias in GO_ALIASES and "execution" in identity):
        execution = identity.get("execution")
        model_id = identity.get("id")
        if (type(execution) is not dict or set(execution) != {"transport", "billing"}
                or type(model_id) is not str
                or not ((identity['provider'] == 'opencode-zen' and execution.get('transport') == 'response-only'
                         and execution.get('billing') in ('free', 'metered')
                         and re.fullmatch(r'opencode/[a-z0-9][a-z0-9._-]{1,159}', model_id))
                        or (identity['provider'] == 'opencode-go' and execution.get('billing') == 'subscription'
                            and execution.get('transport') in ('response-only', 'installed-cli')
                            and re.fullmatch(r'opencode-go/[a-z0-9][a-z0-9._-]{1,159}', model_id)))):
            raise SettingsError("model has no qualified execution adapter")
        return execution['billing']
    family, mode = allowed
    model_id = identity["id"]
    if identity["provider"] != provider_for(alias):
        raise SettingsError("model provider and alias disagree")
    if alias in GO_ALIASES:
        if model_id != "opencode-go/" + HISTORICAL_GO_MODELS[alias]:
            raise SettingsError("updated Go model requires an execution declaration")
        return mode
    if (type(model_id) is not str or re.fullmatch(r'opencode/[a-z0-9][a-z0-9._-]{1,159}', model_id) is None
            or not model_id.startswith("opencode/" + family + "-")
            or model_id.endswith("-free") != (mode == "free")):
        raise SettingsError("model alias, family or billing contract changed")
    if "execution" in identity and identity['execution'] != {'transport': 'response-only', 'billing': mode}:
        raise SettingsError("model alias and execution billing disagree")
    return mode


def packet_execution_contract(alias, identity, *, settings_sha256, registry_sha256):
    """Freeze owner-selected identity; never attest availability or actual cost."""
    if type(alias) is not str or re.fullmatch(r'[a-z][a-z0-9.-]{0,95}', alias) is None:
        raise SettingsError("invalid model alias")
    for value in (settings_sha256, registry_sha256):
        if type(value) is not str or re.fullmatch(r'[a-f0-9]{64}', value) is None:
            raise SettingsError("exact settings and registry hashes required")
    if identity.get('runtime') != 'opencode' or identity.get('provider') not in ('opencode-zen', 'opencode-go'):
        raise SettingsError("packet execution provider is not admitted")
    contract = {'schema': 1, 'alias': alias, 'provider': identity['provider'],
                'runtime': identity['runtime'], 'model_id': identity['id'],
                'billing': billing(alias, identity), 'lane': 'packet-response',
                'settings_sha256': settings_sha256, 'registry_sha256': registry_sha256}
    return {**contract, 'sha256': digest(canonical(contract))}


def validate_packet_execution_contract(row):
    """Validate a frozen response-only contract received by a child process."""
    fields = {'schema', 'alias', 'provider', 'runtime', 'model_id', 'billing', 'lane',
              'settings_sha256', 'registry_sha256', 'sha256'}
    if type(row) is not dict or set(row) != fields or type(row['schema']) is not int or row['schema'] != 1:
        raise SettingsError('invalid packet execution contract')
    identity = {'provider': row['provider'], 'runtime': row['runtime'], 'id': row['model_id'],
                'execution': {'transport': 'response-only', 'billing': row['billing']}}
    expected = packet_execution_contract(row['alias'], identity, settings_sha256=row['settings_sha256'],
                                         registry_sha256=row['registry_sha256'])
    if canonical(row) != canonical(expected):
        raise SettingsError('packet execution contract mismatch')
    return expected


def is_admitted_alias(alias, identity):
    """Source-qualified aliases, or a model declared in personal/task config.

    Declared Zen metered and Go subscription identities require an explicit
    transport contract. A declaration does not prove free-price eligibility.
    """
    try:
        if alias in OPENCODE_ALIASES:
            return identity.get('runtime') == 'opencode' and billing(alias, identity) in ('free', 'metered', 'subscription')
        return (identity.get('runtime') == 'opencode' and
                ((identity.get('provider') == 'opencode-zen' and billing(alias, identity) == 'metered')
                or (identity.get('provider') == 'opencode-go' and billing(alias, identity) == 'subscription')))
    except SettingsError:
        return False


def require_packet_dispatch(contract):
    """Admit only a validated frozen response contract."""
    checked = validate_packet_execution_contract(contract)
    if checked['alias'] not in OPENCODE_ALIASES and not (
            (checked['provider'] == 'opencode-zen' and checked['billing'] == 'metered') or
            (checked['provider'] == 'opencode-go' and checked['billing'] == 'subscription')):
        raise SettingsError('declared packet model needs an admitted execution contract')
    return checked


def response_billing(model_id, *, alias=None):
    """One version-independent boundary for the four approved packet aliases.

    Parent callers bind the alias through their frozen registry. The isolated
    wrapper receives that exact ID; it must classify the same family/billing
    shape without a second version table. Availability is a provider observation.
    """
    if alias is not None and (type(alias) is not str or alias not in OPENCODE_ALIASES):
        raise SettingsError('model has no admitted response binding')
    for name in (alias,) if alias is not None else OPENCODE_ALIASES:
        try:
            return billing(name, {'id':model_id, 'provider':provider_for(name), 'runtime':'opencode'})
        except SettingsError:
            pass
    raise SettingsError('model has no admitted response binding')


def admitted_models(registry, *, paid=False):
    """Version IDs come from one frozen registry; capability aliases stay bounded."""
    result = {}
    for alias, identity in registry.data()["models"].items():
        if is_admitted_alias(alias, identity):
            mode = billing(alias, identity)
            if paid or mode == "free":
                result[identity["id"]] = alias
    return result


CLAUDE_TAIL_HOST_REASON = "claude-tail-requires-claude-code-host"
CLAUDE_TAIL_CLOUD_REASON = "claude-cloud-queue-tail-unqualified"


def codex_caller(host, *, environ=None):
    """Budget routing, not authentication: a profile cannot erase Codex context."""
    env = os.environ if environ is None else environ
    return host == "codex" or bool(env.get("CODEX_THREAD_ID"))


def is_claude_identity(*, runtime=None, provider=None, model_id=None):
    """Classify known source identity only; this does not attest served identity."""
    return (runtime == "claude-code" or provider == "anthropic" or
            type(model_id) is str and re.match(r"^(?:[^/]+/)*claude(?:[-.]|$)", model_id, re.I) is not None)


def route_is_claude_identity(route, registry):
    """Use frozen registry providers, never the route's derived family label."""
    if is_claude_identity(runtime=route.runtime, model_id=route.model):
        return True
    if registry is None:
        return False
    return any(is_claude_identity(runtime=row['runtime'], provider=row['provider'], model_id=row['id'])
               for row in registry.data()['models'].values()
               if row['runtime'] == route.runtime and row['id'] == route.model)


def claude_tail_exclusion(snapshot):
    """Why this invocation cannot run a Critic Claude tail, or None.

    Only the owner's Claude Code host consumes a tail; a Claude Code cloud
    container is not qualified. The exclusion is per role and recorded; the
    rest of the queue still runs.
    """
    if codex_caller(snapshot.host) or snapshot.host != "claude-code":
        return CLAUDE_TAIL_HOST_REASON
    critic = str(ROOT / "skills/critic")
    if critic not in sys.path:
        sys.path.insert(0, critic)
    from runtime.adapters import claude_cloud_container
    return CLAUDE_TAIL_CLOUD_REASON if claude_cloud_container() else None


def tail_exclusions(snapshot, role):
    """((alias, reason),) for a Critic queue's Claude tail this invocation excludes."""
    if role not in snapshot.data().get("critic", {}):
        return ()
    row = snapshot.selection("critic", role)
    if "queue" not in row:
        return ()
    models = snapshot.data()["models"]
    tails = [entry["model"] for entry in row["queue"] if models[entry["model"]]["runtime"] == "claude-code"]
    reason = claude_tail_exclusion(snapshot) if tails else None
    return tuple((alias, reason) for alias in tails) if reason else ()


def role_selection(snapshot, domain, role):
    """Apply owner routing exclusions to one structurally valid role only.

    Keep the original choice when blocked so inspection and historical pins never
    invent a replacement. Callers must honor the reason before dispatch.
    """
    row = snapshot.selection(domain, role)
    disabled = set(snapshot.data().get("disabledAliases", ()))
    entries = row["queue"] if "queue" in row else [row]
    models = snapshot.data()["models"]
    worker_claude = {entry["model"]: "claude-budget-reserved-on-codex"
                    for entry in entries if domain == "workers" and codex_caller(snapshot.host)
                    and is_claude_identity(runtime=models[entry["model"]]["runtime"],
                        provider=models[entry["model"]]["provider"], model_id=models[entry["model"]]["id"])}
    policy = snapshot.data().get("opencodePolicy")
    excluded = tuple(entry["model"] for entry in entries
                     if entry["model"] in disabled or not model_eligible(models[entry["model"]]["id"], policy))
    if "queue" not in row:
        return row, excluded, ("model-disabled" if excluded else worker_claude.get(row["model"]))
    tails = dict(tail_exclusions(snapshot, role)) if domain == "critic" else worker_claude
    eligible = [entry for entry in entries if entry["model"] not in excluded and entry["model"] not in tails]
    if eligible:
        return {**row, "queue": eligible}, excluded, None
    # A tail that was the only remaining candidate refuses this role.
    return row, excluded, (next(iter(tails.values())) if tails else "no-eligible-route")


def implicit_model_disabled(snapshot, runtime, model):
    """An implicit reserve has no explicit alias intent; fence disabled identities.

    Compare against the frozen catalogue, never today's files or alias spelling.
    Explicit configured choices still use their own alias through role_selection.
    """
    data = snapshot.data()
    return any(data['models'][alias]['runtime'] == runtime
               and data['models'][alias]['id'] == model
               for alias in data.get('disabledAliases', ()))


def configured_preset(snapshot, *, worker=False, unfiltered=False):
    scripts = str(ROOT / "skills/critic")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from runtime.presets import Preset
    registry = snapshot.registry.data()["models"]
    roles, queues = {}, {}
    if worker:
        row, _, reason = ((snapshot.selection("workers", "packet"), (), None) if unfiltered else
                          role_selection(snapshot, "workers", "packet"))
        if reason:
            raise SettingsError(reason)
        entries = row["queue"] if "queue" in row else [{k: row[k] for k in ("model", "effort")}]
        # Exact choices bypass disabled-alias filtering, never host budget policy.
        if codex_caller(snapshot.host):
            entries = [entry for entry in entries if not is_claude_identity(
                runtime=registry[entry["model"]]["runtime"], provider=registry[entry["model"]]["provider"],
                model_id=registry[entry["model"]]["id"])]
            if not entries:
                raise SettingsError("claude-budget-reserved-on-codex")
        queues = {"worker": [{**entry, "billing": billing(entry["model"], registry[entry["model"]])}
                              for entry in entries]}
        # A worker plan must not depend on the user's Critic model selection.
        ladder = {"general": "luna", "specialist": "terra", "strong": "sol",
                  "frontier": "astra", "advisor": "sol"}
        roles = {role: {"model": ladder[role], "effort": "medium"}
                 for role in ("general", "specialist", "strong", "frontier", "advisor")}
    else:
        for role in ("general", "specialist", "strong", "frontier", "advisor"):
            row, _, reason = role_selection(snapshot, "critic", role)
            if reason:
                # Legacy preset projection requires every slot. Use its frozen
                # source binding only as a structural carrier, never as a
                # replacement reviewer: build_plan blocks the original choice
                # and native_bindings omits this role before any issuance.
                binding = 'critic.' + ('frontier' if role == 'advisor' else role)
                roles[role] = {'model': snapshot.data()['bindings'][binding],
                    'effort': 'medium'}
                continue
            if "queue" in row:
                queues[role] = [{**entry, "billing": billing(entry["model"], registry[entry["model"]])}
                                for entry in row["queue"]]
                if role in ("strong", "frontier"):
                    # The protected role's structural native binding remains
                    # explicit; an opt-in queue supplies its ordered candidates.
                    # A Codex reserve carries the role before any Claude tail.
                    native = [entry for entry in row["queue"] if registry[entry["model"]]["runtime"] in ("codex", "claude-code")]
                    if not native:
                        raise SettingsError("protected role queue needs a native reserve")
                    row = native[0]
                else:
                    row = row["queue"][0]
            elif role in ("general", "specialist") and registry[row["model"]]["runtime"] == "opencode" and not snapshot.legacy_cheap_fallback:
                # An exact OpenCode pin is a one-candidate packet queue, never a
                # tool-writing worker or an implicit fallback selection.
                entry = {key: row[key] for key in ("model", "effort")}
                queues[role] = [{**entry, "billing": billing(entry["model"], registry[entry["model"]])}]
            if registry[row["model"]]["runtime"] == "claude-code" and row["effort"] is None:
                raise SettingsError("configured native Critic requires explicit effort; null is unsupported")
            roles[role] = {"model": row["model"],
                           "effort": row["effort"] or "medium"}
    if not worker and "verifier" in snapshot.data().get("critic", {}):
        row, _, reason = role_selection(snapshot, "critic", "verifier")
        if reason:
            raise SettingsError(reason)
        entries = row.get("queue", [row])
        queues['verifier'] = [{**entry, 'billing': billing(entry['model'], registry[entry['model']])} for entry in entries]
    preset = {"schema": 1, "name": "configured", "description": "Resolved shared Spine settings.",
              "slots": {"critic.cheap": roles["general"], "critic.strong": roles["strong"],
                        "critic.advisor": roles["advisor"]},
              "role_models": {role: roles[role]["model"] for role in ("general", "specialist", "strong", "frontier")},
              "role_effort": {role: roles[role]["effort"] for role in ("general", "specialist", "strong", "frontier")},
              "role_queues": queues}
    if not worker and snapshot.legacy_cheap_fallback:
        alias = snapshot.legacy_cheap_fallback
        identity = registry[alias]
        if not implicit_model_disabled(snapshot, identity['runtime'], identity['id']):
            preset["cheap_fallback"] = alias
    # The generated preset is a composite; exact layers remain in the snapshot.
    return Preset.load(preset, name="configured", source="shared-config")


def worker_plan(snapshot, *, choice=None, template=None):
    from runtime.presets import plan_role_queue, resolve as project_preset
    from runtime.core import parse_json
    if choice is not None:
        from spine_config import Snapshot, merge
        data = snapshot.data()
        data['workers']['packet'] = merge(data['workers']['packet'], choice)
        snapshot = Snapshot(canonical(data), snapshot.host, snapshot.sources, snapshot.legacy_cheap_fallback)
    selected = configured_preset(snapshot, worker=True, unfiltered=choice is not None)
    raw = template if template is not None else parse_json((ROOT/'skills/critic/config.json').read_text(encoding='utf-8'))
    effective = project_preset(raw, selected, snapshot.registry)
    return plan_role_queue("configured", "worker", registry=snapshot.registry, raw=effective, selected=selected)


def critic_settings(*, root=ROOT, host='codex', worktree=None, task=None, personal=None, use_user=True):
    """Legacy Critic selectors fill only fields not set by newer user/task layers."""
    critic = str(ROOT / 'skills/critic')
    if critic not in sys.path:
        sys.path.insert(0, critic)
    from runtime.presets import active_selection, load_preset
    worktree = Path.cwd() if worktree is None else worktree
    selected = active_selection(worktree) if use_user else None
    legacy = None
    fallback = None
    if use_user and selected.source != 'default':
        old = load_preset(selected.preset, worktree=worktree)
        fallback = old.cheap_fallback
        models = resolve(root=root, host=host, use_user=False).registry.data()['models']
        def entry(alias, effort):
            if alias not in models:
                raise SettingsError('legacy preset names an unknown model alias')
            return {'model':alias, 'effort':None if models[alias]['runtime'] == 'opencode' else effort}
        legacy = {'critic': {role: entry(*old.role(role))
                             for role in ('general', 'specialist', 'strong', 'frontier')}}
        alias, effort = old.slot('critic.advisor')
        legacy['critic']['advisor'] = entry(alias, effort)
        for role, entries in old.role_queues:
            if role in legacy['critic']:
                legacy['critic'][role] = {'queue': [{'model':entry.model, 'effort':entry.effort} for entry in entries]}
    return resolve(root=root, host=host, task=task, legacy=legacy, personal=personal, use_user=use_user,
                   legacy_cheap_fallback=fallback)
