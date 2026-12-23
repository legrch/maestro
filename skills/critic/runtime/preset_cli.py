"""`critic.py preset list|use|show|validate|queue-plan`: inspect or select a preset.

The selector stores only a preset name. Presets themselves change only through
reviewed commits. No provider calls; `use` writes one small local file atomically.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from .core import Config, ContractError, parse_json, require
from .presets import (DEFAULT_PRESET, ROLE_SLOTS, WORKTREE_SELECTOR, active_selection, load_preset,
                      preset_names, read_selector, resolve, user_selector_path, worktree_root,
                      write_selector, plan_role_queue)
from .profiles import codex_profiles

SKILL = Path(__file__).resolve().parents[1]
ROOT = SKILL.parents[1]


def _registry():
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from spine_config import default_registry
    return default_registry(ROOT)


def _raw():
    return parse_json((SKILL / "config.json").read_text(encoding="utf-8"))


def describe(name: str, registry, raw, worktree=None) -> dict:
    preset = load_preset(name, worktree=worktree)
    resolved = resolve(raw, preset, registry)
    config = Config.load(resolved, model_registry=registry)
    models = registry.data()["models"]
    routes = {route.id: route for route in config.routes}
    codex = config.host.data()["profiles"]["codex"]
    value = {
        "preset": preset.name, "preset_sha256": preset.sha256, "description": preset.description,
        "source": preset.source,
        "resolved_config_sha256": config.sha256,
        "slots": {slot: {"alias": alias, "model": models[alias]["id"], "effort": effort}
                  for slot, alias, effort in preset.slots},
        "roles": {role: {"slot": ROLE_SLOTS[role], "route": codex["role_routes"][role][0],
                         "model": routes[codex["role_routes"][role][0]].model,
                         "effort": codex["role_effort"][role]} for role in ROLE_SLOTS},
        # Maestro pins the active preset's Critic models/efforts at its run start.
        "maestro_bound_reviews": ("unqualified-explicit-standalone-only"
                                  if models[preset.slot('critic.cheap')[0]]['runtime'] == 'opencode'
                                  else "pinned-at-maestro-run-start"),
    }
    if preset.role_queues:
        value["role_queues"] = {role: plan_role_queue(name, role, worktree=worktree,
                                                    registry=registry, raw=raw).receipt()
                                for role, _ in preset.role_queues}
        value["maestro_bound_reviews"] = "task-only-queue;native-host-unqualified"
    return value


def installed_status(config: Config, home: Path) -> dict:
    rows = {}
    for name, (model, effort, _) in codex_profiles(config).items():
        path = home / ".codex/agents" / (name + ".toml")
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            rows[name] = "missing"
            continue
        except (OSError, UnicodeError, tomllib.TOMLDecodeError):
            rows[name] = "unreadable"
            continue
        rows[name] = ("match" if data.get("model") == model and data.get("model_reasoning_effort") == effort
                      else "differs")
    return rows


def _ensure_ignored(root: Path) -> str:
    relative = str(WORKTREE_SELECTOR)
    probe = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "--no-index", relative],
                           capture_output=True, timeout=15)
    if probe.returncode == 0:
        return "gitignored"
    if probe.returncode != 1:
        raise ContractError("cannot verify that the worktree selector is ignored by Git")
    path = subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-path", "info/exclude"],
                          capture_output=True, text=True, timeout=15)
    if path.returncode != 0 or not path.stdout.strip():
        raise ContractError("cannot locate the repository's local exclude file")
    exclude = Path(path.stdout.strip())
    exclude.parent.mkdir(parents=True, exist_ok=True)
    with exclude.open("a", encoding="utf-8") as handle:
        handle.write("\n# Spine Critic per-worktree preset selector (local, untracked)\n/.spine/\n")
    return "added-to-local-git-exclude"


def _print(value: dict, as_json: bool, lines: list[str]) -> None:
    if as_json:
        print(json.dumps({**value, "provider_calls": 0}, ensure_ascii=False, sort_keys=True))
    else:
        print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="critic.py preset", description=__doc__)
    p.add_argument("operation", choices=("list", "use", "show", "validate", "queue-plan"))
    p.add_argument("name", nargs="?", help="Preset name (use or queue-plan).")
    p.add_argument("--worktree", action="store_true",
                   help="use: write the untracked override of the current Git worktree instead of ~/.spine/critic.json.")
    p.add_argument("--json", action="store_true", help="Machine-readable output.")
    p.add_argument("--role", choices=("worker", "general", "specialist"), help="queue-plan role")
    args = p.parse_args(argv)
    try:
        if (args.name is not None) != (args.operation in ("use", "queue-plan")):
            raise ContractError("a preset name is required for use/queue-plan and accepted only there")
        require((args.role is not None) == (args.operation == "queue-plan"), "--role is required only for queue-plan")
        if args.worktree and args.operation != "use":
            raise ContractError("--worktree applies to use; show always reports the effective source")
        registry, raw = _registry(), _raw()
        cwd = Path.cwd()
        if args.operation == "queue-plan":
            plan = plan_role_queue(args.name, args.role, worktree=cwd, registry=registry, raw=raw)
            print(json.dumps({"status": "offline-plan-only", "queue": plan.receipt(),
                              "provider_calls": 0, "automatic_dispatch": False}, sort_keys=True))
            return 0
        if args.operation == "validate":
            results, sources, failed = {}, {}, False
            for name in preset_names(worktree=cwd):
                try:
                    detail = describe(name, registry, raw, worktree=cwd)
                    results[name] = detail["maestro_bound_reviews"]
                    sources[name] = detail["source"]
                except ContractError as exc:
                    results[name], failed = "invalid: " + str(exc)[:200], True
            selectors = {}
            root = worktree_root(cwd)
            for source, path in (("worktree", root / WORKTREE_SELECTOR if root else None), ("user", user_selector_path())):
                if path is None:
                    continue
                try:
                    name = read_selector(path)
                    selectors[source] = ("absent" if name is None else name if name in results
                                         else "invalid: unknown preset " + name)
                except ContractError as exc:
                    selectors[source] = "invalid: " + str(exc)[:200]
                failed = failed or selectors[source].startswith("invalid")
            if DEFAULT_PRESET not in results:
                results[DEFAULT_PRESET], failed = "invalid: default preset is missing", True
            status = "invalid" if failed else "valid"
            _print({"status": status, "presets": results, "sources": sources, "selectors": selectors}, args.json,
                   [f"{status}: presets " + ", ".join(f"{k} ({sources.get(k, '?')}: {v})" for k, v in results.items()),
                    "selectors: " + (", ".join(f"{k}={v}" for k, v in selectors.items()) or "none")])
            return 2 if failed else 0
        if args.operation == "list":
            selection = active_selection(cwd)
            rows = []
            for name in preset_names(worktree=cwd):
                preset = load_preset(name, worktree=cwd)
                marks = ("*" if name == selection.preset else " ") + (" (default)" if name == DEFAULT_PRESET else "")
                rows.append((name, marks, preset.description, preset.source))
            _print({"active": selection.preset, "source": selection.source, "default": DEFAULT_PRESET,
                    "presets": [r[0] for r in rows],
                    "preset_sources": {r[0]: r[3] for r in rows}}, args.json,
                   [f"{mark[0]} {name}{mark[1:]} [{source}]: {text}" for name, mark, text, source in rows]
                   + [f"active: {selection.preset} (from {selection.source})"])
            return 0
        if args.operation == "use":
            describe(args.name, registry, raw, worktree=cwd)  # validate before inspecting the alias
            selected = load_preset(args.name, worktree=cwd)
            require(not selected.role_queues, "role queues are task-only; persistent selector unchanged")
            require(registry.data()["models"][selected.slot("critic.cheap")[0]]["runtime"] != "opencode",
                    "free role presets are task-only: use critic.py --preset NAME; installed host profiles are unqualified")
            ignore = None
            if args.worktree:
                root = worktree_root(cwd)
                if root is None:
                    raise ContractError("--worktree requires running inside a Git worktree")
                ignore = _ensure_ignored(root)
                target = root / WORKTREE_SELECTOR
                source = "worktree"
            else:
                target, source = user_selector_path(), "user"
            write_selector(target, args.name, worktree=cwd)
            effective = active_selection(cwd)
            lines = [f"selected Critic preset '{args.name}' ({source}): {target}"]
            if effective.preset != args.name:
                lines.append(f"note: this directory still resolves '{effective.preset}' from its {effective.source} selector")
            lines += ["New Critic runs use it; runs already in progress keep their snapshot.",
                      f"Codex profiles: cd {ROOT} && bash scripts/install.sh --apply"]
            _print({"status": "selected", "preset": args.name, "source": source,
                    "effective": effective.preset, "ignore": ignore}, args.json, lines)
            return 0
        # show
        config = Config.read(SKILL / "config.json", worktree=cwd)
        snapshot = config.preset
        detail = describe(snapshot.name, registry, raw, worktree=cwd)
        installed = installed_status(config, Path.home())
        value = {**detail, "source": snapshot.source, "installed_codex_profiles": installed}
        lines = [f"preset: {snapshot.name} (from {snapshot.source}; default {DEFAULT_PRESET})",
                 f"preset_sha256: {snapshot.sha256}", f"resolved_config_sha256: {snapshot.resolved_config_sha256}"]
        lines += [f"  {role:<10} -> {row['slot']:<14} {row['model']} / {row['effort']}  [{row['route']}]"
                  for role, row in detail["roles"].items()]
        advisor = detail["slots"]["critic.advisor"]
        lines.append(f"  advisor    -> critic.advisor {advisor['model']} / {advisor['effort']}  [reserved, not routed yet]")
        lines.append("maestro-bound reviews: " + detail["maestro_bound_reviews"])
        if all(state == "match" for state in installed.values()):
            lines.append("installed Codex profiles: match")
        else:
            lines.append("installed Codex profiles: " + ", ".join(f"{k}={v}" for k, v in installed.items())
                         + f" -> cd {ROOT} && bash scripts/install.sh --apply")
        _print(value, args.json, lines)
        return 0
    except (ContractError, OSError, ValueError, subprocess.SubprocessError) as exc:
        detail = str(exc) if isinstance(exc, ContractError) else type(exc).__name__
        print(json.dumps({"status": "blocked", "detail": detail[:300], "provider_calls": 0}), file=sys.stderr)
        return 2
