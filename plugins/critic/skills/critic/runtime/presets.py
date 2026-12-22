"""Critic model presets: checked-in slot selections plus one local name selector.

A preset maps three model slots to registry aliases from configs/defaults.json and
an effort. Roles map onto slots in code (ROLE_SLOTS); risk semantics are untouched.
The local selector holds only a preset name. Resolution happens once, when a
process loads its Config, into an immutable snapshot; switching the selector
affects only later processes. A missing selector selects DEFAULT_PRESET. An
invalid selector or preset is an error; there is no silent fallback.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping

from .core import ContractError, digest, parse_json, require
from .role_queues import parse_queues, response_identity_billing

SCHEMA = 1
SELECTOR_SCHEMA = 1
DEFAULT_PRESET = "balanced"
SLOTS = ("critic.cheap", "critic.strong", "critic.advisor")
# Current mapping; the next policy change may route a role to critic.advisor.
ROLE_SLOTS = {"general": "critic.cheap", "specialist": "critic.cheap",
              "strong": "critic.strong", "frontier": "critic.strong"}
EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")
NAME = re.compile(r"[a-z][a-z0-9-]{0,31}\Z")
ALIAS = re.compile(r"[a-z][a-z0-9-]{0,63}\Z")
PRESET_DIR = Path(__file__).resolve().parents[1] / "presets"
WORKTREE_SELECTOR = Path(".spine") / "critic.local.json"
WORKTREE_PRESET_DIR = Path(".spine") / "critic.presets"
# Explicit free presets may select OpenCode for cheap roles. Expensive roles
# retain their existing native routes; host-native OpenCode is not qualified.
SLOT_RUNTIMES = {"critic.cheap": frozenset({"codex", "opencode", "claude-code"}),
                 "critic.strong": frozenset({"codex", "claude-code"}),
                 "critic.advisor": frozenset({"codex", "claude-code", "opencode"})}
ROLE_RUNTIMES = {"general": frozenset({"codex", "opencode", "claude-code"}), "specialist": frozenset({"codex", "opencode", "claude-code"}),
                 "strong": frozenset({"codex", "claude-code"}),
                 "frontier": frozenset({"codex", "claude-code"})}
SOURCES = ("worktree", "user", "default", "explicit")
PRESET_SOURCES = ("worktree-local", "user-local", "git", "shared-config")
_MAX_PRESET_BYTES = 16384
_MAX_SELECTOR_BYTES = 4096


def _read_regular(path: Path, limit: int) -> str | None:
    """Return None only when the file is absent. Never follow a final symlink."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ContractError("unreadable or symlinked preset/selector file") from exc
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode), "preset/selector must be a regular file")
        data = handle.read(limit + 1)
    require(len(data) <= limit, "preset/selector file is too large")
    try:
        return data.decode("utf-8")
    except UnicodeError as exc:
        raise ContractError("preset/selector must be UTF-8") from exc


def _effort(value: Any, what: str) -> str:
    require(type(value) is str and value in EFFORTS, f"{what}: unsupported effort")
    return value


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    slots: tuple[tuple[str, str, str], ...]          # (slot, registry alias, effort)
    role_effort: tuple[tuple[str, str], ...]         # (role, effort) overrides
    sha256: str
    role_models: tuple[tuple[str, str], ...] = ()    # (role, registry alias) overrides
    source: str = "git"                              # File source or shared-config composite.

    cheap_fallback: str | None = None
    role_queues: tuple = ()

    @classmethod
    def load(cls, value: Any, *, name: str, source: str = "git") -> "Preset":
        require(type(value) is dict, "preset must be a JSON object")
        allowed = {"schema", "name", "description", "slots", "role_effort", "role_models", "cheap_fallback", "role_queues"}
        require({"schema", "name", "description", "slots"} <= set(value) <= allowed, "invalid preset fields")
        require(type(value["schema"]) is int and value["schema"] == SCHEMA, "unsupported preset schema")
        require(value["name"] == name, "preset name must match its file name")
        require(type(value["description"]) is str and 0 < len(value["description"]) <= 400,
                "preset needs a short description")
        slots = value["slots"]
        require(type(slots) is dict and set(slots) == set(SLOTS), "preset must define exactly the Critic slots")
        rows = []
        for slot in SLOTS:
            row = slots[slot]
            require(type(row) is dict and set(row) == {"model", "effort"}, f"{slot}: needs model and effort")
            require(type(row["model"]) is str and ALIAS.fullmatch(row["model"]) is not None,
                    f"{slot}: model must be a registry alias, not a model id")
            rows.append((slot, row["model"], _effort(row["effort"], slot)))
        overrides = value.get("role_effort", {})
        require(type(overrides) is dict and set(overrides) <= set(ROLE_SLOTS), "role_effort names an unknown role")
        role_effort = tuple((role, _effort(overrides[role], role)) for role in ROLE_SLOTS if role in overrides)
        models = value.get("role_models", {})
        require(type(models) is dict and set(models) <= set(ROLE_SLOTS), "role_models names an unknown role")
        role_models = []
        for role in ROLE_SLOTS:
            if role in models:
                require(type(models[role]) is str and ALIAS.fullmatch(models[role]) is not None,
                        f"{role}: model must be a registry alias")
                role_models.append((role, models[role]))
        require(value.get("cheap_fallback") in (None, "luna"), "only explicit Luna pre-dispatch fallback is supported")
        require(source in PRESET_SOURCES, "unknown preset source")
        return cls(name, value["description"], tuple(rows), role_effort, digest(value),
                   tuple(role_models), source, value.get("cheap_fallback"), parse_queues(value.get("role_queues", {})))

    def slot(self, slot: str) -> tuple[str, str]:
        for name, alias, effort in self.slots:
            if name == slot:
                return alias, effort
        raise ContractError("unknown slot")

    def role(self, role: str) -> tuple[str, str]:
        """(registry alias, effort) the preset assigns to an existing Critic role."""
        alias, effort = self.slot(ROLE_SLOTS[role])
        override = dict(self.role_effort).get(role, effort)
        for name, model in self.role_models:
            if name == role:
                return model, override
        return alias, override


def _config_home() -> Path:
    import sys
    scripts = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from spine_config import SettingsError, configuration_home
    try:
        return configuration_home()
    except SettingsError as error:
        raise ContractError(str(error)) from None


def user_preset_dir() -> Path:
    """Use the same personal configuration root as shared settings."""
    return _config_home() / "critic/presets"


def _source_presets_isolated(root: Path | None) -> bool:
    """Test runners suppress only their source checkout; fixture roots keep selectors."""
    source = os.environ.get("SPINE_TEST_SOURCE_ROOT")
    if source is None:
        return False
    require(bool(source) and Path(source).is_absolute(), "test source root must be absolute")
    return root is not None and root.resolve() == Path(source).resolve()


def preset_sources(worktree: Path | None) -> tuple[tuple[str, Path], ...]:
    """Precedence: worktree-local, then user-local, then checked-in git."""
    rows: list[tuple[str, Path]] = []
    root = worktree_root(worktree)
    if root is not None and not _source_presets_isolated(root):
        rows.append(("worktree-local", root / WORKTREE_PRESET_DIR))
    rows.append(("user-local", user_preset_dir()))
    rows.append(("git", PRESET_DIR))
    return tuple(rows)


def preset_names(directory: Path | None = None, *, worktree: Path | None = None) -> tuple[str, ...]:
    """Union of every source; ``directory`` restricts the search to that one dir."""
    sources = (("git", directory),) if directory is not None else preset_sources(worktree)
    names: set[str] = set()
    for _, base in sources:
        try:
            names.update(p.stem for p in base.glob("*.json") if NAME.fullmatch(p.stem))
        except OSError as exc:
            raise ContractError("unreadable preset directory") from exc
    return tuple(sorted(names))


def load_preset(name: str, directory: Path | None = None, *, worktree: Path | None = None) -> Preset:
    """First matching source wins; an invalid local file fails closed."""
    require(type(name) is str and NAME.fullmatch(name) is not None, "invalid preset name")
    sources = (("git", directory),) if directory is not None else preset_sources(worktree)
    for source, base in sources:
        raw = _read_regular(base / (name + ".json"), _MAX_PRESET_BYTES)
        if raw is None:
            continue
        return Preset.load(parse_json(raw), name=name, source=source)
    raise ContractError(f"unknown Critic preset: {name}")


@dataclass(frozen=True)
class Selection:
    preset: str
    source: str  # worktree | user | default; never a path


def user_selector_path() -> Path:
    return _config_home() / "critic.json"


def worktree_root(start: Path | None) -> Path | None:
    """Nearest ancestor holding a .git entry (checkout or linked worktree)."""
    if start is None:
        return None
    current = Path(os.path.abspath(start))
    for candidate in (current, *current.parents):
        if os.path.lexists(candidate / ".git"):
            return candidate
    return None


def read_selector(path: Path) -> str | None:
    raw = _read_regular(path, _MAX_SELECTOR_BYTES)
    if raw is None:
        return None
    try:
        value = parse_json(raw)
    except ContractError as exc:
        raise ContractError("invalid Critic preset selector: not strict JSON") from exc
    require(type(value) is dict and set(value) == {"schema", "preset"},
            "invalid Critic preset selector: only {schema, preset} is allowed")
    require(type(value["schema"]) is int and value["schema"] == SELECTOR_SCHEMA,
            "invalid Critic preset selector: unsupported schema")
    require(type(value["preset"]) is str and NAME.fullmatch(value["preset"]) is not None,
            "invalid Critic preset selector: bad preset name")
    return value["preset"]


def active_selection(worktree: Path | None, *, user_path: Path | None = None) -> Selection:
    """Worktree override, then the user selector, then the documented default."""
    root = worktree_root(worktree)
    candidates = []
    if root is not None and not _source_presets_isolated(root):
        candidates.append(("worktree", root / WORKTREE_SELECTOR))
    candidates.append(("user", user_path or user_selector_path()))
    for source, path in candidates:
        name = read_selector(path)
        if name is not None:
            require(name in preset_names(worktree=worktree),
                    f"Critic preset selector ({source}) names an unknown preset: {name}")
            return Selection(name, source)
    return Selection(DEFAULT_PRESET, "default")


def worktree_for_run(repos) -> Path:
    """The reviewed worktree selects the preset; without --repo, the current directory.

    Hosts may launch the CLI from the Spine checkout, so the target repository's
    override must win. Repositories selecting different presets are refused.
    """
    if not repos:
        return Path.cwd()
    selections = {active_selection(Path(repo)) for repo in repos}
    require(len(selections) == 1, "reviewed repositories select different Critic presets")
    return Path(repos[0])


def write_selector(path: Path, name: str, *, directory: Path | None = None,
                   worktree: Path | None = None) -> None:
    """Atomic same-directory replace; the file holds only {schema, preset}."""
    load_preset(name, directory, worktree=worktree)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(not path.is_symlink(), "refusing to replace a symlinked selector")
    temporary = path.parent / (".critic-selector-" + os.urandom(8).hex() + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write('{"schema": %d, "preset": "%s"}\n' % (SELECTOR_SCHEMA, name))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _slot_models(preset: Preset, registry, *, offline_queue=False) -> dict[str, tuple[str, str]]:
    models = registry.data()["models"]
    result = {}
    for slot, alias, _ in preset.slots:
        require(alias in models, f"preset {preset.name}: {slot} names an unknown registry alias")
        identity = models[alias]
        require(identity["runtime"] in SLOT_RUNTIMES[slot],
                f"preset {preset.name}: {slot} must name a model from {sorted(SLOT_RUNTIMES[slot])}")
        if identity["runtime"] == "opencode" and slot == "critic.cheap":
            entries = dict(preset.role_queues).get('general', ())
            paid_packet = bool(entries and entries[0].model == alias and entries[0].billing == 'metered'
                               and alias in ('deepseek-flash-paid', 'glm-flash-paid'))
            custom_packet = bool(entries and entries[0].model == alias
                                 and response_identity_billing(alias, identity, models) == entries[0].billing)
            require(alias in ("deepseek-flash", "glm-flash") or paid_packet or custom_packet,
                    "cheap model needs an admitted free alias or explicit paid packet queue")
        result[slot] = (alias, identity["id"])
    for role, alias in preset.role_models:
        require(alias in models, f"preset {preset.name}: {role} names an unknown registry alias")
        require(models[alias]["runtime"] in ROLE_RUNTIMES[role],
                f"preset {preset.name}: {role} must name a model from {sorted(ROLE_RUNTIMES[role])}")
    return result


def _route_for(routes: list, by_id: dict, alias: str, model: str, effort: str,
               template: dict, runtime: str, *, response_billing='free', identity=None, models=None,
               variant=None) -> dict:
    if runtime == "opencode":
        import sys
        scripts = str(Path(__file__).resolve().parents[3] / 'scripts')
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from config_routes import billing
        from opencode_policy import generation_seconds
        admitted = (response_identity_billing(alias, identity, models) if identity is not None else
                    billing(alias, {'id':model, 'runtime':runtime, 'provider':'opencode-zen'}))
        require(admitted == response_billing,
                "response alias/model/billing mismatch")
        # A queue's reasoning variant is part of the route identity, so one
        # model at two efforts stays two honest routes.
        route_id = "opencode/" + alias + ("-" + variant if variant is not None else "")
        if route_id in by_id:
            existing = by_id[route_id]
            require(existing["model"] == model and existing["billing"] == response_billing
                    and existing["runtime"] == runtime and existing["effort"] == variant,
                    "existing free route differs from preset")
            existing['timeout_seconds'] = generation_seconds(runtime, model, existing['timeout_seconds'])
            return existing
        route = {**copy.deepcopy(template), "id": route_id, "runtime": runtime,
                 "model": model, "effort": variant, "family": alias.split("-")[0],
                 "quota_pool": "opencode-free" if response_billing == 'free' else ('opencode-go' if response_billing == 'subscription' else 'opencode-paid'),
                 "billing": response_billing, "tags": [], "enabled": True, "priority": 0}
        route['timeout_seconds'] = generation_seconds(runtime, model, route['timeout_seconds'])
        routes.append(route); by_id[route["id"]] = route
        return route
    # One route per model. The effort belongs to the role (`role_effort`), never to the route name.
    known = sorted((r for r in routes if r["runtime"] == runtime and r["transport"] == "agent"
                    and r["billing"] == "subscription" and r["enabled"] and r["model"] == model),
                   key=lambda r: (r["effort"] != effort, r["priority"], r["id"]))
    if known:
        return known[0]
    # A model without an enabled route gets one named after its registry alias.
    route_id = ("claude" if runtime == "claude-code" else runtime) + "/" + alias
    if route_id in by_id:
        route = by_id[route_id]
        route.update(model=model, effort=effort, tags=[], enabled=True)  # The registry names the model.
        return route
    route = {**copy.deepcopy(template), "id": route_id, "runtime": runtime, "model": model,
             "effort": effort, "tags": [], "enabled": True}
    routes.append(route)
    by_id[route_id] = route
    return route


def resolve(raw: Mapping, preset: Preset, registry) -> dict:
    """Project one preset onto the base config. Balanced reproduces the base exactly."""
    _slot_models(preset, registry)
    models = registry.data()["models"]
    from .core import materialize_models
    resolved = copy.deepcopy(materialize_models(raw, registry))
    try:
        routes = resolved["routes"]
        by_id = {r["id"]: r for r in routes}
        profiles = resolved["host"]["profiles"]
        base = profiles["codex"]["role_routes"]
        role_tags = {role: list(resolved["roles"][role]["tags"]) for role in ROLE_SLOTS}
        chosen = {}
        for role in ROLE_SLOTS:
            alias, effort = preset.role(role)
            runtime = models[alias]["runtime"]
            model_id = models[alias]["id"]
            # New model aliases inherit the selected role's budget. The first
            # native route is usually Luna; using it truncates Strong to 300s.
            template = next((r for r in routes if r["runtime"] == runtime and r["transport"] == "agent"
                             and r["billing"] == "subscription"
                             and set(role_tags[role]) <= set(r['tags'])), by_id[base[role][0]])
            entries = dict(preset.role_queues).get(role, ())
            head = entries[0] if entries and entries[0].model == alias else None
            mode = head.billing if head is not None else 'free'
            route = _route_for(routes, by_id, alias, model_id, effort, template, runtime,
                               response_billing=mode, identity=models[alias], models=models,
                               variant=head.effort if head is not None and runtime == 'opencode' else None)
            if route["runtime"] != "opencode" and route["id"] not in {name for name, _ in chosen.values()}:
                route["effort"] = effort  # Two roles on one model: `role_effort` below tells them apart.
            chosen[role] = (route["id"], effort)
        for profile in profiles.values():
            for role, (route_id, effort) in chosen.items():
                current = profile["role_routes"][role]
                current_runtimes = {by_id[name]["runtime"] for name in current}
                chosen_runtime = by_id[route_id]["runtime"]
                # Codex profiles take the selection. A Claude profile takes it when the
                # selection is that family, and also when shared settings named the run.
                # Balanced and test stay equal to the checked-in Claude ladder.
                if (current_runtimes == {"codex"} or current_runtimes == {chosen_runtime}
                        or (preset.name == "configured" and len(current_runtimes) == 1)):
                    profile["role_routes"][role] = [route_id] + (["codex/luna"] if preset.cheap_fallback and role in ("general", "specialist") else [])
                    profile["role_effort"][role] = effort
                    # A cross-host route in a host-native profile is launched
                    # through its own native CLI, never the profile's runtime.
                    if by_id[route_id]["runtime"] != profile["runtime"] and profile["execution"] == "host-native":
                        profile.setdefault("execution_by_route", {})[route_id] = "native-cli"
        # Standalone `critic.py run` selects by role tags: give each tag to the
        # chosen route only, and disable other enabled Codex routes carrying one.
        # Cross-host chosen routes also need their tags (they may be non-Codex).
        managed = {tag for tags in role_tags.values() for tag in tags}
        used = {route_id for route_id, _ in chosen.values()}
        # Preserve explicit Claude tails that were already enabled. They are
        # queue consumers, not replacements for the configured primary route.
        queued_claude = {route['id'] for route in routes
                        if route['enabled'] and route['runtime'] == 'claude-code'
                        and route['transport'] == 'agent'
                        for _, entries in preset.role_queues for entry in entries
                        if models.get(entry.model, {}).get('runtime') == 'claude-code'
                        and models[entry.model]['id'] == route['model']
                        and entry.billing == route['billing']}
        if preset.cheap_fallback:
            require(preset.slot("critic.cheap")[0] in ("deepseek-flash", "glm-flash"), "free-first needs a free primary")
            luna = by_id["codex/luna"]
            require(luna["runtime"] == "codex" and luna["model"] == models["luna"]["id"]
                    and luna["billing"] == "subscription" and luna["transport"] == "agent"
                    and luna["family"] == "openai"
                    and all(luna["effort"] == preset.role(role)[1] for role in ("general", "specialist")),
                    "fallback must be the registry Luna subscription route")
            used.add("codex/luna")
            by_id["codex/luna"]["enabled"] = True
        for route in routes:
            if route["transport"] != "agent" or not route["enabled"]:
                continue
            if route["id"] in used:
                tags = [t for t in route["tags"] if t not in managed]
                for role, (route_id, _) in chosen.items():
                    if route_id == route["id"]:
                        tags += [t for t in role_tags[role] if t not in tags]
                if preset.cheap_fallback and route["id"] == "codex/luna":
                    tags = list(dict.fromkeys(tags + ["efficient"]))
                route["tags"] = tags
            elif route['id'] not in queued_claude and (route["runtime"] == "codex" or (preset.slot("critic.cheap")[0] in ("deepseek-flash", "glm-flash") and "efficient" in route["tags"])) and managed & set(route["tags"]):
                route["enabled"] = False
    except (KeyError, TypeError, AttributeError) as exc:
        raise ContractError("Critic config shape does not support presets") from exc
    return resolved


def alignment(preset: Preset, registry) -> dict[str, tuple[str, str]]:
    """role -> (registry alias, effort): what require_critic_alignment verifies."""
    _slot_models(preset, registry)
    return {role: preset.role(role) for role in ROLE_SLOTS}


@dataclass(frozen=True)
class PresetSnapshot:
    """Immutable run-start identity. No paths, commands or credentials."""
    name: str
    sha256: str
    source: str
    resolved_config_sha256: str

    cheap_fallback: str | None = None
    role_queues: tuple = ()

    def telemetry(self) -> dict:
        return {"preset": self.name, "preset_sha256": self.sha256,
                "resolved_config_sha256": self.resolved_config_sha256}

    def receipt(self) -> dict:
        return {**self.telemetry(), "preset_source": self.source,
                **({"cheap_fallback": "luna-only-before-dispatch-cli-missing"} if self.cheap_fallback else {}),
                **({"role_queues": {role: plan.receipt() for role, plan in self.role_queues}} if self.role_queues else {})}


def resolve_active(raw: Mapping, registry, *, worktree: Path | None, preset: str | None = None,
                   user_path: Path | None = None, allow_role_queues=False) -> tuple[dict, Preset, Selection]:
    selection = (Selection(preset, "explicit") if preset is not None else
                 active_selection(worktree, user_path=user_path))
    selected = load_preset(selection.preset, worktree=worktree)
    require(not selected.role_queues or allow_role_queues,
            "role queues require the explicit standalone dispatcher; host activation is unqualified")
    if selected.name == DEFAULT_PRESET:
        # The checked-in config is the default preset verbatim; the caller's
        # alignment check fails closed if the two ever diverge.
        _slot_models(selected, registry)
        from .core import materialize_models
        return copy.deepcopy(materialize_models(raw, registry)), selected, selection
    return resolve(raw, selected, registry), selected, selection


def plan_role_queue(name, role, *, worktree=None, registry=None, raw=None, selected=None):
    """Resolve an offline queue; Claude entries require exact enabled native routes."""
    import sys
    from .core import Config, Route, materialize_models
    from .role_queues import resolve_queue
    root = Path(__file__).resolve().parents[3]
    scripts = str(root / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from spine_config import default_registry
    registry = registry or default_registry(root)
    raw = raw if raw is not None else parse_json((PRESET_DIR.parent / "config.json").read_text(encoding="utf-8"))
    raw = materialize_models(raw, registry)
    Config.load(raw, model_registry=registry)  # Existing role and protected-route contracts.
    preset = selected if selected is not None else load_preset(name, worktree=worktree)
    _slot_models(preset, registry, offline_queue=True)
    entries = dict(preset.role_queues).get(role)
    require(bool(entries), "preset does not define this role queue")
    models = registry.data()["models"]
    routes = copy.deepcopy(raw["routes"])
    by_id = {r["id"]: r for r in routes}
    tags = raw['roles'][role]['tags'] if role in ROLE_SLOTS else ['efficient']
    for entry in entries:
        require(entry.model in models, "queue names an unknown registry alias")
        identity = models[entry.model]
        matches = [r for r in routes if r['enabled'] and r["runtime"] == identity["runtime"]
                   and r["model"] == identity["id"] and r["effort"] == entry.effort and r["billing"] == entry.billing]
        if matches:
            for route in matches:
                from opencode_policy import generation_seconds
                route['timeout_seconds'] = generation_seconds(
                    route['runtime'], route['model'], route['timeout_seconds'])
                route['tags'] = list(dict.fromkeys([*route['tags'], *tags]))
            continue
        if identity['runtime'] == 'claude-code':
            native = [r for r in routes if r['enabled'] and r['runtime']=='claude-code'
                      and r['transport']=='agent' and r['model']==identity['id']
                      and r['billing']==entry.billing and r['family']==identity['provider']]
            require(bool(native), 'Claude queue route identity, effort or billing is not configured and enabled')
            # Effort is a configured selection in this frozen queue view. This
            # does not qualify an executor or mutate the protected source route.
            route = sorted(native, key=lambda r:(r['priority'],r['id']))[0]
            route['effort'] = entry.effort
            route['tags'] = list(dict.fromkeys([*route['tags'], *tags]))
            continue
        # Reuse the admitted response-route constructor, without changing
        # live configuration, profile tags, selectors or enabled routes.
        if identity["runtime"] == "opencode" and entry.billing in ('free','metered','subscription'):
            route = _route_for(routes, by_id, entry.model, identity["id"], "high",
                               by_id["codex/luna"], "opencode", response_billing=entry.billing,
                               identity=identity, models=models, variant=entry.effort)
            route['enabled'] = True
            route["tags"] = list(tags)  # This explicitly selected queue's role view only.
        elif identity['runtime'] == 'codex' and entry.billing == 'subscription':
            dormant = [r for r in routes if r['runtime']=='codex' and r['transport']=='agent'
                       and r['model']==identity['id'] and r['effort']==entry.effort
                       and r['billing']=='subscription']
            template = next((r for r in routes if r['runtime'] == 'codex' and r['transport'] == 'agent'
                             and r['billing'] == 'subscription' and set(tags) <= set(r['tags'])),
                            by_id['codex/luna'])
            route = (sorted(dormant,key=lambda r:(r['priority'],r['id']))[0] if dormant else
                     _route_for(routes,by_id,entry.model,identity['id'],entry.effort,
                                template,'codex'))
            route['enabled'] = True
            route['effort'] = entry.effort
            route['tags'] = list(dict.fromkeys([*route['tags'], *tags]))
    return resolve_queue(preset, registry, tuple(Route.load(r) for r in routes), role)
