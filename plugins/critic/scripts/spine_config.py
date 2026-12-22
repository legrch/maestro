"""Shared Spine settings. Resolve data once; never launch or grant permissions."""
from __future__ import annotations

import copy
import fnmatch
from datetime import date
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat

from model_registry import Registry, canonical, digest, parse, EFFORTS, ModelRegistryError
from opencode_policy import MAX_QUEUE_ENTRIES

ROOT = Path(__file__).resolve().parents[1]
# Shipped defaults outgrew 64 KiB with the 2026-11-17 Eco worker chain.
MAX_BYTES = 131072
HOSTS = ("codex", "claude-code")
ROLES = ("general", "specialist", "strong", "frontier", "advisor", "verifier")
FIELDS = {"schema", "revision", "models", "bindings", "queues", "workers", "critic", "strategy", "hosts"}
OPTIONAL_FIELDS = {"disabledAliases", "preset", "presets", "maestro", "opencodePolicy", "delegation", "workerRouteTemplate", "workflow", "workflowDefaults", "workflowProfiles", "workflowPolicy"}
MAESTRO_ROLES = ("mechanical", "implementation", "complex", "explorer", "specialist", "review-coordinator")
# Compatibility bindings are projections of these logical roles, not a second
# set of editable model assignments. Existing run pins retain their own bytes.
MAESTRO_BINDINGS = {
    "mechanical": ("maestro.mechanical",),
    "implementation": ("maestro.worker", "maestro.implementer"),
    "complex": ("maestro.complex",),
    "explorer": ("maestro.explorer",),
    "specialist": ("maestro.specialist",),
    "review-coordinator": ("maestro.review-coordinator",),
}
REQUIRED_PRESETS = ("native", "claude", "codex", "open")
REVIEW_MODE_TAGS = {
    "native": "native-review",
    "claude": "claude-review",
    "codex": "codex-review",
    "open": "opencode-review",
}
HISTORICAL_PRESETS = ("CostFirst", "CrossFamily", "Native")
# Old task configs and ledger rows keep these names. One function resolves them.
REVIEW_MODE_ALIASES = {
    "native": "native",
    "Native": "native",
    "claude": "claude",
    "codex": "codex",
    "open": "open",
    "CostFirst": "open",
    "FreeFirst": "open",
    "native-review": "native",
    "claude-review": "claude",
    "codex-review": "codex",
    "open-review": "open",
    "opencode-review": "open",
}
PRESET_NAME = re.compile(r"[A-Za-z][A-Za-z0-9-]{0,63}\Z")


def canonical_review_mode(name, host):
    """Map a review-mode name to native, claude, codex or open.

    CrossFamily meant the other family's ladder. FreeFirst loads as open:
    the four modes have one pool-first mode, and open keeps the paid tails.
    """
    require(type(name) is str and type(host) is str, "unknown review mode")
    if name in ("CrossFamily", "cross-family"):
        require(host in HOSTS, "unknown review mode")
        return "claude" if host == "codex" else "codex"
    resolved = REVIEW_MODE_ALIASES.get(name)
    require(resolved is not None or (PRESET_NAME.fullmatch(name) is not None), "unknown review mode")
    return resolved or name


def shared_preset_names(root=ROOT, *, personal=None, task=None, use_user=True):
    """Recipe names in defaults, the personal config and an optional task config."""
    value = read_object(Path(root) / "configs/defaults.json")
    definitions = value.get("presets")
    require(type(definitions) is dict, "review mode definitions unavailable")
    names = {name for name in definitions if type(name) is str}
    layers = []
    if use_user:
        layers.append(read_personal(Path(personal) if personal is not None else user_path(), optional=True))
    if task is not None:
        layers.append(read_object(Path(task)) if isinstance(task, (str, Path)) else task)
    for layer in layers:
        extra = layer.get("presets") if type(layer) is dict else None
        if type(extra) is dict:
            names |= {name for name in extra if type(name) is str}
    return frozenset(names)


def is_shared_settings_selector(name, root=ROOT, **layers):
    """True when --preset NAME expands through shared settings, not a file preset."""
    if type(name) is not str:
        return False
    if name in shared_preset_names(root, **layers):
        return True
    if name in REVIEW_MODE_ALIASES or name in REVIEW_MODE_TAGS.values():
        return True
    return name in ("CrossFamily", "cross-family")
NAME = re.compile(r"[a-z][a-z0-9-]{0,63}\Z")


def canonical_workflow_mode(name):
    require(type(name) is str, "invalid workflow mode")
    aliases = {"lean": "lean", "лин": "lean", "balanced": "balanced", "balance": "balanced",
               "баланс": "balanced", "performance": "performance", "perf": "performance", "перф": "performance"}
    result = aliases.get(name.lower(), name.lower())
    require(result in aliases.values() or NAME.fullmatch(result), "invalid workflow mode")
    return result


def validate_workflow_identity(configuration, model_id):
    """Check a concrete identity against frozen workflow policy; no dispatch is implied."""
    require(type(model_id) is str, "invalid model identity")
    patterns = configuration.get("workflowPolicy", {}).get("forbiddenModelPatterns", [])
    require(not any(fnmatch.fnmatchcase(model_id.lower(), pattern.lower()) for pattern in patterns),
            "model forbidden by workflow policy")


class SettingsError(ValueError):
    """A configuration failure before dispatch, without raw user content."""


class MigrationRequired(SettingsError):
    """The personal file is still the retired config.json; no reader may fall back to defaults."""


def require(condition, message):
    if not condition:
        raise SettingsError(message)


def is_opencode_first_preset(name, host="codex"):
    """OpenCode-first recipes: the pool-first review mode and the economy chain."""
    if type(name) is not str:
        return False
    try:
        resolved = canonical_review_mode(name, host)
    except SettingsError:
        resolved = name
    return resolved in ("open", "opencode-eco-review", "opencode-eco")


def _read_regular(path: Path, *, optional=False):
    """Bounded bytes of a regular, unsymlinked file. Missing is distinct from unreadable."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        if optional:
            return None
        raise SettingsError("configuration file missing") from None
    except OSError:
        raise SettingsError("configuration file unreadable or symlinked") from None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode), "configuration must be a regular file")
        data = stream.read(MAX_BYTES + 1)
    require(len(data) <= MAX_BYTES, "configuration exceeds byte limit")
    return data


def read_object(path: Path, *, optional=False):
    """Bounded regular UTF-8 JSON. Missing is distinct from invalid/unreadable."""
    data = _read_regular(path, optional=optional)
    if data is None:
        return None
    try:
        # Reuse the existing duplicate-key/nonfinite-value parser at this
        # file's own bound; catalogues and pins keep the parser's default.
        return parse(data, limit=MAX_BYTES)
    except ModelRegistryError:
        raise SettingsError("configuration is not bounded strict UTF-8 JSON") from None


# The owner's personal file is TOML so it can carry comments. Everything else (defaults, task configs, route
# configs, snapshots) stays JSON. TOML has no null, so `effort = "none"` is its spelling of JSON `effort: null` (a
# Claude model that runs without an effort setting, or an OpenCode model without a reasoning variant). Leaving
# `effort` out is NOT null: a Claude model then gets the default effort, and an override cannot clear an inherited one.
PERSONAL_NAME = "config.toml"
RETIRED_PERSONAL_NAME = "config.json"
NO_EFFORT = "none"
TOML_DEPTH = 64
_warned_retired = set()


def _toml_plain(value):
    """Refuse the TOML-only value kinds (dates, times, non-finite floats) and runaway nesting: a setting is JSON-shaped.

    Iterative, so a deeply nested document cannot exhaust the recursion limit.
    """
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        require(depth <= TOML_DEPTH, "configuration is nested too deeply")
        if type(item) is dict:
            stack.extend((child, depth + 1) for child in item.values())
        elif type(item) is list:
            stack.extend((child, depth + 1) for child in item)
        elif type(item) is float:
            require(item == item and item not in (float("inf"), float("-inf")),
                    "configuration holds a non-finite number")
        else:
            require(type(item) in (str, int, bool),
                    "configuration holds a TOML date or time; write dates as quoted strings")


def _spell_no_effort(value):
    """`effort = "none"` is the TOML spelling of JSON null. Iterative, over a document that is already depth-bounded."""
    stack = [value]
    while stack:
        item = stack.pop()
        if type(item) is dict:
            if item.get("effort") == NO_EFFORT:
                item["effort"] = None
            stack.extend(child for child in item.values() if type(child) in (dict, list))
        elif type(item) is list:
            stack.extend(child for child in item if type(child) in (dict, list))


def _recipe_names(document):
    """Every name a recipe selector can take: the shipped recipes, their old aliases and the file's own presets."""
    names = set(REVIEW_MODE_ALIASES) | {"CrossFamily", "cross-family"}
    try:
        names |= set(shared_preset_names(ROOT, use_user=False))
    except (SettingsError, OSError):
        pass
    own = document.get("presets")
    if type(own) is dict:
        names |= {name for name in own if type(name) is str}
    return names


def _check_personal_shape(document):
    """The personal file's own structure, before any normalization reads into it: a scalar where a table belongs
    is a settings error, never a row to replace or a crash further on."""
    critic = document.get("critic")
    require(critic is None or type(critic) is dict, "critic must be a table")
    if critic is not None and "reviewers" in critic:
        _reviewers_value(critic["reviewers"])
    hosts = document.get("hosts")
    require(hosts is None or type(hosts) is dict, "hosts must be a table")
    for name, row in (hosts or {}).items():
        shown = name if re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name) else "<host>"  # the file is data: no odd text in a message
        require(type(row) is dict, f"hosts.{shown} must be a table")
        nested = row.get("critic")
        require(nested is None or type(nested) is dict, f"hosts.{shown}.critic must be a table")
        if nested is not None:
            require("mode" not in nested, HOST_MODE_MESSAGE)
            if "reviewers" in nested:
                _reviewers_value(nested["reviewers"])
    presets = document.get("presets")
    require(presets is None or type(presets) is dict, "presets must be a table")
    require(not (set(presets or {}) & set(REVIEW_DEPTHS)),
            "a personal preset cannot be named lean or balanced: those words are critic.mode depths")


REVIEW_DEPTHS = ("lean", "balanced")
HOST_MODE_MESSAGE = "review depth is file-wide; use [critic] mode, or reviewers for the recipe"


def _reviewers_value(value):
    require(type(value) is str, "critic.reviewers must be a recipe name (a string)")
    return value


def _check_critic_ladder(rows):
    require(type(rows) is dict and set(rows) <= {"r1", "r2", "r3", "r4", "blind"},
            "critic.ladder needs tables named r1 through r4 or blind")
    for name, row in rows.items():
        require(type(row) is dict and bool(row) and set(row) <= {"model", "effort"},
                "critic.ladder tier needs model or effort")
        if "model" in row and name == "blind":
            require(row["model"] in ("opus", "fable"), "critic.ladder.blind model must be opus or fable")
        elif "model" in row:
            model = row["model"]
            require(type(model) is str and model.removeprefix("codex/") in {"luna", "terra", "sol", "astra"},
                    "critic.ladder model must be a Codex model alias")
        if "effort" in row:
            require(row["effort"] in ("medium", "high"), "critic.ladder effort must be medium or high")


def _normalize_personal(document, *, keep_review_ladder=False):
    """Settle the owner-facing spellings of the personal file, before any strictness.

    In this file `critic.mode` is the review depth (lean or balanced) and nothing else, and `critic.reviewers` is
    the recipe: a pure rename of the `critic.mode` every other layer (task configs, presets) still takes as the
    recipe. So `[critic] reviewers = X` becomes the top-level `critic.mode = X`, and `[hosts.<h>.critic] reviewers = X`
    becomes that host row's `critic.mode = X`, at the same position and with the same precedence the resolver always
    gave them. Nothing else is rewritten.

    The review depth (and the retired `review` table) belongs to skills/critic/runtime/review_mode.py alone: a bad
    value there must not stop the resolver, so it is removed unread here. The one exception is a recipe name in
    `critic.mode`, which is an unmigrated selector and would otherwise be dropped silently. `hosts.claude` is the
    owner-facing name of `claude-code`.
    """
    _check_personal_shape(document)
    document.pop("review", None)
    critic = document.get("critic")
    if type(critic) is dict:
        if "mode" in critic:
            mode = critic.pop("mode")
            if type(mode) is str and mode not in REVIEW_DEPTHS:
                require(mode not in _recipe_names(document),
                        'critic.mode is "balanced" or "lean" in the personal file; to choose a recipe use '
                        "critic.reviewers")
        if "reviewers" in critic:
            critic["mode"] = critic.pop("reviewers")
        if not critic:
            document.pop("critic")
    hosts = document.get("hosts")
    if type(hosts) is dict:
        if "claude" in hosts:
            require("claude-code" not in hosts, "hosts.claude and hosts.claude-code are one table; keep hosts.claude")
            hosts["claude-code"] = hosts.pop("claude")
        for row in hosts.values():
            nested = row.get("critic")
            if type(nested) is dict and "reviewers" in nested:
                nested["mode"] = nested.pop("reviewers")
    for layer in (document, *(hosts or {}).values()):
        nested = layer.get("critic")
        if type(nested) is dict and "ladder" in nested:
            _check_critic_ladder(nested["ladder"])
            if not keep_review_ladder:
                del nested["ladder"]
                if not nested:
                    del layer["critic"]


def read_personal(path: Path, *, optional=False, keep_review_ladder=False):
    """The owner's personal settings document; None when optional and absent.

    The owner's personal settings: bounded, regular, unsymlinked, strict UTF-8 TOML.

    The data then takes exactly the validation and merge a JSON layer took. A `config.json` beside a missing
    `config.toml` is an unmigrated file and stops the read; beside an existing one it is ignored with one warning.
    The review depth is removed and `reviewers` renamed before the document is checked (see `_normalize_personal`).
    """
    path = Path(path)
    retired = path.with_name(RETIRED_PERSONAL_NAME) if path.name == PERSONAL_NAME else None
    if path.suffix == ".json":
        raise SettingsError(f"personal settings are TOML; convert {path.name} to {PERSONAL_NAME}")
    data = _read_regular(path, optional=True)
    if data is None:
        if retired is not None and os.path.lexists(retired):
            raise MigrationRequired(f"migrate {retired} to {path}: the personal settings file is config.toml now")
        if optional:
            return None
        raise SettingsError("configuration file missing")
    if retired is not None and os.path.lexists(retired) and str(retired) not in _warned_retired:
        _warned_retired.add(str(retired))
        import sys
        print(f"spine: {retired} is ignored; only {path.name} is read", file=sys.stderr)
    try:
        import tomllib
    except ImportError:
        raise SettingsError("the personal settings file is TOML and needs Python 3.11 or newer (tomllib)") from None
    try:
        # ValueError covers TOMLDecodeError and the interpreter's integer-digit limit.
        value = tomllib.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        raise SettingsError("configuration is not bounded strict UTF-8 TOML") from None
    _normalize_personal(value, keep_review_ladder=keep_review_ladder)
    _toml_plain(value)
    _spell_no_effort(value)
    return value


def configuration_home(*, home=None, environ=None):
    """One personal settings root for shared settings, Critic and installation."""
    env = os.environ if environ is None else environ
    owner_home = Path.home() if home is None else Path(home)
    if env.get("SPINE_CONFIG_HOME"):
        root = Path(env["SPINE_CONFIG_HOME"])
    elif env.get("XDG_CONFIG_HOME"):
        root = Path(env["XDG_CONFIG_HOME"]) / "spine"
    else:
        root = owner_home / ".spine"
        legacy = owner_home / ".config/spine"
        # Preserve the complete legacy settings root until an explicit migration.
        # An existing new root wins, including invalid files: never hide errors.
        if not root.exists() and legacy.exists():
            root = legacy
    require(root.is_absolute(), "configuration home must be absolute")
    return root


def user_path():
    return configuration_home() / PERSONAL_NAME


# The owner's review depth lives in the real account's `~/.spine/config.toml`: `critic.mode` (balanced or lean).
# skills/critic/runtime/review_mode.py is the only reader and validator of it (at R3 and R4 only). The resolver never
# looks at it, so a typo there cannot block a configured run below R3, Maestro admission or an install:
# `read_personal` removes it from every personal file (any file, any content, so a copy in another root is ignored
# and never honored), and so no snapshot or digest carries it. In that file `critic.reviewers` is the recipe and is
# renamed to `critic.mode` for the resolver; every other layer (task configs, presets) keeps `critic.mode` as the
# recipe and refuses the account-only `review` and `reviewers` keys.
OWNER_ONLY = ("review", "reviewers")


def _without_owner_keys(layer, *, refuse=False):
    """A task layer that carries an account-only review key is refused. Personal layers lost theirs at the read."""
    if type(layer) is not dict:
        return layer
    critic = layer.get("critic") if type(layer.get("critic")) is dict else {}
    found = [key for key in OWNER_ONLY if key in layer or key in critic]
    if not found:
        return layer
    require(not refuse, "review settings are set only in the account's ~/.spine/config.toml, not in a task config")
    return {key: value for key, value in layer.items() if key != "review"}


def merge(base, override):
    """Objects merge; sequences replace. Model and queue are exclusive choices."""
    result = copy.deepcopy(base)
    if type(override.get("model")) is str:
        result.pop("queue", None)
        if "effort" not in override and override["model"] != base.get("model"):
            result.pop("effort", None)
    if type(override.get("queue")) in (str, list, dict):
        result.pop("model", None)
        result.pop("effort", None)
    for key, value in override.items():
        result[key] = (merge(result[key], value)
                       if key != "queue" and type(value) is dict and type(result.get(key)) is dict
                       else copy.deepcopy(value))
    return result


def _entry(value, models, *, structural=False):
    require(type(value) is dict and set(value) <= {"model", "effort"}
            and "model" in value, "queue entry needs a model alias and optional effort")
    alias = value["model"]
    require(type(alias) is str and alias in models, "unknown model alias")
    if structural:
        if "effort" in value:
            require(value["effort"] is None or type(value["effort"]) is str
                    and value["effort"] in EFFORTS, "unsupported effort")
        return dict(value)
    identity = models[alias]
    no_effort = identity["runtime"] == "opencode"
    effort = value.get("effort", None if no_effort else "high")
    if no_effort:
        # An OpenCode effort is passed as a reasoning variant. Shipped queues are
        # checked against the capability table by a static test; a refusal at
        # run time hands the task to the next route, so an updated model
        # identity never invalidates settings.
        require(effort is None or type(effort) is str and effort in EFFORTS, "unsupported model effort")
    else:
        require((effort is None and identity["runtime"] == "claude-code") or
                type(effort) is str and effort in EFFORTS, "unsupported model effort")
    return {"model": alias, "effort": effort}


def _reserves(value, models, *, structural=False):
    """One native reserve, or an ordered pair: a Codex reserve, then a Claude tail."""
    rows = value if type(value) is list else [value]
    require(1 <= len(rows) <= 2, "queue reserve needs one or two native entries")
    for row in rows:
        reserve = _entry(row, models, structural=structural)
        require(models[reserve["model"]]["runtime"] in HOSTS, "queue reserve must be native")
    if len(rows) == 2:
        require([models[row["model"]]["runtime"] for row in rows] == ["codex", "claude-code"],
                "a reserve pair is a Codex reserve followed by a Claude tail")
    return rows


def critic_queue_tails(value):
    """Structural Critic rule on every host: a Claude entry is one explicit last tail.

    It must follow every OpenCode and Codex candidate and name its effort
    (an omitted effort is rejected, never defaulted). Which host may run the
    tail is decided per role by config_routes.role_selection, which excludes it
    with a recorded reason elsewhere instead of failing the whole resolution.
    """
    models = value["models"]
    for role, row in value.get("critic", {}).items():
        if type(row) is not dict or "queue" not in row:
            continue
        queue = row["queue"]
        raw = _queue(value["queues"][queue] if type(queue) is str else queue, models, value["queues"],
                     structural=True)
        claude = [index for index, entry in enumerate(raw) if models[entry["model"]]["runtime"] == "claude-code"]
        if not claude:
            continue
        require(claude == [len(raw) - 1], "a Claude queue tail must be the single last entry")
        require(type(raw[-1].get("effort")) is str, "Claude queue tails require explicit effort")


def _queue(value, models, queues=None, *, structural=False):
    if type(value) is dict:
        require(set(value) == {"prefix", "reserve"} and type(value["prefix"]) is str,
                "queue composition needs a named prefix and native reserve")
        prefix = (queues or {}).get(value["prefix"])
        # Prefixes are flat: references cannot recurse, cycle or append hidden tails.
        require(type(prefix) is list, "queue prefix must name a flat queue")
        value = [*prefix, *_reserves(value["reserve"], models, structural=structural)]
    require(type(value) is list and 1 <= len(value) <= MAX_QUEUE_ENTRIES, "queue exceeds the bounded entry limit")
    rows = [_entry(item, models, structural=structural) for item in value]
    require(len({item["model"] for item in rows}) == len(rows), "duplicate model in queue")
    return rows


def is_queue_edit(value):
    """A task-level edit of the queue a role already has: prepend and/or append."""
    return type(value) is dict and bool(value) and set(value) <= {"prepend", "append"}


def _queue_edit(value, models):
    for key in ("prepend", "append"):
        if key in value:
            require(type(value[key]) is list and 1 <= len(value[key]) <= MAX_QUEUE_ENTRIES,
                    "queue edit entries exceed the bounded entry limit")
            for item in value[key]:
                _entry(item, models, structural=True)


def _selection(value, models, queues, *, queue_allowed, partial, deadlines=False, structural=False,
               edits=False):
    fields = {"model", "effort", "queue"}
    if deadlines:
        fields |= {"timeout_seconds", "free_timeout_seconds"}
    require(type(value) is dict and set(value) <= fields,
        "unknown model-selection field")
    require(not ("model" in value and "queue" in value), "choose model or queue, not both")
    require(partial or bool({"model", "queue"} & set(value)), "model selection missing")
    if "model" in value:
        _entry({key: value[key] for key in ("model", "effort") if key in value}, models, structural=structural)
    elif "effort" in value:
        require(value["effort"] is None or type(value["effort"]) is str
                and value["effort"] in EFFORTS, "unsupported effort")
    if "queue" in value:
        require(queue_allowed and "effort" not in value, "queue is unsupported for this role")
        queue = value["queue"]
        if type(queue) is str:
            require(queue in queues, "unknown named queue")
        elif edits and is_queue_edit(queue):
            _queue_edit(queue, models)
        else:
            _queue(queue, models, queues, structural=structural)
    for key, maximum in (("timeout_seconds", 86400), ("free_timeout_seconds", 86400)):
        if key in value:
            require(type(value[key]) is int and 1 <= value[key] <= maximum,
                    "invalid selection deadline")


def _validate(value, *, partial, models=None, queues=None, host_layer=False, definition_layer=False,
              single_host_presets=False, active_host=None, host_catalogues=None):
    edits = partial and not definition_layer
    require(type(value) is dict and set(value) <= ((FIELDS | OPTIONAL_FIELDS) - {"hosts", "schema", "revision", "bindings", "presets", "workerRouteTemplate", "workflowProfiles", "workflowDefaults", "workflowPolicy"}
            if host_layer else FIELDS | OPTIONAL_FIELDS), "unknown Spine configuration field")
    if not host_layer:
        require(type(value.get("schema")) is int and value["schema"] == 1, "unsupported settings schema")
        if partial:
            require(not ({'revision', 'bindings', 'workerRouteTemplate', 'workflowPolicy'} & set(value)), "source definitions are not private settings")
    if not partial:
        require(FIELDS <= set(value), "incomplete versioned defaults")
    models = models if models is not None else value.get("models", {})
    for field in ("workflow", "workflowDefaults"):
        if field in value:
            row = value[field]
            require(type(row) is dict and bool(row) and set(row) <= {"eco", "mode"}, "invalid workflow selection")
            if "eco" in row:
                require(type(row["eco"]) is bool, "invalid workflow selection")
            if "mode" in row:
                canonical_workflow_mode(row["mode"])
            if field == "workflowDefaults":
                require(set(row) == {"eco", "mode"}, "incomplete workflow defaults")
    if "workflowProfiles" in value:
        profiles = value["workflowProfiles"]
        require(type(profiles) is dict and len(profiles) <= 32, "invalid workflow profiles")
        for name, hosts in profiles.items():
            require(type(name) is str and NAME.fullmatch(name) and type(hosts) is dict
                    and bool(hosts) and set(hosts) <= set(HOSTS), "invalid workflow profile")
            for profile in hosts.values():
                require(type(profile) is dict and set(profile) <= {"nativePreset", "ecoPreset", "fallbackPreset", "strategy", "forbiddenModelPatterns"}, "invalid workflow profile")
                for key in ("nativePreset", "ecoPreset", "fallbackPreset"):
                    if key in profile:
                        require(type(profile[key]) is str and PRESET_NAME.fullmatch(profile[key]), "invalid workflow preset reference")
                if "strategy" in profile:
                    require(profile["strategy"] in ("economy", "balanced", "sprint"), "invalid workflow strategy")
                if "forbiddenModelPatterns" in profile:
                    patterns = profile["forbiddenModelPatterns"]
                    require(type(patterns) is list and len(patterns) <= 32 and all(type(p) is str and 0 < len(p) <= 128 and re.fullmatch(r"[A-Za-z0-9._/*?-]+", p) for p in patterns), "invalid workflow model patterns")
    if "workflowPolicy" in value:
        policy = value["workflowPolicy"]
        require(type(policy) is dict and set(policy) == {"forbiddenModelPatterns"}, "invalid workflow policy")
        _validate({"schema": 1, "workflowProfiles": {"policy": {"codex": policy}}}, partial=True, models=models, queues=queues)
    if "preset" in value:
        require(type(value["preset"]) is str and PRESET_NAME.fullmatch(value["preset"]),
                "unknown review mode")
    if "opencodePolicy" in value:
        policy = value["opencodePolicy"]
        require(type(policy) is dict and set(policy) == {"global", "globalRecheck", "extraUsage"}
                and type(policy["global"]) is bool and policy["extraUsage"] is False
                and type(policy["globalRecheck"]) is str, "invalid OpenCode policy")
        try:
            require(date.fromisoformat(policy["globalRecheck"]).isoformat() == policy["globalRecheck"],
                    "invalid OpenCode recheck date")
        except ValueError:
            raise SettingsError("invalid OpenCode recheck date") from None
    if "disabledAliases" in value:
        disabled = value["disabledAliases"]
        require(type(disabled) is list and len(disabled) <= 64
                and all(type(alias) is str and alias in models for alias in disabled),
                "disabled aliases must name existing models")
        require(len(set(disabled)) == len(disabled), "duplicate disabled alias")
    queues = queues if queues is not None else value.get("queues", {})
    require(type(queues) is dict and len(queues) <= 32, "invalid named queues")
    for name, rows in queues.items():
        require(type(name) is str and NAME.fullmatch(name), "invalid queue name")
        _queue(rows, models, queues)
    if "strategy" in value:
        require(value["strategy"] in ("economy", "balanced", "sprint"), "unsupported strategy")
    if "workers" in value:
        require(type(value["workers"]) is dict and set(value["workers"]) <= {"packet", "writer"},
                "unknown worker lane")
        for role, row in value["workers"].items():
            _selection(row, models, queues, queue_allowed=True, partial=partial,
                       deadlines=role == "packet", structural=definition_layer, edits=edits)
    if "workerRouteTemplate" in value:
        template = value["workerRouteTemplate"]
        require(type(template) is dict and set(template) == {"config", "sha256"}
                and type(template["config"]) is dict and type(template["sha256"]) is str
                and template["sha256"] == digest(canonical(template["config"])), "invalid worker route template")
        import sys
        critic = str(ROOT / 'skills/critic')
        if critic not in sys.path:
            sys.path.insert(0, critic)
        from runtime.core import Config
        Config.load(template['config'])
    if "delegation" in value:
        delegation = value["delegation"]
        require(type(delegation) is dict and set(delegation) <= {"defaultBackend", "deliveryBackends", "roles", "hardQueue"}, "invalid delegation")
        if "defaultBackend" in delegation:
            require(delegation["defaultBackend"] in ("native", "opencode", "conductor"), "invalid delegation backend")
        if "deliveryBackends" in delegation:
            backends = delegation['deliveryBackends']
            require(type(backends) is dict and set(backends) <= {'workspace-write', 'response-only'}
                    and all(value in ('native', 'opencode', 'conductor') for value in backends.values()),
                    'invalid delivery backend')
        if "hardQueue" in delegation:
            if edits and is_queue_edit(delegation["hardQueue"]):
                _queue_edit(delegation["hardQueue"], models)
            else:
                _queue(delegation["hardQueue"], models, queues)
        if "roles" in delegation:
            roles = delegation["roles"]
            require(type(roles) is dict and set(roles) <= set(MAESTRO_ROLES), "invalid delegation roles")
            for selection in roles.values():
                require(type(selection) is dict and set(selection) <= {"backend", "model", "effort", "queue"}
                        and selection.get("backend") in ("native", "opencode", "conductor"), "invalid delegation role")
                choice = {k: v for k, v in selection.items() if k != "backend"}
                if choice:
                    _selection(choice, models, queues, queue_allowed=True, partial=False, structural=definition_layer,
                               edits=edits)
    if "maestro" in value:
        require(type(value["maestro"]) is dict and set(value["maestro"]) <= set(MAESTRO_ROLES),
                "unknown Maestro role")
        require(partial or set(value["maestro"]) == set(MAESTRO_ROLES), "required Maestro role missing")
        for row in value["maestro"].values():
            _selection(row, models, queues, queue_allowed=False, partial=partial)
            if "model" in row:
                require(models[row["model"]]["runtime"] in HOSTS, "Maestro roles require a native model")
    if "critic" in value:
        require(type(value["critic"]) is dict and set(value["critic"]) <= set(ROLES) | {"mode"},
                "unknown Critic role")
        mode = value["critic"].get("mode")
        if mode is not None:
            require(type(mode) is str and PRESET_NAME.fullmatch(mode) is not None, "unknown review mode")
        for role, row in value["critic"].items():
            if role == "mode":
                continue
            _selection(row, models, queues, queue_allowed=role != "advisor", partial=partial,
                       structural=definition_layer, edits=edits)
            if role == "frontier" and "queue" in row and not is_queue_edit(row["queue"]):
                entries = _queue(queues[row["queue"]] if type(row["queue"]) is str else row["queue"], models, queues)
                require(all(models[entry["model"]]["runtime"] in HOSTS or models[entry["model"]]["provider"] == "opencode-go" for entry in entries),
                        "Frontier alternatives must be native or approved Go models")
    if "hosts" in value:
        require(type(value["hosts"]) is dict and set(value["hosts"]) <= set(HOSTS), "unknown host")
        # Snapshot host rows are provenance, not executable overlays. The active
        # flattened catalogue already incorporates the layer precedence.
        if not single_host_presets:
            for name, row in value["hosts"].items():
                scope = (host_catalogues or {}).get(name)
                if scope is None:
                    scope = {key: merge(base, row.get(key, {})) if type(row) is dict
                             and type(row.get(key)) is dict else base
                             for key, base in (("models", models), ("queues", queues))}
                _validate(row, partial=True, models=scope["models"], queues=scope["queues"], host_layer=True)

    if "presets" in value:
        _validate_presets(value["presets"], models, queues,
                          strict=not partial and not single_host_presets,
                          host_scopes=value.get("hosts", {}), active_host=active_host,
                          host_catalogues=host_catalogues, active_only=single_host_presets)


OVERLAY_FIELDS = {"workers", "critic", "delegation", "maestro", "strategy", "disabledAliases"}


def _validate_presets(definitions, models, queues, *, strict, host_scopes=None, active_host=None,
                      host_catalogues=None, active_only=False):
    """Named workflow recipes. Defaults define every host; layers may define one."""
    require(type(definitions) is dict and len(definitions) <= 32 and all(
        type(name) is str and PRESET_NAME.fullmatch(name) for name in definitions),
        "invalid review mode definitions")
    names = set(definitions)
    if strict:
        # FreeFirst stood for CostFirst in older personal configs.
        historical = set(names)
        if "FreeFirst" in historical:
            historical.add("CostFirst")
        require(set(REQUIRED_PRESETS) <= names or set(HISTORICAL_PRESETS) <= historical,
                "invalid review mode definitions")
    for name, hosts in definitions.items():
        require(type(hosts) is dict and bool(hosts) and set(hosts) <= set(HOSTS)
                and (not strict or set(hosts) == set(HOSTS)),
                "review mode must define both calling hosts" if strict
                else "review mode must define at least one known calling host")
        for scope_host, overlay in hosts.items():
            require(type(overlay) is dict and set(overlay) <= OVERLAY_FIELDS
                    and "mode" not in overlay.get("critic", {}),
                    "review mode definitions contain only role selections")
            if active_only and scope_host != active_host:
                continue
            scope = (host_catalogues or {}).get(scope_host)
            if scope is None:
                host_row = (host_scopes or {}).get(scope_host, {}) if scope_host != active_host else {}
                scope = {"models": merge(models, host_row.get("models", {})),
                         "queues": merge(queues, host_row.get("queues", {}))}
            scoped_models, scoped_queues = scope["models"], scope["queues"]
            _validate(overlay, partial=True, models=scoped_models, queues=scoped_queues, host_layer=True,
                      definition_layer=True)
            require(name not in {"open", "CostFirst", "FreeFirst"} or "writer" not in overlay.get("workers", {}),
                    "open must preserve ordinary writers")


def catalogue(value):
    """Extract the registry and compatibility bindings from shared settings."""
    result = {key: copy.deepcopy(value[key]) for key in ("schema", "revision", "models", "bindings")}
    if "maestro" in value:
        for role, bindings in MAESTRO_BINDINGS.items():
            require(role in value["maestro"] and "model" in value["maestro"][role], "required Maestro model missing")
            for binding in bindings:
                result["bindings"][binding] = value["maestro"][role]["model"]
                if role in ("mechanical", "implementation", "complex"):
                    for effort in ("medium", "high", "xhigh", "max"):
                        result["bindings"][binding + "-" + effort] = value["maestro"][role]["model"]
    return result


def default_registry(root=ROOT):
    """Load the versioned catalogue without reading personal or task settings."""
    return Registry.load(canonical(catalogue(read_object(Path(root) / "configs/defaults.json"))))


CODEX_MODEL_BINDINGS = (
    ("", "model", "codex.primary"),
    ("agents", "default_subagent_model", "codex.subagent"),
)


def codex_model_id(registry, binding):
    return registry.resolve(binding, runtime="codex")["id"]


@dataclass(frozen=True)
class Snapshot:
    _json: str
    host: str
    sources: tuple[str, ...]
    legacy_cheap_fallback: str | None = None

    @property
    def sha256(self):
        return digest(canonical({"configuration": self.data(), "host": self.host,
                                 "sources": list(self.sources),
                                 "legacy_cheap_fallback": self.legacy_cheap_fallback}))

    def data(self):
        return json.loads(self._json)

    @property
    def registry(self):
        return Registry.load(canonical(catalogue(self.data())))

    def selection(self, domain, role):
        row = self.data()[domain][role]
        if "queue" in row:
            queue = row["queue"]
            rows = self.data()["queues"][queue] if type(queue) is str else queue
            entries = _queue(rows, self.data()["models"], self.data()["queues"])
            for entry in entries:
                validate_workflow_identity(self.data(), self.data()["models"][entry["model"]]["id"])
            return {**row, "queue": entries}
        entry = _entry({key: row[key] for key in ("model", "effort") if key in row}, self.data()["models"])
        validate_workflow_identity(self.data(), self.data()["models"][entry["model"]]["id"])
        return {**row, **entry}

    def receipt(self):
        return {"schema": 1, "host": self.host, "sources": list(self.sources),
                "settings_sha256": self.sha256, "configuration": self.data(), "provider_calls": 0,
                "legacy_cheap_fallback": self.legacy_cheap_fallback}

    @classmethod
    def restore(cls, value, *, expected_sha256, host):
        """Restore an owned run's snapshot, never reread today's aliases."""
        require(type(value) is dict and set(value) == {
            "schema", "host", "sources", "settings_sha256", "configuration", "provider_calls",
            "legacy_cheap_fallback"},
            "invalid settings snapshot")
        require(type(expected_sha256) is str and re.fullmatch(r"[a-f0-9]{64}", expected_sha256)
                and value["host"] == host and host in HOSTS
                and type(value["schema"]) is int and value["schema"] == 1
                and type(value["provider_calls"]) is int and value["provider_calls"] == 0
                and value["legacy_cheap_fallback"] in (None, "luna")
                and type(value["sources"]) is list and all(type(s) is str for s in value["sources"]),
                "foreign or unbound settings snapshot")
        _validate(value["configuration"], partial=False, single_host_presets=True, active_host=host)
        critic_queue_tails(value["configuration"])
        restored = cls(canonical(value["configuration"]), host, tuple(value["sources"]),
                       value["legacy_cheap_fallback"])
        restored.registry
        require(restored.sha256 == expected_sha256 == value["settings_sha256"], "settings snapshot digest mismatch")
        return restored


def _mode_layer(layer, host):
    """Resolve preset and critic.mode before the layer merges into role rows."""
    layer = copy.deepcopy(layer)
    critic = layer.get("critic")
    if type(critic) is dict and "mode" in critic:
        mode = critic.pop("mode")
        if "preset" in layer:
            # Same row: the workflow preset applies first, then the mode's
            # critic-only overlay, so neither selector is dropped.
            layer["_criticMode"] = canonical_review_mode(mode, host)
        else:
            layer["preset"] = mode
        if not critic:
            layer.pop("critic")
    if "preset" in layer:
        layer["preset"] = canonical_review_mode(layer["preset"], host)
    nested = layer.get("hosts", {})
    if type(nested) is dict:
        for name, overlay in list(nested.items()):
            if type(overlay) is dict:
                nested[name] = _mode_layer(overlay, name)
    return layer


def _preset_overlay(definitions, mode, host):
    """Resolve a canonical mode against current or historical definition names."""
    require(type(definitions) is dict, "review mode definitions unavailable")
    if mode in definitions:
        require(host in definitions[mode], "review mode is not defined for this host")
        return definitions[mode][host]
    aliases = ()
    if mode == "open":
        aliases = ("CostFirst", "FreeFirst")
    elif mode == "native":
        aliases = ("Native",)
    elif mode == "claude" and host == "codex":
        aliases = ("CrossFamily",)
    elif mode == "codex" and host == "claude-code":
        aliases = ("CrossFamily",)
    for name in aliases:
        if name in definitions and host in definitions[name]:
            return definitions[name][host]
    raise SettingsError("review mode definitions unavailable")


def _base_queue(value, current):
    """The entries a role would run now, as plain {model, effort?} rows."""
    if type(current) is not dict:
        return []
    if "queue" in current:
        queue = current["queue"]
        if type(queue) is str:
            queue = value.get("queues", {}).get(queue, [])
        if type(queue) is dict and "prefix" in queue:
            queue = [*value.get("queues", {}).get(queue["prefix"], []),
                     *_reserves(queue["reserve"], value["models"])]
        return [dict(item) for item in queue] if type(queue) is list else []
    if "model" in current:
        return [{key: current[key] for key in ("model", "effort") if key in current}]
    return []


def _edited_queue(value, current, edit):
    prepend, append = edit.get("prepend", []), edit.get("append", [])
    moved = {item["model"] for item in (*prepend, *append)}
    kept = [item for item in _base_queue(value, current) if item["model"] not in moved]
    return [copy.deepcopy(item) for item in (*prepend, *kept, *append)]


def _materialize_queue_edits(value, row):
    """Turn prepend/append edits into a plain queue relative to the current roles.

    Entries named by an edit move to its position; the rest keep their order.
    A full replacement is simply a queue list, so every shape is reachable.
    """
    row = copy.deepcopy(row)
    for role, selection in row.get("workers", {}).items():
        if type(selection) is dict and is_queue_edit(selection.get("queue")):
            selection["queue"] = _edited_queue(value, value.get("workers", {}).get(role),
                                               selection["queue"])
    for role, selection in row.get("critic", {}).items():
        if role != "mode" and type(selection) is dict and is_queue_edit(selection.get("queue")):
            selection["queue"] = _edited_queue(value, value.get("critic", {}).get(role),
                                               selection["queue"])
    delegation = row.get("delegation", {})
    for role, selection in delegation.get("roles", {}).items():
        if type(selection) is dict and is_queue_edit(selection.get("queue")):
            current = value.get("delegation", {}).get("roles", {}).get(role)
            selection["queue"] = _edited_queue(value, current, selection["queue"])
    if is_queue_edit(delegation.get("hardQueue")):
        delegation["hardQueue"] = _edited_queue(
            value, {"queue": value.get("delegation", {}).get("hardQueue", [])}, delegation["hardQueue"])
    return row


def _apply_layer(value, layer, host, definitions):
    """Expand each selector once for this host; direct fields win in that row.

    Keep the source host declarations in the snapshot as provenance, but never
    reapply a lower layer's host defaults after a higher global override.
    """
    # Only a workflow selector resets delegation. A critic.mode selector must
    # leave the independently configured worker backend alone.
    workflow_rows = (layer, layer.get("hosts", {}).get(host, {}))
    native_workflows = ["preset" in row and canonical_review_mode(row["preset"], host) == "native"
                        for row in workflow_rows]
    review_only = ["preset" not in row and "mode" in row.get("critic", {})
                   for row in workflow_rows]
    layer = _mode_layer(layer, host)
    extra_modes = [layer.pop("_criticMode", None), None]
    for name, overlay in layer.get("hosts", {}).items():
        if type(overlay) is dict:
            mode = overlay.pop("_criticMode", None)
            if name == host:
                extra_modes[1] = mode
    applied = []
    for index, row in enumerate((layer, layer.get("hosts", {}).get(host, {}))):
        extra_mode = extra_modes[index]
        if "workflow" in row:
            selection = merge(value.get("workflow", row.get("workflowDefaults", value.get("workflowDefaults", {}))), row.pop("workflow"))
            require(set(selection) == {"eco", "mode"} and type(selection["eco"]) is bool, "incomplete workflow selection")
            selection["mode"] = canonical_workflow_mode(selection["mode"])
            profile = value.get("workflowProfiles", {}).get(selection["mode"], {}).get(host)
            require(type(profile) is dict and set(profile) == {"nativePreset", "ecoPreset", "fallbackPreset", "strategy", "forbiddenModelPatterns"}, "workflow profile unavailable for host")
            fallback = _preset_overlay(value.get("presets", {}), profile["fallbackPreset"], host)
            overlay = copy.deepcopy(_preset_overlay(value.get("presets", {}), profile["ecoPreset" if selection["eco"] else "nativePreset"], host))
            if selection["eco"]:
                for domain in ("workers", "critic"):
                    for role, choice in overlay.get(domain, {}).items():
                        queue = choice.get("queue") if type(choice) is dict else None
                        if type(queue) is dict and set(queue) == {"prefix", "reserve"}:
                            reserve = fallback.get(domain, {}).get(role)
                            require(type(reserve) is dict and "model" in reserve, "workflow fallback role unavailable")
                            queue["reserve"] = {key: reserve[key] for key in ("model", "effort") if key in reserve}
            value.pop("delegation", None)
            value.pop("preset", None)
            value = merge(value, overlay)
            value["workflow"] = selection
            value["workflowPolicy"] = {"forbiddenModelPatterns": copy.deepcopy(profile["forbiddenModelPatterns"])}
            value["strategy"] = profile["strategy"]
            applied.append(overlay)
        if "preset" in row:
            value.pop("workflow", None)
            value.pop("workflowPolicy", None)
            overlay = _preset_overlay(value.get("presets", {}), row["preset"], host)
            if review_only[index]:
                overlay = {key: item for key, item in overlay.items() if key == "critic"}
            if row["preset"] == "native":
                if native_workflows[index]:
                    value.pop("delegation", None)
                if "verifier" not in overlay.get("critic", {}):
                    value.get("critic", {}).pop("verifier", None)
            value = merge(value, overlay)
            applied.append(overlay)
        if extra_mode is not None:
            overlay = {key: item for key, item in
                       _preset_overlay(value.get("presets", {}), extra_mode, host).items()
                       if key == "critic"}
            if extra_mode == "native" and "verifier" not in overlay.get("critic", {}):
                value.get("critic", {}).pop("verifier", None)
            value = merge(value, overlay)
            applied.append(overlay)
        # Bind named queues against the final catalogue for this host before
        # flattening an edit, including higher layers and this layer's host row.
        # Role selection still follows the ordinary layer and selector order.
        edit_context = merge(value, {key: definitions[key] for key in ("models", "queues")})
        row = _materialize_queue_edits(edit_context, row)
        value = merge(value, row)
        applied.append(row)
    return value, applied


def _definitions(layer, host):
    """Models and queues a layer declares, at top level and in its host rows."""
    result = {key: copy.deepcopy(layer[key]) for key in ("models", "queues")
              if type(layer.get(key)) is dict}
    rows = layer.get("hosts", {})
    for name in (host,):
        row = rows.get(name) if type(rows) is dict else None
        if type(row) is dict:
            for key in ("models", "queues"):
                if type(row.get(key)) is dict:
                    result[key] = merge(result.get(key, {}), row[key])
    return result


CRITIC_FAMILY_ROLES = ("general", "specialist", "strong", "frontier")


def _advisor_chosen(previous, before, after, layer, host):
    """Whether the advisor that survives this layer was chosen, not defaulted.

    A direct row or a selected preset that this layer defined itself chooses it.
    Otherwise an unchanged advisor keeps its earlier origin, and one a shipped
    preset or workflow rewrote is a default again.
    """
    rows = [row for row in (layer, layer.get("hosts", {}).get(host, {})) if type(row) is dict]
    if any("advisor" in (row.get("critic") or {}) for row in rows):
        return True
    defined = layer.get("presets") if type(layer.get("presets")) is dict else {}
    names = [row.get("preset") for row in rows] + [(row.get("critic") or {}).get("mode") for row in rows]
    for name in names:
        if type(name) is str and name in defined:
            overlay = defined[name].get(host) if type(defined[name]) is dict else None
            if type(overlay) is dict and "advisor" in (overlay.get("critic") or {}):
                return True
    return previous if before == after else False


def critic_family(value):
    """The one native runtime every General..Frontier Critic role selects, else None.

    A queue, an OpenCode or any mixed selection has no single calling family.
    """
    critic = value.get("critic", {})
    runtimes = set()
    for role in CRITIC_FAMILY_ROLES:
        row = critic.get(role)
        if type(row) is not dict or "model" not in row:
            return None
        runtimes.add(value["models"][row["model"]]["runtime"])
    return runtimes.pop() if len(runtimes) == 1 and runtimes <= set(HOSTS) else None


def personal_selector(layer, host):
    """The recipe a personal file selects for this host, without expanding settings (None when it selects none).

    It reads the layer the resolver applies (`reviewers` is already `critic.mode` there), in the resolver's order:
    the host row's preset, the host row's critic.mode, then the file-wide preset, then the file-wide critic.mode.
    """
    if type(layer) is not dict:
        return None
    hosts = layer.get("hosts") if type(layer.get("hosts")) is dict else {}
    row = hosts.get(host) if type(hosts.get(host)) is dict else {}
    if type(row.get("preset")) is str:
        return row["preset"]
    nested = row.get("critic")
    if type(nested) is dict and type(nested.get("mode")) is str:
        return nested["mode"]
    if type(layer.get("preset")) is str:
        return layer["preset"]
    top = layer.get("critic")
    if type(top) is dict and type(top.get("mode")) is str:
        return top["mode"]
    return None


def resolve(*, root=ROOT, host="codex", personal=None, task=None, use_user=True, legacy=None,
            legacy_cheap_fallback=None):
    """A fresh snapshot for one invocation; no workspace-wide task override."""
    require(host in HOSTS, "unsupported calling host")
    require(legacy_cheap_fallback in (None, "luna") and (legacy or legacy_cheap_fallback is None),
            "invalid legacy fallback")
    value = read_object(Path(root) / "configs/defaults.json")
    defaults_registry = Registry.load(canonical(catalogue(value)))
    _validate(value, partial=False)
    sources = ["git-defaults"]
    layers = []
    if use_user:
        private = read_personal(Path(personal) if personal is not None else user_path(), optional=True)
        if private is not None:
            layers.append(("personal", private))
    if task is not None:
        layers.append(("task", _without_owner_keys(
            read_object(Path(task)) if isinstance(task, (str, Path)) else task, refuse=True)))
    # Named presets merge by name (defaults < personal < task) before any selector
    # expands, so a layer can select a recipe that a higher layer redefines.
    definitions = {name: merge(value, _definitions(value, name)) for name in HOSTS}
    if legacy:
        for name in HOSTS:
            definitions[name] = merge(definitions[name], {key: legacy[key] for key in ("models", "queues")
                                                          if type(legacy.get(key)) is dict})
    merged_presets = copy.deepcopy(value.get("presets", {}))
    merged_profiles = copy.deepcopy(value.get("workflowProfiles", {}))
    layer_presets = False
    for _, layer in layers:
        require(type(layer) is dict, "override must be an object")
        for name in HOSTS:
            definitions[name] = merge(definitions[name], _definitions(layer, name))
        if "presets" in layer:
            require(type(layer["presets"]) is dict, "invalid review mode definitions")
            reserved = (set(REVIEW_MODE_ALIASES) - set(REQUIRED_PRESETS)) | {"CrossFamily", "cross-family"}
            require(not (set(layer["presets"]) & reserved), "historical review mode aliases cannot be defined")
            merged_presets = merge(merged_presets, layer["presets"])
            layer_presets = True
        if "workflowProfiles" in layer:
            require(type(layer["workflowProfiles"]) is dict, "invalid workflow profiles")
            merged_profiles = merge(merged_profiles, layer["workflowProfiles"])
    if layer_presets:
        _validate_presets(merged_presets, definitions[host]["models"], definitions[host]["queues"],
                          strict=False, host_catalogues=definitions)
    if merged_presets:
        value["presets"] = merged_presets
    if merged_profiles:
        _validate({"schema": 1, "workflowProfiles": merged_profiles}, partial=True)
        value["workflowProfiles"] = merged_profiles
    # Each family's shipped advisor, read before any layer can replace it.
    family_advisors = {
        "codex": value.get("critic", {}).get("advisor"),
        "claude-code": value.get("hosts", {}).get("claude-code", {}).get("critic", {}).get("advisor")}
    # Each level applies its own host override after its global fields.
    layer_catalogues = {name: merge(value, _definitions(value, name)) for name in HOSTS}
    value, _ = _apply_layer(value, value, host, definitions[host])
    if legacy:
        _validate({"schema":1, **legacy}, partial=True, models=value['models'], queues=value['queues'])
        value = merge(value, legacy)
        sources.append('legacy-selector')
    # Which Critic roles a personal or task layer chose for this host, and whether
    # the advisor that survives was chosen (legacy selector, direct row or a preset
    # that layer defined) rather than supplied by a shipped preset or default.
    chosen_roles = set()
    advisor_chosen = bool(legacy)
    for source, layer in layers:
        advisor_before = value.get("critic", {}).get("advisor")
        for name in HOSTS:
            layer_catalogues[name] = merge(layer_catalogues[name], _definitions(layer, name))
        # Validate the complete merged catalogue before resolving selections.
        candidate = merge(value, _definitions(layer, host))
        Registry.load(canonical(catalogue(candidate)))
        applied_layer = {key: item for key, item in layer.items() if key not in ("presets", "workflowProfiles")}
        _validate(applied_layer, partial=True, models=candidate["models"], queues=candidate["queues"],
                  host_catalogues=layer_catalogues)
        value, applied = _apply_layer(value, applied_layer, host, definitions[host])
        for choice in (applied_layer, applied_layer.get("hosts", {}).get(host, {})):
            critic_choice = choice.get("critic") if type(choice) is dict else None
            if type(critic_choice) is dict:
                chosen_roles |= set(critic_choice) & set(CRITIC_FAMILY_ROLES)
        advisor_chosen = _advisor_chosen(advisor_chosen, advisor_before,
                                         value.get("critic", {}).get("advisor"), layer, host)
        # New cheap-role pins replace legacy fallback policy along with the route.
        if any(set(row.get("critic", {})) & {"general", "specialist"} for row in applied):
            legacy_cheap_fallback = None
        sources.append(source)
    if chosen_roles and not advisor_chosen:
        family = critic_family(value)
        advisor = family_advisors.get(family)
        if family is not None and type(advisor) is dict and "advisor" in value.get("critic", {}):
            current = value["critic"]["advisor"]
            if "model" not in current or value["models"][current["model"]]["runtime"] != family:
                value["critic"]["advisor"] = copy.deepcopy(advisor)
    _validate(value, partial=False, single_host_presets=True, active_host=host)
    # An exact queue pin may be chosen after this fresh snapshot, even without
    # a delegation preset. Restored receipts never gain today's route source.
    if 'presets' in value or 'delegation' in value:
        import sys
        critic = str(ROOT / 'skills/critic')
        if critic not in sys.path:
            sys.path.insert(0, critic)
        from runtime.core import materialize_models
        template_path = root / 'skills/critic/config.json'
        if not template_path.is_file():
            template_path = ROOT / 'skills/critic/config.json'
        raw_template = materialize_models(read_object(template_path), defaults_registry)
        value['workerRouteTemplate'] = {'config': raw_template, 'sha256': digest(canonical(raw_template))}
    _validate(value, partial=False, single_host_presets=True, active_host=host)
    # Normalize all selections now. Invalid fields cannot wait until a later call.
    snapshot = Snapshot(canonical(value), host, tuple(sources), legacy_cheap_fallback)
    for domain, roles in (("workers", ("packet", "writer")), ("critic", ROLES), ("maestro", MAESTRO_ROLES)):
        if domain not in value:
            continue
        required = set(roles) - ({"verifier"} if domain == "critic" else set())
        require(required <= set(value[domain]) <= set(roles), "required role missing")
        for role in value[domain]:
            snapshot.selection(domain, role)
    critic_queue_tails(value)
    for selection in value.get("delegation", {}).get("roles", {}).values():
        for entry in _base_queue(value, selection):
            validate_workflow_identity(value, value["models"][entry["model"]]["id"])
    for entry in _base_queue(value, {"queue": value.get("delegation", {}).get("hardQueue", [])}):
        validate_workflow_identity(value, value["models"][entry["model"]]["id"])
    return snapshot
