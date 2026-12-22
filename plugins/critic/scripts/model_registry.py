#!/usr/bin/env python3
"""One editable model catalogue; immutable, run-bound selections, never a launcher.

No discovery, fallback, environment overrides, providers, or automatic migration.
A pin hash proves byte agreement, not capability, provenance or authenticity.
The caller must bind that hash outside the untrusted claim being validated.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Iterable
from opencode_policy import model_allowed, training_family

MAX_BYTES = 65536
LABEL = re.compile(r"[a-z][a-z0-9.-]{0,95}\Z")
RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
MODEL = re.compile(r"[a-z][a-z0-9._/-]{0,159}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")
EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max", "ultra"})
# Extending transport/provider support is a reviewed code change, not arbitrary JSON.
# OpenCode serves its free/Zen tier through OpenCode's own gateway, not a model vendor.
PROVIDERS = {"codex": "openai", "claude-code": "anthropic", "opencode": "opencode-zen"}


class ModelRegistryError(ValueError):
    """Bounded diagnostic without raw input, provider output or secrets."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ModelRegistryError(code)


def _keys(row: Any, keys: set[str], code: str) -> None:
    _require(type(row) is dict and set(row) == keys, code)


def _label(value: Any, code: str) -> None:
    _require(type(value) is str and LABEL.fullmatch(value) is not None, code)


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    row = {}
    for key, value in pairs:
        _require(key not in row, "duplicate-json-key")
        row[key] = value
    return row


def _constant(_: str) -> None:
    raise ModelRegistryError("nonfinite-json")


def canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise ModelRegistryError("invalid-json-value") from error


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse(raw: str | bytes, *, limit: int = MAX_BYTES) -> dict:
    """Strict bounded JSON. Catalogues and pins keep MAX_BYTES; a caller reading
    the larger shared settings file passes that file's own bound."""
    _require(type(limit) is int and 0 < limit <= 4 * MAX_BYTES, "invalid-input-limit")
    try:
        if type(raw) is bytes:
            _require(len(raw) <= limit, "input-too-large")
            raw = raw.decode("utf-8", errors="strict")
        _require(type(raw) is str and len(raw.encode("utf-8")) <= limit, "input-too-large")
        row = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ModelRegistryError("invalid-json") from error
    _require(type(row) is dict, "json-object-required")
    return row


def validate_rate_card(price: Any) -> None:
    """Validate an exact-model estimate rate. A null rate is unknown."""
    if price is None:
        return
    base = {"in", "cached", "out", "unit"}
    # `long_prompt` is the higher tier a provider charges above its prompt threshold.
    _require(type(price) is dict and set(price) in (base, base | {"long_prompt"}), "invalid-model-price")
    _require(price["unit"] == "usd-per-million", "invalid-model-price-unit")
    tiers = [price]
    if "long_prompt" in price:
        _keys(price["long_prompt"], {"in", "cached", "out"}, "invalid-model-price")
        tiers.append(price["long_prompt"])
    for value in (tier[key] for tier in tiers for key in ("in", "cached", "out")):
        # Reject NaN and infinities; JSON 1e999 becomes inf without parse_constant.
        _require(type(value) in (int, float) and value >= 0 and value == value
                 and value not in (float("inf"), float("-inf")), "invalid-model-price")


# A served native id: family, version, then an optional release date and context marker.
CLAUDE_VERSION = re.compile(r"claude-(haiku|sonnet|opus|fable)-([1-9]\d?(?:-(?:0|[1-9]\d?)){0,2})(?:-20\d{6})?(?:\[1m\])?")


def claude_generation(model: str) -> tuple[str, tuple[int, ...]] | None:
    """Family and version of a served Claude id, or None for any other spelling."""
    match = CLAUDE_VERSION.fullmatch(model.lower())
    return (match[1], tuple(map(int, match[2].split("-")))) if match else None


def rate_key(rates: Any, model: str) -> str | None:
    """The rate row that prices a model id.

    An exact row wins. A Claude id newer than every listed generation of its family uses the
    family alias row, so a release at an unchanged price needs no edit. An older id without a
    row stays unpriced instead of borrowing the current price.
    """
    if model in rates:
        return model
    generation = claude_generation(model)
    if generation is None:
        return None
    family, version = generation
    exact = f"claude-{family}-" + "-".join(map(str, version))
    if exact in rates:
        return exact
    listed = [found[1] for found in map(claude_generation, rates) if found and found[0] == family]
    return family if family in rates and all(version > other for other in listed) else None


def _identity(row: Any) -> None:
    _require(type(row) is dict and {"provider", "runtime", "id"} <= set(row)
             and set(row) <= {"provider", "runtime", "id", "price", "execution", "training"},
             "invalid-model-identity")
    _require(type(row["runtime"]) is str and row["runtime"] in PROVIDERS,
             "unsupported-runtime")
    _require(row["provider"] == PROVIDERS[row["runtime"]] or row["runtime"] == "opencode" and row["provider"] == "opencode-go", "provider-runtime-mismatch")
    _require(model_allowed(row["id"]), "model-excluded-by-owner-policy")
    _require(type(row["id"]) is str and MODEL.fullmatch(row["id"]) is not None,
             "invalid-model-id")
    if "price" in row:
        validate_rate_card(row["price"])
    _require("latest" not in row["id"].split("-"), "mutable-latest-selector-forbidden")
    # Data-use declaration (owner data policy 2026-11-17): a model whose terms
    # use requests for training is flagged, and dispatch drops it for Vault
    # workspaces. Known training endpoints cannot be declared unflagged.
    if "training" in row:
        _require(row["training"] is True and row["runtime"] == "opencode", "invalid-training-flag")
    _require(not training_family(row["id"]) or row.get("training") is True,
             "training-model-must-be-flagged")
    if "execution" in row:
        _require(row["runtime"] == "opencode" and row["provider"] in ("opencode-zen", "opencode-go"),
                 "execution-provider-runtime-mismatch")
        execution = row["execution"]
        _keys(execution, {"transport", "billing"}, "invalid-execution")
        _require(type(execution["transport"]) is str and (execution["transport"] == "response-only"
                 or row["provider"] == "opencode-go" and execution["transport"] == "installed-cli"),
                 "unsupported-execution-transport")
        # This is the owner's requested billing mode, not provider price evidence.
        _require(type(execution["billing"]) is str and execution["billing"] in (("subscription",) if row["provider"] == "opencode-go" else ("free", "metered")),
                 "unsupported-execution-billing")


@dataclass(frozen=True)
class Registry:
    """Only canonical immutable JSON is stored; accessors return independent copies."""
    _json: str

    @classmethod
    def load(cls, raw: str | bytes) -> "Registry":
        row = parse(raw)
        _keys(row, {"schema", "revision", "models", "bindings"}, "invalid-registry-schema")
        _require(type(row["schema"]) is int and row["schema"] == 1, "unsupported-registry-schema")
        # Revisions are labels, not proof of when a model became available.
        _require(type(row["revision"]) is str and re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,95}", row["revision"]) is not None,
                 "invalid-registry-revision")
        models, bindings = row["models"], row["bindings"]
        _require(type(models) is dict and 0 < len(models) <= 64, "invalid-model-catalogue")
        _require(type(bindings) is dict and 0 < len(bindings) <= 128, "invalid-bindings")
        for alias, identity in models.items():
            _label(alias, "invalid-model-alias")
            _identity(identity)
        for binding, alias in bindings.items():
            _label(binding, "invalid-binding-name")
            _require(type(alias) is str and alias in models, "unknown-model-alias")
        # No alias-to-alias resolution, implicit inheritance, regex replacements or fallback.
        return cls(canonical(row))

    @classmethod
    def read(cls, path: Path) -> "Registry":
        with path.open("rb") as handle:
            return cls.load(handle.read(MAX_BYTES + 1))

    @property
    def sha256(self) -> str:
        return digest(self._json)

    @property
    def revision(self) -> str:
        return json.loads(self._json)["revision"]

    def data(self) -> dict:
        return json.loads(self._json)

    def resolve(self, binding: str, *, runtime: str) -> dict:
        row = self.data()
        _require(type(binding) is str and binding in row["bindings"], "unknown-binding")
        alias = row["bindings"][binding]
        selected = row["models"][alias]
        _require(selected["runtime"] == runtime, "binding-runtime-mismatch")
        return {"alias": alias, **{key: value for key, value in selected.items() if key != "price"}}

    def pin(self, *, run: str, owner: str, requests: Mapping[str, Mapping[str, str]]) -> "RunModelPin":
        """Host policy supplies effort per binding; the catalogue cannot override it."""
        _require(type(run) is str and RUN.fullmatch(run) is not None, "invalid-run-label")
        _label(owner, "invalid-owner-label")
        _require(type(requests) is dict and 0 < len(requests) <= 128, "invalid-pin-requests")
        selected = {}
        for binding, policy in requests.items():
            _keys(policy, {"runtime", "effort"}, "invalid-binding-policy")
            _require(type(policy["effort"]) is str and policy["effort"] in EFFORTS, "unsupported-effort")
            identity = self.resolve(binding, runtime=policy["runtime"])
            identity.pop("price", None)
            selected[binding] = {**identity, "effort": policy["effort"]}
        payload = {"schema": 1, "run": run, "owner": owner,
                   "registry_sha256": self.sha256, "registry_revision": self.revision,
                   "bindings": selected}
        return RunModelPin._validated(payload)


@dataclass(frozen=True)
class RunModelPin:
    """Execution owner persists payload AND externally binds the expected pin digest.

    Restoration does not consult the current registry. Old runs keep their old
    models and efforts. A missing pin on a pin-aware run is an error, not legacy.
    """
    _json: str

    @classmethod
    def _validated(cls, row: dict) -> "RunModelPin":
        _require(type(row) is dict and type(row.get("schema")) is int and row["schema"] in (1, 2, 3, 4), "unsupported-pin-schema")
        fields = {"schema", "run", "owner", "registry_sha256", "registry_revision", "bindings"}
        if row["schema"] == 4:
            fields.remove("bindings")
            fields.add("execution_manifest_sha256")
            _require(row.get("owner") == "maestro" and type(row.get("execution_manifest_sha256")) is str
                     and HASH.fullmatch(row["execution_manifest_sha256"]) is not None, "invalid-execution-manifest-pin")
        if row["schema"] in (2, 3):
            fields.add("adaptive_policy_sha256")
            _require(row.get("owner") == "maestro" and type(row.get("adaptive_policy_sha256")) is str
                     and HASH.fullmatch(row["adaptive_policy_sha256"]) is not None, "invalid-adaptive-policy-pin")
        if row["schema"] == 3:
            fields.add("run_contract_sha256")
            _require(type(row.get("run_contract_sha256")) is str and HASH.fullmatch(row["run_contract_sha256"]) is not None, "invalid-run-contract-pin")
        _keys(row, fields, "invalid-pin-schema")
        _require(type(row["run"]) is str and RUN.fullmatch(row["run"]) is not None, "invalid-run-label")
        _label(row["owner"], "invalid-owner-label")
        _require(type(row["registry_sha256"]) is str and HASH.fullmatch(row["registry_sha256"]) is not None,
                 "invalid-registry-digest")
        _require(type(row["registry_revision"]) is str and re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,95}", row["registry_revision"]) is not None,
                 "invalid-registry-revision")
        bindings = row.get("bindings", {})
        if row["schema"] != 4:
            _require(type(bindings) is dict and 0 < len(bindings) <= 128, "invalid-pin-bindings")
        for binding, identity in bindings.items():
            _label(binding, "invalid-binding-name")
            _require(type(identity) is dict and set(identity) in
                     ({"alias", "provider", "runtime", "id", "effort"},
                      {"alias", "provider", "runtime", "id", "effort", "execution"}),
                     "invalid-pinned-binding")
            _label(identity["alias"], "invalid-model-alias")
            _identity({k: identity[k] for k in ("provider", "runtime", "id", "execution") if k in identity})
            _require(type(identity["effort"]) is str and identity["effort"] in EFFORTS, "unsupported-effort")
        text = canonical(row)
        _require(len(text.encode()) <= MAX_BYTES, "pin-too-large")
        return cls(text)

    @classmethod
    def restore(cls, raw: str | bytes, *, expected_sha256: str, run: str, owner: str) -> "RunModelPin":
        _require(type(expected_sha256) is str and HASH.fullmatch(expected_sha256) is not None,
                 "external-pin-digest-required")
        pin = cls._validated(parse(raw))
        _require(pin.sha256 == expected_sha256, "pin-digest-mismatch")
        row = pin.data()
        _require(row["run"] == run and row["owner"] == owner, "foreign-run-pin")
        return pin

    @property
    def sha256(self) -> str:
        return digest(self._json)

    def data(self) -> dict:
        return json.loads(self._json)

    def resolve(self, binding: str, *, runtime: str, effort: str) -> dict:
        row = self.data().get("bindings", {})
        _require(type(binding) is str and binding in row, "binding-not-pinned")
        identity = row[binding]
        _require(identity["runtime"] == runtime and identity["effort"] == effort,
                 "run-binding-policy-changed")
        return dict(identity)

    def require_supported(self, binding: str, *, runtime: str, effort: str,
                          available: Iterable[tuple[str, str, str]]) -> dict:
        """Compare with current host evidence. This function does NOT discover it."""
        identity = self.resolve(binding, runtime=runtime, effort=effort)
        _require(available is not None, "host-capability-evidence-required")
        _require((runtime, identity["id"], effort) in available, "selected-model-or-effort-unavailable")
        return identity


def require_critic_alignment(registry: Registry, config: dict, expected: Mapping[str, tuple[str, str]]) -> None:
    """Startup seam: verify resolved concrete IDs before opening a new run.

    `expected` maps each Critic role to (registry alias, effort) and comes from the
    Critic preset resolver; this function holds no role, route or model table.
    Call on a fresh config load, not during a recheck of a pinned live run.
    The existing Critic Config validator still owns all other config semantics.
    """
    try:
        rows = config["routes"]
        _require(type(rows) is list, "invalid-critic-routes")
        ids = [r["id"] for r in rows]
        _require(len(set(ids)) == len(ids), "duplicate-critic-route")
        by_id = {r["id"]: r for r in rows}
        profile = config["host"]["profiles"]["codex"]
        models = registry.data()["models"]
        _require(type(expected) is dict and set(expected) == set(profile["role_routes"]), "critic-role-set-changed")
        for role, selection in expected.items():
            _require(type(selection) is tuple and len(selection) == 2, "critic-slot-selection-invalid")
            alias, effort = selection
            _require(alias in models, "critic-slot-alias-invalid")
            runtime = models[alias]["runtime"]
            from config_routes import billing
            _require(runtime in ("codex", "claude-code") or (role in ("general", "specialist")
                     and runtime == "opencode"), "critic-slot-alias-invalid")
            configured = profile["role_routes"][role]
            _require(type(configured) is list and (len(configured) == 1 or (runtime == "opencode" and configured[1:] == ["codex/luna"])), "critic-role-route-policy-changed")
            route = by_id[configured[0]]
            if runtime == 'opencode':
                _require(route['billing'] == billing(alias, models[alias]), 'critic-billing-projection-drift')
            _require(route["model"] == models[alias]["id"] and route["runtime"] == runtime
                     and (runtime == "opencode" or route["family"] == PROVIDERS[runtime]) and route["enabled"] is True
                     and profile["role_effort"][role] == effort, "critic-model-projection-drift")
    except (KeyError, TypeError) as error:
        raise ModelRegistryError("invalid-critic-binding-shape") from error
