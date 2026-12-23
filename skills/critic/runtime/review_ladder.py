"""Shared model selections for exact Git heads and frozen decisions."""
from __future__ import annotations

from dataclasses import replace
import os
import re
from pathlib import Path
import sys

from .core import ContractError, MigrationRequiredError, digest

CLAUDE_MODELS = ("haiku", "sonnet", "opus", "fable")
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def caller_host() -> str:
    return "claude-code" if os.environ.get("CLAUDECODE") and not os.environ.get("CODEX_THREAD_ID") else "codex"


def _claude_tiers(document: dict, host_row: dict, host: str, tiers: dict, path: Path | None) -> dict | None:
    """The same tiers on Claude models, when the owner's `reviewers` picks a Claude recipe for a Claude Lead.

    Each tier keeps its role and takes that role's model and effort from the resolved Critic rows, so the shipped
    recipe and `[hosts.claude.critic.<role>]` stay the only two places that name them. A recipe with a queue or
    another family keeps the Codex ladder."""
    choice = next((row["critic"]["mode"] for row in (host_row, document) if "mode" in row.get("critic", {})), None)
    if host != "claude-code" or choice in (None, "codex", "codex-review"):
        return None
    from spine_config import SettingsError, resolve as settings
    try:
        data = settings(host=host, personal=path).data()
    except SettingsError as error:
        raise ContractError(str(error)) from None
    rows = {row["role"]: data["critic"][row["role"]] for row in tiers.values()}
    if any("model" not in row or data["models"][row["model"]]["runtime"] != "claude-code"
           or row["model"] not in CLAUDE_MODELS for row in rows.values()):
        return None
    return {risk: {**row, "route": "claude/" + rows[row["role"]]["model"], "effort": rows[row["role"]]["effort"]}
            for risk, row in tiers.items()}


def resolve(policy: dict, host: str, *, path: Path | None = None, use_personal: bool = True,
            codex_only: bool = False) -> dict:
    """Project checked-in defaults, personal defaults, then the matching Lead's partial overrides.

    `codex_only` keeps the Codex tiers for a run whose caller named the Codex reviewers."""
    if not use_personal:
        return policy
    scripts = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from spine_config import MigrationRequired, SettingsError, read_personal, user_path

    try:
        document = read_personal(path or user_path(), optional=True, keep_review_ladder=True) or {}
    except MigrationRequired as error:
        raise MigrationRequiredError(str(error)) from None
    except SettingsError as error:
        raise ContractError(str(error)) from None
    host_key = "claude-code" if host == "claude" else host
    host_row = document.get("hosts", {}).get(host_key, {})
    ladder = policy["review_ladder"]
    tiers = {risk: row.copy() for risk, row in ladder["tiers"].items()}
    blind = ladder["fable"].copy()
    for layer in (document, host_row):
        for name, row in layer.get("critic", {}).get("ladder", {}).items():
            selected, family = (blind, "claude/") if name == "blind" else (tiers[name[1:]], "codex/")
            if "model" in row:
                selected["route"] = family + row["model"].removeprefix("codex/")
            if "effort" in row:
                selected["effort"] = row["effort"]
    if not codex_only:
        tiers = _claude_tiers(document, host_row, host_key, tiers, path) or tiers
    return {**policy, "review_ladder": {**ladder, "tiers": tiers, "fable": blind}}


def frozen(policy: dict, risk: int, origin) -> dict:
    """Rebuild the initial selection. Correction validation still checks the exact config and source lane."""
    route = origin.get("route") if type(origin) is dict else None
    match = re.fullmatch(r"(codex)/(?:gpt-)?(luna|terra|sol|astra)(?:-(?:medium|high))?|(claude)/(haiku|sonnet|opus|fable)",
                         route) if type(route) is str else None
    effort = origin.get("effort") if type(origin) is dict else None
    role = origin.get("role") if type(origin) is dict else None
    fallback = tier(policy, risk, "lean")
    default = fallback if fallback["role"] == role else tier(policy, risk)
    if match is None or effort not in (("medium", "high") if match[1] else EFFORTS) or role != default["role"]:
        raise ContractError("correction source does not describe a shared ladder reviewer")
    ladder = policy["review_ladder"]
    tiers = {**ladder["tiers"], str(risk): {**default, "route": "/".join(filter(None, match.groups())), "effort": effort}}
    return {**policy, "review_ladder": {**ladder, "tiers": tiers}}


def tier(policy: dict, risk: int, codex_mode: str = "balanced") -> dict:
    tiers = policy["review_ladder"]["tiers"]
    row = tiers[str(risk)]
    # Only a Codex Frontier has a lean stand-in; a Claude one runs in both modes.
    return tiers["2"] if codex_mode == "lean" and row["role"] == "frontier" and family(row) == "codex" else row


def family(reviewer: dict) -> str:
    """`codex` or `claude`: also the name of the shipped recipe that holds the reviewer's whole family."""
    return reviewer["route"].split("/", 1)[0]


def with_tier_effort(config, risk: int, reviewer: dict):
    from .host_policy import HostPolicy

    value = config.host.data()
    for profile in value["profiles"].values():
        profile["risk_effort"].setdefault(str(risk), {})[reviewer["role"]] = reviewer["effort"]
    host = HostPolicy.load(value, task_scoped=True)
    return replace(config, host=host, shared_review_ladder=True, sha256=digest({"config": config.sha256, "review_policy": host.sha256}))


def task_settings(policy: dict, risk: int, *, effort: str | None = None, codex_mode: str = "balanced") -> dict:
    reviewer = tier(policy, risk, codex_mode)
    alias = reviewer["route"].split("/", 1)[1]
    return {"schema": 1, "preset": family(reviewer),
            "critic": {reviewer["role"]: {"model": alias, "effort": effort or reviewer["effort"]}}}


def fable_required(policy: dict, risk: int, *, requested: bool = False, claude_mode: str = "balanced") -> bool:
    return requested or (claude_mode != "lean" and risk >= policy["review_ladder"]["fable"]["automatic_from"])
