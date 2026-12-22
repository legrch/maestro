"""`critic.py budget`: what the two review modes ask of one review. No provider calls.

The review modes (lean or balanced each, set by the `critic.mode` of `~/.spine/config.toml` only; the shared
settings and `workflow.mode` are never read) say what runs at a risk. Claude: balanced keeps the blind second review required
from R4, lean skips it. Codex: balanced runs the Frontier (Astra) from R3 (medium at R3, high at R4), lean never runs the
Codex Frontier and Strong (Sol) stands in at R3 and R4; a Claude-family Frontier (Opus High as the ladder's own Frontier) is never swapped and still runs, which this
preview cannot see because it reads the modes, not the ladder (`frontier` is the Codex Frontier). A mode never changes a model's effort. The table is data in `risk-policy.json` (`budget`).
"""
from __future__ import annotations

import argparse
import json
import sys

from . import review_ladder, review_mode, risk_policy
from .core import ContractError, require


def read_modes() -> tuple[str, str, str]:
    """(Claude mode, Codex mode, source) from `~/.spine/config.toml` (review); each is balanced when its key is absent."""
    return review_mode.modes()


def read_mode() -> tuple[str, str]:
    """(Claude mode, source) from the review keys of the `critic` table of `~/.spine/config.toml`.

    The keys are the review budget's own (runtime/review_mode.py): it is read from the real account home,
    found without any environment variable and refused in every other settings layer, so no task or worktree
    layer can lower the mode. An absent file or key is `balanced`. A section that exists but is
    malformed raises: a review must not fall back to another budget silently.
    """
    return review_mode.claude_mode()


def frontier_skipped(risk: int, codex_mode: str) -> bool:
    """True when the lean Codex mode takes the Frontier out of a review that would have run it (R3 and R4)."""
    return risk >= risk_policy.FRONTIER_FROM_RISK and codex_mode == "lean"


def freeze_modes(risk: int) -> dict:
    """The review modes for one run, read once at its start and frozen until merge.

    Both modes are read from R3, the first tier either can change (the Codex Frontier runs from R3, Fable from R4); below
    that the file is not read, so it cannot block a review and the mode is None. An unusable file means
    balanced plus a warning, never a silent cheaper review."""
    value = {"claude_mode": None, "codex_mode": None, "source": "not read", "warning": None}
    if risk < risk_policy.MODES_FROM_RISK:
        return value
    try:
        claude, codex, source = review_mode.modes()
    except Exception as exc:
        # The reason is the reader's own message (migrate, which key, what value); anything else is its type only.
        reason = str(exc) if isinstance(exc, ContractError) else type(exc).__name__
        return {"claude_mode": "balanced", "codex_mode": "balanced",
                "source": f"default: balanced (the review settings could not be used: {reason})",
                "warning": f"the review settings are unusable, so the run assumed balanced (the Frontier runs from R3 and the blind second review from R4): {reason}; "
                           "fix critic.mode (or a misspelled key of a critic table) in ~/.spine/config.toml, the owner's file, "
                           "before relying on lean"
                           + (f"; {legacy}" if (legacy := review_mode.legacy_warning()) else "")}
    value.update(claude_mode=claude, codex_mode=codex, source=source,
                 warning=review_mode.legacy_warning())
    return value


def cadence_fields(policy: dict | None, *, risk: int, profile: str, roles, claude_mode: str | None,
                   codex_mode: str | None, checkpoint: bool = False, requested: bool = False) -> dict:
    """The `run-started` cadence fields shared by both routes: the profile, the modes frozen at wave start, the
    roles the first wave planned, and whether a lean mode skipped the Frontier or Fable. Unknown stays absent."""
    value = {"profile": profile, "wave_roles": list(dict.fromkeys(roles))}
    for key, mode in (("claude_mode", claude_mode), ("codex_mode", codex_mode)):
        if mode is not None:
            value[key] = mode
    if checkpoint:
        return value  # A checkpoint is L0 plus one cheap review: neither mode changes it.
    if frontier_skipped(risk, codex_mode or "balanced"):
        value["frontier_skipped"] = "codex-lean"
    try:
        first = policy["budget"]["claude"]["fable_from_risk"]["balanced"]
    except (TypeError, KeyError):
        first = risk_policy.FABLE_FROM_RISK
    if not requested and claude_mode == "lean" and first is not None and risk >= first:
        value["fable_skipped"] = "claude-lean"
    return value


NOTE_BOTH_LEAN = "R4 without frontier or blind second reviewers: review modes lean"
NOTE_CODEX_LEAN = "R{risk} without the frontier reviewer: Codex mode lean, Strong reviews in its place"
NOTE_CODEX_LEAN_UNPLANNED = "R{risk} without the frontier reviewer: Codex mode lean (this plan runs no Strong reviewer)"
# `critic.py budget` reads the modes only, not the Critic ladder, so its note says what lean skips (the Codex Frontier
# and the blind second review) and that a Claude-family Frontier (Opus High as the ladder's own Frontier) is never
# swapped and still runs. A run, which knows its ladder, prints the NOTE_* texts above only when the Frontier was skipped.
PREVIEW_BOTH_LEAN = ("R4 without the Codex Frontier and the blind second review: review modes lean "
                     "(a Claude-family Frontier, Opus High as the ladder's own Frontier, still runs)")
PREVIEW_CODEX_LEAN = ("R{risk} without the Codex Frontier: Codex mode lean, Strong reviews in its place "
                      "(a Claude-family Frontier, Opus High as the ladder's own Frontier, still runs)")


def lean_note(risk: int, fable_skipped: bool) -> str:
    """The note for a review whose Frontier the lean Codex mode took out (R3 or R4). Both reviewers are named only
    where the blind review was also owed (from R4); at R3 the Claude mode changes nothing."""
    if fable_skipped and risk >= risk_policy.FABLE_FROM_RISK:
        return NOTE_BOTH_LEAN
    return NOTE_CODEX_LEAN.format(risk=risk)


def review_note(fields: dict, risk: int = 4) -> str | None:
    """The note a run prints when the Codex lean mode took the Frontier out of R3 or R4 (`cadence_fields` output)."""
    if "frontier_skipped" not in fields:
        return None
    return lean_note(risk, "fable_skipped" in fields)


def compute(policy: dict, *, risk: int, claude_mode: str, codex_mode: str = "balanced", source: str = "") -> dict:
    require(type(risk) is int and 0 <= risk <= 4, "risk must be 0..4")
    require(claude_mode in risk_policy.MODES and codex_mode in risk_policy.MODES, "unknown-review-mode")
    start = policy["budget"]["claude"]["fable_from_risk"][claude_mode]
    fable = start is not None and risk >= start
    reason = f"Claude {claude_mode}: blind second review " + ("never runs" if start is None else
             f"{'runs' if fable else 'skipped'} (from R{start}, this is R{risk})")
    first = policy["budget"]["codex"]["frontier_from_risk"][codex_mode]
    frontier = first is not None and risk >= first
    reason += "; Codex " + codex_mode + ": Frontier " + ("never runs, Strong stands in" if first is None else
              f"{'runs' if frontier else 'not needed'} (from R{first}, this is R{risk})")
    if first is None:
        reason += " (the Codex Frontier only: a Claude-family Frontier, Opus High as the ladder's own Frontier, is never swapped and still runs)"
    value = {"claude_mode": claude_mode, "codex_mode": codex_mode, "risk": risk,
             "fable": "required" if fable else "skip", "frontier": "run" if frontier else "skip",
             "source": source, "reason": reason}
    if frontier_skipped(risk, codex_mode):
        value["frontier_skipped"] = "codex-lean"
        value["review_note"] = (PREVIEW_BOTH_LEAN if not fable and risk >= risk_policy.FABLE_FROM_RISK
                                else PREVIEW_CODEX_LEAN.format(risk=risk))
    return value


def fable_obligation(policy: dict | None, *, risk: int, claude_mode: str | None, checkpoint: bool = False,
                     requested: bool = False) -> bool:
    """Whether the run owes the blind second review, from the effective risk and the Claude mode frozen at its start.

    This is the run's own answer; a later `critic.py budget` read of the review settings is not. No readable policy means
    required from R4 (never a silent cheaper review), and a checkpoint is L0 plus one cheap review: never."""
    if checkpoint or risk < 1:
        return False
    if requested:
        return True
    if policy is None:
        return risk >= 4
    return compute(policy, risk=risk, claude_mode=claude_mode or "balanced")["fable"] == "required"


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="critic.py budget", description=__doc__.splitlines()[0])
    p.add_argument("--risk", type=int, choices=range(5), required=True)
    p.add_argument("--host", choices=("codex", "claude", "claude-code"), default=review_ladder.caller_host())
    p.add_argument("--with-fable", action="store_true", help="Preview an explicit owner request for the blind second review.")
    p.add_argument("--legacy-review-modes", action="store_true", help="Preview a previously selected legacy review mode.")
    args = p.parse_args(argv)
    try:
        policy = risk_policy.load()
        lowest = 3  # Historical preview reads the saved modes for R3 correction contexts.
        if args.risk < lowest:
            # No mode changes anything at this risk, so the review settings are not read and cannot block the answer.
            value = {"claude_mode": None, "codex_mode": None, "risk": args.risk, "fable": "skip", "frontier": "skip",
                     "source": "not read: no mode changes a review below R" + str(lowest),
                     "reason": f"R{args.risk}: no review mode changes anything below R{lowest}; the review settings are not read"}
        else:
            claude, codex, source = read_modes()
            value = compute(policy, risk=args.risk, claude_mode=claude, codex_mode=codex, source=source)
            if legacy := review_mode.legacy_warning():
                value["warning"] = legacy
        if not args.legacy_review_modes:
            if args.risk:
                selection = review_ladder.resolve(policy, args.host)
                value["reviewer"] = review_ladder.tier(selection, args.risk, value["codex_mode"] or "balanced")
                policy = selection
            else:
                value["reviewer"] = None
            if args.with_fable and args.risk and value["fable"] != "required":
                value["fable"] = "required"
                value["reason"] = "owner explicitly requested the blind second review"
                if "frontier_skipped" in value:
                    value["review_note"] = PREVIEW_CODEX_LEAN.format(risk=args.risk)
            if value["fable"] == "required":
                row = policy["review_ladder"]["fable"]
                value["fable_binding"] = {key: row[key] for key in ("route", "effort")}
    except (ContractError, OSError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "provider_calls": 0}), file=sys.stderr)
        return 2
    print(json.dumps({**value, "provider_calls": 0}, indent=2))
    return 0
