"""`critic.py fable-log`: record one blind second review step in the telemetry journal. No provider calls.

The step runs as a host subagent (Opus since 2026-12-21, Fable before; `--route` says which), so no critic.py run
sees it. The host calls this once after every step (blind
review, delta recheck or decision review) and it appends one validated `fable-step` event: the same journal, schema
and `SPINE_TEST_TELEMETRY_ROOT` / `--telemetry-dir` rules as every other event. Metadata only: no finding text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

from .core import ContractError, require
from . import risk_policy
from .telemetry import JSONLStore, default_store, telemetry_event

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"


def event_for(args: argparse.Namespace) -> dict:
    require(args.run_id is not None or args.head is not None, "give --run-id or --head")
    fields = {"fable_kind": args.kind, "risk": args.risk, "status": "completed", "duration_ms": args.duration_ms,
              "severity_counts": {"P0": args.p0, "P1": args.p1, "P2": args.p2, "P3": args.p3}}
    for key, value in (("verdict", args.verdict), ("head_sha", args.head), ("findings_fixed", args.fixed),
                       ("findings_rejected", args.rejected), ("harness", "claude-code-host"), ("role", "fable"),
                       ("route", args.route),
                       ("input_tokens", args.input_tokens), ("cached_input_tokens", args.cached_input_tokens),
                       ("output_tokens", args.output_tokens), ("cost_microusd", args.cost_microusd)):
        if value is not None:
            fields[key] = value
    # A Fable step with no review run behind it still needs a run identity; the head SHA is what joins it.
    run_id = args.run_id or str(uuid.uuid4())
    require(str(uuid.UUID(run_id)) == run_id, "--run-id must be a lowercase UUID")
    return telemetry_event("fable-step", run_id=run_id, **fields)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="critic.py fable-log", description=__doc__.splitlines()[0])
    p.add_argument("--run-id", help="The run_id of the Critic run this step belongs to.")
    p.add_argument("--head", help="The reviewed head SHA (40 or 64 hex); use it when there is no run id.")
    p.add_argument("--kind", choices=("blind", "delta", "decision"), required=True)
    p.add_argument("--risk", type=int, choices=range(5), required=True)
    p.add_argument("--route", choices=("claude/opus", "claude/fable"), default=risk_policy.BLIND_REVIEW_BINDING[0],
                   help="The route that ran the step: the binding the run froze (default: the current one).")
    p.add_argument("--duration-ms", type=int, required=True)
    p.add_argument("--verdict", choices=("ACCEPT", "REWORK", "INSUFFICIENT_EVIDENCE"))
    for severity in ("p0", "p1", "p2", "p3"):
        p.add_argument("--" + severity, type=int, default=0, help="Findings of this severity the step reported.")
    p.add_argument("--fixed", type=int, help="Optional: findings the host fixed.")
    p.add_argument("--rejected", type=int, help="Optional: findings the host rejected.")
    for flag, label in (("input-tokens", "fresh input tokens"), ("cached-input-tokens", "cached input tokens"),
                        ("output-tokens", "output tokens"), ("cost-microusd", "cost in millionths of a dollar")):
        p.add_argument("--" + flag, type=int, help="Optional, as the host measured it: " + label +
                       ". A step logged without a cost leaves the tier's cost unknown in the report.")
    p.add_argument("--telemetry-dir", type=Path, help="Dedicated telemetry root (default: the private journal).")
    args = p.parse_args(argv)
    try:
        row = event_for(args)
        if args.telemetry_dir:
            store = JSONLStore(args.telemetry_dir)
        else:
            store = default_store(json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["host"]["telemetry"])
        outcome = store.append(row)
    except (ContractError, OSError, ValueError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "provider_calls": 0}), file=sys.stderr)
        return 2
    print(json.dumps({"status": outcome, "run_id": row["run_id"], "event_id": row["event_id"], "provider_calls": 0}))
    return 0 if outcome in ("written", "disabled") else 2
