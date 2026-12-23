"""Optional read-only DeepSeek advisor (non-gating, never writes review state).

The advisor is a bounded second opinion that runs through the existing Maestro
``opencode-worker.py`` bridge with a read-only packet and an empty check command.
It is never part of the acceptance gate: ``gate`` is always false and an
unavailable advisor is recorded, not retried or substituted.

Live spawning is opt-in (``CRITIC_ADVISOR_SPAWN=1`` plus the OpenCode binary);
without it the slot lands a DEFERRED receipt so no metered call is made.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import time

from .core import Task, canonical, require

ADVISOR_ALIAS = "deepseek-flash"
WORKER = Path(__file__).resolve().parents[2] / "maestro" / "scripts" / "opencode-worker.py"
ADVISOR_TIMEOUT_SECONDS = 600
SPAWN_ENV = "CRITIC_ADVISOR_SPAWN"

PACKET_INSTRUCTIONS = (
    "You are a read-only advisory reviewer. Give one concise independent opinion on the "
    "sanitized task below: the most plausible defect or the strongest missing evidence. "
    "Do not edit, create, commit, run project code or change any file. Do not claim CI, "
    "tests or release acceptance. This opinion is advisory only and is not a gate."
)


def _packet(task: Task) -> str:
    payload = {"intent": task.intent, "risk": task.risk, "risk_basis": task.risk_basis,
               "profile": task.profile, "lenses": list(task.lenses),
               "targets": [{"repo": t.repo, "base": t.base, "head": t.head}
                           if hasattr(t, "base") else {"path": t.path}
                           for t in task.targets]}
    return PACKET_INSTRUCTIONS + "\n\n" + canonical(payload)


def available() -> bool:
    return os.environ.get(SPAWN_ENV) == "1" and shutil.which("opencode") is not None


def _spawn(argv: list[str], cwd: str, timeout: float, *, cancel=None, process=None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    if not math.isfinite(timeout) or timeout <= 3:
        return {"status": "unavailable", "reason": "advisor-timeout-too-short", "gate": False,
                "outcome": "unknown", "replay_allowed": False, "usage_coverage": "unknown"}
    if process is None:
        from .process import Process
        process = Process(cancel=cancel)
    done = process.run(argv, cwd=cwd, data=b"", deadline=time.monotonic() + timeout, env=env)
    try:
        receipt = json.loads(done.stdout)
    except (ValueError, UnicodeError):
        receipt = {"status": "unavailable", "reason": "advisor-output-invalid", "gate": False,
                   "outcome": "unknown", "replay_allowed": False, "usage_coverage": "unknown"}
    if type(receipt) is not dict:
        receipt = {"status": "unavailable", "reason": "advisor-output-invalid", "gate": False,
                   "outcome": "unknown", "replay_allowed": False, "usage_coverage": "unknown"}
    if done.status in ("timeout", "cancelled", "cleanup-unknown"):
        receipt.update(status=done.status, reason="advisor-worker-" + done.status,
                       outcome="unknown", replay_allowed=False,
                       usage_coverage=receipt.get("usage_coverage", "unknown"), cleanup_outcome="unknown")
    elif receipt.get("status") == "completed" and (done.status != "completed" or done.exit_code != 0):
        # A worker JSON receipt cannot overrule the process owner's terminal
        # observation. In particular, never certify completion from stdout when
        # the child failed or its exit status was not confirmed.
        status = done.status if done.status != "completed" else (
            "failed" if done.exit_code is not None else "unavailable")
        coverage = receipt.get("usage_coverage", "unknown")
        if coverage == "adapter-reported":
            coverage = "partial"
        receipt.update(status=status, reason="advisor-worker-" + status,
                       outcome="unknown", replay_allowed=False, usage_coverage=coverage)
    return receipt


def run(task: Task, *, runner=None, timeout: float = ADVISOR_TIMEOUT_SECONDS, cancel=None, process=None) -> dict:
    """Return one advisor receipt with gate=false; never raises, never blocks."""
    require(isinstance(task, Task), "advisor needs a task")
    if runner is None and not available():
        return {"status": "unavailable", "gate": False, "reason": "advisor-spawn-deferred",
                "model": ADVISOR_ALIAS}
    if runner is None:
        script = WORKER
        if not script.is_file():
            return {"status": "unavailable", "gate": False, "reason": "advisor-bridge-missing",
                    "model": ADVISOR_ALIAS}
        import tempfile
        packet_path = None
        try:
            try:
                with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as handle:
                    packet_path = handle.name
                    handle.write(_packet(task))
            except (OSError, UnicodeError):
                return {"status": "unavailable", "gate": False,
                        "reason": "advisor-packet-unavailable", "model": ADVISOR_ALIAS,
                        "worker_dispatched": False}
            argv = ["python3", str(script), "--packet", packet_path, "--model", ADVISOR_ALIAS,
                    "--test-cmd", "", "--risk", "1", "--dir", str(Path.cwd()),
                    "--total-timeout", str(timeout - 3), "--supervised-group"]
            receipt = _spawn(argv, str(Path.cwd()), timeout, cancel=cancel, process=process)
        finally:
            if packet_path is not None:
                try:
                    os.unlink(packet_path)
                except OSError:
                    pass
    else:
        try:
            receipt = runner(task)
        except Exception:
            receipt = {"status": "unavailable", "reason": "advisor-spawn-failed"}
    if type(receipt) is not dict:
        receipt = {"status": "unavailable", "reason": "advisor-output-invalid"}
    opinion = receipt.get("opinion") or receipt.get("summary")
    result = {"status": receipt.get("status", "unavailable"), "gate": False,
              "model": receipt.get("model", ADVISOR_ALIAS)}
    if type(receipt.get("usage")) is dict:
        usage = receipt["usage"]
        result["usage"] = {key: usage[key] for key in ("requests", "input_tokens", "output_tokens",
                                                        "cached_input_tokens", "reasoning_tokens", "cost_usd")
                            if key in usage}
    for key in ("usage_coverage", "outcome", "replay_allowed", "failure_class", "observed_signals", "paid_fallback",
                "phase", "cleanup_outcome", "test_outcome", "worker_exit_code", "worker_dispatched"):
        if key in receipt:
            result[key] = receipt[key]
    if opinion:
        result["opinion"] = str(opinion)[:8000]
    if result["status"] != "completed":
        result["reason"] = receipt.get("reason", "advisor-unavailable")
    elif receipt.get("outcome") == "unknown":
        result["reason"] = receipt.get("reason", "advisor-outcome-unknown")
    return result
