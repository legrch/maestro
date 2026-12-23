"""Prepare and check one document review performed by the calling native hosts."""
from __future__ import annotations

import argparse
import fcntl
from dataclasses import asdict
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from uuid import uuid4

from . import artifacts, budget, review_ladder, risk_policy
from .core import (ArtifactTarget, Assignment, Capability, Config, ContractError, Review, Task,
                   RESPONSE_INSTRUCTIONS, agent_prompt, build_plan, canonical, digest, parse_json, require, text)
from .host_review import parse_recheck
from .presets import EFFORTS

CONFIG = Path(__file__).resolve().parents[1] / "config.json"
STEPS = ("codex", "fable", "p0")


def _read(path: Path) -> dict:
    value = parse_json(artifacts.read(str(path)).decode("utf-8"))
    require(type(value) is dict, "expected a JSON object")
    return value


def _once(path: Path, value: dict) -> None:
    """Publish complete JSON once in the private run directory."""
    encoded = (canonical(value) + "\n").encode("utf-8")
    require(len(encoded) <= artifacts.MAX_BYTES, "decision record exceeds the artifact limit")
    descriptor, candidate = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(candidate, path)
    except FileExistsError:
        raise ContractError("decision step already recorded or issued; reconcile the original") from None
    finally:
        Path(candidate).unlink()


def _run(path: Path) -> Path:
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
            "decision run must be a private directory owned by the caller")
    return path


def _packet(run_id: str, step: str, task: Task, route: dict, prompt: str, *, assigned=(), before=()) -> dict:
    prompt += ("\nFor this host-native request, prefix the requested JSON with one line "
               "'Document SHA256: <hash>', computed from the file you actually read. The JSON is otherwise unchanged.")
    packet = {"run_id": run_id, "step": step, "target": asdict(task.targets[0]), "before": list(before),
              "binding": route, "prompt": prompt, "assigned_p0": list(assigned)}
    # The reviewer reports hashes from the file itself. The host supplies this request ID alongside the raw response.
    return {**packet, "request_sha256": digest(packet)}


def _binding(route) -> dict:
    return {"route": route.id, "runtime": route.runtime, "model": route.model, "effort": route.effort}


def begin(args) -> dict:
    require(args.self_checks_passed, "attest author self-review before issuing a decision review")
    host = "claude-code" if args.host == "claude" else args.host
    policy = review_ladder.resolve(risk_policy.load(), host)
    basis = risk_policy.enforce(args.risk, args.risk_trigger, args.risk_basis, policy)
    modes = budget.freeze_modes(args.risk)
    mode = modes["codex_mode"] or "balanced"
    reviewer = review_ladder.tier(policy, args.risk, mode)
    role, pin = reviewer["role"], reviewer["route"]
    settings = review_ladder.task_settings(policy, args.risk, effort=args.effort, codex_mode=mode)
    config = Config.configured(CONFIG, host=host, task_config=settings)
    target = artifacts.resolve(args.artifact)
    task = Task((target,), args.intent, args.risk, basis, profile="decision")
    plan = build_plan(config, task, roles=(role,))
    assignments = [agent for phase in plan.phases for agent in phase.agents]
    effort = args.effort or reviewer["effort"]
    require(len(assignments) == 1 and assignments[0].route.effort == effort,
            "decision reviewer unavailable at the requested effort")
    fable = None
    if review_ladder.fable_required(policy, args.risk, requested=args.with_fable, claude_mode=modes["claude_mode"] or "balanced"):
        fable_policy = policy["review_ladder"]["fable"]
        fable_route = next((r for r in config.routes if r.id == fable_policy["route"] and r.enabled), None)
        require(fable_route is not None, "configured blind review route is unavailable")
        from config_routes import implicit_model_disabled
        claude_settings = Config.configured(CONFIG, host="claude-code").settings
        require(not implicit_model_disabled(claude_settings, fable_route.runtime, fable_route.model),
                "the required blind reviewer is model-disabled in Claude settings")
        fable = {**_binding(fable_route), "effort": fable_policy["effort"]}
    run_id = str(uuid4())
    assignment = assignments[0]
    binding = {**_binding(assignment.route), "route": pin}
    packet = _packet(run_id, "codex", task, binding, agent_prompt(config, task, assignment))
    args.run.mkdir(mode=0o700, exist_ok=True)
    run = _run(args.run)
    _once(run / "run.json", {"id": run_id, "risk": args.risk, "risk_triggers": args.risk_trigger,
                                 "risk_basis": basis, "intent": task.intent, "reviewer": binding, "review_modes": modes,
                                 "fable": fable, "primary_role": role, "initial_request": packet})
    return packet


def _request(run: Path, step: str) -> dict:
    if step == "codex":
        initial = _read(run / "run.json").get("initial_request")
        if initial is not None:
            return initial
    return _read(run / f"{step}-request.json")


def read_request(args) -> dict:
    return _request(_run(args.run), args.step)



def _completed(run: Path, step: str) -> dict:
    path = run / f"{step}-result.json"
    require(path.exists(), f"{step} review is blocked until its original result is recorded")
    result = _read(path)
    require(result["status"] == "completed", f"{step} review is blocked")
    return result


def issue(args) -> dict:
    run = _run(args.run)
    state = _read(run / "run.json")
    first = _completed(run, "codex")
    task = Task((artifacts.resolve(args.artifact),), state["intent"], state["risk"],
                state["risk_basis"], profile="decision")
    assigned, before = [], []
    if args.step == "fable":
        binding = state["fable"]
        require(binding is not None, "the blind second review is not required for this run")
        # Build the prompt from the new document and frozen intent only. No prior findings reach the blind reviewer.
        config = Config.load(parse_json(CONFIG.read_text(encoding="utf-8")))
        route = next(r for r in config.routes if r.id == binding["route"])
        assignment = Assignment("fable:1", "frontier", route, (), True, "different-family", Capability())
        prompt = agent_prompt(config, task, assignment)
    else:
        sources = [first, *([_completed(run, "fable")] if state["fable"] else [])]
        p0 = {finding["id"]: finding for report in sources for finding in report["findings"]
              if finding["severity"] == "P0"}
        owner_decided = _read(args.owner_decisions) if args.owner_decisions else {}
        require(set(owner_decided) <= set(p0), "owner decisions must name original P0s")
        for reason in owner_decided.values():
            text(reason, "owner decision")
        assigned = [ident for ident in p0 if ident not in owner_decided]
        require(bool(assigned), "no outstanding P0 fix to check")
        target = task.targets[0]
        require(all(target.sha256 != report["target"]["sha256"] for report in sources
                    if any(f["id"] in assigned for f in report["findings"])),
                "the P0 fix must change the reviewed document")
        earlier = [dict(p0[ident], before=next(report["target"] for report in sources
                                               if p0[ident] in report["findings"])) for ident in assigned]
        before = [report["target"] for report in sources if any(f["id"] in assigned for f in report["findings"])]
        for source in before:
            artifacts.verify(ArtifactTarget(**source))
        finder = next(report for report in reversed(sources)
                      if any(f["id"] in assigned for f in report["findings"]))
        binding = finder["binding"]
        prompt = _p0_prompt(target, earlier)
    packet = _packet(state["id"], args.step, task, binding, prompt, assigned=assigned, before=before)
    _once(run / f"{args.step}-request.json", packet)
    return packet


def _p0_prompt(target: ArtifactTarget, findings: list[dict]) -> str:
    return (
        "Read-only decision review. Verify the exact document hashes and compare only the fixes for the "
        "listed P0 findings, from their original versions to the new version. Read only the named documents. "
        "Do not edit files, start other agents, send messages or take any external action. Return one JSON "
        "object with review (coverage, findings, limitations in the Critic review format below) and assessment "
        "(resolved_finding_ids, prior_coverage_applicable, new_risk_surface). Mark only checked P0s resolved. "
        "If the fix adds a P0, include its concrete fix. The review format below applies to the nested review object.\n"
        + canonical({"target": asdict(target), "findings": findings})
        + "\n"
        + RESPONSE_INSTRUCTIONS
    )


def record(args) -> dict:
    run = _run(args.run)
    packet = _request(run, args.step)
    receipt = _read(args.receipt)
    require(packet["request_sha256"] == digest({k: v for k, v in packet.items() if k != "request_sha256"}),
            "native request record changed")
    require(receipt.get("request_sha256") == packet["request_sha256"], "native receipt is for another request")
    require(receipt.get("binding") == packet["binding"], "native dispatch selectors do not match the request")
    require(receipt.get("status") in ("completed", "unavailable", "denied", "failed", "unknown"),
            "unknown native completion status")
    allowed_fields = {"request_sha256", "binding", "status", "native_ref", "actual_model", "actual_effort", "answer"}
    require(set(receipt) <= allowed_fields, "unexpected native receipt fields")
    lock = run / f".{args.step}-receipt.lock"
    with os.fdopen(os.open(lock, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600), "wb") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        return _record_once(run, packet, receipt)


def _record_once(run: Path, packet: dict, receipt: dict) -> dict:
    step = packet["step"]
    result = {key: packet[key] for key in ("target", "binding", "step", "request_sha256")}
    result.update(receipt={key: value for key, value in receipt.items() if key != "answer"},
                  status="blocked", reason=receipt["status"], findings=[])
    unknown = run / f"{step}-unknown.json"
    result_path = run / f"{step}-result.json"
    require(not result_path.exists(), "decision step already recorded or issued; reconcile the original")
    if receipt["status"] == "unknown":
        _once(unknown, result)
        return result
    if unknown.exists():
        original_ref = _read(unknown)["receipt"].get("native_ref")
        require(type(original_ref) is str and original_ref and receipt.get("native_ref") == original_ref,
                "reconcile the original native tool reference")
    if step == "fable" and receipt.get("native_ref"):
        # The primary and the blind reviewer may be the same model, never the same agent.
        primary = _completed(run, "codex")
        require((primary["binding"]["runtime"], primary["receipt"]["native_ref"])
                != (packet["binding"]["runtime"], receipt["native_ref"]),
                "the blind review needs its own agent, not the one that ran the primary review")
    raw_path = run / f"{step}-receipt.json"
    if raw_path.exists():
        require(_read(raw_path) == receipt, "reconcile the original terminal receipt")
    else:
        _once(raw_path, receipt)
    if receipt["status"] == "completed":
        try:
            text(receipt.get("native_ref"), "native tool reference", 300)
            for key in ("model", "effort"):
                actual = receipt.get("actual_" + key)
                require(actual is None or actual == packet["binding"][key], f"native {key} mismatch")
            target = ArtifactTarget(**packet["target"])
            artifacts.verify(target)
            for source in packet["before"]:
                artifacts.verify(ArtifactTarget(**source))
            answer = receipt.get("answer")
            require(type(answer) is str, "native response must be text")
            hash_line, _, review_json = answer.partition("\n")
            require(hash_line == "Document SHA256: " + target.sha256, "reviewer document hash mismatch")
            assessment = None
            if step == "p0":
                review_json, assessment = parse_recheck(review_json)
                ids = assessment.resolved_finding_ids
                require(len(ids) == len(set(ids)) and set(ids) <= set(packet["assigned_p0"]),
                        "P0 assessment refers to unassigned findings")
            review = Review.load(review_json, cap_risk=assessment is None)
            findings = [dict(finding, id=f"{step}:F{index}") for index, finding in enumerate(review.findings, 1)]
            result.update(findings=findings, review={key: value for key, value in asdict(review).items()
                                                        if key != "findings"})
            require(not review.limitations or (assessment and (review.findings or assessment.resolved_finding_ids)),
                    "native review lacks material evidence")
            require(assessment is not None or review.summary.lstrip().startswith("Recommendation:"),
                    "decision recommendation is missing")
            result.update(status="completed", reason=None)
            if assessment:
                result.update(assessment=asdict(assessment), assigned_p0=packet["assigned_p0"],
                              unresolved_p0=sorted(set(packet["assigned_p0"]) - set(assessment.resolved_finding_ids)))
        except (ContractError, OSError) as exc:
            result["reason"] = str(exc)
    if len(canonical(result).encode("utf-8")) >= artifacts.MAX_BYTES:
        result.update(status="blocked", reason="normalized receipt exceeds the result limit", findings=[])
        result.pop("review", None)
    _once(result_path, result)
    return result


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="critic.py decision-native", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("begin")
    start.add_argument("--host", choices=("codex", "claude", "claude-code"), default=review_ladder.caller_host())
    start.add_argument("--run", required=True, type=Path)
    start.add_argument("--artifact", required=True)
    start.add_argument("--risk", type=int, choices=range(1, 5), required=True)
    start.add_argument("--risk-trigger", action="append", required=True)
    start.add_argument("--risk-basis", required=True)
    start.add_argument("--intent", required=True)
    start.add_argument("--effort", choices=EFFORTS, help="Owner-selected effort override for the primary reviewer.")
    start.add_argument("--with-fable", action="store_true", help="Attest an explicit owner request for the blind second review.")
    start.add_argument("--fable-effort", choices=("high",), help=argparse.SUPPRESS)
    start.add_argument("--self-checks-passed", action="store_true")
    for step in ("fable", "p0"):
        follow = commands.add_parser(step)
        follow.set_defaults(step=step)
        follow.add_argument("--run", required=True, type=Path)
        follow.add_argument("--artifact", required=True)
        if step == "p0":
            follow.add_argument("--owner-decisions", type=Path)
    recover = commands.add_parser("read-request", help="Read the original request without issuing another step.")
    recover.add_argument("--run", required=True, type=Path)
    recover.add_argument("--step", required=True, choices=STEPS)
    observe = commands.add_parser("record")
    observe.add_argument("--run", required=True, type=Path)
    observe.add_argument("--step", required=True, choices=STEPS)
    observe.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        action = {"begin": begin, "fable": issue, "p0": issue, "record": record, "read-request": read_request}[args.command]
        value = action(args)
        print(json.dumps({**value, "provider_calls": 0}, ensure_ascii=False, indent=2))
        return 2 if value.get("status") == "blocked" else 0
    except (ContractError, OSError, UnicodeError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "provider_calls": 0}), file=sys.stderr)
        return 2
