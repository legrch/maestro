"""`critic.py close`: what must still run on the merge head, and whether the closure is merge-ready. No provider calls.

Owner decision 2026-12-08 (references/finding-closure.md#recheck-rules). A change gets one review round. After it,
the only thing that goes back to a reviewer is the fix of a P0 finding: one delta check of only that fix, by the
reviewer that found it. P1, P2 and P3 fixes and every other commit after the review need no recheck; the host
closes them by the one-round table in closure.py. The exact-head and tree checks stay: the heads, the descent and the
delta are always read from Git. A delta that touches a risk-sensitive path adds no key: the host reclassifies the
risk on the merge head. This module is stateless: it verifies no receipt and tells the host what must still run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import closure as closure_rules, reports as reports_rules, risk_policy
from .core import ContractError, require
from .git_target import Git
from .host_git import risk_sensitive_paths
from .review_ledger import repo_identity

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"
HOST_STEP_ROLES = frozenset({"fable"})  # A host subagent, never a critic.py route.
# Said by `close` and by a stateless fix or amend whose delta touched a risk-sensitive path.
RECLASSIFY_HINT = ("Sensitive paths changed: reclassify the risk on the merge head under risk-policy.json "
                   "(a higher tier means that tier's wave applies). A new P0 from the P0 delta check is an ordinary "
                   "finding: fix it and record the fixing commit as its `followup`; there is no further round.")


def mode_needed(risk: int) -> bool:
    """The review modes change the answer from R3 up (the Codex mode swaps the Frontier for Strong from R3; Fable
    rechecks in the balanced Claude mode at R4); R1 and R2 are the same in every mode."""
    return risk >= 3


ROLE_RANK = {"general": 0, "specialist": 1, "strong": 2, "frontier": 3, "fable": 4}


def decision_role(risk: int, codex_mode: str = "balanced") -> str:
    """The one Codex reviewer of a decision review: Strong at R1 and R2, the Frontier from R3 (Strong in lean Codex)."""
    return "strong" if risk < risk_policy.FRONTIER_FROM_RISK or codex_mode == "lean" else "frontier"


def tier_role(policy: dict, risk: int, claude_mode: str, codex_mode: str = "balanced", profile: str = "code") -> str:
    """The one rechecker of a tier. Fable appears only in the balanced Claude mode; the lean Codex mode never
    runs the Frontier, so Strong stands in for it. A decision review is reviewed by Strong (Frontier from R3), not by
    the code table's Specialist at R1, so its rechecker is never weaker than that initial reviewer."""
    require(type(risk) is int and 1 <= risk <= 4, "recheck needs a risk of 1 to 4")
    require(claude_mode in risk_policy.MODES and codex_mode in risk_policy.MODES, "unknown-review-mode")
    role = policy["recheck"]["rechecker"][claude_mode][str(risk)]
    role = "strong" if role == "frontier" and codex_mode == "lean" else role
    return role


def routes_for(role: str) -> dict:
    """Where a rechecker role runs: one route per host profile, or the host Fable step."""
    if role in HOST_STEP_ROLES:
        return {"role": role, "host_step": True, "routes": {},
                "how": "host Agent subagent on the run's frozen blind review binding, same agent as the blind review; "
                       "references/fable-code-review.md"}
    profiles = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["host"]["profiles"]
    return {"role": role, "host_step": False,
            "routes": {name: row["role_routes"][role][0] for name, row in profiles.items()}}


def commit(git: Git, repo: str, ref: str) -> str:
    return git.run(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()


def checker_role(policy: dict, risk: int, claude_mode: str | None, codex_mode: str | None, profile: str,
                 found_by) -> str:
    """The one reviewer of a P0 delta check: the reviewer that found the P0 (the strongest, when several did), else
    the tier's rechecker. `close`, the native bridge and the stateless correction all take it from here."""
    roles = [r for r in found_by if r]
    for role in roles:
        require(role in ROLE_RANK, "found_by must be one of " + ", ".join(sorted(ROLE_RANK)))
    if roles:
        role = max(roles, key=ROLE_RANK.get)
        # The lean Codex mode never runs the Frontier: Strong stands in, as it does for the tier's rechecker.
        return "strong" if role == "frontier" and codex_mode == "lean" else role
    return tier_role(policy, risk, claude_mode or "balanced", codex_mode or "balanced", profile)


def _tree(git: Git, repo: str, ref: str) -> str:
    return git.run(repo, "rev-parse", "--verify", ref + "^{tree}").decode().strip()


def followup_problem(git: Git, path: str, after: str, final: str, followup) -> str | None:
    """Why a disposition's `followup` commit is not the fix the delta check's advice asked for, or None when it is.

    It must be a commit after the check's head (so it is a later fix, not the one the check read), on the line to the
    final head (an ancestor of it, or the final head itself), and it must change something against its first parent.
    A commit the disposition does not name closes nothing: this verifies the named commit's position and that it is not
    empty, not that it touches the finding."""
    if type(followup) is not str or not followup.strip():
        return "no followup commit named"
    try:
        fu = commit(git, path, followup)
    except Exception:
        return "followup is not a commit of this repository"
    try:
        descends = fu != after and git.run(path, "merge-base", after, fu).decode().strip() == after
    except Exception:  # no common ancestor: merge-base exits 1
        descends = False
    if not descends:
        return "followup does not descend from the delta check's head"
    try:
        on_line = git.run(path, "merge-base", fu, final).decode().strip() == fu
    except Exception:
        on_line = False
    if not on_line:
        return "followup is not an ancestor of the final head"
    try:
        parent_tree = _tree(git, path, fu + "^1")
    except Exception:
        return "followup has no parent to diff against"
    if parent_tree == _tree(git, path, fu):
        return "followup changes nothing against its first parent"
    return None


def _same_repository(path: str, target: dict) -> bool:
    """The report's target is this repository: the Git common directory is the identity, not the literal path, so a
    report of another worktree matches; a removed review worktree matches by the identity recorded with it."""
    wanted = repo_identity(path)
    seen = str(Path(target["repo"]).expanduser().resolve())
    return seen == path or target.get("identity") == wanted or repo_identity(seen) == wanted


def _matches(path: str, base: str, heads: tuple[str, ...], report: dict, *, git: Git | None = None,
             line: tuple[str, str] | None = None) -> bool:
    """Whether a report describes this repository and base at one of `heads`, or (with `line`) at a commit on the
    line between the reviewed head and the final head: a supplemental review of an intermediate head."""
    def on_line(head: str) -> bool:
        if git is None or line is None:
            return False
        try:
            at = commit(git, path, head)
            return (git.run(path, "merge-base", line[0], at).decode().strip() == line[0]
                    and git.run(path, "merge-base", at, line[1]).decode().strip() == at)
        except Exception:
            return False
    return any(_same_repository(path, t) and t["base"] == base and (t["head"] in heads or on_line(t["head"]))
               for t in report["targets"])


def compute(policy: dict, *, repo: str, base: str, reviewed_head: str, head: str, risk: int,
            claude_mode: str | None = None, codex_mode: str | None = None, git: Git | None = None,
            profile: str = "code", reports: list | None = None, delta_report: dict | None = None,
            decisions: dict | None = None) -> dict:
    """What must still run on `head`, and whether the closure the original reports and the decisions describe is
    merge-ready.

    `reports` are the original review reports (reports.py shapes), `delta_report` the report of the one P0 delta
    check, `decisions` the host's decisions file. The findings come only from the reports; the host decides by id.
    A recheck is required only for a fixed P0 whose single delta check has not answered yet.
    """
    require(type(risk) is int and 0 <= risk <= 4, "risk must be 0..4")
    git = git or Git()
    path = str(Path(repo).expanduser().resolve(strict=True))
    base_sha, old, new = (commit(git, path, ref) for ref in (base, reviewed_head, head))
    for tip in (old, new):
        require(git.run(path, "merge-base", base_sha, tip).decode().strip() == base_sha,
                "base must be an ancestor of both heads")
    descendant = git.run(path, "merge-base", old, new).decode().strip() == old
    raw = git.run(path, "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=none",
                  "--name-only", "-z", old, new, "--")
    # Tree identity, not an empty path list, proves nothing changed (a submodule pointer is a change).
    same_tree = _tree(git, path, old) == _tree(git, path, new)
    delta = tuple(sorted(part.decode("utf-8") for part in raw.split(b"\0") if part))
    patterns = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["host"]["recheck"]["risk_sensitive_patterns"]
    sensitive = risk_sensitive_paths(delta, patterns)
    result = {"repo": path, "base": base_sha, "reviewed_head": old, "head": new, "risk": risk,
              "descendant": descendant, "delta_paths": list(delta), "sensitive_paths": list(sensitive),
              "repeat_wave": False, "claude_mode": None, "codex_mode": None, "provider_calls": 0,
              "closure": None}
    reclassify = RECLASSIFY_HINT
    if risk == 0:
        return {**result, "recheck_required": False, "rechecker_routes": [],
                "risk_recheck_hint": "R0 has no Critic gate: host self-review of the delta."
                                     + (" " + reclassify if sensitive else "")}
    given = bool(reports) or delta_report is not None or decisions is not None
    if not descendant:
        # The merge head is not a fix on top of the reviewed head: nothing reviewed it, so the whole wave repeats.
        return {**result, "recheck_required": True, "repeat_wave": True, "rechecker_routes": [],
                "risk_recheck_hint": "The merge head does not descend from the reviewed head, so the delta is not a "
                                     "fix on top: it is a new candidate, repeat the tier's whole wave on the merge head."
                                     + (" " + reclassify if sensitive else "")}
    # No report, no go: at R1 and above an unchanged head still says report-required, never merge-ready.
    if not given and old == new:
        return {**result, "recheck_required": False, "rechecker_routes": [], "closure": closure_rules.report_required(),
                "risk_recheck_hint": "The merge head is the reviewed head: nothing to recheck, but pass --report FILE "
                                     "(the review's own report) for a closure that can say merge-ready."}
    if not given and same_tree:
        return {**result, "recheck_required": False, "rechecker_routes": [], "closure": closure_rules.report_required(),
                "risk_recheck_hint": "The merge head has the reviewed tree and nothing was decided: nothing to recheck, "
                                     "but pass --report FILE (the review's own report) for a closure that can say merge-ready."}
    require(bool(reports),
            "report-required: pass --report FILE, the original review report (critic.py run JSON or the host-native "
            "result); the findings come from it, never from the host")
    originals = [reports_rules.original(r) for r in reports]
    for report in originals:
        require(_matches(path, base_sha, (old, new), report, git=git, line=(old, new)),
                "report-mismatch: a report does not describe the reviewed base and head")
    # The original is the report of the reviewed head. A report of the final head is supplemental: alone it would
    # stand in for the review that found the P0s, and a clean H2 report would hide them.
    require(any(_matches(path, base_sha, (old,), report) for report in originals),
            "original-report-required: pass at least one report that describes the reviewed head " + old[:12]
            + "; a report of the final head is supplemental")
    reviews = []
    finding_heads = {}
    for report in originals:
        target_heads = {t["head"] for t in report["targets"] if t["base"] == base_sha and _same_repository(path, t)}
        for row in report["reviews"]:
            target = row.get("target")
            if target is not None:
                applicable = _matches(path, base_sha, (old, new), {"targets": [target]}, git=git, line=(old, new))
                if not applicable:
                    continue
                source = target["head"]
            else:
                source = next(iter(target_heads)) if len(target_heads) == 1 else (
                    old if old in target_heads and row.get("kind") in (None, "initial") else None)
            finding_heads.update({f["id"]: source for f in row["findings"]})
            reviews.append({**row, "covers_target": source is not None})
    fable_bindings = [run["fable_binding"] for report in originals if (run := report["run"])["fable_owed"]
                      and run["fable_binding"] is not None]
    require(not fable_bindings or all(b == fable_bindings[0] for b in fable_bindings),
            "reports disagree on the frozen blind review route or effort")
    fable_binding = fable_bindings[0] if fable_bindings else None
    ids = [f["id"] for row in reviews for f in row["findings"]]
    require(len(ids) == len(set(ids)), "report-duplicate: a finding id occurs in two reports")
    findings = [dict(f, found_by=row["role"]) for row in reviews for f in row["findings"]]
    gaps = [g for row in reviews for g in row["limitations"]]
    d = None
    delta_ok, delta_reverts, restored_ids = True, False, set()
    # A host-native result carries its delta check: any check that ran is read, whatever the P0 outcome.
    embedded = [e for e in (reports_rules.embedded_delta(r) for r in reports) if e is not None]
    require(len(embedded) <= 1, "delta-report-mismatch: two reports carry a delta check; there is one per closure")
    if embedded:
        if delta_report is not None:
            require(reports_rules.delta(delta_report) == reports_rules.delta(embedded[0]),
                    "delta-report-mismatch: --delta-report differs from the delta check inside the report")
        delta_report = embedded[0]
    if delta_report is not None:
        d = reports_rules.delta(delta_report)
        if d["pending"]:  # issued, not answered yet: the check is still owed
            d, delta_report = None, None
    if delta_report is not None:
        before = commit(git, path, d["before_head"])
        at = commit(git, path, d["after_head"])
        assigned = set(d["assigned"])
        role = checker_role(policy, risk, claude_mode, codex_mode, profile,
                            [f["found_by"] for f in findings if f["id"] in assigned and f["severity"] == "P0"])
        require(d["role"] == role, "P0 delta reviewer differs from the original finder")
        if role == "fable" and fable_binding is not None:
            require(d.get("binding") == fable_binding, "blind review delta route or effort differs from the frozen obligation")
        sources = {finding_heads.get(ident) for ident in d["assigned"]} or {old}
        delta_ok = (before in sources and None not in sources
                    and git.run(path, "merge-base", old, before).decode().strip() == old
                    and all(git.run(path, "merge-base", before, source).decode().strip() == before
                            and git.run(path, "merge-base", source, at).decode().strip() == source and source != at
                            for source in sources)
                    and git.run(path, "merge-base", at, new).decode().strip() == at)
        delta_reverts = _tree(git, path, at) == _tree(git, path, before)
        if delta_ok and not delta_reverts:
            for source in sources:
                fixed = [p for p in git.run(
                    path, "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=none",
                    "--name-only", "-z", source, at, "--").decode("utf-8").split("\0") if p]
                if not fixed or not git.run(
                    path, "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=none",
                    "--name-only", "-z", source, new, "--", *(":(literal)" + p for p in fixed)).strip(b"\0"):
                    restored_ids.update(ident for ident in assigned if finding_heads[ident] == source)
    facts = {"incomplete": [i for report in originals for i in report["run"]["incomplete"]],
             "fable_owed": any(report["run"]["fable_owed"] for report in originals),
             "fable_review": any(row["role"] == "fable" and row["covers_target"]
                                 and (fable_binding is None or row.get("binding") == fable_binding)
                                 for row in reviews),
             "findings": findings, "limitations": gaps, "delta": d}
    known = {f["id"]: f["severity"] for f in findings}
    known.update({f["id"]: f["severity"] for f in (d["findings"] if d else [])})
    parsed = closure_rules.read_decisions(decisions, known) if decisions is not None else None
    if parsed is not None and type(parsed["self_review"]) is dict:
        sr = parsed["self_review"]
        parsed = {**parsed, "self_review": {**sr, **{k: commit(git, path, sr[k]) for k in ("reviewed", "final")
                                                  if type(sr.get(k)) is str and sr[k]}}}
    followup_ok, followup_why = set(), {}
    if parsed is not None and d is not None and delta_ok:
        for ident, item in parsed["decided"].items():
            if item.get("followup") is None:
                continue
            problem = followup_problem(git, path, commit(git, path, d["after_head"]), new, item["followup"])
            if problem is None:
                followup_ok.add(ident)
            else:
                followup_why[ident] = problem
    state = closure_rules.derive(facts, parsed, delta_ok=delta_ok, delta_reverts=delta_reverts,
                                 reverts=same_tree and old != new, unchanged=same_tree, restored_ids=restored_ids,
                                 self_review_needed=not same_tree,
                                 reviewed=old, final=new, followup_ok=frozenset(followup_ok), followup_why=followup_why)
    result["closure"] = state
    required = bool(state["delta_check_required"])
    if not required:
        if state["delta_check_unavailable"]:
            blocker = next(b for b in state["blockers"] if b["status"] == "delta-check-unavailable")
            hint = ("The P0 delta check could not run or returned no review (" + blocker["reason"] + "). The merge stays "
                    "blocked: do not run it again and do not substitute another reviewer; only the owner's decision on "
                    "the P0 releases it.")
        else:
            hint = ("No P0 fix awaits a delta check: P1/P2/P3 fixes and other commits after the review need no "
                    "recheck." if not state["fixed_p0"] else "The P0 delta check has answered; nothing more to recheck."
                    + (" It did not confirm " + ", ".join(state["advice_open"]) + ": fix each per the check's advice and "
                       "record its fixing commit as the disposition's `followup`; there is no further check."
                       if state["advice_open"] else ""))
        return {**result, "recheck_required": False, "rechecker_routes": [],
                "risk_recheck_hint": hint + (" " + reclassify if sensitive else "")}
    if mode_needed(risk):
        # The modes are frozen at wave start and never re-read here: the host passes the ones it recorded.
        require(claude_mode is not None, "claude-mode-required: pass --claude-mode, the mode recorded at wave start")
        result["claude_mode"] = claude_mode
        if risk >= risk_policy.FRONTIER_FROM_RISK:
            if codex_mode is None and risk < risk_policy.CODEX_MODE_REQUIRED_FROM_RISK:
                codex_mode = "balanced"  # an older R3 run recorded none: the strict default, never a refusal
            require(codex_mode is not None, "codex-mode-required: pass --codex-mode, the mode recorded at wave start")
            result["codex_mode"] = codex_mode
    # The one reviewer of the one check: the reviewer that found the P0s it covers (the strongest of them).
    roles = (checker_role(policy, risk, claude_mode, codex_mode, profile,
                          [f["found_by"] for f in state["findings"] if f["id"] in state["delta_check_required_ids"]]),)
    source_heads = {finding_heads[ident] for ident in state["delta_check_required_ids"]}
    delta_start = next((source for source in sorted(source_heads - {None})
                        if all(other is not None and git.run(path, "merge-base", source, other).decode().strip() == source
                               for other in source_heads)), old)
    hints = ["Run one delta check of ONLY the P0 fix " + delta_start[:12] + ".." + new[:12] + " by "
             + ", ".join(roles) + ", assigned every outstanding P0 " + ", ".join(state["delta_check_required_ids"])
             + ": is each fixed P0 fixed, and does the delta add a new P0? P1/P2 remarks go to the host's "
             "decisions. Pass its answer as --delta-report and run close again (any check that ran must be passed, whatever the P0 outcome)."]
    if sensitive:
        hints.append(reclassify)
    return {**result, "recheck_required": True, "rechecker_routes": [routes_for(role) for role in roles],
            "risk_recheck_hint": " ".join(hints)}


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="critic.py close", description=__doc__.splitlines()[0])
    p.add_argument("--repo", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--reviewed-head", required=True, help="The last head a reviewer saw.")
    p.add_argument("--head", required=True, help="The head about to merge.")
    p.add_argument("--risk", type=int, choices=range(5), required=True)
    p.add_argument("--risk-trigger", action="append", default=[],
                   help="Consequence trigger from risk-policy.json; repeat. Refuses a --risk below the floor.")
    p.add_argument("--profile", choices=("code", "decision"), default="code",
                   help="Review profile of the run: a decision review is rechecked by Strong (Frontier from R3), "
                        "not by the code table's Specialist.")
    p.add_argument("--report", metavar="FILE", action="append", default=[],
                   help="An original review report (repeat per run): critic.py run JSON, the host-native result with "
                        "its summary, or {targets, reviews}. Findings, severities and limitations come "
                        "only from it. Required once the head moved; `-` reads stdin.")
    p.add_argument("--delta-report", metavar="FILE", help="The report of the one P0 delta check (the correction "
                   "result, or the host-native summary's delta_check). `-` reads stdin.")
    p.add_argument("--decisions", metavar="FILE", help="The host's decisions, keyed by finding id: "
                   "{dispositions: [{id, outcome, reason, reference}], closed_limitations, "
                   "self_review}. `-` reads stdin.")
    p.add_argument("--claude-mode", choices=sorted(risk_policy.MODES),
                   help="The Claude mode recorded at the start of the review (it is frozen until merge). Required from R3 "
                        "(balanced rechecks with the blind second reviewer at R4); never re-read from the review settings.")
    p.add_argument("--codex-mode", choices=sorted(risk_policy.MODES),
                   help="The Codex mode recorded at the start of the review. Required from R3 (lean never runs the "
                        "Frontier: Strong rechecks); never re-read from the review settings.")
    args = p.parse_args(argv)
    try:
        policy = risk_policy.load()
        if args.risk_trigger:
            risk_policy.enforce(args.risk, args.risk_trigger, None, policy)
        def load(name):
            raw = sys.stdin.read() if name == "-" else Path(name).read_text(encoding="utf-8")
            return json.loads(raw)
        require([args.delta_report, args.decisions, *args.report].count("-") <= 1, "only one input can read stdin")
        result = compute(policy, repo=args.repo, base=args.base, reviewed_head=args.reviewed_head, head=args.head,
                         risk=args.risk, claude_mode=args.claude_mode, codex_mode=args.codex_mode,
                         profile=args.profile, reports=[load(n) for n in args.report],
                         delta_report=load(args.delta_report) if args.delta_report else None,
                         decisions=load(args.decisions) if args.decisions else None)
    except (ContractError, OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "provider_calls": 0}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 2 if result["closure"] and result["closure"]["status"] == "report-required" else 0
