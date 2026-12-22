"""Lazy External-only evidence preparation, never used by the agent path.

The existing sanitizer is reused without its session manager. Outgoing packets
exclude raw host narrative and local paths. Unqualified multi-repo bundles are
withheld rather than silently sliced or transmitted without alias checks.
"""
from __future__ import annotations

from pathlib import Path
import sys
import hashlib
import os
import time

from .core import ArtifactTarget, Task, ContractError, parse_json, require
from .artifacts import verify as verify_artifact
from .git_target import Git
from .process import Process
from .runtime import Packet, PacketPreparationFailure
from .adapters import failure_reply


class SanitizedGitPacket:
    def __init__(self, sanitizer_script: Path, *, git: Git | None = None, process: Process | None = None):
        self.sanitizer_script = sanitizer_script
        self.git = git or Git()
        self.process = process or Process(limit=2_000_000)

    def trusted_sanitizer(self, target: Target | ArtifactTarget) -> Path:
        script = self.sanitizer_script.resolve()
        require(script.is_file(), "sanitizer unavailable")
        if isinstance(target, ArtifactTarget):
            require(script != Path(target.path).resolve(),
                    "sanitizer must not be the reviewed artifact")
        else:
            target_root = Path(target.repo).resolve()
            try:
                script.relative_to(target_root)
            except ValueError:
                pass
            else:
                raise ContractError("sanitizer must be outside the review target")
        return script

    def __call__(self, task: Task, deadline: float) -> Packet:
        if len(task.targets) != 1:
            return Packet("Source withheld: cross-repository packet sanitization is not qualified.", "withheld")
        target = task.targets[0]
        sanitizer_script = self.trusted_sanitizer(target)
        self.git.verify(task, deadline=deadline)
        environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        environment.update(GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", GIT_PAGER="cat")
        if isinstance(target, ArtifactTarget):
            source = verify_artifact(target, deadline=deadline)
            operation = "sanitize-text"
        else:
            result = self.process.run(
                [self.git.executable, "-c", "core.fsmonitor=false", "-C", target.repo,
                 "diff", "--no-ext-diff", "--no-textconv", "--binary", "--no-color",
                 "--no-renames", target.base, target.head, "--"],
                cwd=target.repo, data=b"", deadline=deadline, env=environment)
            if result.status != "completed" or not result.has_exit_result:
                raise PacketPreparationFailure(failure_reply(result, "external-diff"))
            source = result.stdout
            operation = "sanitize-git-diff"
        sanitized = self.process.run(
            [sys.executable, "-I", "-B", str(sanitizer_script), operation],
            cwd=str(sanitizer_script.parent), data=source, deadline=deadline, env={})
        if sanitized.status != "completed" or not sanitized.has_exit_result:
            raise PacketPreparationFailure(failure_reply(sanitized, "external-sanitizer"))
        try:
            row = parse_json(sanitized.stdout.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ContractError("invalid sanitizer output") from exc
        require(type(row) is dict and set(row) == {"text", "report"}, "invalid sanitizer envelope")
        require(type(row["text"]) is str and type(row["report"]) is dict, "invalid sanitizer fields")
        state = row["report"].get("state")
        require(state in ("exact", "redacted", "withheld"), "unknown sanitizer state")
        report, visible = row["report"], row["text"].encode("utf-8")
        require(report.get("schema") == 1 and report.get("component") == "evidence-sanitizer",
                "invalid sanitizer identity")
        require(report.get("source_sha256") == hashlib.sha256(source).hexdigest()
                and report.get("source_bytes") == len(source), "sanitizer source mismatch")
        require(report.get("visible_sha256") == hashlib.sha256(visible).hexdigest()
                and report.get("visible_bytes") == len(visible), "sanitizer visible mismatch")
        require(report.get("hidden_content_reviewed") is False, "invalid hidden-content claim")
        require(report.get("review_scope") == ("none" if state == "withheld" else "visible-only"),
                "invalid sanitizer scope")
        require(state != "exact" or visible == source, "exact evidence changed")
        require(state != "redacted" or visible != source, "redaction evidence unchanged")
        self.git.verify(task, deadline=deadline)
        require(time.monotonic() <= deadline, "packet deadline exceeded")
        return Packet(row["text"], state)
