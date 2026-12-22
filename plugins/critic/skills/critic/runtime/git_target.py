"""Read-only Git anchors. Agent planning never constructs or reads a source diff."""
from __future__ import annotations

from dataclasses import replace

import os
from pathlib import Path
import subprocess
import time

from .core import ArtifactTarget, ContractError, Target, Task, require
from .artifacts import verify as verify_artifact


class Git:
    def __init__(self, executable: str = "git"):
        self.executable = executable

    def run(self, repo: str, *args: str, timeout: float = 15, deadline: float | None = None) -> bytes:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", GIT_PAGER="cat")
        command = [self.executable, "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
                   "-c", "core.hooksPath=/dev/null", "-c", "submodule.recurse=false", "-C", repo, *args]
        effective_deadline = min(time.monotonic() + timeout, deadline) if deadline is not None else time.monotonic() + timeout
        try:
            if args and args[0] == "status":
                # Status may invoke clean/process filters. Inspect names only,
                # then disable these external commands for this invocation.
                require(time.monotonic() < effective_deadline, "Git read deadline exhausted")
                names = subprocess.run(command[:-len(args)] + ["config", "--name-only", "--get-regexp",
                                        r"^filter\..*\.(clean|smudge|process)$"],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                       env=env, timeout=effective_deadline-time.monotonic(), check=False)
                require(names.returncode in (0, 1), "Git filter metadata unavailable")
                for raw in names.stdout.splitlines():
                    key = raw.decode("utf-8")
                    require(key.startswith("filter.") and "=" not in key, "invalid Git filter metadata")
                    prefix = key.rsplit(".", 1)[0]
                    command[1:1] = ["-c", key + "=", "-c", prefix + ".required=false"]
            require(time.monotonic() < effective_deadline, "Git read deadline exhausted")
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    stdin=subprocess.DEVNULL, env=env, timeout=effective_deadline-time.monotonic(), check=False)
        except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
            raise ContractError("Git read unavailable") from exc
        require(result.returncode == 0, "Git read failed")
        return result.stdout

    def resolve(self, repo: str, base: str, head: str = "HEAD") -> Target:
        path = str(Path(repo).expanduser().resolve(strict=True))
        root = self.run(path, "rev-parse", "--show-toplevel").decode().strip()
        require(str(Path(root).resolve()) == path, "target must be the repository root")
        before = self.run(path, "rev-parse", "--verify", "--end-of-options", "HEAD^{commit}").decode().strip()
        base_sha = self.run(path, "rev-parse", "--verify", "--end-of-options", base + "^{commit}").decode().strip()
        head_sha = self.run(path, "rev-parse", "--verify", "--end-of-options", head + "^{commit}").decode().strip()
        target = Target(path, base_sha, head_sha)
        require(head_sha == before, "head must match the inspected checkout: check out --head in --repo (a git worktree works)")
        require(self.run(path, "merge-base", base_sha, head_sha).decode().strip() == base_sha,
                "base must be an ancestor; resolve the intended merge base explicitly")
        self.verify_one(target)
        return target

    def verify_one(self, target: Target, *, deadline: float | None = None) -> None:
        require(self.run(target.repo, "rev-parse", "--verify", "HEAD^{commit}", deadline=deadline).decode().strip() == target.head,
                "target HEAD changed")
        # Status deliberately trusts these index hints, even when working files
        # changed. Reject them instead of declaring hidden changes clean. Read
        # NUL-delimited names; never clear the owner's flags as a side effect.
        entries = self.run(target.repo, "ls-files", "-v", "-z", deadline=deadline).split(b"\0")
        require(all(not row or (row[:1] != b"S" and not row[:1].islower()) for row in entries),
                "review target uses skip-worktree or assume-unchanged index flags")
        require(not self.run(target.repo, "status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none", deadline=deadline),
                "review requires a stable committed clean target")
        require(self.run(target.repo, "rev-parse", "--verify", "HEAD^{commit}", deadline=deadline).decode().strip() == target.head,
                "target HEAD changed during verification")

    def verify_descent(self, task: Task, *, deadline: float | None = None) -> dict[str, str]:
        """The author's fix after a review: every target is a Git target whose reviewed head is a strict ancestor of
        the checkout's clean HEAD, on the same base. Anything else (an artifact, a dirty tree, another line of
        history, a repository that cannot be read) raises, so `HostReview.close` blocks instead of calling it a move.
        """
        heads: dict[str, str] = {}
        for target in task.targets:
            require(isinstance(target, Target), "an artifact target is never a descendant fix")
            head = self.run(target.repo, "rev-parse", "--verify", "HEAD^{commit}", deadline=deadline).decode().strip()
            require(head != target.head, "target HEAD did not move")
            require(self.run(target.repo, "merge-base", target.head, head, deadline=deadline).decode().strip()
                    == target.head, "target HEAD is not a descendant of the reviewed head")
            require(self.run(target.repo, "merge-base", target.base, head, deadline=deadline).decode().strip()
                    == target.base, "target HEAD is not on the reviewed base")
            self.verify_one(replace(target, head=head), deadline=deadline)
            heads[target.repo] = head
        return heads  # the verified current head of each repository

    def checkout_digest(self, repo: str, *, deadline: float | None = None) -> str:
        """Digest the checkout's status: tracked changes, new untracked files
        and newly created ignored paths.

        Bounded by design: Git lists an ignored directory once and never
        hashes ignored content, so a content change inside an ignored file or
        directory that already existed is NOT seen. That is acceptable for a
        queue advance: the frozen review target is the commits base..head,
        which `verify_one` checks; ignored build output is not review input;
        and the next candidate re-verifies the target before it reads.
        Hashing ignored trees would not fit the 3-second post-target budget.
        """
        import hashlib
        return hashlib.sha256(self.run(repo, "status", "--porcelain=v1", "-z", "--untracked-files=normal",
                                       "--ignored=traditional", "--ignore-submodules=none",
                                       deadline=deadline)).hexdigest()

    def verify(self, task: Task, *, deadline: float | None = None) -> None:
        for target in task.targets:
            if isinstance(target, ArtifactTarget):
                verify_artifact(target, deadline=deadline)
            else:
                self.verify_one(target, deadline=deadline)

    def verify_range(self, target: Target, *, deadline: float | None = None) -> None:
        """Confirm both commits exist locally and base is an ancestor of head.

        Feature-final integration targets are historical PR ranges, not the live
        checkout, so HEAD equality is intentionally not required here.
        """
        for ref in (target.base, target.head):
            self.run(target.repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}",
                     deadline=deadline)
        require(self.run(target.repo, "merge-base", target.base, target.head,
                         deadline=deadline).decode().strip() == target.base,
                "integration base must be an ancestor of head")

    def verify_feature(self, task: Task, *, deadline: float | None = None) -> None:
        """Feature-final: pin the live tip exactly, ranges by ancestry."""
        require(task.targets, "feature-final needs a target")
        for index, target in enumerate(task.targets):
            if isinstance(target, ArtifactTarget):
                verify_artifact(target, deadline=deadline)
            elif index == 0:
                self.verify_one(target, deadline=deadline)
            else:
                self.verify_range(target, deadline=deadline)
