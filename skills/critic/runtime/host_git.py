"""Read-only, exact Git evidence for a narrow in-context fix recheck."""
from .core import Target, Task, require
from .git_target import Git


def verify_fix_transition(before: Task, after: Task, changed_files: tuple[str, ...], *, git: Git | None = None) -> None:
    # Multi-repository dependency changes need a fresh assessment until their
    # affected-closure proof is implemented. Never compare unqualified path sets.
    require(len(before.targets) == len(after.targets) == 1, "multi-target fix requires full review")
    old, new = before.targets[0], after.targets[0]
    require(isinstance(old, Target) and isinstance(new, Target), "artifact fix requires full review")
    require(old.repo == new.repo and old.base == new.base and old.head != new.head, "fix target identity changed")
    git = git or Git()
    git.verify(after)
    require(git.run(new.repo, "merge-base", old.head, new.head).decode().strip() == old.head,
            "fix HEAD must descend from reviewed HEAD")
    raw = git.run(new.repo, "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=none",
                  "--name-only", "-z", old.head, new.head, "--")
    paths = tuple(part.decode("utf-8") for part in raw.split(b"\0") if part)
    require(paths and set(paths) == set(changed_files) and len(changed_files) == len(set(changed_files)),
            "declared fix paths do not cover exact Git delta")
    git.verify(after)


def risk_sensitive_paths(paths: tuple[str, ...], patterns: list[str]) -> tuple[str, ...]:
    """Changed paths that touch auth, permissions, schema or concurrency.

    The file count is only a size limiter. Touching one of these areas adds a second key to the
    recheck, in parallel with the tier's rechecker (finding-closure.md#recheck-rules).
    """
    import re
    compiled = [re.compile(p) for p in patterns]
    return tuple(path for path in paths if any(c.search(path) for c in compiled))
