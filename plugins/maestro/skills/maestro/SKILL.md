---
name: maestro
description: "Split a larger engineering task between the lead and cheaper workers. Use for /maestro, or when a feature has separate parts with objective checks. Not for small edits, questions or tightly coupled work."
---

# Maestro

The lead thinks: it owns the goal, the design, the briefs, integration and acceptance. Cheaper workers carry out
precise briefs. This keeps the expensive model's context for decisions.

## Decide whether to delegate

Delegate a part only when all three hold:

1. it stands alone, with its own files and no open design question;
2. a test or command shows objectively whether it is right;
3. writing the brief and checking the result costs less than doing it yourself.

Otherwise work inline. One worker is often enough. Never fill slots because they exist.

## Choose the agent

| Agent | Model | Use for |
|---|---|---|
| `maestro:worker-light` | Haiku, medium | a rename, a lint fix, a narrow fix with a failing test |
| `maestro:worker` | Sonnet, high | one bounded feature or fix inside settled interfaces |
| `maestro:scout` | Haiku, medium | checking a worker's diff against its brief, read-only |

Keep these with the lead: architecture, shared contracts, security, credentials, money, migrations, deploys,
destructive or external actions, and final acceptance.

## Write the brief

Save it to a file outside the repository, so Scout can read the same text. Number the items and include:

1. the goal and why it matters;
2. the exact files the worker owns, and the starting commit;
3. acceptance criteria, including every place the wording covers (screen, export, stored data, server);
4. constraints and what not to touch;
5. files to read first, as paths rather than pasted text;
6. exact commands that prove the result;
7. when to stop and return instead of guessing.

Give a worker one whole feature. Do not split a feature between workers. Never put secrets in a brief.

## Run

- Two workers write at the same time only in separate worktrees and on separate files.
- Ask for a short report: changed files, tests, exact results, open risks. Its summary is a claim, not evidence.
- Send a quick correction to the same worker while it is still available. Later, start a fresh one with a short
  brief: the problem, the paths and the check.
- After two failed attempts, take the task back and rethink it. Do not just raise the model.

## Accept

1. Run `maestro:scout` with the repository path, the brief's path and the full base and final commit IDs.
2. Read every gap it marks, its doubts, the places it says to read first, and the two or three hunks you judge
   riskiest.
3. Run the checks yourself on the integrated result.
4. If the `critic` plugin is installed, review the merge candidate with it once, at the risk the change deserves.

Scout checks that the work matches the brief. It does not look for bugs and does not replace a review.
