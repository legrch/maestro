---
name: critic
description: "Run one independent, read-only code review whose depth follows the risk of the change. Use for /critic, 'ask the critic', 'спроси критика', or before merging a behaviour change."
---

# Critic

One change gets one independent review. The consequence of a mistake selects the reviewer, the author fixes the
findings, and severity decides what blocks the merge.

The command is `python3 "${CLAUDE_PLUGIN_ROOT}/skills/critic/critic.py"`, written below as `critic.py`. If that path
was not filled in, use `critic.py` in the directory of this file. It needs Python 3.11 or newer, Git, and a
signed-in Claude Code or Codex CLI. A review spends the user's own subscription allowance.

## 1. Classify the risk

Classify by the cost of being wrong, not by file type or size. `critic.py risk-policy` prints every trigger;
`critic.py risk-policy --risk-trigger ID` prints the lowest risk allowed for it. If unsure between two tiers, take
the higher one.

| Risk | Typical change | Reviewer with Claude Code | Reviewer with Codex |
|---|---|---|---|
| R0 | docs, typos, small edits with no behaviour change | none: self-review and tests | none |
| R1 | behaviour inside one module, easy to revert | Sonnet | Terra |
| R2 | several modules, API or schema, a dependency | Opus | Sol |
| R3 | security, concurrency, production data, hard rollback | Opus, high effort | Astra |
| R4 | money, access rights, secrets, destructive migration | Opus, high effort | Astra, high effort |

If the Codex account has no Astra, let Sol review R3 and R4 instead. Set it once, with the user's agreement, in
`~/.spine/config.toml`:

```toml
schema = 1

[critic]
mode = {codex = "lean"}
```

## 2. Prepare

- Read your own diff and run the relevant tests first. Pass `--self-checks-passed` only when that is true.
- Commit the change. Critic reviews an exact committed range from a clean checkout.
- Do not review every checkpoint. Review the candidate you are about to merge.

## 3. Run once

```bash
critic.py run --native-runtime claude-code --repo "$PWD" --base BASE_SHA --head HEAD_SHA \
  --risk 2 --risk-trigger multi-module --risk-basis "What breaks if this is wrong" \
  --intent "What the change should do" --lens correctness --self-checks-passed
```

Use `--native-runtime codex` to review with Codex. Outside Claude Code, a Claude review also needs
`--owner-requested-claude`, and only when the user asked for it. Replace `run` with `plan` to preview the reviewer without a model
call. Add `--lens` for other dominant risks, such as `security` or `reliability`. The run can take several minutes:
start it in the background and wait for it to exit. The reviewer CLI needs its normal login and network, so if
commands run in a sandbox, ask for this one to run outside it.

Exit status 0 means the review completed. Status 2 means open findings or an incomplete review; read the report to
see which. Status 3 means the review was skipped because the change is already merged, closed or
replaced; the report's `reason` says which. A timeout, missing login or spent
limit is not a pass: tell the user, and do not switch provider on your own.

The reviewer is told to only read, but it runs with the CLI's ordinary permissions. This is an instruction, not a
sandbox.

## 4. Close every finding once

Check each finding against the code before acting. Make one fix plan for all of them, then fix.

| Severity | Meaning | How it closes |
|---|---|---|
| P0 | a revert would not undo the harm: data, money, access, secrets | fix with a test; one check of that fix by the reviewer; only the user may accept the risk |
| P1 | the change breaks its own promise on the normal path | fix with a test, or refute or downgrade it with a reason |
| P2 | wrong only in an edge case | fix, or record a follow-up with a link, or mark it invalid with a reason |
| P3 | wording, naming, style | fix or drop |

There is no second full review. Critic refuses one for a later commit of the same change, unless its risk went up
or the user chose a new design. Only a P0 fix goes back, once: `critic.py run --check-stdin` with the `fix`
operation. `critic.py close --help` describes the optional readiness check. At R4 it also expects a second, blind
review that this plugin does not run. Turning that off is a separate choice for the user: `claude = "lean"` in the
same `mode` table.

## 5. Report

Tell the user the risk and why, the reviewer that ran, the findings by severity with their outcome, the tests, and
anything not verified. A finished review does not grant permission to merge.

## Local data

Critic keeps a ledger of reviewed heads in `.git/spine-critic/` and run metadata (repository name, models, timings,
counts of findings) in `~/.local/state/critic/telemetry/`. Both stay on this machine. The source under review goes
to the selected provider through the user's own CLI.
