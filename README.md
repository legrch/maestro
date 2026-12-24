# Maestro

A Claude Code plugin for people who write code with agents. It has two skills that work well together or alone:

- **`/maestro`**, at the start of a larger task: the main model plans and accepts, cheaper models do well-defined
  parts, and Scout checks the result against the brief.
- **`/critic`**, before a merge: one independent review per change. The risk of the change selects the reviewer, and
  the severity of a finding decides whether it blocks the merge.

## Install

In Claude Code:

```text
/plugin marketplace add legrch/maestro
/plugin install maestro@legrch
```

If you already have a command with one of these names, use `/maestro:maestro` or `/maestro:critic`.

Critic also needs Python 3.11 or newer and Git, and has been used on macOS. Reviews and workers spend your own
Claude or Codex allowance.

## Update

Turn on automatic updates once: `/plugin`, then **Marketplaces**, `legrch`, **Enable auto-update**. To update by
hand:

```bash
claude plugin marketplace update legrch
claude plugin update maestro@legrch
```

Restart Claude Code afterwards. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Choose your own models

You do not have to change anything. Claude reviewers follow the newest Haiku, Sonnet and Opus in your Claude Code.
Codex reviewers use exact versions, and a new release of this plugin updates them.

To choose for yourself, create `~/.spine/config.toml`. The file is yours: plugin updates do not touch it, and it wins
over the plugin's defaults. Start it with `schema = 1`, then add only the parts you need.

**A new Codex model is out, and the plugin does not use it yet.** Replace the example with the real model name:

```toml
schema = 1

[models.sol]
id = "gpt-X.Y-sol"
```

Remove these lines when the plugin catches up, or you will stay on that version.

**A different Claude reviewer.** Critic rates each change from R1 (easy to undo) to R4 (money, access, secrets). This
gives R2 changes to Sonnet:

```toml
schema = 1

[hosts.claude.critic.strong]
model = "sonnet"
effort = "high"
```

| Name in the file | Changes it reviews | Default |
|---|---|---|
| `specialist` | R1 | Sonnet |
| `strong` | R2 | Opus |
| `frontier` | R3 and R4 | Opus, high effort |

**A different Codex reviewer.** Name the risk level, `r1` to `r4`, and choose `luna`, `terra`, `sol` or `astra`:

```toml
schema = 1

[critic.ladder.r1]
model = "sol"
effort = "medium"
```

**Different workers in `/maestro`.** This file does not affect them. Say it in the task: "use Opus for the workers".

To check your choice, ask Claude: "Show the Critic plan for my last commit, do not run it". A mistake in the file stops
the review with a message that says what to fix.

## Good to know

- Plugins run code on your computer with your permissions. Read them before you install.
- A review is advice, not proof that the code is right. Keep your tests.
- Critic stores its review ledger and run metadata on your computer and sends them nowhere. The code under review
  goes to the provider of the CLI you chose.
- This repository is generated, so edits made here are overwritten by the next release.

## License

MIT, see [LICENSE](LICENSE).
