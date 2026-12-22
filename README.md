# Agent Plugins

Two plugins for people who write code with Claude Code. Install either one or both.

- **critic**: one independent review per change. The risk of the change selects the reviewer, and the severity of a
  finding decides whether it blocks the merge.
- **maestro**: the main model plans and accepts, cheaper models do well-defined parts, and Scout checks the result
  against the brief.

## Install

In Claude Code:

```text
/plugin marketplace add legrch/agent-plugins
/plugin install critic@legrch
/plugin install maestro@legrch
```

Then type `/critic` before a merge, or `/maestro` at the start of a larger task. If you already have a command with that
name, use `/critic:critic` or `/maestro:maestro`.

Critic also needs Python 3.11 or newer and Git, and has been used on macOS. Reviews and workers spend your own
Claude or Codex allowance.

## Update

Turn on automatic updates once: `/plugin`, then **Marketplaces**, `legrch`, **Enable auto-update**. To update by
hand:

```bash
claude plugin marketplace update legrch
claude plugin update critic@legrch
claude plugin update maestro@legrch
```

Restart Claude Code afterwards. Each plugin has its own version and `CHANGELOG.md`.

## Good to know

- Plugins run code on your computer with your permissions. Read them before you install.
- A review is advice, not proof that the code is right. Keep your tests.
- Critic stores its review ledger and run metadata on your computer and sends them nowhere. The code under review
  goes to the provider of the CLI you chose.
- This repository is generated, so edits made here are overwritten by the next release.

## License

MIT, see [LICENSE](LICENSE).
