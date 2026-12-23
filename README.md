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

## Good to know

- Plugins run code on your computer with your permissions. Read them before you install.
- A review is advice, not proof that the code is right. Keep your tests.
- Critic stores its review ledger and run metadata on your computer and sends them nowhere. The code under review
  goes to the provider of the CLI you chose.
- This repository is generated, so edits made here are overwritten by the next release.

## License

MIT, see [LICENSE](LICENSE).
