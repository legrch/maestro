"""Shared non-secret Claude billing-settings checks; no provider calls or grants."""
import os
from pathlib import Path
import stat
import sys

CLAUDE_BILLING_SELECTORS = frozenset((
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
    "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID", "ANTHROPIC_ORGANIZATION_ID",
    "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
))

# The official first-party Anthropic API endpoint. A base URL chooses where
# requests go, not who pays: billing follows the credential, and every
# credential and provider selector above stays refused. Claude Code desktop and
# claude.ai/code cloud sessions export exactly this value for themselves while
# running on the account's subscription. Only the exact origin qualifies; any
# other host, scheme, port, path or userinfo remains a billing selector.
CLAUDE_FIRST_PARTY_BASE_URL = "https://api.anthropic.com"


def claude_first_party_base_url(key: str, value: object) -> bool:
    return (key == "ANTHROPIC_BASE_URL" and type(value) is str
            and value in (CLAUDE_FIRST_PARTY_BASE_URL, CLAUDE_FIRST_PARTY_BASE_URL + "/"))


def claude_billing_selector(key: str, value: object) -> bool:
    if key.startswith("CLAUDE_CODE_USE_"):
        return value not in (None, "", "0", "false", False)
    return bool(value) and (key in CLAUDE_BILLING_SELECTORS
                           or key == "AWS_BEARER_TOKEN_BEDROCK"
                           or (key.startswith("ANTHROPIC_") and key.endswith((
                               "_API_KEY", "_AUTH_TOKEN", "_IDENTITY_TOKEN", "_TOKEN",
                               "_TOKEN_FILE", "_BASE_URL", "_CREDENTIALS"))))


def claude_managed_settings_root() -> Path:
    return Path("/Library/Application Support/ClaudeCode" if sys.platform == "darwin"
                else "/etc/claude-code")


def claude_settings_subscription_status(repo: str, env: dict[str, str], *, parse_json, managed_root) -> str | None:
    """Inspect only billing selectors in settings, never native auth storage."""
    try:
        root = Path(repo).resolve()
        home = Path(env["HOME"]) if env.get("HOME") else Path.home()
        config = Path(env.get("CLAUDE_CONFIG_DIR") or str(home / ".claude")).expanduser()
        if not config.is_absolute():
            config = root / config
        paths = {config / "settings.json", root / ".claude/settings.json",
                 root / ".claude/settings.local.json"}
        # Shared settings use the primary cwd; local settings also use the Git
        # root (or main checkout) when that cwd is a nested artifact directory.
        # Keep the legacy cwd-local file alongside the root-local native source.
        for candidate in (root, *root.parents):
            marker = candidate / ".git"
            try:
                mode = marker.stat().st_mode
            except FileNotFoundError:
                continue
            paths.add(candidate / ".claude/settings.local.json")
            if stat.S_ISREG(mode):
                pointer = marker.read_text(encoding="utf-8").strip()
                if not pointer.startswith("gitdir: "):
                    return "native-settings-billing-unproven"
                git_dir = (candidate / pointer[8:]).resolve(strict=True)
                common = git_dir / "commondir"
                if common.is_file():
                    common_dir = (git_dir / common.read_text(encoding="utf-8").strip()).resolve(strict=True)
                    if common_dir.name != ".git":
                        return "native-settings-billing-unproven"
                    paths.add(common_dir.parent / ".claude/settings.local.json")
            elif not stat.S_ISDIR(mode):
                return "native-settings-billing-unproven"
            break
        # Managed JSON files remain ordinary native policy. Their presence is
        # allowed; only an explicit credential/provider selector rejects billing.
        if os.name == "posix":
            managed = managed_root()
            paths.add(managed / "managed-settings.json")
            try:
                paths.update(path for path in (managed / "managed-settings.d").iterdir()
                             if path.name.endswith(".json"))
            except FileNotFoundError:
                pass  # An absent optional directory has no JSON billing selectors.
        for path in sorted(paths, key=str):
            try:
                if not stat.S_ISREG(path.stat().st_mode):
                    return "native-settings-billing-unproven"
                with path.open("rb") as source:
                    raw = source.read(1_000_001)
            except FileNotFoundError:
                continue
            if len(raw) > 1_000_000:
                return "native-settings-billing-unproven"
            row = parse_json(raw.decode("utf-8"))
            if type(row) is not dict:
                return "native-settings-billing-unproven"
            variables = row.get("env", {})
            if type(variables) is not dict:
                return "native-settings-billing-unproven"
            if row.get("apiKeyHelper") or any(claude_billing_selector(key, value)
                                            for key, value in variables.items()):
                return "api-billing-excluded-from-subscription-route"
    except (OSError, UnicodeError, ValueError, RuntimeError):
        return "native-settings-billing-unproven"
    return None

