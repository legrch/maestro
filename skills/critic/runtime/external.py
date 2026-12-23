"""One-shot External CLI adapters over sanitized prompt bytes only.

Native CLI scratch is disposable and is not a Critic session store. No raw
checkout, host narrative, previous output, or credential is written into it.
These native policy contracts require live canary qualification before release.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
from typing import Callable, Iterator

from .adapters import failure_reply, process_observation
from .core import Capability, ContractError, Route, Task, jsonl_lines, parse_json, require
from .process import Process
from .runtime import Reply


GEMINI_POLICY = '''# External is prompt-only, including read and delegation tools.
[[rule]]
toolName = "*"
decision = "deny"
priority = 999
denyMessage = "External reviews consume only the supplied sanitized prompt."
'''
CURSOR_DENY = ["Shell(*)", "Read(**)", "Read(/**)", "Write(**)", "Write(/**)",
               "WebFetch(*)", "Mcp(*:*)"]


def executable(runtime: str) -> str | None:
    name = {"gemini": "gemini", "cursor": "cursor-agent"}.get(runtime)
    return shutil.which(name) if name else None


def gemini_credentials() -> tuple[str | None, str]:
    """Resolve only the existing Gemini key in memory, never log or execute .env.

    This mirrors the established Gemini adapter's auth source. A configured free
    route is the owner's billing declaration, not a Google billing API response.
    No paid-model, endpoint, OAuth, or alternate-key fallback is performed.
    """
    values = {}
    path = Path.home() / ".gemini" / ".env"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        fd = None
    if fd is not None:
        try:
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and info.st_size <= 65536,
                    "Gemini auth configuration is not a bounded regular file")
            raw = os.read(fd, 65537)
            require(len(raw) <= 65536, "Gemini auth configuration grew")
            for line in raw.decode("utf-8").splitlines():
                key, separator, value = line.strip().partition("=")
                if separator and key in ("GEMINI_API_KEY", "GOOGLE_GEMINI_BASE_URL"):
                    value = value.strip()
                    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                        value = value[1:-1]
                    values[key] = value
        finally:
            os.close(fd)
    key = os.environ.get("GEMINI_API_KEY") or values.get("GEMINI_API_KEY")
    endpoint = os.environ.get("GOOGLE_GEMINI_BASE_URL") or values.get("GOOGLE_GEMINI_BASE_URL", "")
    require(endpoint in ("", "https://generativelanguage.googleapis.com"),
            "Gemini External requires the official API origin")
    require(key is None or (len(key) <= 16384 and "\x00" not in key and "\n" not in key),
            "invalid Gemini credential configuration")
    return key, endpoint


@contextmanager
def isolated_settings(runtime: str) -> Iterator[tuple[Path, dict[str, str], dict[Path, bytes]]]:
    """Empty workspace + tool denial, not an unsandboxed retry or source copy."""
    require(runtime in ("gemini", "cursor"), "unknown External runtime")
    with tempfile.TemporaryDirectory(prefix="critic-external-") as directory:
        root = Path(directory)
        home, workspace, tmp = root / "home", root / "workspace", root / "tmp"
        for folder in (home, workspace, tmp):
            folder.mkdir(mode=0o700)
        env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TERM") if key in os.environ}
        env.update(HOME=str(home), TMPDIR=str(tmp), NO_COLOR="1", PYTHONDONTWRITEBYTECODE="1")
        files: dict[Path, bytes] = {}
        if runtime == "gemini":
            config_dir = home / ".gemini"
            config_dir.mkdir(mode=0o700)
            settings = {
                "security": {"auth": {"selectedType": "gemini-api-key", "enforcedType": "gemini-api-key"},
                             "environmentVariableRedaction": {"enabled": True}},
                "general": {"enableAutoUpdate": False, "maxAttempts": 1,
                            "retryFetchErrors": False, "plan": {"modelRouting": False}},
                "hooksConfig": {"enabled": False}, "skills": {"enabled": False},
                "mcpServers": {}, "telemetry": {"enabled": False, "logPrompts": False}
            }
            files[config_dir / "settings.json"] = json.dumps(settings, sort_keys=True).encode()
            files[config_dir / "external.toml"] = GEMINI_POLICY.encode()
            env.update(GEMINI_CLI_HOME=str(home), GEMINI_CLI_TRUST_WORKSPACE="true",
                       SEATBELT_PROFILE="strict-open", GEMINI_TELEMETRY_ENABLED="false")
        else:
            config_dir = home / ".cursor"
            config_dir.mkdir(mode=0o700)
            project_dir = workspace / ".cursor"
            project_dir.mkdir(mode=0o700)
            permissions = {"allow": [], "deny": list(CURSOR_DENY)}
            files[config_dir / "cli-config.json"] = json.dumps({
                "version": 1, "editor": {"vimMode": False}, "permissions": permissions,
                "approvalMode": "allowlist", "notifications": False,
                "rewind": False, "suggestNextPrompt": False,
            }, sort_keys=True).encode()
            files[project_dir / "cli.json"] = json.dumps({"permissions": permissions}, sort_keys=True).encode()
            for folder in (config_dir, project_dir):
                files[folder / "mcp.json"] = b'{"mcpServers":{}}'
                files[folder / "hooks.json"] = b'{"version":1,"hooks":{}}'
            env["CURSOR_CONFIG_DIR"] = str(config_dir)
        for path, content in files.items():
            with path.open("xb") as stream:
                stream.write(content)
            path.chmod(0o600)
        yield workspace, env, files


def command(route: Route, binary: str, workspace: Path, env: dict[str, str]) -> list[str]:
    require(route.transport == "packet", "External adapter requires a packet route")
    require(route.billing in ("free", "subscription"), "External adapter excludes metered billing")
    require(route.model is not None, "External requires a pinned model")
    if route.runtime == "gemini":
        return [binary, "-m", route.model, "-p", "", "--approval-mode", "plan", "--sandbox",
                "--admin-policy", str(Path(env["GEMINI_CLI_HOME"]) / ".gemini" / "external.toml"),
                "-e", "none", "--output-format", "json"]
    if route.runtime == "cursor":
        # Piped stdin selects print mode; the prompt is never a long argv value.
        return [binary, "--print", "--model", route.model, "--mode", "ask",
                "--sandbox", "enabled", "--output-format", "stream-json", "--trust",
                "--workspace", str(workspace)]
    raise ContractError("unknown External runtime")


def parse_output(runtime: str, raw: bytes) -> tuple[str, str | None]:
    try:
        data = raw.decode("utf-8")
        if runtime == "gemini":
            row = parse_json(data)
            require(type(row) is dict and not row.get("error"), "Gemini failed")
            require(type(row.get("response")) is str, "missing Gemini response")
            statistics = row.get("stats")
            require(type(statistics) is dict, "missing Gemini statistics")
            tools = statistics.get("tools")
            require(type(tools) is dict, "missing Gemini tool statistics")
            total_calls = tools.get("totalCalls")
            require(type(total_calls) is int and total_calls == 0,
                    "Gemini tool-call telemetry missing or nonzero")
            models = statistics.get("models", {})
            require(type(models) is dict and len(models) <= 1, "ambiguous Gemini model identity")
            return row["response"], next(iter(models), None)
        require(runtime == "cursor", "unknown External output format")
        result = None
        actual = None
        initialized = False
        for line in jsonl_lines(data):
            row = parse_json(line)
            require(type(row) is dict, "invalid Cursor event")
            require(result is None, "unexpected event after Cursor terminal result")
            kind = row.get("type")
            require(kind in ("system", "user", "assistant", "tool_call", "error", "result"),
                    "unknown Cursor event type")
            if not initialized:
                require(kind == "system" and row.get("subtype") == "init",
                        "Cursor initialization must be first")
            require(kind not in ("tool_call", "error"), "External tool call or error")
            if kind == "system":
                require(not initialized and row.get("apiKeySource") == "login",
                        "Cursor included-login route not confirmed")
                require(row.get("subtype") == "init", "unknown Cursor system event")
                initialized = True
                # Cursor's `model` is a display label, not necessarily a model ID.
                actual = row.get("model_id")
                require(actual is None or type(actual) is str, "invalid actual model identity")
            elif kind in ("user", "assistant"):
                require(initialized, "Cursor message before initialization")
            elif kind == "result":
                require(initialized and row.get("subtype") == "success" and row.get("is_error") is False,
                        "Cursor did not complete successfully")
                require(type(row.get("result")) is str, "missing Cursor result")
                result = row["result"]
        require(result is not None, "Cursor terminal result missing")
        return result, actual
    except (UnicodeError, TypeError) as exc:
        raise ContractError("invalid External response envelope") from exc


class ExternalAdapter:
    def __init__(self, runtime: str, *, process: Process | None = None,
                 resolver: Callable[[str], str | None] = executable):
        require(runtime in ("gemini", "cursor"), "unknown External runtime")
        self.runtime, self.process, self.resolver = runtime, process or Process(), resolver

    def capability(self, route: Route) -> Capability:
        return (Capability("unknown", "external-cli-present-account-quota-not-proven")
                if self.resolver(route.runtime) else Capability("unavailable", "external-cli-not-found"))

    def invoke(self, route: Route, prompt: str, task: Task, deadline: float) -> Reply:
        require(route.runtime == self.runtime and route.transport == "packet", "External route mismatch")
        binary = self.resolver(route.runtime)
        if binary is None:
            return Reply("unavailable", detail="external-cli-not-found", model_dispatched=False)
        # No silent switch from an API-key account to an included-login account.
        if route.runtime == "cursor" and os.environ.get("CURSOR_API_KEY"):
            return Reply("auth", detail="cursor-api-key-excluded-from-included-route", model_dispatched=False)
        if time.monotonic() >= deadline:
            return Reply("timeout", detail="shared-external-deadline", model_dispatched=False)
        facts = {"model_dispatched":False}
        failed = None
        try:
            credential = None
            if route.runtime == "gemini":
                credential, _ = gemini_credentials()
                if not credential:
                    return Reply("auth", detail="gemini-key-not-configured", **facts)
            with isolated_settings(route.runtime) as (workspace, env, controls):
                if credential:
                    env["GEMINI_API_KEY"] = credential
                argv = command(route, binary, workspace, env)
                # Entering the original process call may dispatch even if it raises.
                facts = {"model_dispatched":None}
                response = self.process.run(argv, cwd=str(workspace),
                                            data=prompt.encode("utf-8"), deadline=deadline, env=env)
                facts = {"process_observation":process_observation(response)}
                if response.status != "completed" or not response.has_exit_result:
                    failed = failure_reply(response, "external-run")
                    facts["model_dispatched"] = failed.model_dispatched
                    return failed
                facts["model_dispatched"] = True
                require(all(not p.is_symlink() and p.read_bytes() == content for p, content in controls.items()),
                        "External policy changed during execution")
                answer, actual = parse_output(route.runtime, response.stdout)
                return Reply("completed", answer, actual, **facts)
        except ContractError:
            return failed if failed is not None else Reply(
                "invalid-output", detail="external-policy-or-response-contract", **facts)
        except (OSError, UnicodeError):
            return failed if failed is not None else Reply(
                "unavailable", detail="external-local-setup-or-cleanup-unavailable", **facts)
