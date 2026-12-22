"""Native agent adapters. Model names and effort belong to config.json.

Import, validation and planning launch nothing. Explicit invocation uses the
native runtime's permissions, never a sandbox or approval bypass.
"""
from __future__ import annotations

import errno
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import threading
import time
from dataclasses import replace
from typing import Callable

from .core import (ArtifactTarget, Capability, ContractError, Route, Task, jsonl_lines,
                   parse_json, parse_transport_json, require)
from .host_policy import DEFAULT_IDLE_SECONDS
from .liveness import IdleLease
from .process import CommandResult, Process, ProcessObservation
from .runtime import Reply
from .output_diagnostics import native_envelope_diagnostic


def executable(runtime: str) -> str | None:
    if runtime == "codex":
        explicit = os.environ.get("CODEX_BIN")
        if explicit:
            return explicit if Path(explicit).is_file() and os.access(explicit, os.X_OK) else None
        for path in ("/Applications/ChatGPT.app/Contents/Resources/codex",
                     "/Applications/Codex.app/Contents/Resources/codex"):
            if Path(path).is_file() and os.access(path, os.X_OK):
                return path
        return shutil.which("codex")
    if runtime == "claude-code":
        return shutil.which("claude")
    return None


# Present in every native reviewer's environment. A run started inside a
# reviewer is refused before any auth or model call, so hosts never cycle.
NESTED_REVIEW_MARKER = "CRITIC_NATIVE_REVIEWER"
HEADLESS_WORKER_MARKER = "SPINE_HEADLESS_WORKER"


def native_environment(runtime: str) -> dict[str, str]:
    """Keep native login/settings paths without transferring environment secrets."""
    require(runtime in ("codex", "claude-code"), "unknown native runtime")
    keys = ["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TERM"]
    keys += ["CODEX_HOME"] if runtime == "codex" else ["CLAUDE_CONFIG_DIR", "USER"]
    env = {key: os.environ[key] for key in keys if key in os.environ}
    env[NESTED_REVIEW_MARKER] = runtime
    return env



# Claude Code cloud containers (claude.ai/code) run the parent session over a
# platform-managed transport and store an OAuth login for the account's
# subscription. The native child gets only the native_environment() allowlist,
# so this parent selector never reaches it. The first-party base URL they also
# set is tolerated on every host (claude_parent_selector_tolerated).
CLAUDE_CLOUD_PARENT_SELECTORS = {"CLAUDE_CODE_USE_CCR_V2": None}


def claude_cloud_container() -> bool:
    # Environment markers are caller-settable, so they are an operational
    # convention, not proof of identity. Cloud containers are Linux; the owner's
    # Mac, where the Keychain subscription login lives, never takes this path.
    return (sys.platform.startswith("linux")
            and os.environ.get("CLAUDE_CODE_REMOTE") == "true"
            and os.environ.get("CLAUDE_CODE_REMOTE_ENVIRONMENT_TYPE", "").startswith("cloud"))


def claude_cloud_parent_selector(key: str, value: str) -> bool:
    """A parent selector that a cloud container sets for itself, not API billing."""
    if not claude_cloud_container() or key not in CLAUDE_CLOUD_PARENT_SELECTORS:
        return False
    expected = CLAUDE_CLOUD_PARENT_SELECTORS[key]
    return expected is None or value.rstrip("/") == expected


def claude_parent_selector_tolerated(key: str, value: str) -> bool:
    """A caller-environment selector that cannot move this route to API billing.

    The exact first-party base URL qualifies on any host: Claude Code desktop on
    the owner's Mac exports it while running on the subscription, it is not a
    credential, and the child never receives it. Credentials, other endpoints
    and provider switches stay refused, and the native `auth status` check
    below must still confirm a first-party subscription login.
    """
    return claude_first_party_base_url(key, value) or claude_cloud_parent_selector(key, value)


# Codex API-key credentials honoured from the process environment. The launch
# allowlist omits them; the auth check refuses a launch environment that has one.
CODEX_API_KEY_SELECTORS = ("OPENAI_API_KEY", "CODEX_API_KEY")


# Native auth status can describe the stored login while print mode uses an
# API credential from settings. These selectors are subscription qualification
# metadata; values never leave this function or enter prompts/results/telemetry.
_shared_scripts = str(Path(__file__).resolve().parents[3] / "scripts")
if _shared_scripts not in sys.path:
    sys.path.insert(0, _shared_scripts)
from agent_transport import claude_subscription as _claude_subscription

CLAUDE_BILLING_SELECTORS = _claude_subscription.CLAUDE_BILLING_SELECTORS
claude_billing_selector = _claude_subscription.claude_billing_selector
claude_first_party_base_url = _claude_subscription.claude_first_party_base_url


def claude_managed_settings_root() -> Path:
    return _claude_subscription.claude_managed_settings_root()


def claude_settings_subscription_status(repo: str, env: dict[str, str]) -> str | None:
    return _claude_subscription.claude_settings_subscription_status(
        repo, env, parse_json=parse_json, managed_root=claude_managed_settings_root)


NESTED_MARKER_FILTERED = "nested-review-marker-filtered"
# Checked selectors in Codex 0.160's PROJECT_LOCAL_CONFIG_DENYLIST: stripped
# from project-local .codex/config.toml. Login-method keys stay effective there.
CODEX_PROJECT_IGNORED = frozenset((
    "model_provider", "model_providers", "openai_base_url", "chatgpt_base_url", "profile",
    "profiles"))


def codex_env_pattern_matches(pattern: str, name: str) -> bool:
    """Codex shell patterns are case-insensitive with only `*` and `?` wildcards."""
    regex = re.escape(pattern).replace(r"\*", ".*").replace(r"\?", ".")
    return re.fullmatch(regex, name, re.IGNORECASE | re.DOTALL) is not None


def codex_managed_config_root() -> Path:
    return Path("/etc/codex")


CODEX_FIRST_PARTY_HOSTS = frozenset(("api.openai.com", "chatgpt.com"))


# Only an unambiguous scheme://host[:port][/path] form: Python and the Rust URL
# parser Codex uses disagree on backslashes, userinfo and other edge syntax.
CODEX_ENDPOINT = re.compile(
    r"(https?)://([A-Za-z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]{1,5})?(?:/[A-Za-z0-9._~%/-]*)?")


def codex_endpoint_is_owner_or_first_party(url: str) -> bool:
    """A loopback endpoint is an owner-run local process; remote ones must be OpenAI."""
    match = CODEX_ENDPOINT.fullmatch(url)
    if match is None:
        return False
    scheme, host = match.group(1), match.group(2).lower().strip("[]")
    if host in CODEX_FIRST_PARTY_HOSTS:
        return scheme == "https"  # the login must not cross the network in clear
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def codex_config_subscription_status(repo: str, env: dict[str, str], *,
                                     required_marker=NESTED_REVIEW_MARKER) -> str | None:
    """Inspect only billing selectors in Codex config, never auth storage.

    The ordinary user config is loaded, so it may select another provider or
    API-key login. Endpoint and transport settings remain owner configuration;
    with no API credential in the launch environment they reuse the ChatGPT login.
    It also reports a shell filter that would drop the selected native marker.
    """
    require(required_marker in (NESTED_REVIEW_MARKER, HEADLESS_WORKER_MARKER),
            'unsupported native marker')
    try:
        import tomllib
    except ImportError:
        return "native-settings-billing-unproven"
    try:
        root = Path(repo).resolve()
        home = Path(env["HOME"]) if env.get("HOME") else Path.home()
        codex_home = Path(env.get("CODEX_HOME") or str(home / ".codex")).expanduser()
        if not codex_home.is_absolute():
            codex_home = root / codex_home
        managed = codex_managed_config_root()
        # Administrator requirements can enforce a provider over every config layer.
        paths = [codex_home / "config.toml", codex_home / "requirements.toml", managed / "config.toml",
                 managed / "managed_config.toml", managed / "requirements.toml"]
        # Project layers apply from the working directory up to the project
        # root, which project_root_markers can move above the Git root. Inspect
        # every ancestor: a superset of Codex discovery. A file that is also a
        # machine-local layer (CODEX_HOME inside the repo) keeps every selector.
        machine = {path.resolve() for path in paths}
        project = set()
        for candidate in (root, *root.parents):
            layer = candidate / ".codex/config.toml"
            if layer.resolve() not in machine:
                project.add(layer)
            paths.append(layer)
        loaded_rows = []
        selected_profiles = set()
        for path in paths:
            try:
                if not stat.S_ISREG(path.stat().st_mode):
                    return "native-settings-billing-unproven"
                with path.open("rb") as source:
                    raw = source.read(4_000_001)
            except FileNotFoundError:
                continue
            if len(raw) > 4_000_000:
                return "native-settings-billing-unproven"
            row = tomllib.loads(raw.decode("utf-8"))
            if path in project:
                # Codex strips provider, endpoint and profile keys from
                # project config; login-method and shell policy keys remain.
                row = {key: value for key, value in row.items() if key not in CODEX_PROJECT_IGNORED}
            loaded_rows.append(row)
            if 'profile' in row:
                selected = row['profile']
                if (type(selected) is not str or not re.fullmatch(r'[A-Za-z0-9._-]+', selected)
                        or selected.startswith('.')):
                    return 'native-settings-billing-unproven'
                selected_profiles.add(selected)
                profile_file = codex_home / (selected + '.config.toml')
                if profile_file not in paths:
                    paths.append(profile_file)
        # A selector and its profile definition may belong to different layers.
        # Inspect every admitted definition for every seen selector rather than
        # assuming a single file supplies the effective profile.
        for row in loaded_rows:
            layers = [row]
            profiles = row.get('profiles', {})
            if type(profiles) is not dict:
                return 'native-settings-billing-unproven'
            for name in selected_profiles:
                selected = profiles.get(name, {})
                if type(selected) is not dict:
                    return 'native-settings-billing-unproven'
                layers.append(selected)
            for layer in layers:
                providers = layer.get("model_providers", {})
                policy = layer.get("shell_environment_policy", {})
                if type(providers) is not dict or type(policy) is not dict:
                    return "native-settings-billing-unproven"
                # `set` survives exclusions but not an include filter; a shell
                # without the marker could start another review chain.
                include = policy.get("include_only", [])
                filters = policy.get("filters", {})
                if (type(include) is not list or not all(type(p) is str for p in include)
                        or type(filters) is not dict):
                    return "native-settings-billing-unproven"
                # Canonical `filters` map: anything but an exclusion may allowlist,
                # and its include/exclude precedence is not a published contract,
                # so any exclusion matching the marker also stops the route.
                include = include + [p for p, action in filters.items() if action != "exclude"]
                if ((include and not any(codex_env_pattern_matches(p, required_marker)
                                         for p in include))
                        or any(action == "exclude" and codex_env_pattern_matches(p, required_marker)
                               for p, action in filters.items())):
                    return (NESTED_MARKER_FILTERED if required_marker == NESTED_REVIEW_MARKER
                            else 'required-native-marker-filtered')
                allowed = layer.get("allowed_login_methods")
                # Codex login methods are exactly "chatgpt" and "api"; anything
                # else cannot be qualified.
                if allowed is not None and (type(allowed) is not list
                                            or not all(m in ("chatgpt", "api") for m in allowed)):
                    return "native-settings-billing-unproven"
                if (layer.get("model_provider", "openai") != "openai"
                        or layer.get("forced_login_method") == "api"
                        or layer.get("preferred_auth_method") == "apikey"
                        or "openai" in providers
                        # A requirement that does not admit ChatGPT login.
                        or (allowed is not None and "chatgpt" not in allowed)):
                    return "api-billing-excluded-from-subscription-route"
                for key in ("openai_base_url", "chatgpt_base_url"):
                    if key not in layer:
                        continue
                    if type(layer[key]) is not str:
                        return "native-settings-billing-unproven"
                    # A remote custom endpoint would receive the ChatGPT login
                    # with unknown billing; reject it like a Claude endpoint.
                    if not codex_endpoint_is_owner_or_first_party(layer[key]):
                        return "api-billing-excluded-from-subscription-route"
    except (OSError, UnicodeError, ValueError, RuntimeError):
        return "native-settings-billing-unproven"
    return None


OUTPUT_SCHEMAS = {"review": "review-output.schema.json", "correction": "correction-output.schema.json",
                  "verification": "verifier-transport.schema.json",
                  "verification-multi": "verifier-multi-transport.schema.json"}


def command(route: Route, binary: str, task: Task, *, ordinary: bool = False,
            correction: bool = False, output: str | None = None) -> list[str]:
    output = output or ("correction" if correction else "review")
    if output == "verification" and len(task.targets) > 1:
        output = "verification-multi"
    require(output in OUTPUT_SCHEMAS, "unknown native output schema")
    require(route.transport == "agent", "native agent adapter cannot consume a packet route")
    require(route.billing == "subscription", "native adapters require subscription billing")
    if route.runtime == "codex":
        # --json selects the event transport, not the final answer's schema.
        # This static checked-in schema is a protocol asset, never run state.
        schema = Path(__file__).resolve().parents[1] / "assets" / OUTPUT_SCHEMAS[output]
        # Only an explicit `--native-runtime codex` selection uses the ordinary
        # terminal contract: the owner's config, sandbox, rules, hooks and MCP
        # apply and read-only review is an instruction, as for Claude. Other
        # standalone runs keep the isolated read-only launch.
        isolation = [] if ordinary else ["--ignore-user-config", "--sandbox", "read-only"]
        # Model-run shells get the reviewer marker even under a `core` policy.
        result = [binary, "--ask-for-approval", "never", "exec", *isolation, "--json", "--ephemeral",
                  "--color", "never", "--cd", task.targets[0].repo,
                  "--output-schema", str(schema),
                  "--config", f'shell_environment_policy.set.{NESTED_REVIEW_MARKER}="codex"']
        if isinstance(task.targets[0], ArtifactTarget):
            # Documents may live outside Git. This changes only the CLI's Git
            # precondition, never its sandbox, filesystem or approval policy.
            result.append("--skip-git-repo-check")
        if route.model:
            result += ["--model", route.model]
        if route.effort:
            result += ["--config", f'model_reasoning_effort="{route.effort}"']
        return result + ["-"]
    if route.runtime == "claude-code":
        # Read-only is a review instruction. Honor the owner's normal native
        # settings instead of injecting a second filesystem/tool policy.
        schema = Path(__file__).resolve().parents[1] / "assets" / OUTPUT_SCHEMAS[output]
        result = [binary, "--print", "--permission-mode", "auto",
                  "--output-format", "json", "--no-session-persistence",
                  "--json-schema", schema.read_text(encoding="utf-8")]
        if route.model:
            result += ["--model", route.model]
        if route.effort:
            result += ["--effort", route.effort]
        return result
    raise ContractError("unknown native runtime")


def _failure_messages(result: CommandResult) -> str:
    """Inspect failure envelopes, never scan source/tool/model text for errno words.

    Text is used only inside this classifier and is never returned or persisted.
    Unknown output remains a failed invocation; missing evidence is not success.
    """
    messages: list[str] = []

    def error_text(value: object) -> None:
        if type(value) is str:
            messages.append(value)
        elif type(value) is dict:
            for key in ("message", "code", "type"):
                field = value.get(key)
                if type(field) is str:
                    messages.append(field)
                elif key == "code" and type(field) is int:
                    messages.append(f"status code {field}")

    def envelope(row: object) -> None:
        if type(row) is not dict:
            return
        kind = row.get("type")
        if kind in ("error", "turn.failed"):
            error_text(row.get("error"))
            error_text(row.get("message"))
        elif kind == "result" and row.get("is_error") is True:
            error_text(row.get("error"))
            error_text(row.get("result"))
            errors = row.get("errors")
            if type(errors) is list:
                for error in errors:
                    error_text(error)
            if row.get("subtype") == "error_max_structured_output_retries":
                messages.append("error_max_structured_output_retries")
        elif kind is None and "error" in row:
            error_text(row["error"])

    output = result.stdout.decode("utf-8", "replace")
    try:
        parsed = parse_json(output)
        for row in parsed if type(parsed) is list else (parsed,):
            envelope(row)
    except ContractError:
        for line in jsonl_lines(output):
            try:
                envelope(parse_json(line))
            except ContractError:
                continue
    for line in result.stderr.decode("utf-8", "replace").split("\n"):
        line = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).strip()
        # Codex may continue after a PATH-alias warning containing EPERM. Such
        # a warning neither proves process launch failure nor explains exit 1.
        if re.match(r"(?:warn(?:ing)?\b|\d{4}-\d\d-\d\d[T ][^ ]+\s+WARN(?:ING)?\b)", line, re.IGNORECASE):
            continue
        if re.match(r"(?:error\b|fatal\b|sandbox-exec:|permission denied\b|operation not permitted\b)", line, re.IGNORECASE):
            messages.append(line)
        elif re.match(r"\d{4}-\d\d-\d\d[T ][^ ]+\s+ERROR\b", line):
            messages.append(line)
    return "\n".join(messages).lower()


def _failure_reason(result: CommandResult) -> str:
    data = _failure_messages(result)
    if "sandbox_apply" in data or "sandbox initialization" in data:
        return "sandbox-initialization"
    if any(s in data for s in ("policy denied", "permission denied", "operation not permitted", "safety check")):
        return "permission-unspecified"
    if any(s in data for s in ("quota", "rate limit", "rate_limit", "resource_exhausted", "session limit", "usage limit", "usage_limit")) or re.search(r"\b(?:http|(?:error )?code|status(?: code)?)\s*[:=]?\s*429\b", data):
        return "quota"
    if any(s in data for s in ("unauthorized", "not logged in", "authentication", "invalid_api_key")) or re.search(r"\b(?:http|(?:error )?code|status(?: code)?)\s*[:=]?\s*401\b", data):
        return "auth"
    if (any(s in data for s in ("model not found", "unsupported model", "model is not available", "model_not_found"))
            or re.search(r"\bmodel\b[^\n]{0,160}\b(?:not supported|does not exist|not available)\b", data)):
        return "model-unavailable"
    if any(s in data for s in ("connection refused", "failed to connect", "network is unreachable", "failed to lookup address")):
        return "network-connection"
    if "error_max_structured_output_retries" in data:
        return "structured-output-retries"
    if "not a valid json schema" in data:
        return "output-schema-rejected"
    return "unclassified"


def classify_failure(result: CommandResult) -> str:
    if result.status in ("unavailable", "timeout", "denied", "cleanup-unknown", "cancelled"):
        return result.status
    if result.status == "output-limit":
        return "invalid-output"
    reason = _failure_reason(result)
    if reason in ("permission-unspecified", "sandbox-initialization"):
        return "denied"
    if reason == "structured-output-retries":
        return "invalid-output"
    return reason if reason in ("quota", "auth", "model-unavailable") else "failed"


def process_observation(result: CommandResult) -> ProcessObservation:
    """Preserve original lifecycle facts with only allowlisted diagnostic values."""
    operations = []
    for item in result.detail.split(";"):
        operation, separator, code = item.partition(":")
        if (separator and operation in ("spawn", "selector-open", "observe", "signal-owned-group", "reap-owned-child")
                and code in set(errno.errorcode.values()) | {"UNKNOWN", "TIMEOUT"}):
            operations.append(item)
    statuses = ("completed", "failed", "unavailable", "timeout", "denied", "cleanup-unknown",
                "cancelled", "output-limit")
    return ProcessObservation(result.process_identity, result.status if result.status in statuses else "unknown",
                              result.root_reaped, result.cleanup_complete, ";".join(operations[:4]),
                              result.execution_status if result.execution_status in statuses else None,
                              result.exit_code)


def failure_reply(result: CommandResult, phase: str) -> Reply:
    """Return useful provenance without exporting raw stderr or auth output."""
    require(phase in ("native-auth", "native-run", "external-run", "external-diff", "external-sanitizer"),
            "unknown failure phase")
    status = classify_failure(result)
    if result.status in ("completed", "failed") and not result.has_exit_result and status != "denied":
        status = "cleanup-unknown"
    observation = process_observation(result)
    operations = observation.detail.split(";") if observation.detail else []
    started = ("false" if any(s.startswith("spawn:") for s in operations)
               else "true" if type(result.exit_code) is int else "unknown")
    lifecycle = result.status if result.status in ("completed", "failed", "unavailable", "timeout", "denied", "cleanup-unknown", "cancelled", "output-limit") else "unknown"
    exit_code = str(result.exit_code) if type(result.exit_code) is int else "unknown"
    detail = f"phase={phase};process={lifecycle};exit={exit_code};started={started};reason={_failure_reason(result)}"
    detail += (f";root_reaped={str(result.root_reaped).lower()}"
               f";cleanup_complete={str(result.cleanup_complete).lower()}")
    if result.execution_status in ("completed", "failed", "unavailable", "timeout", "denied",
                                   "cleanup-unknown", "cancelled", "output-limit"):
        detail += ";execution=" + result.execution_status
    if "reason=quota" in detail:
        from .quota_fallback import quota_class
        classification = quota_class(_failure_messages(result))
        if classification is not None:
            detail += ";quota_class=" + classification
    if operations:
        detail += ";os=" + ",".join(operations[:4])
    if b"could not create PATH aliases" in result.stderr:
        detail += ";warning=path-alias"
    generation_phase = phase in ('native-run', 'external-run')
    dispatched = (False if not generation_phase or started == 'false' else
                  True if started == 'true' or observation.identity is not None else None)
    evidence = None
    if phase == 'native-run' and status == 'timeout' and dispatched is True and type(result.root_reaped) is bool \
            and type(result.cleanup_complete) is bool:
        # A started child that ran out its time carries its own lifetime facts into a role queue, which
        # otherwise sees dispatch `unknown` and cannot tell this timeout from a lost attempt.
        from .role_queues import DispatchEvidence
        evidence = DispatchEvidence('started', root_reaped=result.root_reaped, cleanup_complete=result.cleanup_complete)
    return Reply(status, detail=detail, process_observation=observation, model_dispatched=dispatched,
                 queue_evidence=evidence)


# `codex login status` output when no login is stored; the whole output must match.
CODEX_LOGIN_ABSENT = re.compile(r"not logged in\.?", re.IGNORECASE)
CODEX_LOGIN_ABSENT_DETAIL = "subscription-login-absent"
# Codex JSONL record types that carry no model generation or tool effect.
CODEX_NON_GENERATING = frozenset({"thread.started", "turn.started", "error", "turn.failed"})
# Anchored Codex subscription-limit markers: an error code/type, or the CLI's
# usage-limit sentence at the start of an error message. These are assumed
# Codex CLI shapes, not live-qualified evidence or a documented contract.
CODEX_LIMIT_CODES = frozenset({"usage_limit_reached", "usage_limit_exceeded", "usage_not_included"})
CODEX_LIMIT_MESSAGE = re.compile(r"you(?:'|\u2019)?ve hit your usage limit\b", re.IGNORECASE)


def codex_failure_reported(stdout: bytes) -> bool:
    """Any parseable Codex `error` or `turn.failed` record: an answer, not a broken format."""
    for line in stdout.decode("utf-8", "replace").split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if type(row) is dict and row.get("type") in ("error", "turn.failed"):
            return True
    return False


def codex_login_absent(result: CommandResult) -> bool:
    """One whole output line says "Not logged in"; no line reports a login."""
    lines = [re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).strip()
             for line in (result.stdout + result.stderr).decode("utf-8", "replace").split("\n")]
    return (any(CODEX_LOGIN_ABSENT.fullmatch(line) for line in lines)
            and not any(re.search(r"\blogged in (?:using|as)\b", line, re.IGNORECASE) for line in lines))


def preflight_unavailable(auth: Reply) -> bool:
    """Proven pre-dispatch unavailability of a Codex reserve, and nothing else.

    Only the Codex login diagnostic ran (never a review command); it exited with
    a known code, its process group was fully retired, and its whole output
    positively reported that no login exists. A generic failure, an auth or
    policy refusal, a process-free settings/billing refusal, denial, timeout,
    cancellation or an unknown lifetime never qualifies. (A missing CLI is the
    other admitted case, proven by the resolver before any process starts.)
    """
    observed = auth.process_observation
    return (auth.status == "auth" and auth.detail == CODEX_LOGIN_ABSENT_DETAIL
            and auth.model_dispatched is False and observed is not None
            and observed.native_status in ("completed", "failed") and type(observed.exit_code) is int
            and observed.root_reaped is True and observed.cleanup_complete is True)


def _codex_limit_marker(row: dict) -> bool:
    for value in (row.get("error"), row):
        if type(value) is not dict:
            continue
        for key in ("code", "type"):
            field = value.get(key)
            if type(field) is str and field in CODEX_LIMIT_CODES:
                return True
        message = value.get("message")
        if type(message) is str and CODEX_LIMIT_MESSAGE.match(message.strip()):
            return True
    return False


def subscription_limit_evidence(route: Route, result: CommandResult, reply: Reply):
    """Typed proof that a Codex reserve refused on its subscription limit before generating.

    Requires the classified subscription quota (never a generic rate limit), a
    known exit, positive root reap and group retirement, and a JSONL stream
    whose every record is a non-generating lifecycle or error record.
    """
    from .quota_fallback import REASON, classify_detail
    from .role_queues import DispatchEvidence
    from .core import digest
    if (route.runtime != "codex" or route.billing != "subscription" or reply.status != "quota"
            or classify_detail(reply.detail) != REASON or not result.has_exit_result
            or result.root_reaped is not True or result.cleanup_complete is not True):
        return None
    try:
        records = [parse_json(line) for line in jsonl_lines(result.stdout.decode("utf-8"))]
    except (ContractError, UnicodeError):
        return None
    if not records or not all(type(row) is dict and row.get("type") in CODEX_NON_GENERATING for row in records):
        return None
    if not any(row["type"] in ("error", "turn.failed") and _codex_limit_marker(row) for row in records):
        return None
    return DispatchEvidence("started", refusal_reason=REASON, generation_started=False, tool_effects=False,
                            root_reaped=True, cleanup_complete=True,
                            proof_kind="provider-rejected-before-effects",
                            proof_sha256=digest({"route": route.id, "model": route.model, "reason": REASON,
                                                 "exit": result.exit_code,
                                                 "records": [row["type"] for row in records]}))


# Claude Code runs its small fast model for side work inside one turn (web
# search summaries, for example), so a valid Opus or Sonnet review can report
# a second, Haiku, modelUsage record. Only that family may appear as a helper.
CLAUDE_HELPER_MODEL = re.compile(r"claude-haiku-[0-9]+(?:-[0-9]+){0,3}")


def _contract_reason(exc: ContractError) -> str:
    """Name which envelope check failed; parse messages are fixed strings."""
    from .core import JSONParseError
    source = "json-" + exc.code if isinstance(exc, JSONParseError) else str(exc)
    slug = re.sub(r"[^a-z0-9]+", "-", source.lower()).strip("-")[:80]
    return f"contract={slug or 'unknown'};"


def native_usage(runtime: str, data: bytes) -> tuple[tuple[str, int], ...] | None:
    """Best-effort token and cost counts from a completed native envelope.

    Purely observational: it never raises and never changes the parsed review.
    Claude tokens are summed over every model in ``modelUsage`` when each record
    reports them, matching ``thinkingTokens`` and ``total_cost_usd``; otherwise the
    main-loop ``usage`` is used. Cache reads and writes count as input. Codex
    reports ``turn.completed.usage``.
    """
    def count(value) -> int | None:
        return value if type(value) is int and value >= 0 else None
    try:
        output = data.decode("utf-8")
        found: dict[str, int | None] = {}
        if runtime == "claude-code":
            row = json.loads(output)
            if type(row) is list and row:
                row = row[-1]
            usage = row.get("usage") if type(row) is dict else None
            if type(usage) is not dict:
                return None
            records = row.get("modelUsage")
            records = [r for r in records.values() if type(r) is dict] if type(records) is dict else []
            keys = ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens", "outputTokens")
            per_model = [[count(r.get(key)) for key in keys] for r in records]
            if per_model and all(None not in values for values in per_model):
                # Same whole-session scope as thinking tokens and total cost.
                fresh, read, written, output = (sum(column) for column in zip(*per_model))
                if len(records) > 1:
                    # Aggregated helpers cannot use one answering model's rate card.
                    found["usage_model_count"] = len(records)
            else:
                # Main loop only; a missing cache field stays unreported, not zero.
                fresh, read, written, output = (count(usage.get(key)) for key in (
                    "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"))
            found["input_tokens"] = (None if None in (fresh, read, written)
                                     else fresh + read + written)
            found["cached_input_tokens"] = read
            found["output_tokens"] = output
            thinking = [count(r.get("thinkingTokens")) for r in records]
            if thinking and None not in thinking:
                found["reasoning_tokens"] = sum(thinking)
            cost = row.get("total_cost_usd")
            if not (type(cost) in (int, float) and cost >= 0):
                parts = [r.get("costUSD") for r in records]
                cost = (sum(parts) if parts and all(type(p) in (int, float) and p >= 0 for p in parts)
                        else None)
            if cost is not None:
                # Telemetry stores an integer microdollar count and rejects anything above 10**12.
                found["cost_microusd"] = min(10**12, round(cost * 1_000_000))
        elif runtime == "codex":
            usage = None
            for line in jsonl_lines(output):
                event = json.loads(line)
                if type(event) is dict and event.get("type") == "turn.completed":
                    usage = event.get("usage")
            if type(usage) is not dict:
                return None
            found["input_tokens"] = count(usage.get("input_tokens"))
            found["cached_input_tokens"] = count(usage.get("cached_input_tokens"))
            found["output_tokens"] = count(usage.get("output_tokens"))
            found["reasoning_tokens"] = count(usage.get("reasoning_output_tokens"))
        else:
            return None
        rows = tuple(sorted((k, v) for k, v in found.items() if v is not None))
        return rows or None
    except Exception:  # observational only; a bad envelope is reported by the parser
        return None


def parse_native(runtime: str, data: bytes, route: Route | None = None) -> tuple[str, str | None]:
    response, actual, _helpers = parse_native_identity(runtime, data, route)
    return response, actual


def parse_native_identity(runtime: str, data: bytes,
                          route: Route | None = None) -> tuple[str, str | None, tuple[str, ...]]:
    """Return the answer, the answering model and any Claude helper models.

    Several Claude modelUsage records are accepted only with the requested
    route: exactly one record must match it, and every other record must be a
    Haiku helper. Another reviewer family (a fallback or substitution) or two
    matching records stay ambiguous and fail closed.
    """
    try:
        output = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContractError("non-UTF-8 provider output") from exc
    if runtime == "codex":
        message = None
        actual_model = None
        completed = False
        failed = False
        for line in jsonl_lines(output):
            row = parse_transport_json(line)
            require(type(row) is dict, "invalid Codex event")
            require(not completed, "unexpected event after Codex terminal result")
            kind = row.get("type")
            if kind == "thread.started" and type(row.get("model")) is str:
                actual_model = row["model"]
            if kind in ("item.started", "item.updated", "item.completed"):
                item = row.get("item")
                if type(item) is dict:
                    if item.get("type") in ("command_execution", "mcp_tool_call", "web_search", "file_change"):
                        # Structured-output progress can look like a valid review.
                        # Evidence collected afterward needs a subsequent final
                        # agent answer; never adopt the earlier progress object.
                        message = None
                    elif kind == "item.completed" and item.get("type") == "agent_message":
                        require(type(item.get("text")) is str, "agent message has no text")
                        message = item["text"]
            elif kind == "turn.completed":
                completed = True
            elif kind in ("turn.failed", "error"):
                failed = True
        require(completed and not failed and message is not None, "Codex turn did not complete")
        return message, actual_model, ()
    if runtime == "claude-code":
        row = parse_json(output)
        if type(row) is list:
            # Restricted/safe-mode JSON can contain the complete SDK message
            # batch. Progress or tool output never substitutes for its one
            # final result; malformed, unknown and trailing records fail closed.
            require(bool(row) and all(type(item) is dict for item in row), "invalid Claude message batch")
            require(all(item.get("type") in ("system", "assistant", "user", "rate_limit_event")
                        for item in row[:-1]), "unexpected Claude batch record")
            row = row[-1]
        require(type(row) is dict and row.get("type") == "result", "invalid Claude envelope")
        require(row.get("is_error") is False and row.get("subtype", "success") == "success",
                "Claude did not succeed")
        require(type(row.get("structured_output")) is dict, "Claude structured output missing or invalid")
        actual = row.get("model")
        require(actual is None or type(actual) is str, "invalid model identity")
        helpers: tuple[str, ...] = ()
        if "modelUsage" in row:
            usage = row["modelUsage"]
            require(type(usage) is dict, "invalid Claude model usage")
            for resolved, statistics in usage.items():
                require(type(resolved) is str and resolved.strip() and len(resolved) <= 160
                        and type(statistics) is dict, "invalid Claude model usage")
            if len(usage) == 1:
                resolved = next(iter(usage))
            elif usage:
                require(route is not None and route.runtime == "claude-code",
                        "ambiguous Claude model identity")
                answering = [name for name in usage if route.matches_model(name)]
                require(len(answering) == 1, "ambiguous Claude model identity")
                resolved = answering[0]
                helpers = tuple(sorted(name for name in usage if name != resolved))
                require(all(CLAUDE_HELPER_MODEL.fullmatch(name) for name in helpers),
                        "ambiguous Claude model identity")
                # A name match alone cannot show which model wrote the answer.
                # The envelope's top-level usage counts only the main loop, so
                # exactly the requested record must carry those token counts.
                main_loop = row.get("usage")
                require(type(main_loop) is dict, "unbound Claude helper usage")
                tokens = (main_loop.get("input_tokens"), main_loop.get("output_tokens"))
                require(all(type(value) is int and value >= 0 for value in tokens),
                        "unbound Claude helper usage")
                bound = [name for name, statistics in usage.items()
                         if (statistics.get("inputTokens"), statistics.get("outputTokens")) == tokens]
                require(bound == [resolved], "unbound Claude helper usage")
            if usage:
                require(actual is None or actual == resolved, "conflicting Claude model identity")
                actual = resolved
        return json.dumps(row["structured_output"]), actual, helpers
    raise ContractError("unknown native output format")


class NativeAdapter:
    def __init__(self, runtime: str, *, process: Process | None = None,
                 resolver: Callable[[str], str | None] = executable, ordinary: bool = False,
                 required_marker=NESTED_REVIEW_MARKER, idle_seconds: int = DEFAULT_IDLE_SECONDS):
        require(runtime in ("codex", "claude-code"), "unknown native runtime")
        require(type(idle_seconds) is int and 0 < idle_seconds <= 86400, "invalid idle window")
        require(required_marker == NESTED_REVIEW_MARKER or runtime == 'codex'
                and required_marker == HEADLESS_WORKER_MARKER, 'unsupported native marker')
        require(required_marker != HEADLESS_WORKER_MARKER or ordinary,
                'worker preflight requires ordinary settings')
        self.runtime = runtime
        self.idle_seconds = idle_seconds
        # The worker alternative qualifies auth/settings only. Review generation
        # must retain its own nested-review marker and command contract.
        self.required_marker = required_marker
        # True only for the runtime explicitly selected with --native-runtime.
        self.ordinary = ordinary
        self.process = process or Process()
        self.resolver = resolver
        self._auth_stop: Reply | None = None
        self._auth_lock = threading.RLock()
        self.preflight_observation: Reply | None = None

    def capability(self, route: Route) -> Capability:
        if not self.resolver(route.runtime):
            return Capability("unavailable", "native-cli-not-found")
        return Capability("unknown", "cli-present-auth-model-and-quota-not-yet-proven")

    def preflight(self, route: Route, task: Task, deadline: float) -> Capability:
        """Explicit run only: auth metadata, not an inference/model call."""
        require(route.runtime == self.runtime, "adapter/runtime mismatch")
        if self._auth_stop is not None:
            self.preflight_observation = self._auth_stop
            return Capability('unavailable', f'native-preflight:{self._auth_stop.status}:{self._auth_stop.detail}')
        self.preflight_observation = None
        binary = self.resolver(route.runtime)
        if binary is None:
            return Capability("unavailable", "native-cli-not-found")
        auth = self._auth(binary, task, deadline)
        if auth.status != "completed":
            return Capability("unavailable", f"native-preflight:{auth.status}:{auth.detail}")
        return Capability("available", "subscription-auth-confirmed-model-and-quota-unknown")

    def _auth(self, binary: str, task: Task, deadline: float,
              env: dict[str, str] | None = None, budget: float | None = None) -> Reply:
        with self._auth_lock:
            if self._auth_stop is not None:
                return self._auth_stop
            if budget is not None:
                # Parallel lanes wait for this lock; their auth budget starts when they hold it.
                deadline = min(deadline, time.monotonic() + budget)
            try:
                reply = self._auth_once(binary, task, deadline, env)
            except Exception:
                reply = Reply('outcome-unknown', detail='native-auth-observation-unknown', model_dispatched=False)
            if reply.status != 'completed':
                self._auth_stop = reply
            self.preflight_observation = reply
            return reply

    def _auth_once(self, binary: str, task: Task, deadline: float,
                   env: dict[str, str] | None = None) -> Reply:
        # A billing label is not proof of billing. Use the native diagnostic,
        # discard its potentially identifying output, and do not read auth files.
        if self.runtime == "codex":
            # A caller-shell OpenAI key never reaches the child: the launch
            # environment is the allowlist below, so it cannot select billing.
            # The stored login, config selectors and the launch env still can.
            argv = [binary, "login", "status"]
        else:
            # The subscription OAuth env token is omitted from the launch
            # allowlist; it does not override the stored login in this child.
            if any(key != "CLAUDE_CODE_OAUTH_TOKEN" and claude_billing_selector(key, os.environ[key])
                   and not claude_parent_selector_tolerated(key, os.environ[key])
                   for key in os.environ):
                return Reply("auth", detail="api-billing-excluded-from-subscription-route", model_dispatched=False)
            argv = [binary, "auth", "status"]
        child_env = native_environment(self.runtime) if env is None else env
        if self.runtime == "codex" and any(key in child_env for key in CODEX_API_KEY_SELECTORS):
            return Reply("auth", detail="api-key-excluded-from-subscription-route", model_dispatched=False)
        if self.runtime == "claude-code":
            settings_status = claude_settings_subscription_status(task.targets[0].repo, child_env)
        else:
            # The isolated launch ignores user config, so only the ordinary
            # contract needs its billing and marker selectors qualified.
            settings_status = (codex_config_subscription_status(task.targets[0].repo, child_env,
                                                               required_marker=self.required_marker)
                               if self.ordinary else None)
        if settings_status:
            return Reply("unavailable" if settings_status in (NESTED_MARKER_FILTERED, 'required-native-marker-filtered') else "auth",
                         detail=settings_status, model_dispatched=False)
        result = self.process.run(argv, cwd=task.targets[0].repo, data=b"", deadline=deadline,
                                  env=child_env)
        if self.runtime == "codex" and result.has_exit_result and codex_login_absent(result):
            # The login diagnostic exited with a known code, was fully retired
            # and positively reported no login: no review command was issued.
            return Reply("auth", detail=CODEX_LOGIN_ABSENT_DETAIL, model_dispatched=False,
                         process_observation=process_observation(result))
        if result.status != "completed" or not result.has_exit_result:
            return failure_reply(result, "native-auth")
        if self.runtime == "codex":
            status = (result.stdout + result.stderr).decode("utf-8", "replace").strip().lower()
            confirmed = "logged in using chatgpt" in status and "api key" not in status
        else:
            try:
                row = parse_json(result.stdout.decode("utf-8"))
            except (ContractError, UnicodeError):
                return Reply("auth", detail="native-auth-response-invalid", model_dispatched=False,
                             process_observation=process_observation(result))
            methods = ("claude.ai", "oauth_token") if claude_cloud_container() else ("claude.ai",)
            confirmed = (type(row) is dict and row.get("loggedIn") is True
                         and row.get("authMethod") in methods
                         and row.get("apiProvider") == "firstParty")
        if not confirmed:
            return Reply('auth', detail='subscription-auth-not-confirmed', model_dispatched=False,
                         process_observation=process_observation(result))
        # Successful native first-party OAuth confirmation above is required.
        # Native policy/settings remain effective; Critic adds no Git/helper,
        # platform or personal-tier restrictions to the owner's trusted CLI.
        return Reply('completed', process_observation=process_observation(result), model_dispatched=False)

    def invoke(self, route: Route, prompt: str, task: Task, deadline: float) -> Reply:
        return self._invoke(route, prompt, task, deadline, correction=False)

    def invoke_correction(self, route: Route, prompt: str, task: Task, deadline: float) -> Reply:
        """Use the same native trust/billing boundary with the correction schema."""
        return self._invoke(route, prompt, task, deadline, correction=True)

    def invoke_verification(self, route: Route, prompt: str, task: Task, deadline: float) -> Reply:
        """Same native boundary with the advisory finding-verification schema."""
        return self._invoke(route, prompt, task, deadline, correction=False, output="verification")

    def invoke_before_tail(self, route: Route, prompt: str, task: Task, deadline: float) -> Reply:
        """Queue-consumer entry for a Codex reserve that a Claude tail follows.

        Identical to invoke(), plus typed evidence for the only two transitions
        that may hand the frozen task to the tail: proven pre-dispatch
        unavailability and a subscription-limit refusal before any generation.
        """
        return self._invoke(route, prompt, task, deadline, correction=False, before_tail=True)

    def invoke_verification_before_tail(self, route: Route, prompt: str, task: Task, deadline: float) -> Reply:
        return self._invoke(route, prompt, task, deadline, correction=False, output="verification",
                            before_tail=True)

    def _invoke(self, route: Route, prompt: str, task: Task, deadline: float, *, correction: bool,
                output: str | None = None, before_tail: bool = False) -> Reply:
        from .role_queues import DispatchEvidence, sender_unavailable
        require(self.required_marker == NESTED_REVIEW_MARKER, 'worker marker adapter is preflight-only')
        require(route.runtime == self.runtime, "adapter/runtime mismatch")
        require(not before_tail or self.runtime == "codex", "only a Codex reserve precedes a Claude tail")
        binary = self.resolver(route.runtime)
        if binary is None:
            return Reply("unavailable", detail="native-cli-not-found", queue_evidence=sender_unavailable(route),
                         model_dispatched=False)
        env = native_environment(self.runtime)
        auth = self._auth(binary, task, deadline, env, budget=8)
        if auth.status != "completed":
            if before_tail and preflight_unavailable(auth):
                # The subscription login was not confirmed and no review
                # command was issued: this reserve is unavailable, not refused.
                return replace(auth, status="unavailable", detail="native-preflight-unavailable;" + auth.detail[:3900],
                               queue_evidence=sender_unavailable(route, "model-unavailable"))
            return auth
        # Codex streams JSONL events, so its output is a heartbeat: a silent child is a hang
        # and is stopped after the idle window, while a chatty one may run until the ceiling.
        # Claude emits one envelope at the end, so it has no heartbeat and keeps the ceiling only.
        lease = IdleLease(self.idle_seconds) if self.runtime == "codex" else None
        watchdog = {} if lease is None else {"deadline_provider": lease.deadline, "on_output": lease.output}
        started = time.monotonic()
        result = self.process.run(command(route, binary, task, ordinary=self.ordinary, correction=correction, output=output),
                                  cwd=task.targets[0].repo,
                                  data=prompt.encode("utf-8"), deadline=deadline, env=env, **watchdog)
        if result.status != "completed" or not result.has_exit_result:
            reply = failure_reply(result, "native-run")
            if lease is not None and result.status == "timeout":
                # Tell a hang from a slow run: the idle lease or the per-role ceiling ended it.
                cause = (f"no-activity-{self.idle_seconds}s" if lease.idle_ended(deadline)
                         else f"ceiling-{max(0, round(deadline - started))}s")
                reply = replace(reply, detail=(reply.detail + ";liveness=" + cause)[:4096])
            if before_tail:
                evidence = subscription_limit_evidence(route, result, reply)
                if evidence is not None:
                    return replace(reply, queue_evidence=evidence)
            return reply
        diagnostic = native_envelope_diagnostic(route.runtime, result.stdout)
        try:
            response, actual, helpers = parse_native_identity(route.runtime, result.stdout, route)
        except ContractError as exc:
            # Before a Claude tail, a cleanly retired malformed envelope carries
            # its lifetime facts so the #146 malformed-answer rule can advance.
            evidence = (DispatchEvidence('started', root_reaped=True, cleanup_complete=True)
                        if before_tail and result.root_reaped is True and result.cleanup_complete is True
                        and not codex_failure_reported(result.stdout) else None)
            return Reply("invalid-output", detail="native-turn-envelope-invalid;"
                         + _contract_reason(exc) + diagnostic, process_observation=process_observation(result),
                         model_dispatched=True, usage=native_usage(route.runtime, result.stdout),
                         queue_evidence=evidence)
        if helpers:
            diagnostic += ";helper_models=" + ",".join(helpers)
        return Reply("completed", response, actual, detail=diagnostic,
                     queue_evidence=DispatchEvidence('started', root_reaped=result.root_reaped,
                                                     cleanup_complete=result.cleanup_complete),
                     process_observation=process_observation(result), model_dispatched=True,
                     usage=native_usage(route.runtime, result.stdout))
