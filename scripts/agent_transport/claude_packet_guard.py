#!/usr/bin/env python3
"""Fail-closed PreToolUse filter for a parent-controlled packet invocation.

Arguments: exact child type, exact definition model, lowercase SHA-256 of the
UTF-8 task prompt, and a private empty directory for the single-call marker.
An optional --require-synchronous argument requires explicit foreground input.
--background-disabled instead requires the host environment switch that removes
that input parameter. Legacy callers retain their omitted-field interpretation.
The Agent invocation must omit its model override so the definition's concrete
pin is used. The parent must bind the definition, supply immutable shell-safe
argv and install a synchronous catch-all hook with onFailure:block. This filter
does not qualify the host, model, or native process lifetime.
"""

import hashlib
import json
import os
import re
import stat
import sys

MAX_INPUT = 1024 * 1024
PIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def claim_once(directory):
    """Atomically admit at most one Agent invocation in the owner's private dir."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(directory, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return False
        try:
            marker = os.open("agent-issued", os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                             getattr(os, "O_NOFOLLOW", 0), 0o600, dir_fd=descriptor)
        except FileExistsError:
            return False
        os.close(marker)
        return True
    finally:
        os.close(descriptor)


def record_denied_read(event, child_type, directory):
    """Record only bounded identifiers; never persist tool inputs or contents."""
    agent, tool = event.get("agent_id"), event.get("tool_use_id")
    if not (event.get("agent_type") == child_type and type(agent) is str and PIN.fullmatch(agent)
            and type(tool) is str and PIN.fullmatch(tool)):
        return
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) |
                         getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return
        try:
            marker = os.open("denied-read", os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                             getattr(os, "O_NOFOLLOW", 0), 0o600, dir_fd=descriptor)
        except FileExistsError:
            return
        with os.fdopen(marker, "w", encoding="utf-8") as stream:
            json.dump({"agent_id": agent, "tool_use_id": tool}, stream, separators=(",", ":"))
            stream.write("\n")
    finally:
        os.close(descriptor)


def allowed(event, child_type, model, digest, directory, require_synchronous=False,
            background_disabled=False):
    if background_disabled and os.environ.get('CLAUDE_CODE_DISABLE_BACKGROUND_TASKS') != '1':
        return False
    if not isinstance(event, dict) or event.get("hook_event_name") != "PreToolUse":
        return False
    data = event.get("tool_input")
    if not isinstance(data, dict):
        return False
    if event.get("tool_name") == "Agent":
        if "agent_id" in event or "agent_type" in event:
            return False
        if not set(data) <= {"prompt", "description", "subagent_type", "model", "run_in_background"}:
            return False
        if "description" in data and not isinstance(data["description"], str):
            return False
        if "run_in_background" in data and data["run_in_background"] is not False:
            return False
        if require_synchronous and data.get('run_in_background') is not False:
            return False
        prompt = data.get("prompt")
        # Agent tool invocations support family aliases only; a per-call alias
        # would override the exact model ID in the agent definition.
        matched = (data.get("subagent_type") == child_type and "model" not in data
                and isinstance(prompt, str)
                and hashlib.sha256(prompt.encode("utf-8")).hexdigest() == digest)
        return matched and claim_once(directory)
    if event.get("tool_name") == "SubagentHandback":
        return (isinstance(event.get("agent_id"), str) and bool(event["agent_id"].strip())
                and event.get("agent_type") == child_type
                and set(data) == {"message"} and isinstance(data["message"], str))
    if event.get("tool_name") == "Read":
        record_denied_read(event, child_type, directory)
    return False


def main():
    decision = "deny"
    try:
        strict = len(sys.argv) == 6 and sys.argv[5] == '--require-synchronous'
        disabled = len(sys.argv) == 6 and sys.argv[5] == '--background-disabled'
        if (len(sys.argv) != 5 and not (strict or disabled) or not PIN.fullmatch(sys.argv[1])
                or not PIN.fullmatch(sys.argv[2]) or not DIGEST.fullmatch(sys.argv[3])):
            raise ValueError("invalid pins")
        raw = sys.stdin.buffer.read(MAX_INPUT + 1)
        if len(raw) > MAX_INPUT:
            raise ValueError("oversized input")
        event = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError("constant")))
        if allowed(event, *sys.argv[1:5], require_synchronous=strict, background_disabled=disabled):
            decision = "allow"
    except (ValueError, UnicodeError, RecursionError, OSError):
        pass
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                             "permissionDecision": decision}}))


if __name__ == "__main__":
    main()
