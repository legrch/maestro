"""One explicitly admitted Claude owner with one synchronous response-only Agent.

This is a transport primitive, not a queue selector or an admission authority.
The caller supplies an exact request and one issuance callback. There is no
retry, session persistence, nested CLI or recovery from stored receipts. Actual
host/toolset qualification remains separate from these source invariants.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import sys
import tempfile
import time

from .claude_agent_stream import AgentStreamError, AgentStreamParser
from .process import Process


@dataclass(frozen=True)
class Request:
    cwd: str
    packet: str
    owner_model: str
    child_model: str
    owner_effort: str
    child_effort: str | None
    deadline: float


@dataclass(frozen=True)
class Result:
    status: str
    issued: bool | None
    root_reaped: bool = False
    cleanup_complete: bool = False
    report: str | None = None
    observed_model: str | None = None
    agent_id: str | None = None
    report_source: str | None = None
    handback_disposition: str | None = None
    handback_warning: str | None = None
    reason: str | None = None
    retained_state: str | None = None
    diagnostics: dict = field(default_factory=dict)
    # No source result can establish host qualification by itself.
    live_qualified: bool = False


def run(request: Request, *, executable: str, env: dict[str, str], before_issue,
        process: Process | None = None, hook_endpoint: str | None = None,
        session_id: str | None = None) -> Result:
    """Caller must complete subscription/startup qualification before admission.

    A positive result attests a correlated response-only handback plus cleanup of
    our owned CLI group. It does not by itself prove the native Agent cannot
    outlive that group, remote-generation termination, or general host support.
    """
    pin = r'claude-(?:opus|sonnet|haiku)-[0-9][a-z0-9.-]{0,48}'
    efforts = ('low', 'medium', 'high', 'xhigh', 'max')
    if (not isinstance(request, Request) or not callable(before_issue)
            or not all(isinstance(v, str) and re.fullmatch(pin, v)
                       for v in (request.owner_model, request.child_model))
            or request.owner_effort not in efforts
            or request.child_effort not in (None, *efforts)
            or not isinstance(request.packet, str) or not request.packet.strip()
            or len(request.packet.encode('utf-8')) > 64 * 1024
            or not isinstance(request.cwd, str) or not os.path.isabs(request.cwd) or not os.path.isdir(request.cwd)
            or not isinstance(executable, str) or not os.path.isabs(executable)
            or type(request.deadline) not in (int, float) or not math.isfinite(request.deadline)
            or os.environ.get('CLAUDECODE') or os.environ.get('CRITIC_NATIVE_REVIEWER')):
        return Result('unissued', False, reason='invalid-or-nested-request')
    if time.monotonic() >= request.deadline:
        return Result('unissued', False, reason='deadline-before-issue')
    directory = Path(tempfile.mkdtemp(prefix='spine-claude-packet-'))
    marker = directory / 'marker'
    marker.mkdir(mode=0o700)
    issued = False
    clean = False
    try:
        digest = hashlib.sha256(request.packet.encode('utf-8')).hexdigest()
        child_type = 'spine-packet-' + digest[:12]
        guard = shlex.join([sys.executable, str(Path(__file__).with_name('claude_packet_guard.py')),
                            child_type, request.child_model, digest, str(marker), '--background-disabled'])
        settings = {'hooks': {'PreToolUse': [{'matcher': '*', 'hooks': [
            {'type': 'command', 'command': guard, 'onFailure': 'block'}]}]}}
        if hook_endpoint is not None:
            # The native hook frontend observes the current invocation only;
            # it cannot replace or weaken the existing packet guard.
            from .claude_hook_transport import endpoint
            endpoint(hook_endpoint)
            observer = shlex.join([sys.executable, str(Path(__file__).parents[1] / 'claude-hook.py'), hook_endpoint])
            for kind in ('PreToolUse', 'PostToolUse'):
                settings['hooks'].setdefault(kind, []).append({'matcher':'*', 'hooks':[
                    {'type':'command', 'command':observer, 'onFailure':'block'}]})
        definition = {'description': 'One bounded response-only packet',
                      'prompt': 'Answer only the assigned packet. Do not delegate or use tools.',
                      'tools': [], 'model': request.child_model}
        if request.child_effort is not None:
            definition['effort'] = request.child_effort
        argv = [executable, '--print', '--output-format', 'stream-json', '--verbose',
                '--forward-subagent-text', '--include-hook-events', '--no-session-persistence',
                '--permission-mode', 'auto', '--model', request.owner_model,
                '--effort', request.owner_effort, '--tools', 'Agent',
                '--strict-mcp-config', '--mcp-config', '{"mcpServers":{}}',
                '--agents', json.dumps({child_type: definition}), '--settings', json.dumps(settings)]
        if session_id is not None:
            if not isinstance(session_id, str) or re.fullmatch(
                    r'[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}', session_id) is None:
                return Result('unissued', False, reason='invalid-native-session-id')
            argv += ['--session-id', session_id]
        # This switch removes run_in_background from the native tool schema:
        # https://code.claude.com/docs/en/env-vars
        prompt = (f'Call Agent exactly once, synchronously, with subagent_type {child_type}, '
                  f'no model override and this exact prompt. Background execution is disabled. '
                  f'Do not call any other tool.\n'
                  + request.packet).encode('utf-8')
        if time.monotonic() >= request.deadline:
            return Result('unissued', False, reason='deadline-before-issue')
        try:
            permitted = before_issue()
        except Exception:
            return Result('unknown', None, reason='issuance-outcome-unknown')
        if permitted is not True:
            return Result('unissued', False, reason='admission-not-confirmed')
        # Mark before calling the runner: an exception cannot prove no dispatch.
        issued = True
        try:
            completed = (process or Process()).run(argv, cwd=request.cwd, data=prompt,
                deadline=request.deadline, env={**env, 'CLAUDE_CODE_DISABLE_BACKGROUND_TASKS':'1'})
        except Exception:
            return Result('unknown', True, reason='process-observation-unknown', retained_state=str(directory))
        clean = completed.root_reaped is True and completed.cleanup_complete is True
        facts = dict(issued=True, root_reaped=completed.root_reaped is True, cleanup_complete=clean)
        if not clean:
            return Result('unknown', **facts, reason='cleanup-unproven', retained_state=str(directory))
        if completed.status != 'completed' or completed.exit_code != 0:
            return Result(completed.status, **facts, reason='owner-did-not-complete')
        parser = AgentStreamParser(expected_agent_type=child_type,
            expected_prompt_sha256=digest, expected_resolved_model=request.child_model,
            packet_only=True, report_channel=True,
            expected_owner_model=request.owner_model)
        try:
            # Inspect bounded stream metadata even when the hook never admitted
            # a call; a missing marker must not erase the diagnostic evidence.
            parser.feed(completed.stdout)
            try:
                info = (marker / 'agent-issued').lstat()
            except OSError as error:
                raise AgentStreamError('issuance-marker-unproven') from error
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_nlink != 1 or info.st_mode & 0o077 or info.st_size != 0):
                raise AgentStreamError('issuance-marker-unproven')
            parsed = parser.finish()
        except AgentStreamError as error:
            # Parser errors are fixed codes; never native output or packet text.
            return Result('invalid-output', **facts, reason='packet-evidence:' + str(error),
                          diagnostics=parser.diagnostics())
        except (OSError, ValueError):
            return Result('invalid-output', **facts, reason='packet-evidence-unproven')
        return Result('completed', **facts, report=parsed['report'],
                      observed_model=request.child_model, agent_id=parsed['agent_id'],
                      report_source=parsed['report_source'],
                      handback_disposition=parsed['handback_disposition'],
                      handback_warning=parsed['handback_warning'], diagnostics=parser.diagnostics())
    finally:
        if not issued or clean:
            shutil.rmtree(directory)
