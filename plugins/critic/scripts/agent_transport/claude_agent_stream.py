"""Offline, fail-closed parser for ONE synchronous Agent/Task stream-json packet.

No I/O, provider execution, activation, or native lifecycle authority lives here.
Call feed() with stdout bytes and finish() only at EOF; no report is exposed early.
The caller must independently establish native retirement and process cleanup.

Contracts: https://code.claude.com/docs/en/headless#follow-subagent-messages
and https://code.claude.com/docs/en/hooks#agent . The latter documents the Agent
response, not its stream envelope. The tool_use_result envelope, optional task
telemetry/agentId linkage, and supported ordering remain PROVISIONAL until an
exact installed Claude Code version is live-qualified. Fixtures are not proof.
"""

import json
import hashlib
import math
import re


class AgentStreamError(ValueError):
    """Invalid or incomplete evidence. Messages deliberately omit input payloads."""


def _require(condition, code):
    if not condition:
        raise AgentStreamError(code)


def _identifier(value):
    return isinstance(value, str) and bool(value.strip())


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate-json-key")
        result[key] = value
    return result


def _constant(_):
    raise AgentStreamError("nonfinite-json-number")


def _decode(line):
    try:
        text = line.decode("utf-8", errors="strict")
        # Bound nesting BEFORE json.loads, including ignored telemetry. Brackets
        # inside quoted strings do not count; malformed escapes fail in loads.
        depth, quoted, escaped = 0, False, False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
                _require(depth <= 64, "json-depth-limit")
            elif char in "]}":
                depth -= 1
        event = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_constant)
        pending = [event]
        while pending:
            value = pending.pop()
            if isinstance(value, str):
                value.encode("utf-8", errors="strict")  # Reject escaped lone surrogates too.
            elif isinstance(value, float):
                _require(math.isfinite(value), "nonfinite-json-number")
            elif isinstance(value, dict):
                pending.extend(value.keys())
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
        _require(isinstance(event, dict), "event-not-object")
        return event
    except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        if isinstance(exc, AgentStreamError):
            raise
        raise AgentStreamError("invalid-json-or-utf8") from None


class AgentStreamParser:
    """Bounded NDJSON accumulator. Errors are sticky; finish is single-use.

    Missing task_started telemetry is allowed: the parent tool_use is mandatory.
    Unknown child scopes, nested agents, replayed IDs, and ambiguous structured
    result ownership are rejected. Limits cover ignored events as well as reports.
    A final newline is required, even after syntactically valid JSON, to make the
    transport framing contract explicit. No stdout/session files are read here.
    """

    def __init__(self, *, requested_model=None, expected_agent_type=None,
                 expected_prompt_sha256=None, expected_resolved_model=None,
                 packet_only=False, expected_owner_model=None, report_channel=False,
                 require_explicit_foreground=False,
                 max_bytes=2 * 1024 * 1024,
                 max_events=10000, max_line_bytes=256 * 1024):
        _require(requested_model is None or _identifier(requested_model), "invalid-requested-model")
        _require(expected_agent_type is None or _identifier(expected_agent_type), "invalid-agent-type-pin")
        _require(expected_prompt_sha256 is None or (type(expected_prompt_sha256) is str and
                 re.fullmatch(r"[0-9a-f]{64}", expected_prompt_sha256) is not None), "invalid-prompt-pin")
        _require(expected_resolved_model is None or _identifier(expected_resolved_model), "invalid-resolved-model-pin")
        _require(type(packet_only) is bool, "invalid-packet-mode")
        _require(type(report_channel) is bool and (not report_channel or packet_only), 'invalid-report-channel-mode')
        _require(type(require_explicit_foreground) is bool, 'invalid-foreground-mode')
        _require(expected_owner_model is None or _identifier(expected_owner_model), "invalid-owner-model-pin")
        _require(all(type(n) is int and n > 0 for n in
                     (max_bytes, max_events, max_line_bytes)), "invalid-limits")
        self.requested_model = requested_model
        self.expected_agent_type = expected_agent_type
        self.expected_prompt_sha256 = expected_prompt_sha256
        self.expected_resolved_model = expected_resolved_model
        self.packet_only = packet_only
        self.report_channel = report_channel
        self.require_explicit_foreground = require_explicit_foreground
        self._last_tool = None
        self._event_type = 'none'
        self._reported_tool_count = None
        self.expected_owner_model = expected_owner_model
        self._owner_models = set()
        self.max_bytes, self.max_events, self.max_line_bytes = max_bytes, max_events, max_line_bytes
        self.bytes_seen = self.events_seen = 0
        self._buffer = bytearray()
        self._failed = self._finished = self._terminal = False
        self._tools, self._results, self._tasks, self._uuids = {}, set(), {}, set()
        self._agent = self._handback = self._agent_task = None
        self._report_calls = {}
        self._delivered_report = None
        self._task_handback = None
        self._child_models = []
        self._owner_session = None
        self._child_agent_ids = set()
        self._raw_message = None
        self._raw_blocks = {}
        self._raw_indices, self._raw_tools = set(), set()

    def feed(self, chunk):
        try:
            _require(not self._failed and not self._finished, "parser-closed")
            _require(type(chunk) is bytes, "bytes-required")
            self.bytes_seen += len(chunk)
            _require(self.bytes_seen <= self.max_bytes, "stream-byte-limit")
            # Append only one bounded line at a time, even for a large chunk.
            offset = 0
            while offset < len(chunk):
                end = chunk.find(b"\n", offset)
                stop = len(chunk) if end < 0 else end
                _require(len(self._buffer) + stop - offset <= self.max_line_bytes,
                         "line-byte-limit")
                self._buffer.extend(chunk[offset:stop])
                if end < 0:
                    break
                self.events_seen += 1
                _require(self.events_seen <= self.max_events, "event-limit")
                self._event(_decode(self._buffer))
                self._buffer.clear()
                offset = end + 1
        except AgentStreamError:
            self._failed = True
            raise

    def _scope(self, event):
        scope = event.get("parent_tool_use_id")
        if scope is not None:
            _require(_identifier(scope) and self._agent is not None
                     and scope == self._agent["id"] and self._handback is None,
                     "unbound-or-late-child")
        return scope

    def _event(self, event):
        _require(not self._terminal, "event-after-final-result")
        kind = event.get("type")
        _require(_identifier(kind), "missing-event-type")
        self._event_type = kind if kind in ('assistant','user','system','result','stream_event') else 'other'
        if "session_id" in event:
            session_id = event["session_id"]
            _require(_identifier(session_id), "invalid-session-id")
            _require(self._owner_session is None or self._owner_session == session_id,
                     "owner-session-mismatch")
            self._owner_session = session_id
        if "uuid" in event:
            uuid = event["uuid"]
            _require(_identifier(uuid) and uuid not in self._uuids, "duplicate-or-invalid-event-id")
            self._uuids.add(uuid)
        _require(not event.get("error") and not event.get("errors"), "event-error")
        _require(event.get("is_error", False) is False, "event-error")
        _require(event.get("isReplay", False) is False, "replayed-event")
        scope = self._scope(event)
        if scope is None and kind == 'system' and event.get('subtype') == 'init' and event.get('model'):
            _require(_identifier(event['model']), 'invalid-owner-model')
            self._owner_models.add(event['model'])
        if scope is not None and "agent_id" in event:
            _require(_identifier(event["agent_id"]), "invalid-child-agent-id")
            self._child_agent_ids.add(event["agent_id"])
        if kind in ("assistant", "user"):
            self._message(event, kind, scope)
        elif kind == "system":
            self._system(event)
        elif kind == "stream_event":
            self._stream_event(event, scope)
        elif kind == "result":
            _require(scope is None and event.get("subtype") == "success"
                     and event.get("is_error") is False, "unsuccessful-final-result")
            _require(event.get("stop_reason") in (None, "end_turn")
                     and event.get("terminal_reason") in (None, "completed")
                     and not event.get("permission_denials"), "partial-final-result")
            _require(self._handback is not None, "final-result-without-handback")
            _require(self._raw_message is None, "partial-stream-message")
            _require(self._results == set(self._tools), "unresolved-tool-use")
            self._terminal = True
        # Other typed telemetry (e.g. rate_limit_event/tool_progress) cannot
        # establish completion. Hook events and last_assistant_message never do.

    def _message(self, event, kind, scope):
        message = event.get("message")
        _require(isinstance(message, dict), "missing-message")
        _require(message.get("role", kind) == kind, "message-role-mismatch")
        _require(not message.get("error"), "message-error")
        if kind == "assistant":
            _require(message.get("stop_reason") in (None, "end_turn", "tool_use"),
                     "partial-assistant-message")
            model = message.get("model")
            if scope is None and model is not None:
                _require(_identifier(model), 'invalid-owner-model')
                self._owner_models.add(model)
            if scope is not None and model is not None:
                _require(_identifier(model), "invalid-observed-model")
                if model not in self._child_models:
                    self._child_models.append(model)
        content = message.get("content")
        if isinstance(content, str):
            _require(kind == "user" and "tool_use_result" not in event, "invalid-message-content")
            return  # Foreground child's initial user prompt, never a report.
        _require(isinstance(content, list), "invalid-message-content")
        results = []
        for block in content:
            _require(isinstance(block, dict) and _identifier(block.get("type")), "invalid-content-block")
            if block["type"] == "tool_use":
                _require(kind == "assistant", "tool-use-role-mismatch")
                tool_id, name, inputs = block.get("id"), block.get("name"), block.get("input")
                _require(_identifier(tool_id) and tool_id not in self._tools, "duplicate-or-invalid-tool-id")
                _require(_identifier(name) and isinstance(inputs, dict), "invalid-tool-use")
                safe_name = name if name in ('Agent','Task','SubagentHandback','Read','Bash','Write',
                                             'Edit','TaskStop','SendMessage') else 'other'
                self._last_tool = {'scope':'owner' if scope is None else 'child', 'name':safe_name,
                                   'id_sha256':hashlib.sha256(tool_id.encode('utf-8')).hexdigest()}
                if self.packet_only:
                    _require((scope is None and name == 'Agent') or (
                        self.report_channel and scope is not None and name == 'SubagentHandback'
                        and set(inputs) == {'message'}), "packet-tool-use")
                self._tools[tool_id] = (scope, name)
                if name == "SubagentHandback":
                    _require(scope is not None and not self._report_calls,
                             "invalid-or-duplicate-subagent-handback")
                    report = inputs.get("message")
                    _require(isinstance(report, str) and bool(report.strip()), "invalid-subagent-report")
                    self._report_calls[tool_id] = report
                if name in ("Agent", "Task"):
                    _require(scope is None and self._agent is None, "multiple-or-nested-agents")
                    if self.require_explicit_foreground:
                        _require(inputs.get('run_in_background') is False, 'foreground-not-explicit')
                    _require(inputs.get("run_in_background", False) is False, "async-agent")
                    model = inputs.get("model")
                    if self.expected_agent_type is not None:
                        _require(name == "Agent" and inputs.get("subagent_type") == self.expected_agent_type,
                                 "agent-type-pin-mismatch")
                        # A per-call alias overrides the concrete definition model.
                        _require("model" not in inputs, "agent-model-override")
                    if self.expected_prompt_sha256 is not None:
                        prompt = inputs.get("prompt")
                        _require(isinstance(prompt, str) and
                                 hashlib.sha256(prompt.encode("utf-8")).hexdigest() == self.expected_prompt_sha256,
                                 "agent-prompt-pin-mismatch")
                    _require(model is None or _identifier(model), "invalid-tool-model")
                    _require(self.requested_model is None or model is None
                             or self.requested_model == model, "requested-model-mismatch")
                    self._agent = {"id": tool_id, "name": name, "model": model}
            elif block["type"] == "tool_result":
                _require(kind == "user", "tool-result-role-mismatch")
                tool_id = block.get("tool_use_id")
                _require(_identifier(tool_id) and tool_id in self._tools, "unbound-tool-result")
                _require(self._tools[tool_id][0] == scope, "tool-result-scope-mismatch")
                _require(tool_id not in self._results, "duplicate-tool-result")
                _require(block.get("is_error", False) is False, "tool-result-error")
                self._results.add(tool_id)
                if tool_id in self._report_calls:
                    self._delivered_report = self._report_calls[tool_id]
                results.append(tool_id)
        agent_results = [i for i in results if self._agent and i == self._agent["id"]]
        if agent_results:
            # tool_use_result is envelope-wide; do not guess which of several
            # simultaneous tool_result blocks owns it.
            _require(len(results) == 1, "ambiguous-structured-result")
            self._complete(event.get("tool_use_result"))
        elif isinstance(event.get("tool_use_result"), dict):
            _require(event["tool_use_result"].get("status") not in
                     ("completed", "async_launched", "sub_agent_entered"), "unbound-agent-result")

    def _complete(self, result):
        _require(isinstance(result, dict), "missing-structured-agent-result")
        _require(result.get("status") == "completed", "agent-not-synchronous-completed")
        _require(not result.get("error") and not result.get("errors")
                 and result.get("is_error", False) is False, "agent-result-error")
        if self.packet_only:
            count = result.get('totalToolUseCount')
            self._reported_tool_count = count if type(count) is int and 0 <= count <= 100000 else None
            _require(type(result.get('totalToolUseCount')) is int
                     and result['totalToolUseCount'] == len(self._report_calls), 'packet-tool-count-unproven')
        agent_id = result.get("agentId")
        _require(_identifier(agent_id), "missing-agent-id")
        _require(not self._child_agent_ids or self._child_agent_ids == {agent_id}, "child-agent-id-mismatch")
        if self._agent_task is not None:
            _require(agent_id == self._agent_task, "agent-task-id-mismatch")
        for field in ("tool_use_id", "parent_tool_use_id"):
            if field in result:
                _require(result[field] == self._agent["id"], "structured-tool-id-mismatch")
        if "task_id" in result:
            _require(result["task_id"] == agent_id, "structured-task-id-mismatch")
        model = result.get("resolvedModel")
        _require(model is None or _identifier(model), "invalid-resolved-model")
        models = result.get("modelsUsed", [])
        _require(isinstance(models, list) and all(_identifier(m) for m in models), "invalid-models-used")
        blocks = result.get("content")
        _require(isinstance(blocks, list) and bool(blocks), "missing-delivered-content")
        _require(all(isinstance(b, dict) and b.get("type") == "text"
                     and isinstance(b.get("text"), str) for b in blocks), "invalid-delivered-content")
        # Submitted Handback text is not proof of delivery: native policy can
        # withhold or modify it. Only the completed Agent's delivered report is
        # authoritative. This envelope is provisional to the qualified CLI build.
        disposition = result.get("handback")
        delivered = result.get("handbackReport")
        warning = None
        if self._report_calls or disposition is not None or delivered is not None:
            _require(disposition in ("send", "flagged"), "handback-not-delivered")
            _require(isinstance(delivered, dict) and set(delivered) <= {"text", "warning"}
                     and isinstance(delivered.get("text"), str), "missing-delivered-handback-report")
            warning = delivered.get("warning")
            _require(warning is None or isinstance(warning, str), "invalid-handback-warning")
            report = delivered["text"]
            source = "tool_use_result.handbackReport"
        else:
            report = "\n".join(b["text"] for b in blocks)
            source = "tool_use_result.content"
        _require(bool(report.strip()), "empty-delivered-content")
        self._handback = {"agent_id": agent_id, "report": report, "report_source": source,
                          "handback_disposition": disposition, "handback_warning": warning,
                          "observed_model": model, "models_used": list(models)}

    def _system(self, event):
        subtype = event.get("subtype")
        if subtype not in ("task_started", "task_progress", "task_notification"):
            return  # Hook lifetimes do not prove native agent retirement.
        task_id, tool_id = event.get("task_id"), event.get("tool_use_id")
        _require(_identifier(task_id), "invalid-task-id")
        if subtype == "task_started":
            _require(task_id not in self._tasks, "duplicate-task-start")
            if tool_id is not None:
                _require(_identifier(tool_id) and tool_id in self._tools, "unbound-task-start")
                _require(tool_id not in [t["tool"] for t in self._tasks.values()], "conflicting-task-start")
            else:
                # Optional SDK tool_use_id cannot be reconstructed from prose.
                _require(event.get("task_type") not in ("Agent", "Task", "local_agent"), "unbound-agent-start")
            self._tasks[task_id] = {"tool": tool_id, "terminal": False}
            if self._agent and tool_id == self._agent["id"]:
                _require(self._handback is None, "late-agent-start")
                _require(event.get("task_type") in (None, "Agent", "Task", "local_agent"),
                         "agent-task-type-mismatch")
                self._agent_task = task_id
        else:
            _require(task_id in self._tasks, "unbound-task-event")
            task = self._tasks[task_id]
            _require(tool_id is None or tool_id == task["tool"], "task-tool-id-mismatch")
            _require(not task["terminal"], "duplicate-or-late-task-event")
            if subtype == "task_notification":
                _require(event.get("status") == "completed", "task-not-completed")
                if task["tool"] == (self._agent or {}).get("id") and (
                        "handback" in event or "handback_report" in event):
                    self._task_handback = (event.get("handback"), event.get("handback_report"))
                task["terminal"] = True

    def _stream_event(self, envelope, scope):
        _require(scope is None, "unsupported-child-partial-stream")
        event = envelope.get("event")
        _require(isinstance(event, dict), "invalid-partial-event")
        kind = event.get("type")
        if kind == "message_start":
            _require(self._raw_message is None, "overlapping-stream-messages")
            self._raw_message = True
            self._raw_indices.clear()
        elif kind == "ping":
            return
        else:
            _require(self._raw_message is not None, "unbound-partial-event")
            if kind == "content_block_start":
                index, block = event.get("index"), event.get("content_block")
                _require(type(index) is int and index >= 0 and index not in self._raw_indices
                         and isinstance(block, dict) and _identifier(block.get("type")),
                         "invalid-stream-block-start")
                if block["type"] == "tool_use":
                    tool_id = block.get("id")
                    _require(_identifier(tool_id) and tool_id not in self._raw_tools
                             and _identifier(block.get("name")), "duplicate-or-invalid-stream-tool")
                    self._raw_tools.add(tool_id)
                self._raw_indices.add(index)
                self._raw_blocks[index] = block
            elif kind == "content_block_delta":
                index = event.get("index")
                _require(type(index) is int and index in self._raw_blocks
                         and isinstance(event.get("delta"), dict), "unbound-stream-delta")
            elif kind == "content_block_stop":
                index = event.get("index")
                _require(type(index) is int and index in self._raw_blocks, "unbound-stream-block-stop")
                block = self._raw_blocks.pop(index)
                if block.get("type") == "tool_use":
                    _require(block.get("id") in self._tools
                             and self._tools[block["id"]] == (None, block.get("name")),
                             "partial-tool-without-complete-message")
            elif kind == "message_delta":
                delta = event.get("delta")
                _require(isinstance(delta, dict) and delta.get("stop_reason") in
                         (None, "end_turn", "tool_use"), "partial-message-stop-reason")
            elif kind == "message_stop":
                _require(not self._raw_blocks, "partial-stream-block")
                self._raw_message = None
            else:
                raise AgentStreamError("unknown-partial-event")

    def diagnostics(self):
        """Bounded failure evidence, never arguments, reports, raw IDs or auth."""
        observed = set(self._child_models)
        if self._handback is not None:
            observed.update(self._handback['models_used'])
            if self._handback['observed_model'] is not None:
                observed.add(self._handback['observed_model'])
        return {'events_seen':self.events_seen, 'bytes_seen':self.bytes_seen,
                'event_type':self._event_type, 'last_tool':self._last_tool,
                'agent_call_observed':self._agent is not None,
                'report_controls_observed':len(self._report_calls),
                'reported_tool_count':self._reported_tool_count,
                'owner_model_matches':self._owner_models == {self.expected_owner_model}
                    if self.expected_owner_model is not None else None,
                'child_model_matches':observed == {self.expected_resolved_model}
                    if self.expected_resolved_model is not None else None}

    def finish_native_return(self):
        """Finish a hook projection after its correlated native Agent return.

        The caller supplies original PostToolUse evidence. This does not claim
        that the conductor session ended, nor establish process retirement.
        """
        _require(self._handback is not None and self._raw_message is None
                 and self._results == set(self._tools), 'incomplete-native-return')
        self._terminal = True
        return self.finish()

    def finish(self):
        try:
            _require(not self._failed and not self._finished, "parser-closed")
            self._finished = True
            _require(not self._buffer, "trailing-partial-line")
            _require(self._agent is not None, "missing-agent-tool-use")
            _require(self._handback is not None, "missing-correlated-handback")
            _require(self._terminal and self._raw_message is None, "incomplete-stream")
            if self.expected_owner_model is not None:
                _require(self._owner_models == {self.expected_owner_model}, 'owner-model-unproven-or-mismatch')
            if self.expected_resolved_model is not None:
                observed = set(self._child_models + self._handback["models_used"])
                if self._handback["observed_model"] is not None:
                    observed.add(self._handback["observed_model"])
                _require(observed == {self.expected_resolved_model}, "resolved-model-unproven-or-mismatch")
            if self._task_handback is not None:
                disposition, delivered = self._task_handback
                expected = {"text": self._handback["report"]}
                if self._handback["handback_warning"] is not None:
                    expected["warning"] = self._handback["handback_warning"]
                _require(disposition == self._handback["handback_disposition"] and delivered == expected,
                         "task-handback-conflict")
            return {**self._handback, "tool_use_id": self._agent["id"],
                    "tool_name": self._agent["name"],
                    "requested_model": self.requested_model or self._agent["model"],
                    "child_models_observed": list(self._child_models),
                    "task_started_observed": self._agent_task is not None,
                    "task_id": self._agent_task,
                    "correlated_handback_observed": True,
                    "native_retirement_proven": False, "process_cleanup_proven": False,
                    "live_qualified": False, "bytes_seen": self.bytes_seen,
                    "events_seen": self.events_seen}
        except AgentStreamError:
            self._failed = True
            raise


def parse_agent_stream(data, **options):
    """Parse caller-supplied bytes (or an iterable of byte chunks), without I/O."""
    parser = AgentStreamParser(**options)
    for chunk in (data,) if isinstance(data, bytes) else data:
        parser.feed(chunk)
    return parser.finish()
