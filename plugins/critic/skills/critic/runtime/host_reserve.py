"""Opt-in, current-call JSONL transport to the calling Codex host.

The host binds exact advertised selectors or matching loaded managed profiles.
One reader owns stdin; concurrent Runner specialists only wait on their own IDs.
No receipt, child conversation, retry, or resume state is written to disk.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
import select
import sys
import threading
import time
import uuid
import termios
import tty

from .core import Capability, ContractError, Target, digest, require
from .role_queues import DispatchEvidence, sender_stopped
from .runtime import Reply


PROTOCOL = 1
VERIFIER_PROTOCOL = 2
COLLABORATION_PROTOCOL = 3


def pin_options(value):
    """Keep single-pin compatibility while allowing explicitly frozen alternatives."""
    if len(value) == 2 and isinstance(value[0], str):
        return (tuple(value),)
    return tuple(tuple(pin) for pin in value)


def verifier_bindings(config):
    from .verification import frozen_policy
    policy = frozen_policy(config)
    queue = dict(getattr(config.preset, 'role_queues', ())).get('verifier')
    if queue is not None:
        pins = tuple((c.route.model, c.route.effort) for c in queue.candidates
                     if c.route.runtime == 'codex' and c.route.billing == 'subscription')
        return {'strong': pins[0] if len(pins) == 1 else pins} if pins else {}
    routes = {r.id: r for r in (config.verifier_routes or ())}
    # Prefer the projected Strong pin so the handshake matches preparation.
    host = getattr(config, 'host', None)
    if host is not None:
        for name in host.data()['profiles']['codex']['role_routes'].get('strong', ()):
            route = routes.get(name)
            if (route is not None and route.enabled and route.runtime == 'codex'
                    and route.billing == 'subscription'):
                return {'strong': (route.model, route.effort)}
    return {tier: (routes[ident].model, routes[ident].effort)
            for tier, ident in policy.get('routes', {}).get('codex', {}).items()
            if ident in routes and routes[ident].enabled and routes[ident].runtime == 'codex'
            and routes[ident].billing == 'subscription'}


def native_bindings(config, risk=None):
    """Resolve expected pins from the frozen queue/config, never the handshake. With a `risk`, each pin carries the
    effort the plan runs at that risk (the shared per-risk rule), so the handshake matches what is dispatched."""
    from .core import role_effort, route_effort
    profile = config.host.data()['profiles']['codex']
    routes = {route.id: route for route in config.routes}
    queues = dict(getattr(config.preset, 'role_queues', ()))
    result = {}
    for role in ('general', 'specialist', 'strong', 'frontier'):
        if config.settings is not None:
            from config_routes import role_selection
            if role_selection(config.settings, 'critic', role)[2]:
                continue
        if role in queues:
            options = [c.route for c in queues[role].candidates
                       if c.route.runtime == 'codex' and c.route.billing == 'subscription']
        else:
            options = [routes[name] for name in profile['role_routes'][role]
                       if name in routes and routes[name].enabled and routes[name].runtime == 'codex'
                       and routes[name].billing == 'subscription']
        if options:
            pins = tuple((route.model, role_effort(config, route, role) if risk is None else route_effort(config, route, risk, role))
                         for route in options)
            result[role] = pins[0] if len(pins) == 1 else pins
    return result
ANCHORS = ("binding_id", "request_id", "role", "model", "effort", "deadline_unix_ms",
           "task_sha256", "prompt_sha256")


def strict_json(line):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, "host-reserve-duplicate-key")
            value[key] = item
        return value
    try:
        return json.loads(line, object_pairs_hook=pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError) as exc:
        raise ContractError("host-reserve-invalid-json") from exc


class HostReserveAdapter:
    def __init__(self, *, expected, task, source=None, sink=None, cancel=None, limit=1048576,
                 handshake_seconds=30, verifier_expected=None, collaboration=False):
        require(type(collaboration) is bool and (not collaboration or verifier_expected is not None),
                'collaboration-needs-verifier-protocol')
        require(len(task.targets) == 1 and isinstance(task.targets[0], Target), 'host-reserve-needs-one-git-target')
        self.targets = [asdict(target) for target in task.targets]
        self.task_sha256 = task.fingerprint
        self.source = source if source is not None else sys.stdin
        self.sink = sink if sink is not None else sys.stdout
        self.cancel = cancel if cancel is not None else threading.Event()
        self.limit = limit
        self.lock = threading.RLock()
        self.pending = {}
        self.bindings = {}
        self.expected = dict(expected)
        self.protocol = (COLLABORATION_PROTOCOL if collaboration else
                         VERIFIER_PROTOCOL if verifier_expected is not None else PROTOCOL)
        self.anchors = (*ANCHORS, 'purpose') if self.protocol >= VERIFIER_PROTOCOL else ANCHORS
        self.verifier_expected = dict(verifier_expected or {})
        self.verifier_bindings = {}
        self.binding_id = None
        self.offered_binding_id = str(uuid.uuid4())
        self.failure = None
        self.dispatch_stopped = False
        self.ready = threading.Event()
        self.stopped = threading.Event()
        self.terminal_settings = None
        if self.source.isatty():
            self.terminal_settings = termios.tcgetattr(self.source.fileno())
            tty.setcbreak(self.source.fileno())
            settings = termios.tcgetattr(self.source.fileno())
            settings[3] &= ~termios.ECHO
            termios.tcsetattr(self.source.fileno(), termios.TCSANOW, settings)
        self.sink.write(json.dumps({"type": "host-reserve-ready", "protocol": self.protocol,
                                   "binding_id": self.offered_binding_id, 'targets': self.targets,
                                   "expected_bindings": [dict(role=role, model=model, effort=effort)
                                       for role, pins in self.expected.items() for model, effort in pin_options(pins)],
                                   'task_sha256': self.task_sha256,
                                   **({'expected_verifier_bindings': [dict(role=role, model=model, effort=effort)
                                       for role, pins in self.verifier_expected.items() for model, effort in pin_options(pins)]}
                                      if self.protocol >= VERIFIER_PROTOCOL else {})}) + "\n")
        self.sink.flush()
        self.reader = threading.Thread(target=self._read, daemon=True, name="critic-host-reserve")
        self.reader.start()
        handshake_deadline = time.monotonic() + handshake_seconds
        while not self.ready.wait(min(0.05, max(0, handshake_deadline - time.monotonic()))):
            if self.cancel.is_set():
                self._fail("host-reserve-cancelled")
                break
            if time.monotonic() >= handshake_deadline:
                self._fail("host-reserve-handshake-timeout")
                break
        if self.cancel.is_set():
            self._fail("host-reserve-cancelled")
        if self.failure:
            self.close()
            raise ContractError(self.failure)

    def _fail(self, reason):
        with self.lock:
            self.failure = self.failure or reason
            self.ready.set()
            for pending in self.pending.values():
                pending["event"].set()

    def _hello(self, value):
        fields = {"type", "protocol", "binding_id", "bindings", "task_sha256"}
        if self.protocol >= VERIFIER_PROTOCOL:
            fields.add('verifier_bindings')
        require(type(value) is dict and set(value) == fields
                and value["type"] == "host-reserve-hello" and type(value["protocol"]) is int
                and value["protocol"] == self.protocol and value['task_sha256'] == self.task_sha256,
                "host-reserve-invalid-handshake")
        require(type(value["binding_id"]) is str and value["binding_id"] == self.offered_binding_id,
                "host-reserve-invalid-binding-id")
        rows = value["bindings"]
        require(type(rows) is list and len(rows) <= 8, "host-reserve-invalid-bindings")
        seen = set()
        for row in rows:
            require(type(row) is dict and set(row) == {"role", "model", "effort", "profile"},
                    "host-reserve-invalid-profile")
            role = row["role"]
            require(type(role) is str and role in ('general', 'specialist', 'strong', 'frontier')
                    and (role, row['model'], row['effort']) not in seen and type(row['model']) is str
                    and row['effort'] in ('low', 'medium', 'high', 'xhigh', 'max', 'ultra')
                    and row["profile"] in ("default", "critic-" + role), "host-reserve-unqualified-profile")
            seen.add((role, row["model"], row["effort"]))
            # Loaded profiles outside the frozen queue are inventory, not routes.
            # Never make an unused profile available to capability()/invoke().
            if role not in self.expected:
                continue
            require((row['model'], row['effort']) in pin_options(self.expected[role]),
                    'host-reserve-unqualified-profile')
            key = role if role not in self.bindings else role + ":" + row["model"] + ":" + row["effort"]
            self.bindings[key] = row
        self.binding_id = value["binding_id"]
        if self.protocol >= VERIFIER_PROTOCOL:
            rows = value['verifier_bindings']
            require(type(rows) is list and len(rows) <= 2, 'host-reserve-invalid-verifier-bindings')
            seen = set()
            for row in rows:
                require(type(row) is dict and set(row) == {'role', 'model', 'effort', 'profile'},
                        'host-reserve-invalid-verifier-binding')
                role = row['role']
                require(type(role) is str and role in ('strong', 'frontier') and role not in seen
                        and role in self.verifier_expected and (row['model'], row['effort']) in pin_options(self.verifier_expected[role])
                        and row['profile'] in ('default', 'critic-' + role), 'host-reserve-unqualified-verifier-binding')
                seen.add(role)
                self.verifier_bindings[role] = row
        self.ready.set()

    def _response(self, value):
        require(type(value) is dict and set(value) == set(self.anchors) | {
            "type", "protocol", "status", "text", "terminal", "cleanup_verified"} |
            ({'model_dispatched'} if self.protocol >= VERIFIER_PROTOCOL else set()) |
            ({'lifecycle', 'native_ref'} if self.protocol == COLLABORATION_PROTOCOL else set())
            and value["type"] == "host-reserve-response" and type(value["protocol"]) is int
            and value["protocol"] == self.protocol, "host-reserve-invalid-response")
        with self.lock:
            require(type(value["request_id"]) is str and value["request_id"] in self.pending,
                    "host-reserve-unbound-response")
            pending = self.pending[value["request_id"]]
            request = pending["request"]
            require(all(type(value[key]) is type(request[key]) and value[key] == request[key]
                        for key in self.anchors), "host-reserve-response-binding-mismatch")
            if self.protocol >= VERIFIER_PROTOCOL:
                require(value['model_dispatched'] is None or type(value['model_dispatched']) is bool,
                        'host-reserve-invalid-dispatch-observation')
                require(value['status'] != 'completed' or value['model_dispatched'] is True,
                        'host-reserve-completion-without-dispatch')
            require(pending["response"] is None, "host-reserve-duplicate-response")
            require(type(value["status"]) is str and value["status"] in {
                "completed", "denied", "timeout", "failed", "unknown"}
                and type(value["text"]) is str and len(value["text"].encode("utf-8")) <= self.limit
                and type(value["terminal"]) is bool and type(value["cleanup_verified"]) is bool,
                "host-reserve-invalid-result")
            if self.protocol == COLLABORATION_PROTOCOL:
                retained = value['lifecycle'] == 'collaboration-turn-retained'
                require(value['lifecycle'] in ('collaboration-turn-retained', 'not-issued'),
                        'host-reserve-invalid-lifecycle')
                if retained:
                    ref = value['native_ref']
                    require(value['cleanup_verified'] is False and value['model_dispatched'] is not False
                            and (ref is None and value['model_dispatched'] is None or
                                 type(ref) is str and 1 < len(ref) <= 512 and ref.startswith('/')
                                 and '\0' not in ref and not any(c.isspace() for c in ref) and value['model_dispatched'] is True),
                            'host-reserve-retained-child-cannot-claim-cleanup')
                    require(value['status'] != 'completed' or
                            value['terminal'] and value['model_dispatched'] is True and bool(value['text'].strip()),
                            'host-reserve-completion-without-native-final')
                else:
                    require(value['model_dispatched'] is False and value['native_ref'] is None
                            and value['terminal'] and value['cleanup_verified'] and value['status'] != 'completed',
                            'host-reserve-invalid-unissued-result')
            else:
                require(value["status"] != "completed" or (value["terminal"]
                        and value["cleanup_verified"] and bool(value["text"].strip())),
                        "host-reserve-completion-without-terminal-cleanup")
            pending["response"] = value
            if (self.protocol == COLLABORATION_PROTOCOL and value['status'] != 'completed' or
                    value["status"] in {"denied", "unknown"} or not (value["terminal"] and
                    (value["cleanup_verified"] or self.protocol == COLLABORATION_PROTOCOL))):
                self.dispatch_stopped = True
            pending["event"].set()

    def _read(self):
        try:
            fd = self.source.fileno()
            buffer = b""
            while not self.stopped.is_set():
                readable, _, _ = select.select([fd], [], [], 0.05)
                if not readable:
                    continue
                chunk = os.read(fd, 65536)
                require(bool(chunk), "host-reserve-input-closed")
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    require(len(line) <= self.limit * 6 + 16384, "host-reserve-line-too-large")
                    value = strict_json(line)
                    if self.binding_id is None:
                        self._hello(value)
                    else:
                        self._response(value)
                require(len(buffer) <= self.limit * 6 + 16384, "host-reserve-line-too-large")
        except Exception:
            self._fail("host-reserve-protocol-failure")

    def capability(self, route):
        if (not self.failure and not self.dispatch_stopped and not self.stopped.is_set()
                and route.runtime == "codex" and route.transport == "agent"
                and route.billing == "subscription" and any(
                    (route.model, route.effort) == (row["model"], row["effort"])
                    for row in self.bindings.values())):
            return Capability("available", "host-request-binding-entitlement-unproven")
        return Capability("unavailable", "host-reserve-binding-unavailable")

    def preflight(self, route, task, deadline):
        return self.capability(route)  # Metadata only; never a provider/auth CLI.

    def preflight_verification(self, route, task, deadline):
        # Protocol 3 has only an observed retained turn, never process/child
        # retirement. verification.complete() requires root-reaped AND cleanup.
        # Refuse before dispatch instead of spending a doomed verifier call.
        # Protocol 2 continues to carry its original cleanup evidence.
        if self.protocol not in (VERIFIER_PROTOCOL,):
            return Capability('unavailable', 'host-reserve-verifier-unsupported')
        if (not self.failure and not self.dispatch_stopped and not self.stopped.is_set()
                and route.runtime == 'codex' and route.transport == 'agent' and route.billing == 'subscription'
                and any((row['model'], row['effort']) == (route.model, route.effort)
                        for row in self.verifier_bindings.values())):
            return Capability('available', 'host-verifier-request-bound')
        return Capability('unavailable', 'host-reserve-verifier-binding-unavailable')

    def invoke_verification(self, route, prompt, task, deadline):
        preflight = self.preflight_verification(route, task, deadline)
        if preflight.status != 'available':
            return Reply('unavailable', detail=preflight.detail, model_dispatched=False)
        role = next(role for role, row in self.verifier_bindings.items()
                    if (row['model'], row['effort']) == (route.model, route.effort))
        return self._invoke_bound(route, prompt, task, deadline, role, 'finding-verifier')

    def emit(self, value):
        with self.lock:
            self.sink.write(json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n")
            self.sink.flush()

    def invoke(self, route, prompt, task, deadline):
        if self.capability(route).status != "available":
            return Reply("unavailable", detail="host-reserve-binding-unavailable", model_dispatched=False)
        require(task.fingerprint == self.task_sha256 and [asdict(t) for t in task.targets] == self.targets,
                'host-reserve-task-drift')
        # agent_prompt owns this canonical JSON line. Intent cannot inject a
        # second line because its newlines are escaped by canonical JSON.
        payloads = [strict_json(line) for line in prompt.splitlines() if line.startswith('{"assessment_scope":')]
        require(len(payloads) == 1, "host-reserve-role-payload-missing")
        payload = payloads[0]
        role = payload.get("role")
        require(type(role) is str and role in self.expected
                and (route.model, route.effort) in pin_options(self.expected[role])
                and any(row['role'] == role and (row['model'], row['effort']) == (route.model, route.effort)
                        for row in self.bindings.values())
                and payload.get("targets") == [asdict(t) for t in task.targets],
                "host-reserve-role-or-target-mismatch")
        return self._invoke_bound(route, prompt, task, deadline, role, 'source-review')

    def _invoke_bound(self, route, prompt, task, deadline, role, purpose):
        require(purpose in ('source-review', 'finding-verifier'), 'host-reserve-invalid-purpose')
        require(task.fingerprint == self.task_sha256 and [asdict(t) for t in task.targets] == self.targets,
                'host-reserve-task-drift')
        require(type(prompt) is str and len(prompt.encode("utf-8")) <= self.limit,
                "host-reserve-prompt-too-large")
        remaining = deadline - time.monotonic()
        if not math.isfinite(remaining) or remaining <= 0:
            return Reply("timeout", detail="host-reserve-deadline-exhausted",
                         queue_evidence=sender_stopped(route, "timeout"), model_dispatched=False)
        request = {"type": "host-reserve-request", "protocol": self.protocol,
                   "binding_id": self.binding_id, "request_id": str(uuid.uuid4()),
                   "model": route.model, "effort": route.effort, "role": role,
                   "deadline_unix_ms": math.floor((time.time() + remaining) * 1000),
                   "task_sha256": task.fingerprint, "prompt_sha256": digest(prompt),
                   "prompt": prompt, "targets": [asdict(t) for t in task.targets],
                   **({'purpose': purpose} if self.protocol >= VERIFIER_PROTOCOL else {})}
        pending = {"request": request, "event": threading.Event(), "response": None}
        with self.lock:
            if self.failure or self.dispatch_stopped or self.stopped.is_set() or self.cancel.is_set():
                return Reply("cleanup-unknown", detail="host-reserve-stopped", model_dispatched=False)
            self.pending[request["request_id"]] = pending
            try:
                self.emit(request)
            except Exception:
                self._fail("host-reserve-output-unknown")
        while time.monotonic() < deadline and not self.cancel.is_set():
            if pending["event"].wait(min(0.05, max(0, deadline - time.monotonic()))):
                break
        with self.lock:
            value = pending["response"]
            if value is None:
                self._fail("host-reserve-response-unknown")
                return Reply("cleanup-unknown", detail="host-reserve-response-unknown")
            observed_dispatch = value.get('model_dispatched')
            retained = (self.protocol == COLLABORATION_PROTOCOL and
                        value['lifecycle'] == 'collaboration-turn-retained')
            evidence = None
            if retained and observed_dispatch is True:
                evidence = DispatchEvidence('started', native_turn_complete=value['terminal'])
            elif not retained and (observed_dispatch is True or self.protocol == PROTOCOL and value['status'] == 'completed'):
                evidence = DispatchEvidence('started', root_reaped=value['terminal'],
                                            cleanup_complete=value['cleanup_verified'])
            if time.monotonic() > deadline:
                return Reply("timeout", detail="host-reserve-late-terminal-result", queue_evidence=evidence,
                             model_dispatched=observed_dispatch)
            settled = value['terminal'] and (value['cleanup_verified'] or retained and observed_dispatch is True)
            if not settled or value['status'] == 'unknown':
                return Reply("cleanup-unknown", detail="host-reserve-native-lifetime-unknown", queue_evidence=evidence,
                             model_dispatched=observed_dispatch)
            status = value["status"]
            return Reply(status, value["text"] if status == "completed" else "",
                         actual_model=None,
                         detail=('native-turn-completed;child-retained;retirement=unavailable;served_model=unknown' if retained else
                                 'host-reserve-terminal-request-bound;served_model=unknown'),
                         queue_evidence=evidence, model_dispatched=observed_dispatch)

    def close(self):
        self.stopped.set()
        self.reader.join(timeout=0.2)
        if self.terminal_settings is not None:
            termios.tcsetattr(self.source.fileno(), termios.TCSANOW, self.terminal_settings)
            self.terminal_settings = None
