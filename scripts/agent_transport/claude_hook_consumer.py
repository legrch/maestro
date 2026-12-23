"""Current-call Claude packet reducer driven by original native hook events.

No launcher, provider calls, session adoption or authority from saved receipts.
The frontend owns admission, version/toolset qualification and event provenance.
"""
import hashlib
import json
import time

from .claude_agent_stream import AgentStreamParser, AgentStreamError


def require(condition, code):
    if not condition:
        raise AgentStreamError(code)


class HookConsumer:
    def __init__(self, *, binding, packet, agent_type, session_id, recheck, issue, clock=time.time):
        fields = {'runtime', 'billing', 'taskHash', 'packetHash', 'settingsHash', 'queueHash',
                  'model', 'effort', 'role', 'deadline', 'admission'}
        require(type(binding) is dict and set(binding) == fields, 'invalid-native-binding')
        require(binding['runtime'] == 'claude-code' and binding['billing'] == 'subscription',
                'native-subscription-binding-required')
        require(all(type(binding[k]) is str and len(binding[k]) == 64 and
                    all(c in '0123456789abcdef' for c in binding[k])
                    for k in ('taskHash', 'packetHash', 'settingsHash', 'queueHash')), 'invalid-binding-hash')
        require(type(packet) is str and 0 < len(packet.encode()) <= 512000 and
                hashlib.sha256(packet.encode()).hexdigest() == binding['packetHash'], 'native-packet-mismatch')
        require(type(binding['deadline']) is int and binding['deadline'] > 0 and
                type(binding['admission']) is dict and set(binding['admission']) == {'runId', 'dispatchKey'}
                and all(type(v) is str and v.strip() for v in binding['admission'].values()),
                'native-deadline-admission-required')
        require(all(type(v) is str and v.strip() for v in (agent_type, session_id, binding['model']))
                and (binding['effort'] is None or type(binding['effort']) is str), 'native-selector-required')
        require(callable(recheck) and callable(issue) and callable(clock), 'native-controller-required')
        self.binding = json.loads(json.dumps(binding))
        self.packet, self.agent_type, self.session_id = packet, agent_type, session_id
        self.recheck, self.issue, self.clock = recheck, issue, clock
        self.issued = self.retired = False
        self.effects_unknown = False
        self.tool_id = self.agent_id = None
        self.report_id = None
        self.agent_input = self.report_input = None
        self.fault = None
        self.result = None
        self.parser = AgentStreamParser(expected_agent_type=agent_type,
            expected_prompt_sha256=binding['packetHash'], expected_resolved_model=binding['model'],
            packet_only=True, report_channel=True,
            max_bytes=8 * 1024 * 1024, max_line_bytes=4 * 1024 * 1024)

    def _feed(self, kind, block, *, child=False, response=None):
        row = {'type':kind, 'message':{'role':kind, 'content':[block]},
               'parent_tool_use_id':self.tool_id if child else None}
        if child:
            row['agent_id'] = self.agent_id
        if response is not None:
            row['tool_use_result'] = response
        self.parser.feed(json.dumps(row).encode() + b'\n')

    def _current(self):
        require(self.recheck() == self.binding, 'native-binding-drift')
        require(self.clock() * 1000 < self.binding['deadline'], 'native-deadline-exhausted')

    def event(self, event):
        """Return a hook decision; errors stick, but original completion can drain."""
        try:
            require(type(event) is dict and event.get('session_id') == self.session_id,
                    'native-session-mismatch')
            kind, tool = event.get('hook_event_name'), event.get('tool_name')
            require(kind in ('PreToolUse', 'PostToolUse'), 'unsupported-native-hook')
            tool_id, data = event.get('tool_use_id'), event.get('tool_input')
            child = 'agent_id' in event or 'agent_type' in event
            if kind == 'PostToolUse' and child and tool != 'SubagentHandback':
                # An executed tool is different from a blocked attempt. Native
                # Agent completion cannot retire an escaped shell descendant.
                self.effects_unknown = True
            require(type(tool_id) is str and tool_id.strip() and type(data) is dict,
                    'native-tool-correlation-required')
            if tool == 'Agent' and not child:
                if kind == 'PreToolUse':
                    require(not self.fault and not self.issued and not self.tool_id, 'native-call-already-consumed')
                    self._current()
                    require(set(data) <= {'prompt','description','subagent_type','run_in_background'}
                            and data.get('subagent_type') == self.agent_type and data.get('prompt') == self.packet
                            and data.get('run_in_background', False) is False, 'native-invocation-mismatch')
                    self.tool_id = tool_id
                    self.agent_input = json.loads(json.dumps(data))
                    # An uncertain issuance callback is never safe to repeat.
                    self.issued = True
                    receipt = self.issue(json.loads(json.dumps(self.binding)))
                    require(receipt == {'status':'issued', **self.binding['admission']}, 'native-admission-unproven')
                    self._feed('assistant', {'type':'tool_use', 'id':tool_id, 'name':tool, 'input':data})
                    return 'allow'
                require(self.issued and tool_id == self.tool_id and not self.retired, 'unbound-native-return')
                response = event.get('tool_response')
                require(type(response) is dict and response.get('status') == 'completed', 'native-return-not-completed')
                require(type(response.get('agentId')) is str and
                        (self.agent_id is None or response['agentId'] == self.agent_id), 'native-agent-id-mismatch')
                # Native foreground return proves this invocation ended, even
                # when its output is later withheld for drift or a bad report.
                self.retired = True
                count = response.get('totalToolUseCount')
                if type(count) is not int or count != (1 if self.report_id is not None else 0):
                    self.effects_unknown = True
                require(data == self.agent_input, 'native-tool-input-drift')
                self._feed('user', {'type':'tool_result', 'tool_use_id':tool_id}, response=response)
                parsed = self.parser.finish_native_return()
                self._current()
                require(not self.fault and parsed['handback_disposition'] != 'flagged'
                        and parsed['handback_warning'] is None, 'native-report-withheld')
                self.result = parsed
                return 'observe'
            require(self.issued and not self.retired and not self.fault and
                    event.get('agent_type') == self.agent_type and type(event.get('agent_id')) is str
                    and event['agent_id'].strip(), 'unbound-native-child')
            if self.agent_id is None:
                self.agent_id = event['agent_id']
            require(event['agent_id'] == self.agent_id, 'native-child-id-mismatch')
            require(tool == 'SubagentHandback' and set(data) == {'message'}, 'native-packet-tool-forbidden')
            if kind == 'PreToolUse':
                self._current()
                require(self.report_id is None, 'native-report-already-consumed')
                self.report_id = tool_id
                self.report_input = json.loads(json.dumps(data))
                self._feed('assistant', {'type':'tool_use', 'id':tool_id, 'name':tool, 'input':data}, child=True)
                return 'allow'
            require(self.report_id == tool_id and data == self.report_input, 'unbound-native-report')
            self._feed('user', {'type':'tool_result', 'tool_use_id':tool_id}, child=True)
            return 'observe'
        except Exception as error:
            self.fault = self.fault or (str(error) if isinstance(error, AgentStreamError) else 'native-observation-unknown')
            self.result = None
            return 'deny' if not isinstance(event, dict) or event.get('hook_event_name') == 'PreToolUse' else 'observe'

    def snapshot(self):
        return {'issued':self.issued, 'invocation_retired':self.retired, 'fault':self.fault,
                'effects_cleanup_unknown':self.effects_unknown,
                'can_release':self.retired and not self.effects_unknown,
                'result':self.result if self.retired and not self.fault else None, 'replay_allowed':False}
