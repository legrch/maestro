"""Value-free native envelope facts. No output text, command, path or thread ID."""
from __future__ import annotations

from collections import Counter

from .core import ContractError, JSONParseError, parse_transport_json


EVENTS = frozenset({"thread.started", "turn.started", "turn.completed", "turn.failed",
                    "item.started", "item.updated", "item.completed", "error"})
ITEMS = frozenset({"agent_message", "reasoning", "command_execution", "file_change",
                   "mcp_tool_call", "web_search", "plan", "error"})


def native_envelope_diagnostic(runtime: str, raw: bytes) -> str:
    """Counts use closed vocabularies: unknown provider names become `other`.

    A terminal event observed here is not an acceptance claim. parse_native and
    Review.load remain authoritative, including rejection of late/failed turns.
    """
    if runtime != "codex":
        return "envelope=claude-code" if runtime == "claude-code" else "envelope=unknown"
    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return (f"envelope=codex;encoding=invalid;encoding_byte_start={exc.start};"
                f"encoding_byte_end={exc.end}")
    events: Counter[str] = Counter()
    items: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    samples: list[str] = []
    malformed = 0
    records = 0
    byte_offset = 0
    model_reported = False
    equivalent_duplicates = 0

    def record_equivalent(count: int) -> None:
        nonlocal equivalent_duplicates
        equivalent_duplicates += count

    def record_failure(number: int, start: int, code: str, column: int | None = None) -> None:
        nonlocal malformed
        malformed += 1
        failures[code] += 1
        # Physical line numbers are 1-based, record byte offsets are 0-based;
        # columns are decoder-reported character positions, not guessed bytes.
        if len(samples) < 8:
            samples.append(f"line:{number}/byte:{start}/code:{code}/"
                           f"column:{column if column is not None else 'unknown'}")

    # Same LF-only and ASCII-blank framing as jsonl_lines, retaining positions
    # for diagnostics. Do not split Unicode inside strings or repair records.
    for number, line in enumerate(source.split("\n"), 1):
        start = byte_offset
        byte_offset += len(line.encode("utf-8")) + 1
        if not line.strip(" \t\r"):
            continue
        records += 1
        try:
            row = parse_transport_json(line, on_equivalent_duplicates=record_equivalent)
        except JSONParseError as exc:
            record_failure(number, start, exc.code, exc.column)
            continue
        except ContractError:
            record_failure(number, start, "json-other")
            continue
        if type(row) is not dict:
            kind = {list: "array", str: "string", bool: "boolean", int: "number",
                    float: "number", type(None): "null"}.get(type(row), "other")
            record_failure(number, start, "root-" + kind)
            continue
        event = row.get("type")
        events[event if type(event) is str and event in EVENTS else "other"] += 1
        if event == "thread.started" and type(row.get("model")) is str:
            model_reported = True
        if event in ("item.started", "item.updated", "item.completed"):
            item = row.get("item")
            item_type = item.get("type") if type(item) is dict else None
            items[item_type if type(item_type) is str and item_type in ITEMS else "other"] += 1
    def counts(value: Counter[str]) -> str:
        return ",".join(f"{key}:{value[key]}" for key in sorted(value)) or "none"
    terminal = ("conflicting" if events["turn.completed"] > 1
                or (events["turn.completed"] and events["turn.failed"])
                else "failed" if events["turn.failed"] or events["error"]
                else "completed" if events["turn.completed"] else "missing")
    return (f"envelope=codex;terminal={terminal};events={counts(events)};items={counts(items)};"
            f"malformed_lines={malformed};model_identity={'reported' if model_reported else 'unreported'};"
            f"records={records};malformed_kinds={counts(failures)};"
            f"equivalent_duplicates={equivalent_duplicates};"
            f"conflicting_duplicates={failures['duplicate-key-conflict']};"
            f"malformed_samples={','.join(samples) or 'none'};malformed_omitted={malformed - len(samples)}")
