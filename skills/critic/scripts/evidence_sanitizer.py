#!/usr/bin/env python3
"""Pure evidence transformation: continue review with less data, never raw fallback.

Detection/redaction and final verification are separate injected content stages.
This module has no filesystem, network, provider, approval or Git authority. Only
explicit content-uncertainty exceptions become opaque evidence. Operational and
integrity failures remain errors in their owning layer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import BinaryIO, Callable

SCHEMA = 1
POLICY = "continue-with-redaction-v1"
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_REPORTED_RANGES = 128
STATES = frozenset({"exact", "redacted", "withheld"})
REASONS = frozenset({
    "unchanged", "recognized-content", "uncertain-content", "unsupported-text",
    "input-too-large", "output-too-large", "verification-uncertain", "bundle-withheld",
})
WITHHELD_TEXT = (
    b"[EVIDENCE WITHHELD BY EVIDENCE SANITIZER]\n"
    b"No source text is available in this representation.\n"
    b"Use Verdict: INSUFFICIENT_EVIDENCE and cite review-target-evidence.md.\n"
    b"Explain which missing source evidence prevents a correctness assessment.\n"
    b"Do not infer correctness or acceptance of hidden code.\n"
    b"Do not recover hidden originals through tools or another transport.\n"
)
WITHHELD_CONTEXT = (
    b"Review the available evidence below. The original context and source tree\n"
    b"were also withheld because the boundaries of sensitive content were uncertain.\n"
    b"Report the limits of this review; hidden material has not been reviewed.\n"
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def line_count(data: bytes) -> int:
    # Count physical LF-delimited lines, not Unicode or vertical-tab separators.
    return data.count(b"\n") + int(bool(data) and not data.endswith(b"\n"))


def is_text(data: bytes) -> bool:
    if b"\0" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def changed_ranges(original: bytes, visible: bytes) -> tuple[tuple[tuple[int, int], ...], bool]:
    if original == visible:
        return (), True
    original_lines = original.split(b"\n")
    visible_lines = visible.split(b"\n")
    total = line_count(original)
    if line_count(visible) != total:
        return ((1, total),) if total else (), False
    ranges: list[tuple[int, int]] = []
    for number, (before, after) in enumerate(zip(original_lines, visible_lines), 1):
        if number > total or before == after:
            continue
        if ranges and ranges[-1][1] == number - 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
            if len(ranges) > MAX_REPORTED_RANGES:
                return ((1, total),), False
    return tuple(ranges), True


@dataclass(frozen=True)
class SanitizedEvidence:
    text: bytes
    state: str
    reason: str
    source_sha256: str
    source_bytes: int
    source_lines: int
    changed_input_line_ranges: tuple[tuple[int, int], ...]
    exact_line_ranges: bool

    def report(self) -> dict[str, object]:
        return {
            "schema": SCHEMA,
            "component": "evidence-sanitizer",
            "policy": POLICY,
            "state": self.state,
            "reason": self.reason,
            "review_scope": "none" if self.state == "withheld" else "visible-only",
            "hidden_content_reviewed": False,
            "source_sha256": self.source_sha256,
            "source_bytes": self.source_bytes,
            "source_lines": self.source_lines,
            "visible_sha256": digest(self.text),
            "visible_bytes": len(self.text),
            "changed_input_line_ranges": [list(item) for item in self.changed_input_line_ranges],
            "exact_line_ranges": self.exact_line_ranges,
            "line_mapping_available": self.state != "withheld" and self.exact_line_ranges,
        }

    def wire_bytes(self) -> bytes:
        return (json.dumps(
            {"report": self.report(), "text": self.text.decode("utf-8")},
            sort_keys=True, ensure_ascii=True, separators=(",", ":"),
        ) + "\n").encode("utf-8")

    def notice(self) -> bytes:
        if self.state == "exact":
            message = "No transformation was required by the configured detectors. This is not a proof that all secrets were detected."
        elif self.state == "redacted":
            message = "Some source content was masked. Review only the visible representation; hidden content is not reviewed."
        else:
            message = "All source content was withheld. Return an insufficient-evidence assessment, not acceptance of hidden code."
        report = json.dumps(self.report(), sort_keys=True, separators=(",", ":"))
        return (
            "<!-- CRITIC_SANITIZATION_REPORT_V1\n" + report + "\n-->\n"
            "Evidence Sanitizer: " + message + "\n"
        ).encode("ascii")


def withheld_identity(source_sha256: str, source_bytes: int, source_lines: int,
                      *, reason: str) -> SanitizedEvidence:
    if reason not in REASONS - {"unchanged", "recognized-content"}:
        raise ValueError("invalid withholding reason")
    return SanitizedEvidence(
        WITHHELD_TEXT, "withheld", reason, source_sha256, source_bytes, source_lines,
        ((1, source_lines),) if source_lines else (), True,
    )


def withhold(data: bytes, *, reason: str = "bundle-withheld") -> SanitizedEvidence:
    return withheld_identity(digest(data), len(data), line_count(data), reason=reason)


def sanitize(data: bytes, *, redact: Callable[[bytes], bytes],
             verify: Callable[[bytes], None],
             content_errors: tuple[type[Exception], ...],
             max_bytes: int = MAX_INPUT_BYTES) -> SanitizedEvidence:
    """Return exact/redacted/opaque bytes for completely acquired content.

    Do not pass OSError, PermissionError, Exception, BaseException or a generic
    host exception as content_errors. In particular this is not an execution,
    authorization or integrity-error recovery API.
    """
    if type(data) is not bytes or type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("sanitizer requires bytes and a positive integer limit")
    if not content_errors or any(
        not isinstance(item, type) or not issubclass(item, Exception)
        or issubclass(OSError, item) or issubclass(item, OSError)
        for item in content_errors
    ):
        raise ValueError("only specific content errors may be transformed")
    if len(data) > max_bytes:
        return withhold(data, reason="input-too-large")
    if not is_text(data):
        return withhold(data, reason="unsupported-text")
    try:
        visible = redact(data)
    except content_errors:
        # Exception text may contain the source or a credential. Never copy it.
        return withhold(data, reason="uncertain-content")
    if type(visible) is not bytes:
        raise TypeError("redactor returned an invalid result type")
    if len(visible) > max_bytes:
        return withhold(data, reason="output-too-large")
    if not is_text(visible):
        return withhold(data, reason="verification-uncertain")
    try:
        verify(visible)
    except content_errors:
        return withhold(data, reason="verification-uncertain")
    ranges, exact = changed_ranges(data, visible)
    return SanitizedEvidence(
        visible, "exact" if visible == data else "redacted",
        "unchanged" if visible == data else "recognized-content",
        digest(data), len(data), line_count(data), ranges, exact,
    )


def sanitize_stream(stream: BinaryIO, *, transform: Callable[[bytes], SanitizedEvidence],
                    max_bytes: int = MAX_INPUT_BYTES) -> SanitizedEvidence:
    """Hash the complete stream; never label a truncated prefix as the source.

    Above the input budget retain only aggregate identity, then return opaque
    evidence. Read failures propagate: there is no proved complete source then.
    """
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("stream limit must be a positive integer")
    sha = hashlib.sha256()
    parts: list[bytes] = []
    total = newlines = 0
    last = b""
    while chunk := stream.read(64 * 1024):
        sha.update(chunk)
        total += len(chunk)
        newlines += chunk.count(b"\n")
        last = chunk[-1:]
        if total <= max_bytes:
            parts.append(chunk)
        else:
            parts.clear()
    if total > max_bytes:
        return withheld_identity(sha.hexdigest(), total, newlines + int(last != b"\n"),
                                 reason="input-too-large")
    return transform(b"".join(parts))


def decode_wire(raw: bytes, source: bytes) -> SanitizedEvidence:
    """Validate the bounded worker result against the exact caller input.

    A corrupt protocol is an integrity error, not permission to send raw bytes
    or reinterpret an unknown worker/host failure as a content decision.
    """
    def invalid() -> ValueError:
        return ValueError("invalid Evidence Sanitizer result")

    if len(raw) > MAX_INPUT_BYTES * 6 + 65_536:
        raise invalid()

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise invalid()
            result[key] = value
        return result

    try:
        value = json.loads(raw, object_pairs_hook=unique_object)
        if type(value) is not dict or set(value) != {"report", "text"}:
            raise invalid()
        report = value["report"]
        if type(report) is not dict or type(value["text"]) is not str:
            raise invalid()
        visible = value["text"].encode("utf-8")
        ranges = report["changed_input_line_ranges"]
        if type(ranges) is not list or len(ranges) > MAX_REPORTED_RANGES:
            raise invalid()
        previous = 0
        source_lines = line_count(source)
        for item in ranges:
            if (type(item) is not list or len(item) != 2
                    or any(type(number) is not int for number in item)
                    or not previous < item[0] <= item[1] <= source_lines):
                raise invalid()
            previous = item[1]
        if (report["state"] not in STATES or report["reason"] not in REASONS
                or type(report["exact_line_ranges"]) is not bool
                or not is_text(visible) or len(visible) > MAX_INPUT_BYTES):
            raise invalid()
        result = SanitizedEvidence(
            visible, report["state"], report["reason"], digest(source), len(source),
            line_count(source), tuple(tuple(item) for item in ranges), report["exact_line_ranges"],
        )
        if json.dumps(result.report(), sort_keys=True) != json.dumps(report, sort_keys=True):
            raise invalid()
        if result.state == "withheld":
            if result != withhold(source, reason=result.reason):
                raise invalid()
        else:
            state = "exact" if visible == source else "redacted"
            reason = "unchanged" if state == "exact" else "recognized-content"
            expected_ranges, exact = changed_ranges(source, visible)
            if (result.state, result.reason, result.changed_input_line_ranges, result.exact_line_ranges) != (
                state, reason, expected_ranges, exact
            ):
                raise invalid()
        return result
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError):
        raise invalid() from None
