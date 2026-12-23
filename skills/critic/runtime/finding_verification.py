"""Pure, shadow-only verification of independently supplied finding claims.

No model invocation, host review transition, terminal attestation, file I/O or
integration authority is implemented here. A trusted current-run controller must
construct VerificationRequest from original (immutable) review receipts.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .core import MAX_REVIEW_LENSES, ContractError, parse_json

MAX_PACKET_BYTES = 65536
MAX_FINDINGS = 32
MAX_EVIDENCE = 8
HASH = re.compile(r"[0-9a-f]{64}\Z")
ROLES = frozenset(("general", "specialist", "strong", "frontier"))
SEVERITIES = frozenset(("P0", "P1", "P2", "P3"))
DECISIONS = frozenset(("confirmed", "refuted", "needs_evidence"))
RESPONSE_FIELDS = frozenset(("schema", "target_sha256", "results"))
RESULT_FIELDS = frozenset(("finding_id", "source_review_sha256", "source_role",
                           "source_lenses", "severity", "decision", "evidence", "limitations"))


class FindingVerificationError(ContractError):
    """Value-free validation failure; untrusted review prose is never echoed."""


def check(condition: bool, code: str) -> None:
    if not condition:
        raise FindingVerificationError(code)


def valid_hash(value: object) -> bool:
    return type(value) is str and HASH.fullmatch(value) is not None


def bounded_text(value: object, *, limit: int = 4000) -> bool:
    if type(value) is not str or not value.strip() or "\x00" in value:
        return False
    try:
        return len(value.encode("utf-8", "strict")) <= limit
    except UnicodeError:
        return False


@dataclass(frozen=True)
class OriginalFinding:
    """Trusted input derived from one original reviewer attempt and its finding."""

    finding_id: str
    source_review_sha256: str
    source_role: str
    source_lenses: tuple[str, ...]
    severity: str

    def __post_init__(self) -> None:
        check(bounded_text(self.finding_id, limit=256), "invalid-original-id")
        check(valid_hash(self.source_review_sha256), "invalid-original-review")
        check(type(self.source_role) is str and self.source_role in ROLES, "invalid-original-role")
        check(type(self.severity) is str and self.severity in SEVERITIES, "invalid-original-severity")
        check(type(self.source_lenses) is tuple and len(self.source_lenses) <= MAX_REVIEW_LENSES
              and all(bounded_text(v, limit=80) for v in self.source_lenses)
              and len(set(self.source_lenses)) == len(self.source_lenses), "invalid-original-lenses")


@dataclass(frozen=True)
class VerificationRequest:
    """A Host-owned frozen target and exact finding set, not model-supplied state."""

    target_sha256: str
    findings: tuple[OriginalFinding, ...]

    def __post_init__(self) -> None:
        check(valid_hash(self.target_sha256), "invalid-frozen-target")
        check(type(self.findings) is tuple and 0 < len(self.findings) <= MAX_FINDINGS
              and all(isinstance(f, OriginalFinding) for f in self.findings), "invalid-original-findings")
        check(len({f.finding_id for f in self.findings}) == len(self.findings), "duplicate-original-id")


@dataclass(frozen=True)
class FindingAssessment:
    finding_id: str
    decision: str
    evidence: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class ValidatedVerification:
    """Advisory evidence only. Cannot mutate raw verdicts or approve integration."""

    target_sha256: str
    results: tuple[FindingAssessment, ...]


def _statements(value: object, name: str) -> tuple[str, ...]:
    check(type(value) is list and len(value) <= MAX_EVIDENCE, "invalid-" + name)
    check(all(bounded_text(v) for v in value), "invalid-" + name + "-text")
    check(len(set(value)) == len(value), "duplicate-" + name)
    return tuple(value)


def parse_finding_verification(raw: str, *, expected: VerificationRequest) -> ValidatedVerification:
    """Validate ONE complete response. Any error rejects the whole batch.

    No gate transitions occur here, even when a P0/P1 finding is 'refuted'.
    No trusted identity, tool lifecycle or independent source evidence is
    inferred from model text. The Host must validate those separately.
    """
    check(isinstance(expected, VerificationRequest), "missing-trusted-request")
    check(type(raw) is str, "invalid-response-type")
    try:
        payload = raw.encode("utf-8", "strict")
    except UnicodeError:
        raise FindingVerificationError("invalid-response-utf8") from None
    check(0 < len(payload) <= MAX_PACKET_BYTES, "response-size")
    try:
        body = parse_json(raw)
    except (ContractError, ValueError):
        raise FindingVerificationError("invalid-json") from None

    check(type(body) is dict and set(body) == RESPONSE_FIELDS, "invalid-response-fields")
    check(type(body["schema"]) is int and body["schema"] == 1, "unsupported-schema")
    check(body["target_sha256"] == expected.target_sha256, "target-mismatch")
    rows = body["results"]
    check(type(rows) is list, "invalid-results")
    check(len(rows) == len(expected.findings), "finding-count-mismatch")
    originals = {entry.finding_id: entry for entry in expected.findings}
    seen = set()
    parsed = []
    for item in rows:
        check(type(item) is dict and set(item) == RESULT_FIELDS, "invalid-result-fields")
        ident = item["finding_id"]
        check(type(ident) is str and ident in originals, "foreign-finding-id")
        check(ident not in seen, "duplicate-finding-id")
        seen.add(ident)
        original = originals[ident]
        check(item["source_review_sha256"] == original.source_review_sha256, "source-review-mismatch")
        check(item["source_role"] == original.source_role, "source-role-mismatch")
        check(type(item["source_lenses"]) is list
              and tuple(item["source_lenses"]) == original.source_lenses, "source-lenses-mismatch")
        check(item["severity"] == original.severity, "source-severity-mismatch")
        decision = item["decision"]
        check(type(decision) is str and decision in DECISIONS, "invalid-decision")
        evidence = _statements(item["evidence"], "evidence")
        limitations = _statements(item["limitations"], "limitations")
        if decision == "needs_evidence":
            check(bool(limitations), "needs-evidence-without-limitation")
        else:
            check(bool(evidence) and not limitations, "unproven-final-decision")
        parsed.append(FindingAssessment(ident, decision, evidence, limitations))
    check(seen == set(originals), "finding-set-mismatch")
    return ValidatedVerification(expected.target_sha256, tuple(parsed))
