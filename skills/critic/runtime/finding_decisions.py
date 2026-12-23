"""Pure contract for the merged finding verifier: one fix/accept/drop per root cause.

Nothing here calls a model, Git or a gate. A trusted current-run controller builds
the request from immutable reviewer attempts and passes a target reader. The rules
that keep a verifier from quietly waiving a blocker live here, in code:

- every sent finding appears in exactly one cluster, or the whole batch is rejected;
- a citation must quote a whole line that really exists at the reviewed head;
- closing a blocker must cite a file the finding names or the diff changed;
- only a Frontier verifier call can close a blocker, whoever reported it;
- anything that fails those checks stays open as `needs_evidence`, never accepted.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Callable, Sequence

from .core import ContractError, parse_json

SCHEMA = 2
MAX_RESPONSE_BYTES = 262144
MAX_FINDINGS = 32
MAX_CITATIONS = 8
MAX_LIMITATIONS = 8
CITATION_WINDOW = 3
DECISIONS = ("fix", "accept", "drop", "needs_evidence")
SEVERITIES = ("P0", "P1", "P2", "P3")
BLOCKING = frozenset(("P0", "P1"))
ROLES = frozenset(("external", "general", "specialist", "strong", "frontier"))
HASH = re.compile(r"[0-9a-f]{64}\Z")
RESPONSE_FIELDS = frozenset(("schema", "target_sha256", "clusters"))
CLUSTER_FIELDS = frozenset(("finding_ids", "title", "assessed_severity", "decision", "reason",
                            "citations", "limitations"))
CITATION_FIELDS = frozenset(("path", "line", "quote"))

# Fixed, value-free reasons a decision was reduced to needs_evidence.
CITATION_UNVERIFIED = "citation-not-found-at-reviewed-head"
BLOCKER_NEEDS_FRONTIER = "blocker-refutation-needs-a-frontier-verifier"
CONTRADICTORY = "decision-contradicts-assessed-severity"
CITATION_UNRELATED = "blocker-refutation-cites-nothing-the-finding-or-diff-names"
TARGET_SCOPES_UNPROVEN = "blocker-refutation-does-not-cover-frozen-target-scopes"
MIN_QUOTE_ALNUM = 4


class DecisionContractError(ContractError):
    """Value-free failure: untrusted model text is never echoed."""


def check(condition: bool, code: str) -> None:
    if not condition:
        raise DecisionContractError(code)


def severity_rank(severity: str) -> int:
    return SEVERITIES.index(severity)


def bounded(value: object, limit: int = 4000) -> bool:
    if type(value) is not str or not value.strip() or "\x00" in value:
        return False
    try:
        return len(value.encode("utf-8", "strict")) <= limit
    except UnicodeError:
        return False


@dataclass(frozen=True)
class Claim:
    """One reviewer finding, frozen from the original attempt by the controller."""
    finding_id: str
    source_role: str
    severity: str

    def __post_init__(self) -> None:
        check(bounded(self.finding_id, 256), "invalid-claim-id")
        check(self.source_role in ROLES, "invalid-claim-role")
        check(self.severity in SEVERITIES, "invalid-claim-severity")


@dataclass(frozen=True)
class Request:
    target_sha256: str
    claims: tuple[Claim, ...]
    closes_blockers: bool
    target_ids: tuple[str, ...] = ()
    claim_targets: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        check(type(self.target_sha256) is str and HASH.fullmatch(self.target_sha256) is not None,
              "invalid-frozen-target")
        check(type(self.claims) is tuple and 0 < len(self.claims) <= MAX_FINDINGS, "invalid-claims")
        check(len({c.finding_id for c in self.claims}) == len(self.claims), "duplicate-claim-id")
        check(type(self.closes_blockers) is bool, "invalid-verifier-authority")
        check(type(self.target_ids) is tuple and len(self.target_ids) <= 16
              and all(type(t) is str and HASH.fullmatch(t) for t in self.target_ids)
              and len(set(self.target_ids)) == len(self.target_ids), "invalid-target-set")
        check(type(self.claim_targets) is tuple, "invalid-claim-targets")
        if self.target_ids:
            check(len(self.target_ids) >= 2 and len(self.claim_targets) == len(self.claims), "invalid-claim-targets")
            check(all(type(row) is tuple and len(row) == 2 and type(row[0]) is str
                      and type(row[1]) is tuple and row[1] and all(type(t) is str for t in row[1])
                      and len(set(row[1])) == len(row[1])
                      and set(row[1]) <= set(self.target_ids) for row in self.claim_targets), "invalid-claim-targets")
            check(len(dict(self.claim_targets)) == len(self.claims)
                  and set(dict(self.claim_targets)) == {c.finding_id for c in self.claims}, "invalid-claim-targets")
        else:
            check(not self.claim_targets, "invalid-claim-targets")


@dataclass(frozen=True)
class Citation:
    path: str
    line: int
    quote: str
    target_id: str | None = None


@dataclass(frozen=True)
class Cluster:
    finding_ids: tuple[str, ...]
    title: str
    source_severity: str
    assessed_severity: str
    decision: str
    reason: str
    citations: tuple[Citation, ...]
    limitations: tuple[str, ...]

    @property
    def open_blocker(self) -> bool:
        """Still blocks delivery: a blocker confirmed, or one nobody refuted."""
        if self.decision == "needs_evidence":
            return self.source_severity in BLOCKING or self.assessed_severity in BLOCKING
        return self.decision == "fix" and self.assessed_severity in BLOCKING


def _citation(value: object, request: Request) -> Citation:
    fields = CITATION_FIELDS | {"target_id"} if request.target_ids else CITATION_FIELDS
    check(type(value) is dict and set(value) == fields, "invalid-citation-fields")
    target_id = value.get("target_id")
    if request.target_ids:
        check(type(target_id) is str and target_id in request.target_ids, "foreign-citation-target")
    path, line, quote = value["path"], value["line"], value["quote"]
    check(bounded(path, 1024), "invalid-citation-path")
    parts = path.split("/")
    check(not path.startswith(("/", "-")) and ".." not in parts and "." not in parts[1:]
          and "\n" not in path, "invalid-citation-path")
    check(type(line) is int and line >= 1, "invalid-citation-line")
    # Bounded by the response size: a whole long source line must stay citable.
    check(bounded(quote, MAX_RESPONSE_BYTES) and "\n" not in quote.strip(), "invalid-citation-quote")
    return Citation(path[2:] if path.startswith("./") else path, line, quote, target_id)


def _strings(value: object, code: str) -> tuple[str, ...]:
    check(type(value) is list and len(value) <= MAX_LIMITATIONS and all(bounded(v) for v in value), code)
    return tuple(value)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def citation_exists(citation: Citation, read: Callable[[str], Sequence[str] | None]) -> bool:
    """The quoted line must exist, whole, near the cited line at the reviewed head."""
    try:
        lines = read(citation.path)
    except Exception:
        return False
    if lines is None or citation.line > len(lines):
        return False
    quote = _collapse(citation.quote)
    if sum(ch.isalnum() for ch in quote) < MIN_QUOTE_ALNUM:
        return False  # A lone brace exists in every file and proves nothing was read.
    start = max(0, citation.line - 1 - CITATION_WINDOW)
    # A whole line, not a substring: "return" alone would match almost anywhere.
    return any(quote == _collapse(line) for line in lines[start:citation.line + CITATION_WINDOW])


def _settle(cluster: Cluster, request: Request, read: Callable[[str], Sequence[str] | None],
            relevant: Callable[[tuple[str, ...], str], bool]) -> Cluster:
    """Apply the deterministic rules. A failed rule leaves the claim open, never closed."""
    def open_with(code: str) -> Cluster:
        return replace(cluster, decision="needs_evidence", limitations=(*cluster.limitations, code))

    if cluster.decision == "needs_evidence":
        return cluster
    if not all(citation_exists(c, (lambda path, ident=c.target_id: read(ident, path))
                               if request.target_ids else read) for c in cluster.citations):
        return open_with(CITATION_UNVERIFIED)
    if cluster.decision == "accept" and cluster.assessed_severity in BLOCKING:
        return open_with(CONTRADICTORY)
    if cluster.decision == "fix" and cluster.assessed_severity == "P3":
        return open_with(CONTRADICTORY)  # P3 is optional and cannot request work.
    closes_blocker = cluster.source_severity in BLOCKING and not cluster.open_blocker
    if closes_blocker:
        is_relevant = lambda c: (relevant(cluster.finding_ids, c.target_id, c.path)
                                 if request.target_ids else relevant(cluster.finding_ids, c.path))
        if not any(is_relevant(c) for c in cluster.citations):
            return open_with(CITATION_UNRELATED)
        if request.target_ids:
            scopes = dict(request.claim_targets)
            required = {target for ident in cluster.finding_ids for target in scopes[ident]}
            covered = {c.target_id for c in cluster.citations if is_relevant(c)}
            if not required <= covered:
                return open_with(TARGET_SCOPES_UNPROVEN)
        if not request.closes_blockers:
            return open_with(BLOCKER_NEEDS_FRONTIER)
    return cluster


def parse(raw: str, *, expected: Request, read: Callable[[str], Sequence[str] | None],
          relevant: Callable[[tuple[str, ...], str], bool]) -> tuple[Cluster, ...]:
    """Validate ONE complete response. Shape or identity errors reject the whole batch."""
    check(isinstance(expected, Request), "missing-trusted-request")
    check(type(raw) is str, "invalid-response-type")
    try:
        size = len(raw.encode("utf-8", "strict"))
    except UnicodeError:
        raise DecisionContractError("invalid-response-utf8") from None
    check(0 < size <= MAX_RESPONSE_BYTES, "response-size")
    try:
        body = parse_json(raw)
    except (ContractError, ValueError):
        raise DecisionContractError("invalid-json") from None
    check(type(body) is dict and set(body) == RESPONSE_FIELDS, "invalid-response-fields")
    check(type(body["schema"]) is int and body["schema"] == (3 if expected.target_ids else SCHEMA), "unsupported-schema")
    check(body["target_sha256"] == expected.target_sha256, "target-mismatch")
    rows = body["clusters"]
    check(type(rows) is list and rows, "invalid-clusters")
    claims = {c.finding_id: c for c in expected.claims}
    seen: set[str] = set()
    result = []
    for row in rows:
        check(type(row) is dict and set(row) == CLUSTER_FIELDS, "invalid-cluster-fields")
        ids = row["finding_ids"]
        check(type(ids) is list and ids and all(type(i) is str for i in ids), "invalid-cluster-ids")
        check(len(set(ids)) == len(ids), "duplicate-finding-id")
        check(set(ids) <= claims.keys(), "foreign-finding-id")
        check(not seen & set(ids), "finding-in-two-clusters")
        seen |= set(ids)
        decision, assessed = row["decision"], row["assessed_severity"]
        check(type(decision) is str and decision in DECISIONS, "invalid-decision")
        check(type(assessed) is str and assessed in SEVERITIES, "invalid-assessed-severity")
        check(bounded(row["title"], 400), "invalid-cluster-title")
        check(bounded(row["reason"]), "invalid-cluster-reason")
        check(type(row["citations"]) is list and len(row["citations"]) <= MAX_CITATIONS, "invalid-citations")
        citations = tuple(_citation(c, expected) for c in row["citations"])
        limitations = _strings(row["limitations"], "invalid-limitations")
        if decision == "needs_evidence":
            check(bool(limitations), "needs-evidence-without-limitation")
        else:
            # A decision without a checked line of code is an opinion on the finding's text.
            check(bool(citations) and not limitations, "unproven-final-decision")
        members = [claims[i] for i in ids]
        source = min((c.severity for c in members), key=severity_rank)
        result.append(_settle(Cluster(tuple(ids), row["title"], source, assessed, decision, row["reason"],
                                      citations, limitations), expected, read, relevant))
    check(seen == claims.keys(), "finding-set-mismatch")
    return tuple(result)
