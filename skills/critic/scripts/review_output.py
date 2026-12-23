"""Deterministic minimum-quality checks for provider review text.

This module deliberately does not try to judge whether a review is *correct*.
It rejects provider/tool narration and thin verdicts that name no concrete
inspected surface. Those responses are preserved as immutable provider
outputs, but they must never satisfy Critic coverage.
"""

from __future__ import annotations

import re
import unicodedata


_TOOL_PLACEHOLDER = re.compile(
    r"^\s*(?:[*_`~]+\s*)?\[(?:tool|search|read|command):[^]]+\]"
    r"(?:\s*[*_`~]+)?[.!]?\s*$",
    re.IGNORECASE,
)
_ACTIVITY_VERB = (
    r"(?:searched|read|ran|run|checked|edited|viewed|listed|opened|"
    r"inspected|examined|reviewed|analy[sz]ed|traced|investigated|scanned|"
    r"verified|tested|used|called|executed|looked|assessed|audited|studied|"
    r"walked(?:\s+through)?)"
)
_ACTIVITY_PREFIX = re.compile(
    r"^\s*(?:[*_`~]+\s*)?(?:(?:i|we)\s+)?"
    + _ACTIVITY_VERB
    + r"\b",
    re.IGNORECASE,
)
_AGENT_ACTIVITY_PREFIX = re.compile(
    r"^\s*(?:the|a|an)\s+"
    r"(?:reviewer|specialist|agent|provider|model|assistant|author|system)\s+"
    + _ACTIVITY_VERB
    + r"\b",
    re.IGNORECASE,
)
_FIRST_PERSON_ACTIVITY_CLAUSE = re.compile(
    r"\b(?:i|we)\s+" + _ACTIVITY_VERB + r"\b",
    re.IGNORECASE,
)
_AGENT_ACTIVITY_CLAUSE = re.compile(
    r"\b(?:the|a|an)\s+"
    r"(?:reviewer|specialist|agent|provider|model|assistant|author|system)\s+"
    + _ACTIVITY_VERB
    + r"\b",
    re.IGNORECASE,
)
_PASSIVE_ACTIVITY_CLAUSE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+"
    + _ACTIVITY_VERB
    + r"\b",
    re.IGNORECASE,
)
_NOMINAL_ACTIVITY_CLAUSE = re.compile(
    r"\b(?:(?:an?|the)\s+)?"
    r"(?:inspection|review|analysis|audit|scan|check|search|verification)\s+of\s+",
    re.IGNORECASE,
)
_NOMINAL_ACTIVITY_PREFIX = re.compile(
    r"^\s*(?:the\s+)?"
    r"(?:inspection|review|analysis|audit|scan|check|search|verification)"
    r"(?:\s+of)?\s+",
    re.IGNORECASE,
)
_FIRST_PERSON_PREFIX = re.compile(
    r"^\s*(?:[*_`~]+\s*)?(?:i|we)\b",
    re.IGNORECASE,
)
_REVIEW_ACTION = (
    r"(?:start(?:\s+by)?|first\s+|check|inspect|examine|read|search|look|review|"
    r"analy[sz]e|verify|investigate|trace|open|scan|run|execute|test|use|call|"
    r"assess|audit|study|walk(?:\s+through)?)"
)
_TECHNICAL_PREDICATE = (
    r"(?:validated|handled|enforced|bounded|preserved|anchored|bound|covered|"
    r"retryable|idempotent|atomic|durable|redacted|isolated|immutable|authorized|"
    r"rejected)"
)
_ACTIVE_RESULT_VERB = (
    r"(?:found|identified|confirmed|observed|detected|revealed|verified|"
    r"demonstrated|established|concluded|show|showed|returned|prevent|"
    r"prevents|prevented|allow|allows|allowed|cause|causes|caused|"
    r"support|supports|supported|reject|rejects|rejected|return|returns|"
    r"overflows|overflowed|overflow|block|blocks|blocked)"
)
_ACTIVE_RESULT_CLAUSE = re.compile(
    r"\b" + _ACTIVE_RESULT_VERB + r"\b(?P<object>[^.!?\n]{1,200})",
    re.IGNORECASE,
)
_GENERIC_RESULT_OBJECT = re.compile(
    r"^\s*(?:"
    r"(?:that\s+)?(?:it|this|that)\s+(?:(?:is|was|has)\s+)?"
    r"(?:complete|completed|passed|failed|fine|safe|correct|acceptable|"
    r"successful|rejected)|"
    r"(?:it|this)\s+(?:passed|failed|worked|succeeded)\s+"
    r"(?:my|the)\s+(?:initial|quick|full|basic)?\s*"
    r"(?:review|check|test)|"
    r"(?:the\s+|my\s+|an?\s+)?"
    r"(?:review|check|test|report|output|result|response|inspection|process)"
    r"\s*(?:(?:is|was|has)\s+)?"
    r"(?:complete|completed|passed|failed|fine|safe|correct|acceptable|"
    r"successful)|"
    r"(?:the\s+|my\s+|an?\s+)?"
    r"(?:review|check|test|report|output|result|response|inspection|process)|"
    r"(?:the|my)\s+(?:initial|quick|full|basic)\s+"
    r"(?:review|check|test)|"
    r"(?:a|the)\s+(?:complete|completed|successful|finished)\s+"
    r"(?:review|check|test|report|result)|"
    r"(?:nothing|all\s+good|success(?:fully)?|ok(?:ay)?)|"
    r"no\s+(?:blocking\s+|actionable\s+|material\s+)?"
    r"(?:findings?|issues?|problems?|blockers?|concerns?|risks?|defects?|"
    r"errors?|bugs?|flaws?)"
    r")\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_EMPTY_RESULT_WORDS = frozenset(
    """
    a an the it this that these those i me my mine myself you your yours yourself
    yourselves we us our ours ourselves he him his himself she her hers herself
    they them their theirs themselves its itself no none one ones nobody someone
    somebody something any anyone anybody anything every everyone everybody
    everything some each either neither all both another other many few several
    enough much little more most less fewer what which whose whatever whoever
    whichever whomever who whom where when how why here there somewhere anywhere
    everywhere nowhere such same else own of and or but as for to from with
    without by at in on into onto under over between among through within beyond
    before after during since until above below
    """.split()
)
_EMPTY_NOMINAL_RESULT_OBJECT = re.compile(
    r"^\s*(?:(?:a|an|the|this|that|these|those|some|any|each|every|another|"
    r"other|my|your|his|her|its|our|their)\s+)?"
    r"(?:file|path|function|method|symbol|entry|result|"
    r"output|response|value|item|thing|object|record|data|content|text|"
    r"payload|status)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_RESULT_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_FAILED_WITH_DETAIL = re.compile(
    r"\bfailed\s+(?:with|at|when|because|due\s+to|on)\s+"
    r"[^.!?\n]{2,200}",
    re.IGNORECASE,
)
_PASSIVE_TECHNICAL_RESULT = re.compile(
    r"(?P<subject>[^.!?\n]{1,160}?)\s+"
    r"\b(?:is|are|was|were|be|been|being)\s+(?:not\s+)?"
    + _TECHNICAL_PREDICATE
    + r"\b",
    re.IGNORECASE,
)
_PASSIVE_RESULT = re.compile(
    r"(?P<subject>[^.!?\n]{2,160}?)\s+"
    r"(?:is|are|was|were|be|been|being)\s+(?:found|returned)\b",
    re.IGNORECASE,
)
_REFERENCE_RESULT_TOKEN = (
    r"(?:`[^`\n]{2,160}`|"
    r"[A-Za-z_][A-Za-z0-9_]*\(\)|"
    r"[A-Za-z0-9_.-]+(?:[/.:#]+[A-Za-z0-9_.-]+)+(?:\(\))?|"
    r"(?:lines?|sections?|requirements?|criteria|criterion|options?)\s+"
    r"[A-Za-z0-9_`'\"][A-Za-z0-9_`'\".-]*)"
)
_REFERENCE_ONLY_RESULT_FRAGMENT = re.compile(
    r"^\s*(?:(?:the|a|an)\s+)?"
    r"(?:(?:file|path|function|method|symbol|entry)\s+(?:at\s+)?)?"
    + _REFERENCE_RESULT_TOKEN
    + r"\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_CODE_RESULT_LITERAL = re.compile(
    r"^`(?:None|True|False|null|true|false|-?\d+(?:\.\d+)?)`$"
)
_REFERENCE_ONLY_PASSIVE_RESULT_LINE = re.compile(
    r"^\s*(?:(?:the|a|an)\s+)?"
    r"(?:(?:file|path|function|method|symbol|entry)\s+(?:at\s+)?)?"
    + _REFERENCE_RESULT_TOKEN
    + r"\s+(?:is|are|was|were|be|been|being)\s+(?:found|returned)"
    r"\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_REFERENCE_ONLY_ACTIVE_RESULT_LINE = re.compile(
    r"\b(?:found|returned)\s+(?P<object>"
    + _REFERENCE_RESULT_TOKEN
    + r")\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_THIN_ACTIVITY_ASSESSMENT = re.compile(
    r"(?:\b(?:found|confirmed|verified)\s+"
    r"(?:the\s+output\s+(?:fine|ok(?:ay)?|good|safe|correct|sound|working|acceptable)|"
    r"everything\s+(?:fine|ok(?:ay)?|good|safe|correct|sound|working|acceptable)|"
    r"it\s+(?:is|was|looks?|seems?|appears?)\s+"
    r"(?:fine|ok(?:ay)?|good|safe|correct|sound|working|acceptable))\b|"
    r"\b(?:it|this|that|(?:the\s+)?(?:code|implementation|result|output))\s+"
    r"(?:[^!?\n]{1,160}?\s+)?"
    r"(?:is|was|looks?|seems?|appears?)\s+"
    r"(?:fine|ok(?:ay)?|good|safe|correct|sound|working|acceptable)\b|"
    r"\bno\s+(?:blocking\s+|actionable\s+|material\s+)?"
    r"(?:issues?|problems?|blockers?|findings?|concerns?|risks?|defects?|"
    r"errors?|bugs?|flaws?)\b)",
    re.IGNORECASE,
)
_GENERIC_CAUSAL_RESULT = re.compile(
    r"\b(?:it|this|that|(?:the\s+)?"
    r"(?:output|result|code|implementation|response|everything))\s+"
    r"(?:(?:is|was|looks?|seems?|appears?)\s+)?"
    r"(?:fine|ok(?:ay)?|good|safe|correct|sound|working|works?|"
    r"passes?|passed|succeeds?|succeeded|fails?|failed|completed|"
    r"returned(?:\s+(?:successfully|success|ok))?)\b",
    re.IGNORECASE,
)
_GENERIC_REFERENCE_ASSESSMENT = re.compile(
    r"(?:"
    r"(?:is|was|looks?|seems?|appears?)\s+"
    r"(?:fine|ok(?:ay)?|good|safe|correct|sound|working|acceptable)"
    r"|works?(?:\s+correctly)?|worked(?:\s+correctly)?|"
    r"passes?|passed|completed\s+successfully|"
    r"succeeds?(?:\s+successfully)?|succeeded(?:\s+successfully)?"
    r")\s*[.!]?\s*$",
    re.IGNORECASE,
)
_CAUSAL_CONNECTOR = re.compile(r"\b(?:because|since|as)\b", re.IGNORECASE)
_CLAUSE_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_TOOL_MARKER = re.compile(
    r"\[(?:tool|search|read|command)\s*:",
    re.IGNORECASE,
)
_SEMANTIC_FIELD_LABEL = re.compile(
    r"^[*_`~]*(?:evidence|inspected\s+surface|review\s+evidence|observation)"
    r"[*_`~]*\s*:\s*",
    re.IGNORECASE,
)
_PROCESS_NARRATION = re.compile(
    r"(?:"
    r"(?:(?:i|we)(?:'|’)ll|(?:i|we)\s+will|"
    r"let\s+me|(?:i(?:'|’)m|we(?:'|’)re)\s+going\s+to|"
    r"(?:i|we)\s+(?:am|are)\s+going\s+to)\s+"
    + _REVIEW_ACTION
    + r"|(?:(?:i|we)\s+)?(?:plan|intend|need|want|expect|aim|hope|try)\s+to\s+"
    + _REVIEW_ACTION
    + r"|(?:i|we)\s+(?:am|are)\s+about\s+to\s+"
    + _REVIEW_ACTION
    + r"|\babout\s+to\s+"
    + _REVIEW_ACTION
    + r"|\bnext\s+step\s+is\s+to\s+"
    + _REVIEW_ACTION
    + r"|first,?\s+(?:(?:i|we)(?:'|’)ll|(?:i|we)\s+will|let\s+me)"
    + r")\b",
    re.IGNORECASE,
)
_VERDICT_TOKEN = (
    r"(?:accept(?:ed)?|approv(?:e|ed)|rework|pass(?:ed)?|fail(?:ed)?|"
    r"request[ _-]+changes|changes[ _-]+requested|insufficient[ _-]+evidence)"
)
_VERDICT_LINE = re.compile(
    r"^(?:(?:verdict|conclusion|decision)\s*:\s*"
    + _VERDICT_TOKEN
    + r"\b.*|"
    + _VERDICT_TOKEN
    + r"(?:\s*[:—-]\s*.*|[.!]?))$",
    re.IGNORECASE,
)
_SIGNAL_PREFIX = re.compile(
    r"^(?:"
    r"(?:verdict|decision|conclusion)\s*:\s*"
    + _VERDICT_TOKEN
    + r"(?:\s*(?=$)|\s*[:—-]\s*|\s+)|"
    r"(?:finding\s+)?(?:\[\s*p[0-3]\s*\]|\(\s*p[0-3]\s*\)|p[0-3])\s*[:—-]\s*|"
    + _VERDICT_TOKEN
    + r"\s*[:—-]\s*)",
    re.IGNORECASE,
)
_SEVERITY_LINE = re.compile(
    r"^(?:finding\s+)?(?:\[p[0-3]\]|\(p[0-3]\)|p[0-3]\b)", re.IGNORECASE
)
_NO_FINDINGS_LINE = re.compile(
    r"^no\s+(?:blocking\s+|actionable\s+|material\s+)?"
    r"(?:findings?|issues?|blockers?)\b",
    re.IGNORECASE,
)
_CONCRETE_REFERENCE = re.compile(
    r"(?:`[^`\n]{2,160}(?:[/.:#()]|\btests?\b)[^`\n]*`|"
    r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+|"
    r"\b[A-Za-z_][A-Za-z0-9_]*\(\)|"
    r"\b(?:lines?|sections?|requirements?|criteria|criterion|options?)\s+"
    r"[A-Za-z0-9_`'\"])",
    re.IGNORECASE,
)


def normalized_signal_line(raw_line: str) -> str:
    """Remove Markdown decoration before matching a line-level verdict."""

    line = raw_line.strip()
    while True:
        updated = re.sub(r"^(?:>\s*|#{1,6}\s+|[-+*]\s+)", "", line, count=1)
        if updated == line:
            break
        line = updated.lstrip()
    return line.replace("**", "").replace("__", "").replace("`", "").strip()


def has_explicit_review_signal(text: str) -> bool:
    """Return whether a completed verdict/finding starts its own Markdown line."""

    return any(
        _VERDICT_LINE.match(line)
        or _SEVERITY_LINE.match(line)
        or _NO_FINDINGS_LINE.match(line)
        for line in map(normalized_signal_line, text.splitlines())
        if line
    )


def substantive_content_line(raw_line: str) -> str:
    """Strip Markdown decoration and semantic labels before quality checks."""

    line = raw_line.strip()
    while True:
        updated = re.sub(r"^(?:>\s*|#{1,6}\s+|[-+*]\s+)", "", line, count=1)
        updated = _SEMANTIC_FIELD_LABEL.sub("", updated, count=1).strip()
        if updated == line:
            break
        line = updated.lstrip()
    return _SIGNAL_PREFIX.sub("", line, count=1).strip()


def is_activity_led(line: str) -> bool:
    """Recognize first-person, impersonal, and agent activity clauses."""

    if any(
        prefix.match(line) is not None
        for prefix in (
            _FIRST_PERSON_PREFIX,
            _ACTIVITY_PREFIX,
            _AGENT_ACTIVITY_PREFIX,
            _NOMINAL_ACTIVITY_PREFIX,
        )
    ):
        return True
    return any(
        clause.search(line) is not None
        for clause in (
            _FIRST_PERSON_ACTIVITY_CLAUSE,
            _AGENT_ACTIVITY_CLAUSE,
            _PASSIVE_ACTIVITY_CLAUSE,
            _NOMINAL_ACTIVITY_CLAUSE,
        )
    )


def has_first_person_substantive_claim(line: str, reference_end: int) -> bool:
    """Accept a causal first-person finding without a verb-name allowlist."""

    if _FIRST_PERSON_PREFIX.match(line) is None:
        return False
    connector = _CAUSAL_CONNECTOR.search(line)
    if connector is None:
        return False
    if connector.end() > reference_end:
        return False
    return len(_CLAUSE_WORD.findall(line[reference_end:])) >= 2


def is_reference_only_result_fragment(fragment: str) -> bool:
    """Recognize a path/name echoed as a result without technical content."""

    fragment = _SEMANTIC_FIELD_LABEL.sub("", fragment.strip(), count=1).strip()
    if _CODE_RESULT_LITERAL.fullmatch(fragment) is not None:
        return False
    if "`" in fragment:
        if (
            fragment.startswith("`")
            and fragment.endswith("`")
            and fragment.count("`") == 2
        ):
            fragment = fragment[1:-1].strip()
        else:
            fragment = fragment.replace("`", "").strip()
    return _REFERENCE_ONLY_RESULT_FRAGMENT.fullmatch(fragment) is not None


def is_empty_result_object(fragment: str) -> bool:
    """Recognize a bare closed-class object without technical substance."""

    fragment = fragment.strip()
    # Preserve only strict code literals and the explicit capitalized None value.
    if _CODE_RESULT_LITERAL.fullmatch(fragment) is not None or fragment == "None":
        return False
    if "`" in fragment:
        if (
            fragment.startswith("`")
            and fragment.endswith("`")
            and fragment.count("`") == 2
        ):
            fragment = fragment[1:-1].strip()
        else:
            fragment = fragment.replace("`", "").strip()
        if fragment == "None":
            return False
    if _EMPTY_NOMINAL_RESULT_OBJECT.fullmatch(fragment) is not None:
        return True
    words = _RESULT_WORD.findall(fragment)
    return bool(words) and all(word.casefold() in _EMPTY_RESULT_WORDS for word in words)


def is_reference_only_result_line(raw_line: str) -> bool:
    """Recognize a complete line that only echoes a path/name as a result."""

    line = substantive_content_line(raw_line)
    if not line:
        return False
    if _REFERENCE_ONLY_PASSIVE_RESULT_LINE.fullmatch(line) is not None:
        return True
    match = _REFERENCE_ONLY_ACTIVE_RESULT_LINE.search(line)
    if match is None or not is_reference_only_result_fragment(match.group("object")):
        return False
    prefix = line[: match.start()].strip()
    if not prefix:
        return True
    if (
        _FAILED_WITH_DETAIL.search(prefix) is not None
        or _PASSIVE_TECHNICAL_RESULT.search(prefix) is not None
        or re.search(r"\b" + _TECHNICAL_PREDICATE + r"\b", prefix, re.IGNORECASE)
        is not None
    ):
        return False
    for completed in _ACTIVE_RESULT_CLAUSE.finditer(prefix):
        result_object = completed.group("object").strip()
        if result_object and not is_reference_only_result_fragment(result_object):
            return False
    return True


def has_reference_only_result(text: str) -> bool:
    """Recognize discovery/transport output with no substantive result object."""

    for raw_line in text.splitlines():
        if is_reference_only_result_line(raw_line):
            return True
        line = substantive_content_line(raw_line)
        for match in _ACTIVE_RESULT_CLAUSE.finditer(line):
            if (
                _GENERIC_RESULT_OBJECT.fullmatch(match.group("object")) is not None
                or is_empty_result_object(match.group("object"))
            ):
                return True
    return False


def has_structured_completed_result(text: str) -> bool:
    """Recognize a bounded technical result rather than a bare completion verb."""

    text = "\n".join(
        line for line in text.splitlines() if not is_reference_only_result_line(line)
    )
    generic_active_result = False
    for match in _ACTIVE_RESULT_CLAUSE.finditer(text):
        result_object = match.group("object").strip()
        if not result_object:
            continue
        if is_reference_only_result_fragment(result_object):
            continue
        if (
            _GENERIC_RESULT_OBJECT.fullmatch(result_object)
            or is_empty_result_object(result_object)
        ):
            generic_active_result = True
            continue
        return True
    if generic_active_result:
        return False
    if _FAILED_WITH_DETAIL.search(text) is not None:
        return True
    for pattern in (_PASSIVE_TECHNICAL_RESULT, _PASSIVE_RESULT):
        for match in pattern.finditer(text):
            subject = match.group("subject")
            if (
                _GENERIC_RESULT_OBJECT.fullmatch(subject) is not None
                or is_empty_result_object(subject)
            ):
                continue
            if pattern is _PASSIVE_RESULT and is_reference_only_result_fragment(
                subject
            ):
                continue
            return True
    return False


def is_thin_assessment_line(line: str) -> bool:
    """Reject generic assessment text unless a causal technical result follows."""

    match = _THIN_ACTIVITY_ASSESSMENT.search(line)
    if match is None:
        return False
    suffix = line[match.end() :]
    connector = _CAUSAL_CONNECTOR.search(suffix)
    if connector is None:
        return True
    causal_suffix = suffix[connector.end() :]
    if _GENERIC_CAUSAL_RESULT.search(causal_suffix) is not None:
        return True
    return not has_structured_completed_result(causal_suffix)


def is_generic_reference_assessment(line: str) -> bool:
    """Reject a concrete reference followed only by a generic outcome."""

    reference = _CONCRETE_REFERENCE.search(line)
    if reference is None:
        return False
    prefix = line[: reference.start()].strip()
    if prefix and not re.fullmatch(
        r"(?:the\s+)?(?:function|file|path)\s+at", prefix, re.IGNORECASE
    ):
        return False
    return (
        _GENERIC_REFERENCE_ASSESSMENT.fullmatch(line[reference.end() :].strip())
        is not None
    )


def is_completed_activity_trace(line: str) -> bool:
    """Keep activity-led evidence only with a reference and completed claim."""

    if not is_activity_led(line):
        return False
    reference = _CONCRETE_REFERENCE.search(line)
    if reference is None:
        return False
    return (
        (
            has_structured_completed_result(line)
            or has_first_person_substantive_claim(line, reference.end())
        )
        and not is_thin_assessment_line(line)
    )


def is_activity_or_process_narration(line: str) -> bool:
    """Reject activity/process narration unless it is a completed evidence trace."""

    if _PROCESS_NARRATION.search(line) is not None:
        return True
    if not is_activity_led(line):
        return False
    return not is_completed_activity_trace(line)


def substantive_review_lines(text: str) -> list[str]:
    """Return non-empty lines that contain completed review content."""

    substantive: list[str] = []
    for raw_line in text.splitlines():
        line = substantive_content_line(raw_line)
        if not line:
            continue
        if (
            _TOOL_PLACEHOLDER.fullmatch(line)
            or _TOOL_MARKER.search(line)
            or is_thin_assessment_line(line)
            or is_generic_reference_assessment(line)
            or is_activity_or_process_narration(line)
        ):
            continue
        substantive.append(line)
    return substantive


def is_explained_insufficient_evidence(text: str) -> bool:
    """Recognize a completed negative assessment, never a positive acceptance.

    An opaque packet has no source function to discuss. Require one explicit
    insufficiency verdict, a concrete evidence reference, and an explanation of
    both the missing material and the resulting assessment limit. Keep thin,
    contradictory and reference-only responses outside this narrow case.
    """
    raw_lines = text.splitlines()
    lines = [normalized_signal_line(line) for line in raw_lines]
    verdicts = [line for line in lines if _VERDICT_LINE.match(line)]
    if len(verdicts) != 1 or re.fullmatch(
        r"(?:verdict|conclusion|decision)\s*:\s*insufficient[ _-]+evidence[.!]?",
        verdicts[0], re.IGNORECASE,
    ) is None:
        return False
    body_lines = [line for line in lines if line != verdicts[0] and line.strip()]
    body = "\n".join(body_lines)
    assessment_lines = [line for raw, line in zip(raw_lines, lines)
                        if line != verdicts[0] and line.strip()
                        and re.fullmatch(r"#{1,6}\s+\S.*", raw.strip()) is None]
    return (
        sum(character.isalnum() for character in body) >= 80
        and bool(assessment_lines)
        and all(re.search(
            r"\b(?:withheld|redacted|masked|opaque|unavailable|missing|cannot|unable|insufficient|unreviewed)\b|\bnot\s+(?:been\s+)?reviewed\b",
            line, re.IGNORECASE,
        ) is not None for line in assessment_lines)
        and (_CONCRETE_REFERENCE.search(body) is not None
             or re.search(r"\breview-target-evidence\.md\b", body) is not None)
        and re.search(r"\b(?:withheld|redacted|masked|opaque|unavailable|missing)\b", body, re.IGNORECASE) is not None
        and re.search(r"\b(?:cannot|unable|insufficient|not\s+(?:been\s+)?reviewed)\b", body, re.IGNORECASE) is not None
        # A negative evidence verdict has no basis for a release or approval
        # claim. Refuse even negated approval language here; reviewers can
        # express the evidence limit without those ambiguous terms.
        and re.search(r"\b(?:approv\w*|accept\w*|merg\w*|shipp?\w*|releas\w*|deploy\w*|rollout|promot\w*|produc\w*|publish\w*|launch\w*|live|ready|safe|correct|valid|pass(?:ed|es)?)\b", body, re.IGNORECASE) is None
    )


def non_review_response_detail(text: str) -> str | None:
    """Return a stable reason for narration/tool-only output, otherwise ``None``."""

    if is_explained_insufficient_evidence(text):
        return None
    substantive = substantive_review_lines(text)

    if has_reference_only_result(text) and not has_structured_completed_result(text):
        return (
            "provider output contains only tool/activity narration and no completed "
            "review content"
        )

    alphanumeric = sum(character.isalnum() for character in " ".join(substantive))
    if alphanumeric >= 12:
        return None
    return (
        "provider output contains only tool/activity narration and no completed "
        "review content"
    )


def structured_review_detail(text: str) -> str | None:
    """Require a verdict/finding plus a concrete inspected-surface reference."""

    if is_explained_insufficient_evidence(text):
        return None
    if not has_explicit_review_signal(text):
        return "review lacks an explicit verdict or severity-classified finding"
    substantive_text = "\n".join(substantive_review_lines(text))
    alphanumeric = sum(character.isalnum() for character in substantive_text)
    if (
        alphanumeric >= 24
        and _CONCRETE_REFERENCE.search(substantive_text) is not None
    ):
        return None
    return (
        "review verdict lacks a concrete inspected-surface or evidence reference"
    )


def review_output_disposition(
    data: bytes,
    *,
    require_structured_review: bool = False,
) -> tuple[str, str] | None:
    """Return a deterministic disqualification reason for unusable output."""

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "invalid-markdown", "provider output is not valid UTF-8 review text"
    if not text.strip():
        return "invalid-markdown", "provider output contains no review text"
    if any(
        (unicodedata.category(character) == "Cc" and character not in "\n\r\t")
        or (character == "\r" and (index + 1 == len(text) or text[index + 1] != "\n"))
        for index, character in enumerate(text)
    ):
        return "invalid-markdown", "provider output contains forbidden control characters"
    if re.search(r"(?im)^\s*(?:verdict|conclusion|decision)\s*:\s*insufficient[ _-]+evidence\b", text):
        if not is_explained_insufficient_evidence(text):
            return "non-review-response", "insufficient-evidence verdict lacks a consistent explanation"
    semantic_detail = non_review_response_detail(text)
    if semantic_detail is not None:
        return "non-review-response", semantic_detail
    if require_structured_review:
        thin_detail = structured_review_detail(text)
        if thin_detail is not None:
            return "non-review-response", thin_detail
    return None
