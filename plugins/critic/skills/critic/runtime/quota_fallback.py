"""Classify native quota failures.

A subscription/usage exhaustion and a generic rate limit are both reported
as-is. There is no fallback to another model: one subscription pool serves every
model of a family, so an exhausted pool blocks the stage. The single bounded
exception is the Claude-host Critic queue tail: a Codex reserve's classified
subscription limit, with an anchored marker and no generated record, hands the
frozen task to that one Claude tail (see role-queues.md#claude-tail).
"""
from __future__ import annotations

import re

REASON = "subscription-quota-exhausted"
QUOTA_PATTERNS = ("quota", "rate limit", "rate_limit", "resource_exhausted", "session limit")
SUBSCRIPTION_PATTERNS = ("subscription", "quota exhausted", "usage limit", "usage_limit",
                         "session limit", "plan limit", "reached your")


def quota_class(message: str) -> str | None:
    """Classify a raw adapter failure message without retaining it."""
    data = message.lower()
    if not data:
        return None
    quota = (any(token in data for token in QUOTA_PATTERNS)
             or re.search(r"\b(?:http|code|status)\s*[:=]?\s*429\b", data) is not None)
    subscription = (any(token in data for token in SUBSCRIPTION_PATTERNS)
                    or re.search(r"\b(?:subscription|plan)\b[^\n]{0,80}(?:limit|exhaust|reached)", data) is not None)
    if subscription:
        return REASON
    return "rate-limit" if quota else None


def classify_detail(detail: str) -> str | None:
    """Read the bounded fields the native failure reply already exposes."""
    reason = quota_class_field(detail, "reason")
    if reason != "quota":
        return None
    return REASON if quota_class_field(detail, "quota_class") == REASON else None


def quota_class_field(detail: str, key: str) -> str | None:
    if type(detail) is not str:
        return None
    for item in detail.split(";"):
        name, sep, value = item.partition("=")
        if sep and name.strip() == key:
            return value.strip()
    return None
