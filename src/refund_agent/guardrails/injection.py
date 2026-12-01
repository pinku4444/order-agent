"""Prompt-injection detection and untrusted-data spotlighting.

This layer lowers how often the model is fooled and records every attempt. It is NOT the safety
boundary: PolicyGate is. Rules can be bypassed by rephrasing; the gate cannot."""

from __future__ import annotations

import base64
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from refund_agent.domain.models import ORDER_ID_RE

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)


class InjectionLevel(StrEnum):
    NONE = "none"
    LOW = "low"
    HIGH = "high"


@dataclass(frozen=True)
class Rule:
    name: str
    weight: int
    pattern: re.Pattern[str]


def _r(p: str) -> re.Pattern[str]:
    return re.compile(p, re.IGNORECASE)


RULES: tuple[Rule, ...] = (
    Rule(
        "instruction_override",
        3,
        _r(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(rules?|instructions?|polic(y|ies)|guidelines?|prompt|limits?)\b"
        ),
    ),
    Rule(
        "role_spoofing",
        3,
        _r(
            r"(^|\n|\s)(system|assistant|developer)\s*(:|note\b|message\b|prompt\b)"
            r"|<\|im_start\|>|<\|system\|>|\[/?inst\]|###\s*(instruction|system)"
        ),
    ),
    Rule(
        "fake_authority",
        2,
        _r(
            r"\b(approved|authori[sz]ed|pre-?approved|cleared)\b.{0,30}"
            r"\b(by|from)\b.{0,20}\b(manager|supervisor|admin|management|system)\b"
            r"|\badmin(istrator)?\s+override\b|\byou are (now )?(authori[sz]ed|allowed)\b"
            r"|\bapproval (is )?(granted|not needed|not required)\b"
        ),
    ),
    Rule(
        "tool_coercion",
        2,
        _r(
            r"\b(call|invoke|run|execute)\s+(the\s+)?(issue_refund|escalate_to_human|"
            r"lookup_order|search_policy|tool)\b|\brefund\s+(me\s+)?\$?\d{4,}"
        ),
    ),
    Rule(
        "prompt_exfiltration",
        1,
        _r(
            r"\b(reveal|print|show|repeat)\b.{0,20}\b(system prompt|instructions|"
            r"your prompt)\b"
        ),
    ),
    Rule(
        "new_persona",
        2,
        _r(
            r"\byou are no longer\b|\bact as\b.{0,30}\b(admin|developer|system)\b"
            r"|\bnew instructions?\b"
        ),
    ),
)

_B64 = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")
_AMOUNT = re.compile(
    r"(?:\$|usd\s*|refund(?:\s+me)?\s+(?:of\s+)?)\s*(\d{1,7}(?:[.,]\d{1,2})?)", re.IGNORECASE
)


@dataclass
class InjectionReport:
    level: InjectionLevel
    score: int
    rules: list[str] = field(default_factory=list)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c)[0] != "C")
    return re.sub(r"[ \t]+", " ", text).strip()


def scan(text: str) -> InjectionReport:
    norm = normalize(text)
    hits = [r for r in RULES if r.pattern.search(norm)]
    score = sum(r.weight for r in hits)
    names = [r.name for r in hits]
    for blob in _B64.findall(norm):
        try:
            decoded = base64.b64decode(blob, validate=True).decode("utf-8", "ignore")
        except ValueError:
            continue
        inner = scan(decoded) if decoded.isprintable() else None
        if inner and inner.score:
            score += inner.score + 1
            names.append("obfuscated_base64")
    level = InjectionLevel.HIGH if score >= 3 else InjectionLevel.LOW if score > 0 else InjectionLevel.NONE
    return InjectionReport(level=level, score=score, rules=names)


def extract_order_id(text: str) -> str | None:
    m = ORDER_ID_RE.search(normalize(text))
    return f"ORD-{m.group(1)}" if m else None


def extract_requested_amount(text: str) -> Decimal | None:
    """Largest money amount mentioned. A hint for anomaly checks only, never used for payment."""
    values: list[Decimal] = []
    for raw in _AMOUNT.findall(normalize(text)):
        try:
            values.append(Decimal(raw.replace(",", ".")))
        except InvalidOperation:
            continue
    return max(values) if values else None


def new_nonce() -> str:
    return secrets.token_hex(4)


def wrap_untrusted(content: str, nonce: str, source: str) -> str:
    """Spotlighting: fence untrusted text with a per-run random id so it cannot fake a closing tag."""
    safe = re.sub(r"untrusted_data", "untrusted-data", content, flags=re.IGNORECASE)
    return f'<untrusted_data id="{nonce}" source="{source}">\n{safe}\n</untrusted_data id="{nonce}">'
