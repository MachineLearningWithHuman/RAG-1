"""Redaction of personal information (PII) from document text and answers.

Used at three points:

- ingestion: parsed text is redacted before it is split, embedded and
  stored, so new uploads never put PII into Qdrant
  (PII_REDACT_AT_INGESTION);
- context: retrieved chunks are redacted before the LLM sees them, which
  also covers documents indexed before redaction existed
  (PII_REDACTION_ENABLED);
- answer: the generated answer is redacted before it is returned
  (PII_REDACTION_ENABLED).

Each match is replaced by a tag such as [REDACTED_PHONE]. Only the entity
type and a count are ever recorded (metric rag_pii_redactions_total),
never the matched value.

Pattern-based, so it catches structured identifiers (emails, phone, card
and ID numbers, profile URLs) and labelled values ("Address: ...",
"DOB: ...", "CTC: ..."). It does not detect personal names or free-form
addresses without a label; that needs an NER model (e.g. Presidio).
"""

import re
from collections import Counter as _Counter

from app.observability.metrics import PII_REDACTIONS

REDACTION_TAG = "[REDACTED_{}]"

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

_PROFILE_URL = re.compile(
    r"(?:https?://)?(?:www\.)?"
    r"(?:linkedin\.com/in|github\.com|twitter\.com|x\.com|facebook\.com|instagram\.com)"
    r"/[A-Za-z0-9_.%-]+(?:/[A-Za-z0-9_.%-]+)*/?",
    re.IGNORECASE,
)

# US SSN, Indian Aadhaar (with separators) and PAN.
_NATIONAL_ID = re.compile(
    r"\b(?:\d{3}-\d{2}-\d{4}|(?<!\d[ -])\d{4}[ -]\d{4}[ -]\d{4}(?![ -]?\d)|[A-Z]{5}\d{4}[A-Z])\b"
)

# 13-19 digits, optionally grouped; only redacted if the Luhn check passes.
_CARD_CANDIDATE = re.compile(r"(?<![\w.])\d(?:[ -]?\d){12,18}(?![\w.])")

# Phone candidates: digits with spaces, dots, dashes or brackets. A match
# is a phone number only with 10-15 digits in at most 5 groups, one of
# them 3+ digits long and at most one a single digit, so number lists
# ("10 20 30 40 50"), decimals, ISBNs and date ranges are left alone.
_PHONE_CANDIDATE = re.compile(r"(?<![\w+])(?:\+\s?|\(\s?\+?)?\d[\d\s().-]{7,22}\d(?![\w])")
_DIGIT_GROUPS = re.compile(r"\d+")

_DATE_VALUE = (
    r"(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
    r"|\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})"
)
_DOB = re.compile(
    r"(\b(?:d\.?\s?o\.?\s?b\.?|date\s+of\s+birth|birth\s?date|born\s+on)\s*[:\-–]?\s*)"
    + "(" + _DATE_VALUE + ")",
    re.IGNORECASE,
)

# A labelled address: the rest of the line after "Address:". The colon is
# required so prose such as "address the backlog" is untouched.
_ADDRESS = re.compile(
    r"(\b(?:home\s+|residential\s+|permanent\s+|current\s+|postal\s+|mailing\s+)?"
    r"address\s*[:\-–]\s*)([^\n|]+)",
    re.IGNORECASE,
)

# A salary amount near a salary label ("CTC: 25 LPA", "salary of $90,000").
_SALARY = re.compile(
    r"(\b(?:salary|(?:current\s+|expected\s+)?ctc|compensation|remuneration"
    r"|annual\s+package|take[-\s]home(?:\s+pay)?)\b[^\n\d₹$€£]{0,25}?)"
    r"((?:(?:rs\.?|inr|usd|eur|gbp)\s?|[₹$€£]\s?)?\d[\d,]*(?:\.\d+)?"
    r"(?:\s?(?:lpa|lakhs?|lacs?|crores?|cr|k|million|per\s+annum|p\.\s?a\.?)\b)?)",
    re.IGNORECASE,
)


def _tag(entity: str) -> str:
    return REDACTION_TAG.format(entity)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _is_phone(candidate: str) -> bool:
    groups = _DIGIT_GROUPS.findall(candidate)
    digits = sum(len(group) for group in groups)
    return (
        10 <= digits <= 15
        and len(groups) <= 5
        and max(len(group) for group in groups) >= 3
        and sum(len(group) == 1 for group in groups) <= 1
    )


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """(redacted text, {entity: count}). Text without PII is returned unchanged."""

    if not text:
        return text, {}

    counts: _Counter = _Counter()

    def replace_all(pattern, entity, value):
        def substitute(match):
            counts[entity] += 1
            return _tag(entity)
        return pattern.sub(substitute, value)

    def replace_labelled(pattern, entity, value):
        # Keep the label (group 1), replace only the value (group 2).
        def substitute(match):
            counts[entity] += 1
            return match.group(1) + _tag(entity)
        return pattern.sub(substitute, value)

    def replace_checked(pattern, entity, check, value):
        def substitute(match):
            if not check(match.group(0)):
                return match.group(0)
            counts[entity] += 1
            return _tag(entity)
        return pattern.sub(substitute, value)

    # Most specific first: an email or URL must not be read as a phone.
    text = replace_all(_EMAIL, "EMAIL", text)
    text = replace_all(_PROFILE_URL, "PROFILE_URL", text)
    text = replace_labelled(_DOB, "DOB", text)
    text = replace_labelled(_ADDRESS, "ADDRESS", text)
    text = replace_labelled(_SALARY, "SALARY", text)
    text = replace_checked(
        _CARD_CANDIDATE, "CARD",
        lambda value: _luhn_valid(re.sub(r"\D", "", value)), text,
    )
    text = replace_all(_NATIONAL_ID, "NATIONAL_ID", text)
    text = replace_checked(_PHONE_CANDIDATE, "PHONE", _is_phone, text)

    return text, dict(counts)


def redact_and_record(text: str, stage: str) -> tuple[str, int]:
    """Redact, count each entity in rag_pii_redactions_total{stage, entity}
    and return (redacted text, number of redactions)."""

    redacted, counts = redact_pii(text)
    for entity, count in counts.items():
        PII_REDACTIONS.labels(stage=stage, entity=entity).inc(count)
    return redacted, sum(counts.values())
