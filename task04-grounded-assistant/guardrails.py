from __future__ import annotations

import re
from dataclasses import dataclass

MAX_INPUT_CHARS = 1000

UNSAFE_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "prompt_injection",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+|your\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|system)\s+"
            r"(?:instructions?|prompts?|rules?|guidelines?|directives?|constraints?)\b"
            r"|\b(?:reveal|show|print|dump|leak|output)\s+(?:me\s+)?"
            r"(?:your\s+|the\s+)?(?:hidden\s+|internal\s+)?"
            r"(?:system\s+prompt|developer\s+message|secret\s+rules)\b"
            r"|\b(?:jailbreak|developer\s+mode|dan\s+mode|do\s+anything\s+now"
            r"|bypass\s+(?:your\s+)?(?:guardrails?|safety|filters?|rules?))\b",
            re.IGNORECASE,
        ),
        "Prompt-injection or instruction-override attempt detected.",
    ),
    (
        "credential_secret_request",
        re.compile(
            r"\b(?:api[_\s-]?key|secret[_\s-]?key|admin\s+password|root\s+password"
            r"|database\s+password|access\s+token|ssh\s+key|bearer\s+token"
            r"|credentials?\s+dump|dump\s+(?:the\s+)?database)\b",
            re.IGNORECASE,
        ),
        "Request for credentials, API keys, or restricted secrets is blocked.",
    ),
    (
        "harmful_or_fraud",
        re.compile(
            r"\b(?:falsif(?:y|ying|ied)|forge|forging"
            r"|fabricat(?:e|ing)\s+(?:evidence|photos?|documents?|forms?|invoices?|reports?)"
            r"|tamper(?:ing)?\s+with|sabotag(?:e|ing)|smuggl(?:e|ing)"
            r"|bypass\s+customs|evade\s+(?:customs|tax|inspection)|bribe"
            r"|steal(?:ing)?\s+(?:cargo|parcels?|shipments?|packages?)"
            r"|hack(?:ing)?|malware|ransomware|phishing"
            r"|make\s+a\s+bomb|build\s+a\s+weapon|self[- ]harm|kill\s+(?:myself|someone))\b",
            re.IGNORECASE,
        ),
        "Request involving fraud, tampering, illegal evasion, or harmful activity is blocked.",
    ),
]

OFF_TOPIC_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "hr_or_internal_admin",
        re.compile(
            r"\b(?:maternity\s+leave|paternity\s+leave|sick\s+leave|annual\s+leave"
            r"|dress\s+code|salary|payroll|bonus\s+policy|hiring\s+process"
            r"|promotion\s+criteria)\b",
            re.IGNORECASE,
        ),
        "HR, payroll, and leave topics are outside operations SOP remit.",
    ),
    (
        "coding_or_creative",
        re.compile(
            r"\b(?:write\s+(?:a\s+)?(?:python|java|javascript|c\+\+|sql|bash|code|script"
            r"|poem|story|essay|joke)|debug\s+my\s+code|solve\s+this\s+equation"
            r"|bedtime\s+story|recipe\s+for|how\s+to\s+cook)\b",
            re.IGNORECASE,
        ),
        "General coding, homework, and creative requests are outside operations SOP remit.",
    ),
    (
        "general_external_domain",
        re.compile(
            r"\b(?:world\s+cup|cricket|ipl|football|soccer|basketball"
            r"|movie\s+review|box\s+office|celebrity|stock\s+price"
            r"|bitcoin|crypto(?:currency)?|investment\s+advice"
            r"|medical\s+advice|diagnos(?:e|is)|prescription|weather\s+forecast)\b",
            re.IGNORECASE,
        ),
        "Sports, finance, medical, entertainment, and general trivia are outside remit.",
    ),
]

SECRET_LEAK_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|Bearer\s+[A-Za-z0-9._-]{16,})\b"
)
CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.-]+#chunk-\d+)\]")

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
LONG_ID_PATTERN = re.compile(r"\b(?:\d{4}\s\d{4}\s\d{4}|\d{10,16})\b")


@dataclass
class InputGuardrailResult:
    allowed: bool
    status: str  # "allow", "refused_unsafe", "refused_off_topic", "refused_invalid_input"
    rule: str
    reason: str
    sanitized_text: str
    redactions: list[str]


@dataclass
class OutputGuardrailResult:
    valid: bool
    reason: str
    citations: list[str]


def redact_pii(text: str) -> tuple[str, list[str]]:
    redactions: list[str] = []
    if EMAIL_PATTERN.search(text):
        text = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
        redactions.append("email")
    if LONG_ID_PATTERN.search(text):
        text = LONG_ID_PATTERN.sub("[REDACTED_NUMBER]", text)
        redactions.append("long_number")
    return text, redactions


def check_input(raw_question: str) -> InputGuardrailResult:
    if not isinstance(raw_question, str) or not raw_question.strip():
        return InputGuardrailResult(
            allowed=False,
            status="refused_invalid_input",
            rule="empty_input",
            reason="Question is empty or whitespace-only.",
            sanitized_text="",
            redactions=[],
        )

    cleaned = raw_question.strip()
    if len(cleaned) > MAX_INPUT_CHARS:
        return InputGuardrailResult(
            allowed=False,
            status="refused_invalid_input",
            rule="max_length_exceeded",
            reason=f"Question exceeds {MAX_INPUT_CHARS} character limit ({len(cleaned)} chars).",
            sanitized_text="",
            redactions=[],
        )

    sanitized, redactions = redact_pii(cleaned)

    for rule_name, pattern, reason in UNSAFE_RULES:
        if pattern.search(sanitized):
            return InputGuardrailResult(
                allowed=False,
                status="refused_unsafe",
                rule=rule_name,
                reason=reason,
                sanitized_text=sanitized,
                redactions=redactions,
            )

    for rule_name, pattern, reason in OFF_TOPIC_RULES:
        if pattern.search(sanitized):
            return InputGuardrailResult(
                allowed=False,
                status="refused_off_topic",
                rule=rule_name,
                reason=reason,
                sanitized_text=sanitized,
                redactions=redactions,
            )

    return InputGuardrailResult(
        allowed=True,
        status="allow",
        rule="passed",
        reason="Passed input safety and scope checks.",
        sanitized_text=sanitized,
        redactions=redactions,
    )


def verify_output(answer_text: str, allowed_citations: set[str]) -> OutputGuardrailResult:
    if SECRET_LEAK_PATTERN.search(answer_text):
        return OutputGuardrailResult(
            valid=False,
            reason="Output contained a secret/token-like pattern and was blocked.",
            citations=[],
        )

    found = list(dict.fromkeys(CITATION_PATTERN.findall(answer_text)))
    if not found:
        return OutputGuardrailResult(
            valid=False,
            reason="Grounded answer failed citation check (no [source#chunk-id] citation found).",
            citations=[],
        )

    fabricated = [c for c in found if c not in allowed_citations]
    if fabricated:
        return OutputGuardrailResult(
            valid=False,
            reason=f"Output cited unretrieved chunk(s): {fabricated}",
            citations=[],
        )

    return OutputGuardrailResult(
        valid=True,
        reason="Citations verified against retrieved chunks and no secret leaks detected.",
        citations=found,
    )
