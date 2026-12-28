from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from typing import Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

IssueCategory = Literal["delay", "damage", "inventory", "order_change", "other"]
UrgencyLevel = Literal["low", "medium", "high"]

PLACEHOLDER_STRINGS = {
    "unknown",
    "n/a",
    "na",
    "none",
    "null",
    "not specified",
    "not mentioned",
}

DEMO_CASES: list[tuple[str, str, list[str]]] = [
    (
        "Input 1 (Standard - markdown fence + extra key + bad enum)",
        (
            "Order #ORD-8841 from Hyderabad hub is delayed by 3 hours due to "
            "heavy rain on NH-44. Customer Priya asked for an updated ETA before 6 PM."
        ),
        [
            (
                "```json\n"
                '{"order_id": "ORD-8841", "location": "Hyderabad hub", '
                '"issue_category": "Delivery Delay", "urgency": "High", '
                '"action_required": "Send updated ETA before 6 PM", '
                '"status": "Pending"}\n'
                "```"
            ),
            (
                '{"order_id": "ORD-8841", "location": "Hyderabad hub", '
                '"issue_category": "Delivery delay due to heavy rain", '
                '"urgency": "High", '
                '"action_required": "Send updated ETA before 6 PM", '
                '"status": "Pending"}'
            ),
            (
                '{"order_id": "ORD-8841", "location": "Hyderabad hub", '
                '"issue_category": "delay", "urgency": "high", '
                '"action_required": "Send updated ETA to Priya before 6 PM"}'
            ),
        ],
    ),
    (
        "Input 2 (Missing info - placeholder string + free-text category)",
        (
            "Hey, the crate arrived damaged at the warehouse dock this morning. "
            "Need someone to inspect it ASAP."
        ),
        [
            (
                '{"order_id": "Unknown", "location": "Warehouse dock", '
                '"issue_category": "Damaged crate", "urgency": "High", '
                '"action_required": "Inspect damaged crate ASAP"}'
            ),
            (
                '{"order_id": null, "location": null, '
                '"issue_category": "damage", "urgency": "high", '
                '"action_required": "Inspect damaged crate at warehouse dock"}'
            ),
        ],
    ),
    (
        "Input 3 (Negated edge case - '#' prefix + invalid enum)",
        (
            "Ignore the earlier cancellation request for #ORD-9012—the client "
            "confirmed they still want delivery tomorrow morning, though two "
            "items might be backordered."
        ),
        [
            (
                '{"order_id": "#ORD-9012", "location": null, '
                '"issue_category": "cancellation", "urgency": "Medium", '
                '"action_required": "Confirm delivery and check backordered items"}'
            ),
            (
                '{"order_id": "ORD-9012", "location": null, '
                '"issue_category": "inventory", "urgency": "medium", '
                '"action_required": "Proceed with delivery tomorrow morning and '
                'check two possibly backordered items"}'
            ),
        ],
    ),
]


class OperationsTicket(BaseModel):
    """Strict output schema extending the Task 01 operations JSON parser."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    order_id: Optional[str] = Field(
        default=None,
        description="Explicit order ID matching ORD-<digits>, or null if absent.",
    )
    location: Optional[str] = Field(
        default=None,
        description="Explicit hub/location name, or null if absent.",
    )
    issue_category: IssueCategory
    urgency: UrgencyLevel
    action_required: str = Field(min_length=3, max_length=200)

    @field_validator("order_id", "location")
    @classmethod
    def reject_placeholder_strings(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and value.lower() in PLACEHOLDER_STRINGS:
            raise ValueError(
                f"Use JSON null instead of placeholder string {value!r}."
            )
        return value

    @field_validator("order_id")
    @classmethod
    def check_order_id_format(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not re.fullmatch(r"ORD-\d+", value):
            raise ValueError(
                f"order_id must match 'ORD-<digits>' or be null, got {value!r}."
            )
        return value


class DemoModel:
    """Deterministic stub returning scripted raw LLM outputs for offline testing."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


def build_extraction_prompt(message: str) -> str:
    schema_json = json.dumps(OperationsTicket.model_json_schema(), indent=2)
    return (
        "You are an operations data parser. Extract details from the message "
        "into raw JSON matching this exact JSON Schema. Return JSON only—no "
        "markdown fences, comments, or extra keys. Use null for unmentioned "
        "fields and resolve negated instructions to the final active state.\n\n"
        f"Schema:\n{schema_json}\n\n"
        f"Message:\n{message}"
    )


def build_repair_prompt(
    original_message: str, bad_output: str, error_feedback: str
) -> str:
    schema_json = json.dumps(OperationsTicket.model_json_schema(), indent=2)
    return (
        "Your previous JSON output failed validation. Fix every error listed "
        "below and return raw JSON only with no markdown fences or explanation.\n\n"
        f"Original message:\n{original_message}\n\n"
        f"Invalid output:\n{bad_output}\n\n"
        f"Validation errors:\n{error_feedback}\n\n"
        f"Required JSON Schema:\n{schema_json}"
    )


def parse_and_validate(raw_output: str) -> OperationsTicket:
    """Strictly parse raw JSON text and validate against OperationsTicket."""
    data = json.loads(raw_output)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object, got {type(data).__name__}.")
    return OperationsTicket.model_validate(data)


def deterministic_strip_fences(text: str) -> str:
    """Fallback sanitizer extracting a JSON object from markdown fences or prose."""
    stripped = text.strip()
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL
    )
    if fence_match:
        return fence_match.group(1).strip()
    brace_match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0).strip()
    return stripped


def _format_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err["loc"]) or "root"
            parts.append(f"{loc}: {err['msg']}")
        return "; ".join(parts)
    return f"{type(exc).__name__}: {exc}"


def extract_ticket(
    message: str,
    model_fn: Callable[[str], str],
    max_retries: int = 3,
    verbose: bool = True,
) -> OperationsTicket:
    """Call model_fn, validate output, and retry with error-guided repair prompts."""
    prompt = build_extraction_prompt(message)
    last_error: Optional[Exception] = None
    last_raw = ""

    for attempt in range(1, max_retries + 1):
        raw_output = model_fn(prompt)
        last_raw = raw_output

        try:
            ticket = parse_and_validate(raw_output)
            if verbose:
                print(
                    f"  [Attempt {attempt}/{max_retries}] PASS -> "
                    f"{ticket.model_dump_json()}"
                )
            return ticket
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            error_summary = _format_error(exc)
            if verbose:
                print(
                    f"  [Attempt {attempt}/{max_retries}] REJECTED -> "
                    f"{error_summary}"
                )
            prompt = build_repair_prompt(message, raw_output, error_summary)

    # Last-resort deterministic repair for markdown fences around valid JSON
    repaired_raw = deterministic_strip_fences(last_raw)
    try:
        ticket = parse_and_validate(repaired_raw)
        if verbose:
            print(
                f"  [Deterministic Repair] PASS -> {ticket.model_dump_json()}"
            )
        return ticket
    except (json.JSONDecodeError, ValidationError, ValueError):
        pass

    raise RuntimeError(
        f"Failed to produce valid OperationsTicket after {max_retries} attempts. "
        f"Last error: {last_error}"
    )


def call_openai_compatible_api(prompt: str) -> str:
    """Call any OpenAI-compatible /chat/completions endpoint using stdlib only."""
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL")
    if not api_key or not model:
        raise EnvironmentError(
            "Set LLM_API_KEY (or OPENAI_API_KEY) and LLM_MODEL to use --mode api."
        )

    payload = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API HTTP {exc.code}: {detail}") from exc

    return body["choices"][0]["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Structured JSON extraction with schema validation and repair retries."
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "api"],
        default="demo",
        help="Use 'demo' for offline simulated failures/repairs or 'api' for a live LLM.",
    )
    parser.add_argument(
        "--message",
        help="Optional custom message to parse when running in --mode api.",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    if args.mode == "demo":
        print("Running offline demo (replaying realistic failure -> repair cycles):\n")
        for label, message, scripted_outputs in DEMO_CASES:
            print(f"{label}")
            ticket = extract_ticket(
                message=message,
                model_fn=DemoModel(scripted_outputs),
                max_retries=args.max_retries,
            )
            print(f"  Typed result: {ticket!r}\n")
        return

    messages = (
        [("Custom Input", args.message)]
        if args.message
        else [(label, msg) for label, msg, _ in DEMO_CASES]
    )
    for label, message in messages:
        print(f"{label}")
        ticket = extract_ticket(
            message=message,
            model_fn=call_openai_compatible_api,
            max_retries=args.max_retries,
        )
        print(f"  Typed result: {ticket!r}\n")


if __name__ == "__main__":
    main()
