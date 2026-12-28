# Task 02: Structured Output (Schema Validation + Repair Loop)

**Intern:** Martha Shiva Kumar | **Track:** Artificial Intelligence & Generative AI (UpStartInterns)

Extends the Task 01 operations JSON parser into a typed Python script that validates LLM output against a strict Pydantic v2 schema, rejects malformed or hallucinated JSON, and retries with error-guided repair prompts until valid typed data is returned.

## Schema (`OperationsTicket`)

| Field | Type / Allowed Values | Constraint |
| :--- | :--- | :--- |
| `order_id` | `str \| null` | Matches `ORD-<digits>` or `null` (rejects `"Unknown"`, `"#ORD-..."`, etc.) |
| `location` | `str \| null` | Explicit location name or `null` (rejects placeholder strings) |
| `issue_category` | `Literal["delay", "damage", "inventory", "order_change", "other"]` | Closed enum |
| `urgency` | `Literal["low", "medium", "high"]` | Closed lowercase enum |
| `action_required` | `str` | 3-200 chars, whitespace stripped |

`ConfigDict(extra="forbid")` rejects unexpected keys such as `"status": "Pending"`.

## How Retry & Repair Work

1. **Attempt 1:** Sends the JSON Schema extraction prompt to `model_fn`.
2. **Strict validation:** Runs `json.loads()` + `OperationsTicket.model_validate()`. Markdown fences, extra keys, wrong types, invalid enums, and placeholder strings fail loudly.
3. **Repair retry:** Formats the exact `JSONDecodeError` or Pydantic `ValidationError` messages alongside the bad output into a targeted repair prompt and retries up to `--max-retries` (default: `3`).
4. **Deterministic fallback:** If retries exhaust while the last response contains valid JSON wrapped in markdown fences/prose, `deterministic_strip_fences()` extracts and re-validates it before raising `RuntimeError`.

## Run Locally (No API Key Needed)

```bash
python3 -m pip install -r requirements.txt
python3 parser.py
python3 -m unittest -v
```

### Optional Live Mode (Any OpenAI-Compatible Endpoint)

```bash
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_API_KEY="your-key"
export LLM_MODEL="your-model-name"
python3 parser.py --mode api --message "Order #ORD-5501 from Warangal hub is delayed 2 hours."
```

## Sample Demo Output

```text
Running offline demo (replaying realistic failure -> repair cycles):

Input 1 (Standard - markdown fence + extra key + bad enum)
  [Attempt 1/3] REJECTED -> JSONDecodeError: Expecting value: line 1 column 1 (char 0)
  [Attempt 2/3] REJECTED -> issue_category: Input should be 'delay', 'damage', 'inventory', 'order_change' or 'other'; urgency: Input should be 'low', 'medium' or 'high'; status: Extra inputs are not permitted
  [Attempt 3/3] PASS -> {"order_id":"ORD-8841","location":"Hyderabad hub","issue_category":"delay","urgency":"high","action_required":"Send updated ETA to Priya before 6 PM"}
  Typed result: OperationsTicket(order_id='ORD-8841', location='Hyderabad hub', issue_category='delay', urgency='high', action_required='Send updated ETA to Priya before 6 PM')

Input 2 (Missing info - placeholder string + free-text category)
  [Attempt 1/3] REJECTED -> order_id: Value error, Use JSON null instead of placeholder string 'Unknown'.; issue_category: Input should be 'delay', 'damage', 'inventory', 'order_change' or 'other'; urgency: Input should be 'low', 'medium' or 'high'
  [Attempt 2/3] PASS -> {"order_id":null,"location":null,"issue_category":"damage","urgency":"high","action_required":"Inspect damaged crate at warehouse dock"}
  Typed result: OperationsTicket(order_id=None, location=None, issue_category='damage', urgency='high', action_required='Inspect damaged crate at warehouse dock')

Input 3 (Negated edge case - '#' prefix + invalid enum)
  [Attempt 1/3] REJECTED -> order_id: Value error, order_id must match 'ORD-<digits>' or be null, got '#ORD-9012'.; issue_category: Input should be 'delay', 'damage', 'inventory', 'order_change' or 'other'; urgency: Input should be 'low', 'medium' or 'high'
  [Attempt 2/3] PASS -> {"order_id":"ORD-9012","location":null,"issue_category":"inventory","urgency":"medium","action_required":"Proceed with delivery tomorrow morning and check two possibly backordered items"}
  Typed result: OperationsTicket(order_id='ORD-9012', location=None, issue_category='inventory', urgency='medium', action_required='Proceed with delivery tomorrow morning and check two possibly backordered items')

```

## Unit Tests

```text
test_deterministic_fence_repair_recovers (test_parser.StructuredOutputTests.test_deterministic_fence_repair_recovers) ... ok
test_exhausted_retries_raise_error (test_parser.StructuredOutputTests.test_exhausted_retries_raise_error) ... ok
test_rejects_extra_hallucinated_key (test_parser.StructuredOutputTests.test_rejects_extra_hallucinated_key) ... ok
test_rejects_invalid_enum (test_parser.StructuredOutputTests.test_rejects_invalid_enum) ... ok
test_rejects_invalid_order_id_format (test_parser.StructuredOutputTests.test_rejects_invalid_order_id_format) ... ok
test_rejects_markdown_fenced_json (test_parser.StructuredOutputTests.test_rejects_markdown_fenced_json) ... ok
test_rejects_placeholder_string (test_parser.StructuredOutputTests.test_rejects_placeholder_string) ... ok
test_retry_loop_repairs_bad_output (test_parser.StructuredOutputTests.test_retry_loop_repairs_bad_output) ... ok

----------------------------------------------------------------------
Ran 8 tests in 0.024s

OK
```
