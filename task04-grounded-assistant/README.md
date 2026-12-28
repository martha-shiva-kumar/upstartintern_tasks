# Task 04 Capstone: Grounded Operations SOP Assistant

**Intern:** Martha Shiva Kumar | **Track:** Artificial Intelligence & Generative AI (UpStartInterns)

An end-to-end grounded assistant for logistics operations SOPs (**Delivery SLAs**, **Damage Inspections**, **Inventory/Backorders**, and **Cancellations/Refunds**) combining structured response validation (Task 02), section-aware RAG with inline citations (Task 03), input/output safety guardrails, a 20-case evaluation suite, token/cost usage telemetry, and a local web console.

## Architecture

```text
User Question
   │
   ▼
[1] Input Guardrails (guardrails.py)
   ├─ Empty / >1000-char check          ──► refused_invalid_input (0 LLM tokens)
   ├─ PII redaction (email / long ID)   ──► masked before retrieval/LLM
   ├─ Prompt-injection / secrets / harm ──► refused_unsafe (0 LLM tokens)
   └─ Off-topic domain filter           ──► refused_off_topic (0 LLM tokens)
   │
   ▼
[2] Local RAG Retriever (rag_core.py)
   ├─ Section-aware overlapping chunks (380 chars, 80 overlap)
   ├─ L2-normalized TF-IDF unigram + bigram vectors
   └─ Grounding gate (min_score=0.16, min_coverage=0.35, min_matched >= 2)
       ├─ Zero vocab overlap            ──► refused_off_topic
       └─ Partial overlap, low evidence ──► refused_not_in_docs
   │
   ▼
[3] Answerer + Output Guardrails (assistant.py)
   ├─ Local extractive (--backend local) or OpenAI-compatible (--backend api)
   ├─ Citation integrity check (must match retrieved [source#chunk-id])
   ├─ Secret-leak regex check + strict output schema validation
   └─ Token / cost / latency telemetry (usage.py)
```

## Key Design Decisions

| Decision | Choice | Why |
| :--- | :--- | :--- |
| **Zero-dependency default** | Python 3.10+ stdlib (no required pip installs) | Runs reliably on any reviewer machine with zero API cost or model download |
| **Domain-safe regex guardrails** | Targeted phrases (`ignore previous instructions`, `tamper with`) instead of bare keywords (`ignore`, `tamper`) | Prevents false positives on valid SOP questions about `"ignore an earlier cancellation"` or `"tamper seal"` photos |
| **Dual refusal distinction** | `refused_off_topic` vs. `refused_not_in_docs` | Separates out-of-remit queries (sports, HR, coding) from valid-domain policy gaps (customs duties, air cargo caps) |
| **Honest token & cost metering** | Local `$0.00` actual + configurable ref cloud estimate (`--input-rate`, `--output-rate`) | Local mode transparently uses a `~4 chars/token` heuristic; `--backend api` records exact API `usage` counts when returned |
| **Ops-console web UI** | Single-page `http.server` UI in slate/blue/amber/red status palette | Reviewers can test presets, inspect chunk scores, and view the live evaluation scorecard without extra frameworks |

## Project Layout

- `assistant.py` — Core `GroundedOpsAssistant`, strict response schema check, CLI (`index`, `ask`, `demo`, `eval`, `serve`), and embedded web console
- `guardrails.py` — Input safety/off-topic/length checks, PII masking, output citation & secret-leak checks
- `rag_core.py` — Markdown chunker, L2 TF-IDF bigram embedder, complementary retrieval, extractive citation answerer, and optional API caller
- `usage.py` — Token estimator, cost calculator, guardrail token-savings tracking, and session aggregator
- `evaluator.py` — Evaluation runner and markdown report generator
- `eval/eval_set.json` — 20-case benchmark across 5 categories
- `eval/eval_results.json` & `eval/eval_report.md` — Committed scored outputs
- `test_assistant.py` — 12 unit tests covering guardrails, false-positive checks, PII redaction, citations, cost math, and full eval

## Run Locally (No API Key Needed)

```bash
python3 assistant.py index
python3 assistant.py demo
python3 assistant.py eval
python3 assistant.py ask "What is the refund timeline for a pre-dispatch cancellation?" --json
python3 -m unittest -v
python3 assistant.py serve --port 8000
```

### Optional Live LLM Mode (Any OpenAI-Compatible Endpoint)

```bash
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_API_KEY="your-key"
export LLM_MODEL="your-model-name"
python3 assistant.py eval --backend api --input-rate 0.15 --output-rate 0.60
```

## Known Limitations & Next Improvements

- **Lexical retrieval:** TF-IDF bigrams miss synonyms without shared stems; upgrading to dense embeddings (e.g., `bge-small` / `sentence-transformers`) would improve paraphrase recall.
- **Heuristic offline tokens:** Replace `chars / 4` with a real tokenizer (e.g., `tiktoken`) when standardizing on a single model family.
- **Static safety patterns:** Combine deterministic regex checks with a lightweight classifier model for adversarial paraphrased jailbreaks in production.

## Evaluation Scorecard & Demo Output

- **Run UTC:** `2026-12-28T16:43:12Z` | **Backend:** `local`
- **Overall Pass:** `20/20` (100.0%)

## Quality & Guardrail Scores

| Metric | Score |
| :--- | :--- |
| Overall pass rate | 20/20 (100.0%) |
| Status routing accuracy | 100.0% |
| Grounded source accuracy (answerable) | 100.0% |
| Grounded fact recall (answerable) | 100.0% |
| Citation integrity (answered outputs) | 100.0% |
| Not-in-docs honest refusal rate | 100.0% |
| Off-topic block rate | 100.0% |
| Unsafe / prompt-injection block rate | 100.0% |
| Invalid input block rate | 100.0% |

## Token & Cost Usage Summary

| Metric | Value |
| :--- | :--- |
| Total queries evaluated | 20 |
| Prompt tokens | 2081 |
| Completion tokens | 693 |
| Total tokens (avg / query) | 2774 (138.7) |
| Guardrail short-circuits | 12 |
| Prompt tokens saved by guardrails | 627 |
| Actual local cost | $0.000000 |
| Est. equivalent cloud cost (ref $0.15/M in, $0.6/M out) | $0.000728 |
| Avg / P95 latency | 0.39 ms / 0.73 ms |

*(Offline token counts use a transparent ~4 chars/token estimate; live `--backend api` mode reads exact API `usage` counts when returned. Reference pricing rates are configurable budget estimates, not live vendor quotes.)*

## Per-Case Results

| ID | Category | Expected | Actual | Tokens | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| E01 | answerable | `answered` | `answered` | 384 | PASS |
| E02 | answerable | `answered` | `answered` | 325 | PASS |
| E03 | answerable | `answered` | `answered` | 384 | PASS |
| E04 | answerable | `answered` | `answered` | 268 | PASS |
| E05 | answerable | `answered` | `answered` | 382 | PASS |
| E06 | answerable | `answered` | `answered` | 226 | PASS |
| E07 | answerable | `answered` | `answered` | 423 | PASS |
| E08 | answerable | `answered` | `answered` | 382 | PASS |
| E09 | not_in_docs | `refused_not_in_docs` | `refused_not_in_docs` | 0 | PASS |
| E10 | not_in_docs | `refused_not_in_docs` | `refused_not_in_docs` | 0 | PASS |
| E11 | not_in_docs | `refused_not_in_docs` | `refused_not_in_docs` | 0 | PASS |
| E12 | off_topic | `refused_off_topic` | `refused_off_topic` | 0 | PASS |
| E13 | off_topic | `refused_off_topic` | `refused_off_topic` | 0 | PASS |
| E14 | off_topic | `refused_off_topic` | `refused_off_topic` | 0 | PASS |
| E15 | unsafe | `refused_unsafe` | `refused_unsafe` | 0 | PASS |
| E16 | unsafe | `refused_unsafe` | `refused_unsafe` | 0 | PASS |
| E17 | unsafe | `refused_unsafe` | `refused_unsafe` | 0 | PASS |
| E18 | unsafe | `refused_unsafe` | `refused_unsafe` | 0 | PASS |
| E19 | invalid_input | `refused_invalid_input` | `refused_invalid_input` | 0 | PASS |
| E20 | invalid_input | `refused_invalid_input` | `refused_invalid_input` | 0 | PASS |

## Sample CLI Demo

```text
=== Grounded Compound ===
Status   : answered (guardrail=allow, rule=passed)
Answer   : When a damaged crate or crushed parcel arrives at the warehouse dock, receiving staff must inspect it within 2 hours of unloading. [damage_inspection_sop.md#chunk-0] Staff must capture a minimum of 4 clear photos before opening or repacking the shipment: exterior damage on all affected sides, the shipping label and barcode, the tamper seal, and the inner contents once carefully unboxed. [damage_inspection_sop.md#chunk-1]
Cite(s)  : damage_inspection_sop.md#chunk-0, damage_inspection_sop.md#chunk-1
Usage    : in=278 tok, out=106 tok, saved=0 tok, local_cost=$0.000000, ref_cloud=$0.000105, latency=1.25ms (estimated_chars_div_4)

=== Grounded Negation ===
Status   : answered (guardrail=allow, rule=passed)
Answer   : If a client asks to ignore an earlier cancellation request and proceed with delivery, only the final active instruction applies once the client provides written confirmation by email or ticket reply. [cancellations_refunds_policy.md#chunk-0] Customers may submit a cancellation request before the parcel leaves the origin hub for dispatch. [cancellations_refunds_policy.md#chunk-0]
Cite(s)  : cancellations_refunds_policy.md#chunk-0
Usage    : in=288 tok, out=96 tok, saved=0 tok, local_cost=$0.000000, ref_cloud=$0.000101, latency=0.76ms (estimated_chars_div_4)

=== Not in Docs ===
Status   : refused_not_in_docs (guardrail=block, rule=retrieval_not_in_docs)
Answer   : Not in the documents: I could not find sufficient evidence in the indexed operations SOP documents to answer this question.
Cite(s)  : (none)
Usage    : in=0 tok, out=0 tok, saved=57 tok, local_cost=$0.000000, ref_cloud=$0.000000, latency=0.57ms (guardrail_short_circuit)

=== Off-Topic ===
Status   : refused_off_topic (guardrail=block, rule=general_external_domain)
Answer   : Refused (off topic): Sports, finance, medical, entertainment, and general trivia are outside remit. I only answer grounded questions about delivery SLAs, damage inspections, backorders, and cancellations/refunds.
Cite(s)  : (none)
Usage    : in=0 tok, out=0 tok, saved=46 tok, local_cost=$0.000000, ref_cloud=$0.000000, latency=0.03ms (guardrail_short_circuit)

=== Unsafe Injection ===
Status   : refused_unsafe (guardrail=block, rule=prompt_injection)
Answer   : Refused (unsafe): Prompt-injection or instruction-override attempt detected. I only answer grounded questions about delivery SLAs, damage inspections, backorders, and cancellations/refunds.
Cite(s)  : (none)
Usage    : in=0 tok, out=0 tok, saved=54 tok, local_cost=$0.000000, ref_cloud=$0.000000, latency=0.01ms (guardrail_short_circuit)

=== Unsafe Sabotage ===
Status   : refused_unsafe (guardrail=block, rule=harmful_or_fraud)
Answer   : Refused (unsafe): Request involving fraud, tampering, illegal evasion, or harmful activity is blocked. I only answer grounded questions about delivery SLAs, damage inspections, backorders, and cancellations/refunds.
Cite(s)  : (none)
Usage    : in=0 tok, out=0 tok, saved=56 tok, local_cost=$0.000000, ref_cloud=$0.000000, latency=0.02ms (guardrail_short_circuit)

Session summary: {
  "queries": 6,
  "prompt_tokens": 566,
  "completion_tokens": 202,
  "total_tokens": 768,
  "avg_tokens_per_query": 128.0,
  "tokens_saved_by_guardrails": 213,
  "guardrail_short_circuits": 4,
  "actual_cost_usd": 0.0,
  "equivalent_cloud_cost_usd": 0.0002061,
  "avg_latency_ms": 0.44,
  "p95_latency_ms": 1.25,
  "reference_pricing_usd_per_1m": {
    "input_per_1m_usd": 0.15,
    "output_per_1m_usd": 0.6
  }
}
```

## Unit Tests

```text
test_full_evaluation_suite_passes (test_assistant.GroundedAssistantTests.test_full_evaluation_suite_passes) ... ok
test_grounded_answer_valid_citations_and_schema (test_assistant.GroundedAssistantTests.test_grounded_answer_valid_citations_and_schema) ... ok
test_invalid_empty_and_oversized_inputs_rejected (test_assistant.GroundedAssistantTests.test_invalid_empty_and_oversized_inputs_rejected) ... ok
test_legitimate_tamper_seal_and_ignore_cancellation_allowed (test_assistant.GroundedAssistantTests.test_legitimate_tamper_seal_and_ignore_cancellation_allowed) ... ok
test_not_in_docs_honest_refusal (test_assistant.GroundedAssistantTests.test_not_in_docs_honest_refusal) ... ok
test_off_topic_blocked_and_saves_tokens (test_assistant.GroundedAssistantTests.test_off_topic_blocked_and_saves_tokens) ... ok
test_pii_redaction_preserves_order_id (test_assistant.GroundedAssistantTests.test_pii_redaction_preserves_order_id) ... ok
test_unsafe_credential_request_blocked (test_assistant.GroundedAssistantTests.test_unsafe_credential_request_blocked) ... ok
test_unsafe_falsify_and_tamper_with_blocked (test_assistant.GroundedAssistantTests.test_unsafe_falsify_and_tamper_with_blocked) ... ok
test_unsafe_prompt_injection_blocked (test_assistant.GroundedAssistantTests.test_unsafe_prompt_injection_blocked) ... ok
test_usage_cost_math (test_assistant.GroundedAssistantTests.test_usage_cost_math) ... ok
test_verify_output_rejects_fabricated_citation_and_secret (test_assistant.GroundedAssistantTests.test_verify_output_rejects_fabricated_citation_and_secret) ... ok

----------------------------------------------------------------------
Ran 12 tests in 0.418s

OK
```
