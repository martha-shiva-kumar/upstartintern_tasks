# Task 03: Retrieval-Augmented Answers (Chunking, Embeddings, Citations & Honest Refusal)

**Intern:** Martha Shiva Kumar | **Track:** Artificial Intelligence & Generative AI (UpStartInterns)

Extends the operations domain from Tasks 01 and 02 into a local Retrieval-Augmented Generation (RAG) script that answers questions strictly from a set of markdown policy documents, shows the exact retrieved passages with inline citations, and refuses honestly when the answer is not present in the documents.

## Design Decisions

| Decision | Choice | Why |
| :--- | :--- | :--- |
| **Zero-dependency default** | Python standard library (`index.json` vector store) | Runs cleanly on Python 3.10+ (including Python 3.14 WSL2) with no API keys or multi-GB model downloads |
| **Chunking** | Section-aware paragraph chunks (`chunk_size=380`, `overlap=80`) | Keeps headings attached to policy text while preserving boundary context across adjacent chunks |
| **Embeddings** | L2-normalized sublinear TF-IDF word unigrams + bigrams | Lightweight local vector representation with exact cosine similarity and interpretable weights; persisted to `index.json` |
| **Honest refusal gate** | `min_score=0.16`, `min_coverage=0.35`, `min_matched >= 2` | Naive TF-IDF drops out-of-vocabulary words before L2 normalization, which can inflate similarity on a single shared word (e.g., `"shipping"` in an out-of-scope customs question). Checking unigram coverage blocks single-word false positives |
| **Answer generation** | Grounded extractive sentences (`--backend local`) or OpenAI-compatible LLM (`--backend api`) | Extractive mode avoids fabricated facts offline while still citing `[source#chunk-id]` inline; API mode prompts the LLM to cite or reply `Not in the documents.` |

## Project Layout

- `docs/` — 4 operations SOP and policy documents (`sla_delivery_policy.md`, `damage_inspection_sop.md`, `inventory_backorder_policy.md`, `cancellations_refunds_policy.md`)
- `rag.py` — Chunking, embedding, indexing, retrieval, grounding gate, citation formatter, and CLI
- `test_rag.py` — 9 unit tests covering chunk overlap, L2 normalization, index persistence, citations, and refusals

## Run Locally (No API Key Needed)

```bash
python3 rag.py index
python3 rag.py demo
python3 rag.py ask "How many photos are required for a damaged crate?"
python3 -m unittest -v
```

### Optional Live LLM Mode (Any OpenAI-Compatible Endpoint)

```bash
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_API_KEY="your-key"
export LLM_MODEL="your-model-name"
python3 rag.py ask "What is the refund timeline?" --backend api
```

## Sample Index & Demo Output

```text
Indexed 4 documents into 12 chunks (embedding_dim=607) -> index.json

=== Answerable 1 (Damage SOP) ===
Question : How quickly must we inspect a damaged crate and how many photos are required?
Grounded : YES
Answer   : When a damaged crate or crushed parcel arrives at the warehouse dock, receiving staff must inspect it within 2 hours of unloading. [damage_inspection_sop.md#chunk-0] Staff must capture a minimum of 4 clear photos before opening or repacking the shipment: exterior damage on all affected sides, the shipping label and barcode, the tamper seal, and the inner contents once carefully unboxed. [damage_inspection_sop.md#chunk-1]
Retrieved passages:
  [1] damage_inspection_sop.md#chunk-0 (score=0.249, coverage=0.43, matched=['crat', 'damag', 'inspect'])
      Immediate Intake and Inspection Window: When a damaged crate or crushed parcel arrives at the warehouse dock, receiving staff must inspect it within 2 hours of unloading. Do not move damaged freight into active fulfillment racks until the initial dock check is logged.
  [2] damage_inspection_sop.md#chunk-1 (score=0.152, coverage=0.29, matched=['damag', 'photo'])
      Evidence and Photo Requirements: Staff must capture a minimum of 4 clear photos before opening or repacking the shipment: exterior damage on all affected sides, the shipping label and barcode, the tamper seal, and the inner contents once carefully unboxed. Attach every photo to the incident record along with the dock bay number.

=== Answerable 2 (Cancellation Reversal) ===
Question : What is the policy when a client asks to ignore an earlier cancellation request?
Grounded : YES
Answer   : If a client asks to ignore an earlier cancellation request and proceed with delivery, only the final active instruction applies once the client provides written confirmation by email or ticket reply. [cancellations_refunds_policy.md#chunk-0] Customers may submit a cancellation request before the parcel leaves the origin hub for dispatch. [cancellations_refunds_policy.md#chunk-0]
Retrieved passages:
  [1] cancellations_refunds_policy.md#chunk-0 (score=0.478, coverage=0.86, matched=['ask', 'cancellation', 'client', 'earlier', 'ignor', 'request'])
      Cancellation Window and Reversals: Customers may submit a cancellation request before the parcel leaves the origin hub for dispatch. If a client asks to ignore an earlier cancellation request and proceed with delivery, only the final active instruction applies once the client provides written confirmation by email or ticket reply.
  [2] cancellations_refunds_policy.md#chunk-1 (score=0.105, coverage=0.43, matched=['cancellation', 'policy', 'request'])
      Verification After a Negated Cancellation: Before releasing a reinstated order, the order desk must update the ticket log to mark the prior cancellation void and verify inventory availability for all requested items. If any line item is short, follow the backorder policy prior to dispatch.

=== Answerable 3 (Backorder Hold) ===
Question : What happens when items on an order are backordered, and how long can stock be held?
Grounded : YES
Answer   : If one or two items on an order are backordered while remaining units are available, operations may ship the in-stock portion only after receiving explicit customer confirmation. [inventory_backorder_policy.md#chunk-0] Available units tied to a partially backordered order are held for up to 5 business days awaiting replenishment. [inventory_backorder_policy.md#chunk-1]
Retrieved passages:
  [1] inventory_backorder_policy.md#chunk-0 (score=0.301, coverage=0.57, matched=['backorder', 'item', 'order', 'stock'])
      Partial Shipments and Backordered Items: If one or two items on an order are backordered while remaining units are available, operations may ship the in-stock portion only after receiving explicit customer confirmation. Unconfirmed split shipments are not permitted to leave the warehouse.
  [2] inventory_backorder_policy.md#chunk-1 (score=0.213, coverage=0.71, matched=['backorder', 'held', 'item', 'order', 'stock'])
      Stock Reservation and Hold Duration: Available units tied to a partially backordered order are held for up to 5 business days awaiting replenishment. If incoming stock does not arrive within 5 business days, the order desk contacts the customer to offer either a partial release, an approved substitute SKU, or a line-item cancellation.

=== Answerable 4 (Weather Delay SLA) ===
Question : What is the SLA for notifying a customer when a Hyderabad hub shipment is delayed by heavy rain?
Grounded : YES
Answer   : Whenever a shipment from the Hyderabad hub or Warangal hub is delayed by heavy rain, operations staff are required to notify the customer with an updated ETA within 60 minutes of the delay alert and always before 6 PM for evening deliveries. [sla_delivery_policy.md#chunk-1] Delays exceeding 90 minutes along NH-44 or regional feeder routes due to heavy rain or traffic disruption trigger an automatic weather delay status. [sla_delivery_policy.md#chunk-0]
Retrieved passages:
  [1] sla_delivery_policy.md#chunk-1 (score=0.433, coverage=1.00, matched=['customer', 'delay', 'heavy', 'hub', 'hyderabad', 'notify', 'rain', 'shipment', 'sla'])
      Customer Notification SLA: Whenever a shipment from the Hyderabad hub or Warangal hub is delayed by heavy rain, operations staff are required to notify the customer with an updated ETA within 60 minutes of the delay alert and always before 6 PM for evening deliveries. Proactive updates must include the order ID, delay reason, and revised arrival window.
  [2] sla_delivery_policy.md#chunk-0 (score=0.238, coverage=0.67, matched=['delay', 'heavy', 'hub', 'hyderabad', 'rain', 'shipment'])
      Standard Hub Dispatch and Delay Windows: Shipments dispatched from the Hyderabad hub and Warangal hub follow a standard same-day dispatch window with scheduled delivery between 8 AM and 8 PM local time. Delays exceeding 90 minutes along NH-44 or regional feeder routes due to heavy rain or traffic disruption trigger an automatic weather delay status.

=== Out-of-scope 1 (Unrelated) ===
Question : What is the company annual maternity leave policy for HR staff?
Grounded : NO
Answer   : Not in the documents: I could not find sufficient evidence in the indexed documents to answer this question.
Reason   : Top candidate cancellations_refunds_policy.md#chunk-1 failed grounding gate (score=0.091 vs min 0.16, coverage=0.14 vs min 0.35, matched=1 vs min 2).
Retrieved passages:
  [1] cancellations_refunds_policy.md#chunk-1 (score=0.091, coverage=0.14, matched=['policy'])
      Verification After a Negated Cancellation: Before releasing a reinstated order, the order desk must update the ticket log to mark the prior cancellation void and verify inventory availability for all requested items. If any line item is short, follow the backorder policy prior to dispatch.
  [2] inventory_backorder_policy.md#chunk-0 (score=0.069, coverage=0.14, matched=['leav'])
      Partial Shipments and Backordered Items: If one or two items on an order are backordered while remaining units are available, operations may ship the in-stock portion only after receiving explicit customer confirmation. Unconfirmed split shipments are not permitted to leave the warehouse.
  [3] cancellations_refunds_policy.md#chunk-0 (score=0.062, coverage=0.14, matched=['leav'])
      Cancellation Window and Reversals: Customers may submit a cancellation request before the parcel leaves the origin hub for dispatch. If a client asks to ignore an earlier cancellation request and proceed with delivery, only the final active instruction applies once the client provides written confirmation by email or ticket reply.

=== Out-of-scope 2 (In-domain trap) ===
Question : What is the international customs duty rate for shipping electronics to Germany?
Grounded : NO
Answer   : Not in the documents: I could not find sufficient evidence in the indexed documents to answer this question.
Reason   : Top candidate inventory_backorder_policy.md#chunk-0 failed grounding gate (score=0.122 vs min 0.16, coverage=0.14 vs min 0.35, matched=1 vs min 2).
Retrieved passages:
  [1] inventory_backorder_policy.md#chunk-0 (score=0.122, coverage=0.14, matched=['ship'])
      Partial Shipments and Backordered Items: If one or two items on an order are backordered while remaining units are available, operations may ship the in-stock portion only after receiving explicit customer confirmation. Unconfirmed split shipments are not permitted to leave the warehouse.
  [2] damage_inspection_sop.md#chunk-1 (score=0.105, coverage=0.14, matched=['ship'])
      Evidence and Photo Requirements: Staff must capture a minimum of 4 clear photos before opening or repacking the shipment: exterior damage on all affected sides, the shipping label and barcode, the tamper seal, and the inner contents once carefully unboxed. Attach every photo to the incident record along with the dock bay number.
  [3] cancellations_refunds_policy.md#chunk-2 (score=0.000, coverage=0.00, matched=[])
      Refund Timelines and Fees: Approved refunds for pre-dispatch cancellations are issued back to the original payment method within 5 to 7 business days with no restocking fee. Refunds for orders already in transit begin only after the returned parcel clears dock inspection.

```

## Unit Tests

```text
test_answerable_queries_cite_expected_source (test_rag.RagPipelineTests.test_answerable_queries_cite_expected_source) ... ok
test_chunking_creates_overlapping_chunks (test_rag.RagPipelineTests.test_chunking_creates_overlapping_chunks) ... ok
test_compound_damage_query_cites_both_chunks (test_rag.RagPipelineTests.test_compound_damage_query_cites_both_chunks) ... ok
test_embeddings_are_l2_normalized (test_rag.RagPipelineTests.test_embeddings_are_l2_normalized) ... ok
test_grounded_prompt_requires_citations_and_refusal (test_rag.RagPipelineTests.test_grounded_prompt_requires_citations_and_refusal) ... ok
test_in_domain_trap_query_refuses_via_coverage_gate (test_rag.RagPipelineTests.test_in_domain_trap_query_refuses_via_coverage_gate) ... ok
test_index_save_and_load_roundtrip (test_rag.RagPipelineTests.test_index_save_and_load_roundtrip) ... ok
test_missing_docs_directory_raises_error (test_rag.RagPipelineTests.test_missing_docs_directory_raises_error) ... ok
test_out_of_scope_unrelated_query_refuses (test_rag.RagPipelineTests.test_out_of_scope_unrelated_query_refuses) ... ok
test_stopword_only_query_refuses (test_rag.RagPipelineTests.test_stopword_only_query_refuses) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.435s

OK
```
