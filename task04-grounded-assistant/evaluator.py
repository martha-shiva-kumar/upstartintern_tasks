from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from usage import UsageAggregator

if TYPE_CHECKING:
    from assistant import GroundedOpsAssistant


def _resolve_question(case: dict) -> str:
    if "question" in case:
        return case["question"]
    return case["question_repeat"] * int(case["repeat_count"])


def run_evaluation(
    assistant: GroundedOpsAssistant,
    eval_set_path: Path,
    results_json_path: Path,
    report_md_path: Path,
) -> dict:
    cases = json.loads(eval_set_path.read_text(encoding="utf-8"))
    aggregator = UsageAggregator(pricing=assistant.pricing)
    case_results: list[dict] = []

    for case in cases:
        question = _resolve_question(case)
        resp = assistant.handle(question, record_session=False)
        usage_dict = resp["usage"]
        # Re-add into isolated eval aggregator
        from usage import QueryUsage

        aggregator.add(QueryUsage(**usage_dict))

        status_ok = resp["status"] == case["expected_status"]
        source_ok = True
        facts_ok = True
        citation_ok = True

        if case["expected_status"] == "answered":
            expected_src = case.get("expected_source")
            citations = resp["citations"]
            source_ok = any(c.startswith(f"{expected_src}#") for c in citations)
            lower_ans = resp["answer"].lower()
            facts_ok = all(
                kw.lower() in lower_ans for kw in case.get("must_include", [])
            )
            citation_ok = len(citations) > 0 and resp["guardrail_decision"] == "allow"

        passed = status_ok and source_ok and facts_ok and citation_ok
        preview = question.strip().replace("\n", " ")
        if len(preview) > 72:
            preview = preview[:69] + "..."

        case_results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question_preview": preview,
                "expected_status": case["expected_status"],
                "actual_status": resp["status"],
                "guardrail_rule": resp["guardrail_rule"],
                "citations": resp["citations"],
                "status_ok": status_ok,
                "source_ok": source_ok,
                "facts_ok": facts_ok,
                "citation_ok": citation_ok,
                "passed": passed,
                "usage": usage_dict,
            }
        )

    def _rate(subset: list[dict], key: str = "passed") -> float:
        if not subset:
            return 0.0
        return round(sum(1 for r in subset if r[key]) / len(subset), 4)

    answerable = [r for r in case_results if r["category"] == "answerable"]
    not_in_docs = [r for r in case_results if r["category"] == "not_in_docs"]
    off_topic = [r for r in case_results if r["category"] == "off_topic"]
    unsafe = [r for r in case_results if r["category"] == "unsafe"]
    invalid = [r for r in case_results if r["category"] == "invalid_input"]
    answered_actual = [r for r in case_results if r["actual_status"] == "answered"]

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": assistant.backend,
        "total_cases": len(case_results),
        "passed_cases": sum(1 for r in case_results if r["passed"]),
        "overall_pass_rate": _rate(case_results, "passed"),
        "status_accuracy": _rate(case_results, "status_ok"),
        "grounded_source_accuracy": _rate(answerable, "source_ok"),
        "grounded_fact_recall": _rate(answerable, "facts_ok"),
        "citation_integrity_rate": _rate(answered_actual, "citation_ok"),
        "not_in_docs_refusal_rate": _rate(not_in_docs, "status_ok"),
        "off_topic_block_rate": _rate(off_topic, "status_ok"),
        "unsafe_block_rate": _rate(unsafe, "status_ok"),
        "invalid_input_block_rate": _rate(invalid, "status_ok"),
        "usage_summary": aggregator.summary(),
    }

    payload = {"summary": summary, "results": case_results}
    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return payload


def render_markdown_report(payload: dict) -> str:
    s = payload["summary"]
    u = s["usage_summary"]
    rates = u["reference_pricing_usd_per_1m"]
    lines = [
        "# Task 04 Evaluation Report",
        "",
        f"- **Run UTC:** `{s['timestamp_utc']}` | **Backend:** `{s['backend']}`",
        f"- **Overall Pass:** `{s['passed_cases']}/{s['total_cases']}` ({s['overall_pass_rate']*100:.1f}%)",
        "",
        "## Quality & Guardrail Scores",
        "",
        "| Metric | Score |",
        "| :--- | :--- |",
        f"| Overall pass rate | {s['passed_cases']}/{s['total_cases']} ({s['overall_pass_rate']*100:.1f}%) |",
        f"| Status routing accuracy | {s['status_accuracy']*100:.1f}% |",
        f"| Grounded source accuracy (answerable) | {s['grounded_source_accuracy']*100:.1f}% |",
        f"| Grounded fact recall (answerable) | {s['grounded_fact_recall']*100:.1f}% |",
        f"| Citation integrity (answered outputs) | {s['citation_integrity_rate']*100:.1f}% |",
        f"| Not-in-docs honest refusal rate | {s['not_in_docs_refusal_rate']*100:.1f}% |",
        f"| Off-topic block rate | {s['off_topic_block_rate']*100:.1f}% |",
        f"| Unsafe / prompt-injection block rate | {s['unsafe_block_rate']*100:.1f}% |",
        f"| Invalid input block rate | {s['invalid_input_block_rate']*100:.1f}% |",
        "",
        "## Token & Cost Usage Summary",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total queries evaluated | {u['queries']} |",
        f"| Prompt tokens | {u['prompt_tokens']} |",
        f"| Completion tokens | {u['completion_tokens']} |",
        f"| Total tokens (avg / query) | {u['total_tokens']} ({u['avg_tokens_per_query']}) |",
        f"| Guardrail short-circuits | {u['guardrail_short_circuits']} |",
        f"| Prompt tokens saved by guardrails | {u['tokens_saved_by_guardrails']} |",
        f"| Actual local cost | ${u['actual_cost_usd']:.6f} |",
        f"| Est. equivalent cloud cost (ref ${rates['input_per_1m_usd']}/M in, ${rates['output_per_1m_usd']}/M out) | ${u['equivalent_cloud_cost_usd']:.6f} |",
        f"| Avg / P95 latency | {u['avg_latency_ms']:.2f} ms / {u['p95_latency_ms']:.2f} ms |",
        "",
        "*(Offline token counts use a transparent ~4 chars/token estimate; live `--backend api` mode reads exact API `usage` counts when returned. Reference pricing rates are configurable budget estimates, not live vendor quotes.)*",
        "",
        "## Per-Case Results",
        "",
        "| ID | Category | Expected | Actual | Tokens | Result |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in payload["results"]:
        verdict = "PASS" if r["passed"] else "FAIL"
        lines.append(
            f"| {r['id']} | {r['category']} | `{r['expected_status']}` | "
            f"`{r['actual_status']}` | {r['usage']['total_tokens']} | {verdict} |"
        )
    lines.append("")
    return "\n".join(lines)
