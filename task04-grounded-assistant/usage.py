from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

SYSTEM_INSTRUCTION_SAMPLE = (
    "Answer strictly from retrieved operations SOP passages with inline "
    "[source#chunk-id] citations. Refuse off-topic, unsafe, or unsupported queries."
)


@dataclass
class PricingConfig:
    """Configurable reference rates (USD per 1M tokens) for budget estimation.

    Local extractive execution always incurs $0.00 actual API cost. Default
    reference rates are illustrative placeholders for capacity planning rather
    than live vendor quotes; override via CLI flags when using --backend api.
    """

    input_per_1m_usd: float = 0.15
    output_per_1m_usd: float = 0.60


@dataclass
class QueryUsage:
    backend: str
    usage_source: str  # "api_exact", "estimated_chars_div_4", "guardrail_short_circuit"
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tokens_saved_by_guardrail: int
    actual_cost_usd: float
    equivalent_cloud_cost_usd: float
    latency_ms: float
    guardrail_short_circuit: bool


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def compute_cost_usd(
    prompt_tokens: int, completion_tokens: int, pricing: PricingConfig
) -> float:
    in_cost = (prompt_tokens / 1_000_000) * pricing.input_per_1m_usd
    out_cost = (completion_tokens / 1_000_000) * pricing.output_per_1m_usd
    return round(in_cost + out_cost, 8)


def measure_usage(
    *,
    backend: str,
    prompt_text: str,
    completion_text: str,
    latency_ms: float,
    pricing: PricingConfig,
    short_circuited: bool = False,
    unfiltered_prompt_text: str = "",
    api_usage: Optional[dict[str, int]] = None,
) -> QueryUsage:
    if short_circuited:
        saved = estimate_tokens(unfiltered_prompt_text or SYSTEM_INSTRUCTION_SAMPLE)
        return QueryUsage(
            backend=backend,
            usage_source="guardrail_short_circuit",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            tokens_saved_by_guardrail=saved,
            actual_cost_usd=0.0,
            equivalent_cloud_cost_usd=0.0,
            latency_ms=round(latency_ms, 2),
            guardrail_short_circuit=True,
        )

    if api_usage is not None:
        prompt_tokens = int(api_usage.get("prompt_tokens", 0))
        completion_tokens = int(api_usage.get("completion_tokens", 0))
        source = "api_exact"
    else:
        prompt_tokens = estimate_tokens(prompt_text)
        completion_tokens = estimate_tokens(completion_text)
        source = "estimated_chars_div_4"

    total_tokens = prompt_tokens + completion_tokens
    cloud_cost = compute_cost_usd(prompt_tokens, completion_tokens, pricing)
    actual_cost = cloud_cost if backend == "api" else 0.0

    return QueryUsage(
        backend=backend,
        usage_source=source,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        tokens_saved_by_guardrail=0,
        actual_cost_usd=actual_cost,
        equivalent_cloud_cost_usd=cloud_cost,
        latency_ms=round(latency_ms, 2),
        guardrail_short_circuit=False,
    )


class UsageAggregator:
    def __init__(self, pricing: Optional[PricingConfig] = None) -> None:
        self.pricing = pricing or PricingConfig()
        self.records: list[QueryUsage] = []

    def add(self, usage: QueryUsage) -> None:
        self.records.append(usage)

    def summary(self) -> dict:
        n = len(self.records)
        if n == 0:
            return {
                "queries": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "avg_tokens_per_query": 0.0,
                "tokens_saved_by_guardrails": 0,
                "guardrail_short_circuits": 0,
                "actual_cost_usd": 0.0,
                "equivalent_cloud_cost_usd": 0.0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "reference_pricing_usd_per_1m": asdict(self.pricing),
            }

        latencies = sorted(r.latency_ms for r in self.records)
        p95_idx = min(n - 1, math.ceil(0.95 * n) - 1)
        total_tokens = sum(r.total_tokens for r in self.records)
        return {
            "queries": n,
            "prompt_tokens": sum(r.prompt_tokens for r in self.records),
            "completion_tokens": sum(r.completion_tokens for r in self.records),
            "total_tokens": total_tokens,
            "avg_tokens_per_query": round(total_tokens / n, 1),
            "tokens_saved_by_guardrails": sum(
                r.tokens_saved_by_guardrail for r in self.records
            ),
            "guardrail_short_circuits": sum(
                1 for r in self.records if r.guardrail_short_circuit
            ),
            "actual_cost_usd": round(sum(r.actual_cost_usd for r in self.records), 8),
            "equivalent_cloud_cost_usd": round(
                sum(r.equivalent_cloud_cost_usd for r in self.records), 8
            ),
            "avg_latency_ms": round(sum(latencies) / n, 2),
            "p95_latency_ms": round(latencies[p95_idx], 2),
            "reference_pricing_usd_per_1m": asdict(self.pricing),
        }
