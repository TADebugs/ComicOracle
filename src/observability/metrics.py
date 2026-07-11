import json
import time
from pathlib import Path
from statistics import median
from typing import Any

# Verify current pricing at platform.openai.com/pricing before trusting this —
# prices change. Values below are USD per token as of when this was written.
OPENAI_PRICING_PER_TOKEN = {
    "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
}


def compute_cost_usd(
    token_usage: dict[str, int] | None, model: str = "gpt-4o-mini"
) -> float | None:
    if token_usage is None or model not in OPENAI_PRICING_PER_TOKEN:
        return None
    pricing = OPENAI_PRICING_PER_TOKEN[model]
    input_tokens = token_usage.get("input_tokens", 0)
    output_tokens = token_usage.get("output_tokens", 0)
    return input_tokens * pricing["input"] + output_tokens * pricing["output"]


def record_qa_metrics(
    path: Path,
    question: str,
    latency_ms: float,
    token_usage: dict[str, int] | None,
    cost_usd: float | None,
    declined: bool,
    error: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.time(),
        "question": question,
        "latency_ms": latency_ms,
        "token_usage": token_usage,
        "cost_usd": cost_usd,
        "declined": declined,
        "error": error,
    }
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def load_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, int(round(p * (len(sorted_values) - 1))))
    return sorted_values[index]


def compute_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "total_requests": 0,
            "p50_latency_ms": 0,
            "p95_latency_ms": 0,
            "avg_cost_usd": 0,
            "citation_coverage_pct": 0,
            "failure_rate_pct": 0,
        }
    latencies = sorted(r["latency_ms"] for r in records)
    costs = [r["cost_usd"] for r in records if r["cost_usd"] is not None]
    non_errors = [r for r in records if not r["error"]]
    answered = [r for r in non_errors if not r["declined"]]
    return {
        "total_requests": len(records),
        "p50_latency_ms": median(latencies),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "avg_cost_usd": (sum(costs) / len(costs)) if costs else 0,
        "citation_coverage_pct": (len(answered) / len(non_errors) * 100) if non_errors else 0,
        "failure_rate_pct": (sum(1 for r in records if r["error"]) / len(records)) * 100,
    }
