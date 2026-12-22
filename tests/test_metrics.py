from src.observability.metrics import (
    compute_cost_usd,
    compute_summary,
    load_metrics,
    record_qa_metrics,
)


def test_compute_cost_usd_returns_none_when_token_usage_is_none():
    assert compute_cost_usd(None) is None


def test_compute_cost_usd_returns_none_for_unknown_model():
    token_usage = {"input_tokens": 1000, "output_tokens": 500}

    assert compute_cost_usd(token_usage, model="some-unknown-model") is None


def test_compute_cost_usd_computes_cost_for_known_model():
    token_usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}

    cost = compute_cost_usd(token_usage, model="gpt-4o-mini")

    assert cost == 0.15 + 0.60


def test_compute_cost_usd_treats_missing_token_keys_as_zero():
    cost = compute_cost_usd({}, model="gpt-4o-mini")

    assert cost == 0.0


def test_load_metrics_returns_empty_list_when_file_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.jsonl"

    assert load_metrics(missing_path) == []


def test_record_qa_metrics_then_load_metrics_round_trips(tmp_path):
    path = tmp_path / "metrics" / "qa_metrics.jsonl"

    record_qa_metrics(
        path,
        question="What type is Pikachu?",
        latency_ms=123.4,
        token_usage={"input_tokens": 10, "output_tokens": 5},
        cost_usd=0.0001,
        declined=False,
        error=False,
    )

    records = load_metrics(path)

    assert len(records) == 1
    record = records[0]
    assert record["question"] == "What type is Pikachu?"
    assert record["latency_ms"] == 123.4
    assert record["token_usage"] == {"input_tokens": 10, "output_tokens": 5}
    assert record["cost_usd"] == 0.0001
    assert record["declined"] is False
    assert record["error"] is False
    assert "timestamp" in record


def test_record_qa_metrics_appends_multiple_records(tmp_path):
    path = tmp_path / "qa_metrics.jsonl"

    record_qa_metrics(path, "q1", 10.0, None, None, False, False)
    record_qa_metrics(path, "q2", 20.0, None, None, True, False)

    records = load_metrics(path)

    assert [r["question"] for r in records] == ["q1", "q2"]


def test_compute_summary_empty_list_returns_zeroed_summary():
    summary = compute_summary([])

    assert summary == {
        "total_requests": 0,
        "p50_latency_ms": 0,
        "p95_latency_ms": 0,
        "avg_cost_usd": 0,
        "citation_coverage_pct": 0,
        "failure_rate_pct": 0,
    }


def _record(latency_ms, cost_usd=0.001, declined=False, error=False):
    return {
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
        "declined": declined,
        "error": error,
    }


def test_compute_summary_all_answered_no_errors():
    records = [_record(latency_ms) for latency_ms in (100, 200, 300, 400, 500)]

    summary = compute_summary(records)

    assert summary["total_requests"] == 5
    assert summary["p50_latency_ms"] == 300
    assert summary["p95_latency_ms"] == 500
    assert summary["avg_cost_usd"] == 0.001
    assert summary["citation_coverage_pct"] == 100.0
    assert summary["failure_rate_pct"] == 0.0


def test_compute_summary_mixed_declined_reduces_citation_coverage():
    records = [
        _record(100, declined=False),
        _record(200, declined=False),
        _record(300, declined=False),
        _record(400, cost_usd=None, declined=True),
    ]

    summary = compute_summary(records)

    assert summary["citation_coverage_pct"] == 75.0


def test_compute_summary_errors_excluded_from_citation_coverage_and_counted_in_failure_rate():
    records = [
        _record(100, declined=False),
        _record(200, declined=False),
        _record(300, declined=True),
        _record(400, cost_usd=None, declined=False, error=True),
    ]

    summary = compute_summary(records)

    # citation coverage only considers the 3 non-error records: 2 answered / 3 = 66.67%
    assert round(summary["citation_coverage_pct"], 2) == 66.67
    assert summary["failure_rate_pct"] == 25.0
