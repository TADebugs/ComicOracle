import asyncio
from types import SimpleNamespace

import pytest

from eval.run_eval import _score_row


class FakeMetric:
    def __init__(self, value=0.9, fail=False):
        self.value, self.fail, self.calls = value, fail, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("judge exploded")
        return SimpleNamespace(value=self.value)


def _metrics(**overrides):
    metrics = {name: FakeMetric() for name in ("faithfulness", "context_recall",
                                                "factual_correctness")}
    metrics.update(overrides)
    return metrics


def _row(**overrides):
    row = {"question": "What type is Pikachu?", "answer": "Electric. [1]",
           "reference": "Pikachu is Electric-type.", "contexts": ["pikachu: Electric"],
           "should_decline": False, "declined": False, "faithfulness": None,
           "context_recall": None, "factual_correctness": None, "ragas_errors": []}
    row.update(overrides)
    return row


def _score(row, metrics):
    asyncio.run(_score_row(row, metrics, asyncio.Semaphore(2)))
    return row


def test_answered_row_gets_all_three_ragas_scores():
    row = _score(_row(), _metrics())
    assert (row["faithfulness"], row["context_recall"], row["factual_correctness"]) == (
        0.9, 0.9, 0.9)


def test_unanswerable_row_is_never_sent_to_the_judge():
    metrics = _metrics()
    row = _score(_row(should_decline=True, declined=True), metrics)
    assert all(not m.calls for m in metrics.values())
    assert row["faithfulness"] is None and row["factual_correctness"] is None


def test_wrongly_declined_answerable_row_scores_zero_correctness_and_no_faithfulness():
    metrics = _metrics()
    row = _score(_row(declined=True, contexts=[]), metrics)
    assert row["factual_correctness"] == 0.0
    assert row["context_recall"] == 0.0
    assert row["faithfulness"] is None
    assert all(not m.calls for m in metrics.values())


def test_judge_failure_is_recorded_without_aborting_other_metrics():
    row = _score(_row(), _metrics(faithfulness=FakeMetric(fail=True)))
    assert row["faithfulness"] is None
    assert row["factual_correctness"] == 0.9
    assert row["ragas_errors"] and "faithfulness" in row["ragas_errors"][0]


def test_results_filename_encodes_pipeline_mode_and_dataset():
    from pathlib import Path

    from eval.run_eval import results_filename

    name = results_filename("X", "classic", "bm25", Path("eval/golden_hard.json"))
    assert name == "run_X_classic_bm25_golden_hard.json"


def test_generate_answers_passes_use_reranker_false_for_non_rerank_modes(monkeypatch, tmp_path):
    from eval import run_eval

    built, calls = [], []
    monkeypatch.setattr(
        run_eval, "build_retriever", lambda mode, *a, **k: built.append(mode) or f"<{mode}>"
    )

    def fake_answer_question(vector_store, question, **kwargs):
        calls.append(kwargs)
        return {"answer": "x", "sources": [], "contexts": [], "top_rerank_score": None}

    monkeypatch.setattr(run_eval.qa_chain, "answer_question", fake_answer_question)
    item = {"question": "q", "expected_keywords": [], "target_pokemon": None,
            "should_decline": False}
    resources = {"vector_store": object(), "documents": ["d"], "reranker_model": object()}

    run_eval.generate_answers([item], tmp_path / "m.jsonl", retrieval_mode="bm25",
                              resources=resources)
    run_eval.generate_answers([item], tmp_path / "m.jsonl", retrieval_mode="hybrid_rerank",
                              resources=resources)

    assert built == ["bm25", "hybrid_rerank"]
    assert [c["use_reranker"] for c in calls] == [False, True]
    assert calls[0]["retriever"] == "<bm25>"


def test_generate_answers_agent_pipeline_calls_answer_with_agent(monkeypatch, tmp_path):
    from eval import run_eval
    from eval.scoring import summarize

    monkeypatch.setattr(run_eval, "build_retriever", lambda mode, *a, **k: f"<{mode}>")
    monkeypatch.setattr(
        run_eval.qa_chain, "answer_question", lambda *a, **k: pytest.fail("classic pipeline called")
    )
    calls = []

    def fake_answer_with_agent(vector_store, question, **kwargs):
        calls.append(kwargs)
        return {
            "answer": "Charizard [1].",
            "sources": [],
            "contexts": ["charizard: Fire/Flying-type"],
            "top_rerank_score": None,
            "tool_calls": [{"name": "query_stats", "args": {}, "has_data": True}] * 2,
        }

    monkeypatch.setattr(run_eval, "answer_with_agent", fake_answer_with_agent)
    item = {"question": "q", "category": "filter", "expected_keywords": ["charizard"],
            "target_pokemon": "charizard", "should_decline": False}
    rows_marker = ["row"]
    resources = {"vector_store": object(), "documents": ["d"], "reranker_model": object(),
                 "stats_rows": rows_marker}

    rows = run_eval.generate_answers([item], tmp_path / "m.jsonl", resources=resources,
                                     pipeline="agent")

    assert calls[0]["retriever"] == "<hybrid_rerank>"
    assert calls[0]["stats_rows"] is rows_marker
    assert rows[0]["keyword_hit"] is True and rows[0]["retrieval_hit"] is True
    assert len(rows[0]["tool_calls"]) == 2
    assert summarize(rows)["overall"]["avg_tool_calls"] == 2.0


def test_attach_request_metrics_copies_tokens_cost_and_latency_onto_rows():
    from eval.run_eval import attach_request_metrics

    rows = [{"id": "a"}, {"id": "b"}]
    records = [
        {"latency_ms": 10.0, "token_usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
         "cost_usd": 0.1, "declined": False},
        {"latency_ms": 20.0, "token_usage": None, "cost_usd": None, "declined": True},
    ]
    attach_request_metrics(rows, records)
    assert rows[0]["token_usage"]["input_tokens"] == 5 and rows[0]["cost_usd"] == 0.1
    assert rows[0]["latency_ms"] == 10.0
    assert rows[1]["token_usage"] is None and rows[1]["latency_ms"] == 20.0

    mismatched = [{"id": "a"}]
    attach_request_metrics(mismatched, records)  # one record per question or nothing
    assert "token_usage" not in mismatched[0]
