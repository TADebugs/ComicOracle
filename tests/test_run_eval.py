import asyncio
from types import SimpleNamespace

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
