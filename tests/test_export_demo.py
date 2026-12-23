"""The demo page must only ever show recorded eval output, copied verbatim."""

import json

import pytest

from eval.export_demo import build_demo


def _write_run(path, pipeline, rows, overall=None):
    path.write_text(
        json.dumps(
            {
                "run_id": path.stem,
                "git_sha": "abc1234",
                "config": {"pipeline": pipeline, "prompt_version": "v2"},
                "summary": {"overall": overall or {"keyword_accuracy": 0.5}, "by_category": {}},
                "performance": {"p50_latency_ms": 1000.0, "avg_cost_usd": 0.0001},
                "rows": rows,
            }
        )
    )


def _row(item_id, answer, **extra):
    base = {
        "id": item_id,
        "category": "filter",
        "question": f"Question {item_id}?",
        "reference": "The reference answer.",
        "answer": answer,
        "contexts": ["ctx one", "ctx two"],
        "declined": False,
        "keyword_hit": True,
        "faithfulness": 1.0,
        "factual_correctness": 0.5,
        "top_rerank_score": 3.2,
    }
    base.update(extra)
    return base


@pytest.fixture
def sources(tmp_path):
    _write_run(tmp_path / "classic.json", "classic", [_row("h001", "Classic answer.")])
    agent_row = _row(
        "h001",
        "Agent answer.",
        top_rerank_score=None,
        tool_calls=[{"name": "query_stats", "args": {"type": "fire"}, "has_data": True}],
    )
    _write_run(tmp_path / "agent.json", "agent", [agent_row])
    return tmp_path, {"hard": {"classic": "classic.json", "agent": "agent.json"}}


def test_build_demo_copies_both_pipelines_answers_verbatim(sources):
    results_dir, files = sources
    picks = [{"id": "h001", "dataset": "hard", "group": "agent_wins", "note": "A note."}]

    demo = build_demo(results_dir, picks=picks, sources=files)

    item = demo["questions"][0]
    assert item["id"] == "h001"
    assert item["question"] == "Question h001?"
    assert item["reference"] == "The reference answer."
    assert item["group"] == "agent_wins"
    assert item["note"] == "A note."
    assert item["classic"]["answer"] == "Classic answer."
    assert item["classic"]["contexts"] == ["ctx one", "ctx two"]
    assert item["classic"]["top_rerank_score"] == 3.2
    assert item["agent"]["answer"] == "Agent answer."
    assert item["agent"]["tool_calls"] == [
        {"name": "query_stats", "args": {"type": "fire"}, "has_data": True}
    ]


def test_build_demo_records_where_each_answer_came_from(sources):
    results_dir, files = sources
    picks = [{"id": "h001", "dataset": "hard", "group": "agent_wins", "note": ""}]

    demo = build_demo(results_dir, picks=picks, sources=files)

    runs = demo["runs"]["hard"]
    assert runs["classic"]["file"] == "classic.json"
    assert runs["agent"]["git_sha"] == "abc1234"
    assert runs["agent"]["overall"] == {"keyword_accuracy": 0.5}
    assert runs["agent"]["avg_cost_usd"] == 0.0001


def test_build_demo_fails_loudly_when_a_pick_is_not_in_the_run(sources):
    results_dir, files = sources
    picks = [{"id": "h999", "dataset": "hard", "group": "agent_wins", "note": ""}]

    with pytest.raises(KeyError, match="h999"):
        build_demo(results_dir, picks=picks, sources=files)


def test_default_picks_exist_in_committed_results():
    demo = build_demo()

    assert len(demo["questions"]) == 10
    for item in demo["questions"]:
        assert item["classic"]["answer"]
        assert item["agent"]["answer"]
