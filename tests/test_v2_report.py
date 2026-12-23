import json

from eval.v2_report import BEGIN, END, collect_runs, render_tables, write_into


def _result(tmp_path, run_id, pipeline, mode, dataset, keyword, p50=1500.0, cost=0.0001, tools=None):
    overall = {
        "faithfulness": 0.9, "factual_correctness": 0.8, "keyword_accuracy": keyword,
        "retrieval_hit_rate": 0.5, "decline_accuracy": 1.0, "context_recall": 0.7,
    }  # fmt: skip
    if tools is not None:
        overall["avg_tool_calls"] = tools
    payload = {
        "run_id": run_id,
        "config": {"pipeline": pipeline, "retrieval_mode": mode, "dataset": f"eval/{dataset}.json"},
        "summary": {"overall": overall, "by_category": {}},
        "performance": {"p50_latency_ms": p50, "avg_cost_usd": cost},
        "ragas_error_count": 0,
    }
    path = tmp_path / f"run_{run_id}_{pipeline}_{mode}_{dataset}.json"
    path.write_text(json.dumps(payload))


def test_collect_runs_groups_by_pipeline_mode_dataset_and_skips_legacy_files(tmp_path):
    _result(tmp_path, "1", "classic", "vector", "golden_hard", 0.25)
    _result(tmp_path, "2", "agent", "hybrid_rerank", "golden_hard", 0.9, tools=1.5)
    _result(tmp_path, "3", "agent", "hybrid_rerank", "golden_hard", 0.8, tools=1.7)
    (tmp_path / "run_20261222T221729Z.json").write_text("{}")  # Phase 3 file, no config in name
    runs = collect_runs(tmp_path)
    assert len(runs[("classic", "vector", "golden_hard")]) == 1
    assert len(runs[("agent", "hybrid_rerank", "golden_hard")]) == 2


def test_render_tables_reports_mean_and_range_for_repeated_runs(tmp_path):
    _result(tmp_path, "1", "classic", "hybrid_rerank", "golden_hard", 0.25)
    _result(tmp_path, "2", "agent", "hybrid_rerank", "golden_hard", 0.9, tools=1.5)
    _result(tmp_path, "3", "agent", "hybrid_rerank", "golden_hard", 0.8, tools=1.7)
    text = render_tables(collect_runs(tmp_path))
    assert "25.0%" in text
    assert "85.0% (80.0–90.0)" in text
    assert "1.60" in text


def test_write_into_replaces_only_the_generated_block(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text(f"intro\n{BEGIN}\nold\n{END}\noutro\n")
    write_into(doc, "new table")
    assert doc.read_text() == f"intro\n{BEGIN}\nnew table\n{END}\noutro\n"


def test_agent_runs_with_an_older_prompt_are_kept_apart(tmp_path):
    for run_id, version, keyword in (("1", "agent_v1", 0.5), ("2", "agent_v2", 0.9), ("3", "agent_v2", 0.8)):
        _result(tmp_path, run_id, "agent", "hybrid_rerank", "golden_hard", keyword, tools=1.0)
        path = tmp_path / f"run_{run_id}_agent_hybrid_rerank_golden_hard.json"
        data = json.loads(path.read_text())
        data["config"]["prompt_version"] = version
        path.write_text(json.dumps(data))
    runs = collect_runs(tmp_path, current_agent_prompt="agent_v2")
    assert len(runs[("agent", "hybrid_rerank", "golden_hard")]) == 2
    assert len(runs[("agent@agent_v1", "hybrid_rerank", "golden_hard")]) == 1
    text = render_tables(runs)
    assert "agent, agent_v1 (superseded)" in text and "50.0%" in text
