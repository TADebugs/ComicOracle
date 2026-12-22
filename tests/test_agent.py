import json

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from src.agent.agent import AGENT_PROMPT_VERSION, MAX_MODEL_CALLS, answer_with_agent
from src.generation.qa_chain import LOW_CONFIDENCE_ANSWER

ROWS = [
    {
        "name": name, "id": pid, "types": ["fire"], "generation": 1,
        "hp": 50, "attack": 50, "defense": 50, "special-attack": 50, "special-defense": 50,
        "speed": speed, "height_m": 1.0, "weight_kg": 10.0, "habitat": "mountain",
        "egg_groups": ["monster"], "family": [name],
    }
    for name, pid, speed in [("charizard", 6, 100), ("ninetales", 38, 100), ("vulpix", 37, 65)]
]  # fmt: skip


def _usage(i, o):
    return {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}


def _call(name, args, call_id="c1", usage=(100, 10)):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}], usage_metadata=_usage(*usage))


def _final(text, usage=(200, 20)):
    return AIMessage(content=text, usage_metadata=_usage(*usage))


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.bound_tools = None

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return self.script.pop(0)


class NoDataRetriever:
    def invoke(self, query):
        return [Document(page_content="mew: Mythical.", metadata={"name": "mew", "source_url": ""})]


class LowScoreReranker:
    def predict(self, pairs):
        return [-9.0] * len(pairs)


def _run(llm, tmp_path, **kwargs):
    return answer_with_agent(
        None,
        kwargs.pop("question", "Which Fire-types have Speed above 90?"),
        llm=llm,
        retriever=kwargs.pop("retriever", NoDataRetriever()),
        reranker_model=kwargs.pop("reranker_model", LowScoreReranker()),
        stats_rows=ROWS,
        metrics_log_path=tmp_path / "metrics.jsonl",
        **kwargs,
    )


def test_agent_runs_query_stats_then_answers_with_contexts_from_rows(tmp_path):
    llm = ScriptedLLM(
        [
            _call("query_stats", {"type": "fire", "min_stat": {"stat": "speed", "value": 90}}),
            _final("Charizard [1] and Ninetales [2]."),
        ]
    )
    result = _run(llm, tmp_path)
    assert AGENT_PROMPT_VERSION == "v1"
    assert llm.bound_tools is not None
    assert result["answer"] == "Charizard [1] and Ninetales [2]."
    assert [c.split(":")[0] for c in result["contexts"]] == ["charizard", "ninetales"]
    assert [s["name"] for s in result["sources"]] == ["charizard", "ninetales"]
    assert result["tool_calls"] == [
        {"name": "query_stats", "args": {"type": "fire", "min_stat": {"stat": "speed", "value": 90}}, "has_data": True}
    ]
    assert result["top_rerank_score"] is None
    tool_message = next(m for m in llm.calls[1] if isinstance(m, ToolMessage))
    assert tool_message.tool_call_id == "c1"
    assert "[1] charizard:" in tool_message.content and "[2] ninetales:" in tool_message.content


def test_agent_declines_when_no_tool_returned_data_without_final_model_answer(tmp_path):
    # Mewtwo is in the corpus, but no source says its favorite color: the search (reranked
    # against the user's question) finds nothing above threshold, and the model then "answers"
    # from memory. The code guard must return the decline, not the model's guess.
    llm = ScriptedLLM([_call("search_pokedex", {"query": "mewtwo"}), _final("Mewtwo's favorite color is purple.")])
    result = _run(llm, tmp_path, question="What is Mewtwo's favorite color?")
    assert result["answer"] == LOW_CONFIDENCE_ANSWER
    assert result["contexts"] == [] and result["sources"] == []
    assert result["top_rerank_score"] == -9.0
    assert result["tool_calls"][0]["has_data"] is False

    no_tools = ScriptedLLM([_final("Mewtwo's favorite color is purple.")])
    assert _run(no_tools, tmp_path, question="What is Mewtwo's favorite color?")["answer"] == LOW_CONFIDENCE_ANSWER


def test_agent_declines_after_max_model_calls(tmp_path):
    script = [_call("query_stats", {"type": "fire"}, call_id=f"c{i}") for i in range(MAX_MODEL_CALLS + 3)]
    llm = ScriptedLLM(script)
    result = _run(llm, tmp_path)
    assert MAX_MODEL_CALLS == 5
    assert len(llm.calls) == MAX_MODEL_CALLS
    assert result["answer"] == LOW_CONFIDENCE_ANSWER
    assert len(result["tool_calls"]) == MAX_MODEL_CALLS


def test_agent_recovers_after_tool_error(tmp_path):
    llm = ScriptedLLM(
        [
            _call("query_stats", {"min_stat": {"stat": "luck", "value": 3}}, call_id="bad"),
            _call("query_stats", {"bogus_arg": 1}, call_id="bad2"),
            _call("query_stats", {"type": "fire", "sort_by": "speed", "limit": 1}, call_id="good"),
            _final("Charizard [1]."),
        ]
    )
    result = _run(llm, tmp_path)
    assert result["answer"] == "Charizard [1]."
    assert [c["has_data"] for c in result["tool_calls"]] == [False, False, True]
    error_messages = [m.content for m in llm.calls[3] if isinstance(m, ToolMessage)]
    assert "luck" in error_messages[0]
    assert "bogus_arg" in error_messages[1]


def test_agent_sums_token_usage_into_metrics_record(tmp_path):
    llm = ScriptedLLM([_call("query_stats", {"type": "fire"}, usage=(100, 10)), _final("Fire [1].", usage=(300, 30))])
    _run(llm, tmp_path)
    record = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[-1])
    assert record["token_usage"] == {"input_tokens": 400, "output_tokens": 40, "total_tokens": 440}
    assert record["cost_usd"] > 0
    assert record["declined"] is False and record["error"] is False
