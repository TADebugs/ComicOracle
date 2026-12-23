import json

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent.agent import (
    AGENT_CONFIG_VERSION,
    AGENT_PROMPT_VERSION,
    MAX_MODEL_CALLS,
    answer_with_agent,
)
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
            _final("agent draft, discarded"),
            _final("Charizard [1] and Ninetales [2]."),
        ]
    )
    result = _run(llm, tmp_path)
    assert AGENT_PROMPT_VERSION == "v2"
    assert AGENT_CONFIG_VERSION == "agent_v2+answer_v2"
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
    assert len(llm.calls) == 2  # no strict answer call when there is no evidence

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
            _final("agent draft"),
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
    llm = ScriptedLLM(
        [
            _call("query_stats", {"type": "fire"}, usage=(100, 10)),
            _final("draft", usage=(300, 30)),
            _final("Fire [1].", usage=(50, 5)),
        ]
    )
    _run(llm, tmp_path)
    record = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[-1])
    assert record["token_usage"] == {"input_tokens": 450, "output_tokens": 45, "total_tokens": 495}
    assert record["cost_usd"] > 0
    assert record["declined"] is False and record["error"] is False


def test_final_answer_comes_from_strict_answer_call_over_gathered_evidence(tmp_path):
    # The agent gathers evidence; the answer is then written by a separate call with the
    # classic pipeline's strict QA prompt over that evidence alone: no tool instructions,
    # no conversation. The agent's own draft is never returned.
    llm = ScriptedLLM(
        [
            _call("query_stats", {"type": "fire", "sort_by": "speed", "limit": 2}),
            _final("Pikachu's favorite food is berries."),
            _final("I don't have enough information to answer that."),
        ]
    )
    result = _run(llm, tmp_path, question="Which Fire-type is the fastest?")
    assert len(llm.calls) == 3
    answer_messages = llm.calls[2]
    assert len(answer_messages) == 1 and isinstance(answer_messages[0], HumanMessage)
    prompt = answer_messages[0].content
    assert "Use ONLY the numbered context sources" in prompt  # classic qa_prompt_v2
    assert "[1] charizard:" in prompt and "[2] ninetales:" in prompt
    # The answer call sees what was asked of each tool and how many rows matched, so it can
    # tell a complete list (or a complete evolution line) from a sample.
    assert "query_stats(type='fire', sort_by='speed', limit=2)" in prompt
    assert "3 Pokémon matched; showing the first 2." in prompt
    assert "Question: Which Fire-type is the fastest?" in prompt
    assert "You have two tools" not in prompt  # no agent instructions in the answer call
    assert result["answer"] == "I don't have enough information to answer that."
    record = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[-1])
    assert record["declined"] is True


class ExplodingRetriever:
    def invoke(self, query):
        return query.lower()  # AttributeError when the model sends query=None


def test_tool_argument_errors_of_any_kind_go_back_to_the_model_not_up_the_stack(tmp_path):
    llm = ScriptedLLM(
        [
            _call("search_pokedex", {"query": None}, call_id="bad"),
            _call("query_stats", {"type": "fire", "sort_by": "speed", "limit": 1}, call_id="good"),
            _final("draft"),
            _final("Charizard [1]."),
        ]
    )
    result = _run(llm, tmp_path, retriever=ExplodingRetriever())
    assert result["answer"] == "Charizard [1]."
    assert result["tool_calls"][0]["has_data"] is False
    error = next(m.content for m in llm.calls[1] if isinstance(m, ToolMessage))
    assert error.startswith("Error:") and "search_pokedex" in error
