from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.observability.tracing import TRACE_NAME, get_langfuse_client, trace_qa_request


def test_get_langfuse_client_returns_none_when_public_key_missing():
    assert get_langfuse_client(None, "secret", "https://host") is None


def test_get_langfuse_client_returns_none_when_secret_key_missing():
    assert get_langfuse_client("public", None, "https://host") is None


def test_get_langfuse_client_constructs_client_when_keys_present(monkeypatch):
    constructed = {}

    class FakeLangfuse:
        def __init__(self, public_key, secret_key, host):
            constructed["public_key"] = public_key
            constructed["secret_key"] = secret_key
            constructed["host"] = host

    monkeypatch.setattr("langfuse.Langfuse", FakeLangfuse)

    client = get_langfuse_client("pub", "sec", "https://host")

    assert isinstance(client, FakeLangfuse)
    assert constructed == {"public_key": "pub", "secret_key": "sec", "host": "https://host"}


def test_trace_qa_request_noop_when_client_is_none():
    trace_qa_request(None, "q", [], [], "prompt", "answer", None, False)


def test_trace_qa_request_creates_nested_observations_for_normal_path():
    client = MagicMock()
    doc = Document(page_content="pikachu is electric", metadata={"name": "pikachu"})

    trace_qa_request(
        client,
        question="What type is Pikachu?",
        contributions=[{"content": "pikachu is electric", "source": "both"}],
        reranked=[(doc, 7.2)],
        prompt_text="prompt text",
        answer="Pikachu is Electric-type.",
        token_usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        low_confidence=False,
    )

    names = [call.kwargs["name"] for call in client.start_as_current_observation.call_args_list]
    assert names == [TRACE_NAME, "hybrid_retrieval", "rerank", "generation"]


def test_trace_qa_request_skips_generation_span_when_low_confidence():
    client = MagicMock()

    trace_qa_request(
        client,
        question="What is the capital of France?",
        contributions=[],
        reranked=[],
        prompt_text="",
        answer="I don't have enough information to answer that.",
        token_usage=None,
        low_confidence=True,
    )

    names = [call.kwargs["name"] for call in client.start_as_current_observation.call_args_list]
    assert names == [TRACE_NAME, "hybrid_retrieval", "rerank"]
    assert "generation" not in names


def test_trace_qa_request_swallows_exceptions_from_langfuse_client():
    client = MagicMock()
    client.start_as_current_observation.side_effect = RuntimeError("network down")

    trace_qa_request(client, "q", [], [], "prompt", "answer", None, False)


def test_trace_qa_request_tags_generation_with_model_so_langfuse_can_price_it():
    client = MagicMock()
    doc = Document(page_content="pikachu is electric", metadata={"name": "pikachu"})

    trace_qa_request(
        client,
        question="What type is Pikachu?",
        contributions=[],
        reranked=[(doc, 7.2)],
        prompt_text="prompt text",
        answer="Electric.",
        token_usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        low_confidence=False,
        model="gpt-4o-mini",
    )

    generation_call = client.start_as_current_observation.call_args_list[-1]
    assert generation_call.kwargs["name"] == "generation"
    assert generation_call.kwargs["model"] == "gpt-4o-mini"


def test_trace_agent_request_creates_span_per_tool_call():
    from src.observability.tracing import AGENT_TRACE_NAME, trace_agent_request

    client = MagicMock()
    tool_calls = [
        {"name": "query_stats", "args": {"type": "fire"}, "has_data": True},
        {"name": "search_pokedex", "args": {"query": "charizard"}, "has_data": False},
    ]
    trace_agent_request(
        client,
        question="Which Fire-types are fast?",
        tool_calls=tool_calls,
        answer="Charizard [1].",
        token_usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        model="gpt-4o-mini",
    )
    calls = client.start_as_current_observation.call_args_list
    assert [c.kwargs["name"] for c in calls] == [AGENT_TRACE_NAME, "query_stats", "search_pokedex", "generation"]
    assert [c.kwargs["as_type"] for c in calls[1:3]] == ["tool", "tool"]
    assert calls[1].kwargs["input"] == {"type": "fire"}
    assert calls[-1].kwargs["model"] == "gpt-4o-mini"
    assert calls[-1].kwargs["usage_details"]["input_tokens"] == 10

    broken = MagicMock()
    broken.start_as_current_observation.side_effect = RuntimeError("network down")
    trace_agent_request(broken, "q", tool_calls, "a", None, "gpt-4o-mini")  # must not raise
