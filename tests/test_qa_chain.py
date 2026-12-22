from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_community.embeddings import FakeEmbeddings
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.generation import qa_chain
from src.generation.qa_chain import answer_question
from src.observability.metrics import load_metrics
from src.retrieval.vector_store import get_vector_store


def test_prompt_path_points_to_the_active_version_file():
    assert qa_chain.PROMPT_PATH.name == f"qa_prompt_{qa_chain.PROMPT_VERSION}.txt"
    assert qa_chain.PROMPT_PATH.exists()


def test_answer_question_returns_answer_and_sources(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="Iron Man: Genius billionaire who builds armor.",
                metadata={"name": "Iron Man", "source_url": "http://x/1"},
            )
        ]
    )
    llm = FakeListChatModel(responses=["Iron Man is a genius billionaire. [1]"])
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [1.0]

    result = answer_question(
        vector_store,
        "Who is Iron Man?",
        llm=llm,
        reranker_model=reranker_model,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["answer"] == "Iron Man is a genius billionaire. [1]"
    assert result["sources"] == [{"name": "Iron Man", "source_url": "http://x/1"}]


def test_answer_question_uses_reranked_order_and_truncates_to_rerank_k(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="doc about grass types",
                metadata={"name": "bulbasaur", "source_url": "http://x/1"},
            ),
            Document(
                page_content="doc about electric types",
                metadata={"name": "pikachu", "source_url": "http://x/2"},
            ),
            Document(
                page_content="doc about fire types",
                metadata={"name": "charizard", "source_url": "http://x/3"},
            ),
        ]
    )
    llm = FakeListChatModel(responses=["answer"])
    reranker_model = MagicMock()

    def fake_predict(pairs):
        scores = []
        for _query, text in pairs:
            if "electric" in text:
                scores.append(0.99)
            elif "fire" in text:
                scores.append(0.5)
            else:
                scores.append(0.1)
        return scores

    reranker_model.predict.side_effect = fake_predict

    result = answer_question(
        vector_store,
        "which type",
        llm=llm,
        reranker_model=reranker_model,
        retrieval_k=3,
        rerank_k=1,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["sources"] == [{"name": "pikachu", "source_url": "http://x/2"}]


def test_answer_question_skips_llm_when_all_rerank_scores_below_threshold(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="doc about grass types",
                metadata={"name": "bulbasaur", "source_url": "http://x/1"},
            )
        ]
    )
    llm = MagicMock()
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [-5.0]

    result = answer_question(
        vector_store,
        "unrelated off-topic question",
        llm=llm,
        reranker_model=reranker_model,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["answer"] == "I don't have enough information to answer that."
    assert result["sources"] == []
    llm.invoke.assert_not_called()


def test_answer_question_proceeds_when_at_least_one_score_meets_threshold(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="doc about grass types",
                metadata={"name": "bulbasaur", "source_url": "http://x/1"},
            ),
            Document(
                page_content="doc about electric types",
                metadata={"name": "pikachu", "source_url": "http://x/2"},
            ),
        ]
    )
    llm = FakeListChatModel(responses=["Pikachu is Electric-type. [1]"])
    reranker_model = MagicMock()

    def fake_predict(pairs):
        return [3.0 if "electric" in text else -8.0 for _query, text in pairs]

    reranker_model.predict.side_effect = fake_predict

    result = answer_question(
        vector_store,
        "what type",
        llm=llm,
        reranker_model=reranker_model,
        rerank_k=2,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["answer"] == "Pikachu is Electric-type. [1]"
    assert {source["name"] for source in result["sources"]} == {"pikachu", "bulbasaur"}


def test_answer_question_traces_normal_path_when_langfuse_client_provided(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="Iron Man: Genius billionaire who builds armor.",
                metadata={"name": "Iron Man", "source_url": "http://x/1"},
            )
        ]
    )
    llm = FakeListChatModel(responses=["Iron Man is a genius billionaire. [1]"])
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [1.0]
    langfuse_client = MagicMock()

    result = answer_question(
        vector_store,
        "Who is Iron Man?",
        llm=llm,
        reranker_model=reranker_model,
        langfuse_client=langfuse_client,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["answer"] == "Iron Man is a genius billionaire. [1]"
    names = [
        call.kwargs["name"]
        for call in langfuse_client.start_as_current_observation.call_args_list
    ]
    assert names == ["answer_question", "hybrid_retrieval", "rerank", "generation"]


def test_answer_question_traces_low_confidence_path_without_generation_span(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="doc about grass types",
                metadata={"name": "bulbasaur", "source_url": "http://x/1"},
            )
        ]
    )
    llm = MagicMock()
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [-5.0]
    langfuse_client = MagicMock()

    result = answer_question(
        vector_store,
        "unrelated off-topic question",
        llm=llm,
        reranker_model=reranker_model,
        langfuse_client=langfuse_client,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["answer"] == "I don't have enough information to answer that."
    llm.invoke.assert_not_called()
    names = [
        call.kwargs["name"]
        for call in langfuse_client.start_as_current_observation.call_args_list
    ]
    assert names == ["answer_question", "hybrid_retrieval", "rerank"]


def test_answer_question_skips_tracing_when_langfuse_client_is_none(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="Iron Man: Genius billionaire who builds armor.",
                metadata={"name": "Iron Man", "source_url": "http://x/1"},
            )
        ]
    )
    llm = FakeListChatModel(responses=["Iron Man is a genius billionaire. [1]"])
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [1.0]

    result = answer_question(
        vector_store,
        "Who is Iron Man?",
        llm=llm,
        reranker_model=reranker_model,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["answer"] == "Iron Man is a genius billionaire. [1]"


def test_default_metrics_log_path_matches_documented_default():
    assert qa_chain.DEFAULT_METRICS_LOG_PATH == Path("data/metrics/qa_metrics.jsonl")


def test_answer_question_records_metrics_on_normal_path(tmp_path):
    vector_store = get_vector_store(
        str(tmp_path / "chroma"), embedding_function=FakeEmbeddings(size=32)
    )
    vector_store.add_documents(
        [
            Document(
                page_content="Iron Man: Genius billionaire who builds armor.",
                metadata={"name": "Iron Man", "source_url": "http://x/1"},
            )
        ]
    )
    llm = FakeListChatModel(responses=["Iron Man is a genius billionaire. [1]"])
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [1.0]
    metrics_log_path = tmp_path / "metrics.jsonl"

    answer_question(
        vector_store,
        "Who is Iron Man?",
        llm=llm,
        reranker_model=reranker_model,
        metrics_log_path=metrics_log_path,
    )

    records = load_metrics(metrics_log_path)
    assert len(records) == 1
    assert records[0]["question"] == "Who is Iron Man?"
    assert records[0]["declined"] is False
    assert records[0]["error"] is False
    assert records[0]["latency_ms"] >= 0


def test_answer_question_records_declined_metric_on_low_confidence_path(tmp_path):
    vector_store = get_vector_store(
        str(tmp_path / "chroma"), embedding_function=FakeEmbeddings(size=32)
    )
    vector_store.add_documents(
        [
            Document(
                page_content="doc about grass types",
                metadata={"name": "bulbasaur", "source_url": "http://x/1"},
            )
        ]
    )
    llm = MagicMock()
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [-5.0]
    metrics_log_path = tmp_path / "metrics.jsonl"

    answer_question(
        vector_store,
        "unrelated off-topic question",
        llm=llm,
        reranker_model=reranker_model,
        metrics_log_path=metrics_log_path,
    )

    records = load_metrics(metrics_log_path)
    assert len(records) == 1
    assert records[0]["declined"] is True
    assert records[0]["error"] is False
    assert records[0]["token_usage"] is None
    assert records[0]["cost_usd"] is None


def test_answer_question_records_error_metric_and_reraises_on_generation_failure(tmp_path):
    vector_store = get_vector_store(
        str(tmp_path / "chroma"), embedding_function=FakeEmbeddings(size=32)
    )
    vector_store.add_documents(
        [
            Document(
                page_content="Iron Man: Genius billionaire who builds armor.",
                metadata={"name": "Iron Man", "source_url": "http://x/1"},
            )
        ]
    )
    llm = MagicMock(side_effect=RuntimeError("generation blew up"))
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [1.0]
    metrics_log_path = tmp_path / "metrics.jsonl"

    with pytest.raises(RuntimeError, match="generation blew up"):
        answer_question(
            vector_store,
            "Who is Iron Man?",
            llm=llm,
            reranker_model=reranker_model,
            metrics_log_path=metrics_log_path,
        )

    records = load_metrics(metrics_log_path)
    assert len(records) == 1
    assert records[0]["error"] is True


def test_answer_question_returns_reranked_contexts_and_top_score_for_evaluation(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="pikachu: Electric-type.",
                metadata={"name": "pikachu", "source_url": "http://x/1"},
            ),
            Document(
                page_content="bulbasaur: Grass/Poison-type.",
                metadata={"name": "bulbasaur", "source_url": "http://x/2"},
            ),
        ]
    )
    reranker_model = MagicMock()
    reranker_model.predict.side_effect = lambda pairs: [
        3.5 if "pikachu" in text else 1.0 for _query, text in pairs
    ]

    result = answer_question(
        vector_store,
        "What type is Pikachu?",
        llm=FakeListChatModel(responses=["Electric. [1]"]),
        reranker_model=reranker_model,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["contexts"] == ["pikachu: Electric-type.", "bulbasaur: Grass/Poison-type."]
    assert result["top_rerank_score"] == pytest.approx(3.5)


def test_answer_question_low_confidence_path_returns_empty_contexts_and_top_score(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [Document(page_content="pikachu: Electric-type.", metadata={"name": "pikachu"})]
    )
    reranker_model = MagicMock()
    reranker_model.predict.return_value = [-10.5]

    result = answer_question(
        vector_store,
        "What is the capital of France?",
        llm=FakeListChatModel(responses=["should not be called"]),
        reranker_model=reranker_model,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["contexts"] == []
    assert result["top_rerank_score"] == pytest.approx(-10.5)


class _ListRetriever:
    """Returns a fixed candidate list in a fixed order (stands in for a retriever)."""

    def __init__(self, documents):
        self.documents = documents

    def invoke(self, _query):
        return list(self.documents)


def test_answer_question_without_reranker_uses_retriever_order_and_skips_gate(tmp_path):
    docs = [
        Document(page_content=f"doc {i}", metadata={"name": f"p{i}", "source_url": f"u{i}"})
        for i in range(4)
    ]
    reranker_model = MagicMock()

    result = answer_question(
        None,
        "q",
        llm=FakeListChatModel(responses=["answer [1]"]),
        retriever=_ListRetriever(docs),
        reranker_model=reranker_model,
        rerank_k=2,
        use_reranker=False,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    reranker_model.predict.assert_not_called()
    assert result["contexts"] == ["doc 0", "doc 1"]
    assert result["top_rerank_score"] is None
    assert result["answer"] == "answer [1]"


def test_answer_question_without_reranker_and_no_candidates_declines(tmp_path):
    result = answer_question(
        None,
        "q",
        llm=FakeListChatModel(responses=["should not be used"]),
        retriever=_ListRetriever([]),
        use_reranker=False,
        metrics_log_path=tmp_path / "metrics.jsonl",
    )

    assert result["answer"] == qa_chain.LOW_CONFIDENCE_ANSWER
    assert result["contexts"] == []
