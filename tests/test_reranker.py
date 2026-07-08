from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.retrieval.reranker import rerank


def test_rerank_sorts_documents_by_descending_score():
    documents = [
        Document(page_content="low relevance", metadata={"name": "a"}),
        Document(page_content="high relevance", metadata={"name": "b"}),
        Document(page_content="medium relevance", metadata={"name": "c"}),
    ]
    model = MagicMock()
    model.predict.return_value = [0.1, 0.9, 0.5]

    results = rerank("query", documents, model=model, top_k=5)

    assert [doc.metadata["name"] for doc, _score in results] == ["b", "c", "a"]
    assert results[0][1] == 0.9


def test_rerank_truncates_to_top_k():
    documents = [Document(page_content=f"doc {i}", metadata={"i": i}) for i in range(5)]
    model = MagicMock()
    model.predict.return_value = [0.1, 0.9, 0.5, 0.3, 0.7]

    results = rerank("query", documents, model=model, top_k=2)

    assert len(results) == 2
    assert [doc.metadata["i"] for doc, _score in results] == [1, 4]


def test_rerank_passes_query_and_page_content_pairs_to_model():
    documents = [Document(page_content="alpha"), Document(page_content="beta")]
    model = MagicMock()
    model.predict.return_value = [0.2, 0.8]

    rerank("my query", documents, model=model, top_k=5)

    called_pairs = model.predict.call_args.args[0]
    assert called_pairs == [("my query", "alpha"), ("my query", "beta")]


def test_rerank_returns_empty_list_for_no_documents():
    model = MagicMock()

    results = rerank("query", [], model=model, top_k=5)

    assert results == []
    model.predict.assert_not_called()
