import pytest
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.embeddings import FakeEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from src.retrieval.modes import RETRIEVAL_MODES, build_retriever, uses_reranker
from src.retrieval.vector_store import get_vector_store


@pytest.fixture
def store_and_docs(tmp_path):
    docs = [
        Document(page_content="pikachu: Electric-type.", metadata={"name": "pikachu"}),
        Document(page_content="bulbasaur: Grass-type.", metadata={"name": "bulbasaur"}),
    ]
    store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=16))
    store.add_documents(docs)
    return store, docs


def test_build_retriever_returns_expected_type_per_mode(store_and_docs):
    store, docs = store_and_docs
    assert isinstance(build_retriever("bm25", store, docs, k=2), BM25Retriever)
    assert isinstance(build_retriever("hybrid", store, docs, k=2), EnsembleRetriever)
    assert isinstance(build_retriever("hybrid_rerank", store, docs, k=2), EnsembleRetriever)
    vector = build_retriever("vector", store, docs, k=2)
    assert not isinstance(vector, (BM25Retriever, EnsembleRetriever))
    assert len(vector.invoke("electric")) == 2


def test_build_retriever_rejects_unknown_mode(store_and_docs):
    store, docs = store_and_docs
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        build_retriever("splade", store, docs, k=2)


def test_uses_reranker_only_for_hybrid_rerank():
    assert RETRIEVAL_MODES == ("vector", "bm25", "hybrid", "hybrid_rerank")
    assert [uses_reranker(mode) for mode in RETRIEVAL_MODES] == [False, False, False, True]
