from typing import Any

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore

VECTOR_WEIGHT = 0.5
BM25_WEIGHT = 0.5


def load_all_documents(vector_store: VectorStore) -> list[Document]:
    raw = vector_store.get(include=["documents", "metadatas"])
    return [
        Document(page_content=text, metadata=metadata or {})
        for text, metadata in zip(raw["documents"], raw["metadatas"], strict=True)
    ]


def get_bm25_retriever(documents: list[Document], k: int = 5) -> BM25Retriever:
    retriever = BM25Retriever.from_documents(documents)
    retriever.k = k
    return retriever


def get_hybrid_retriever(
    vector_retriever: Runnable[str, list[Document]] | BaseRetriever,
    documents: list[Document],
    k: int = 5,
) -> EnsembleRetriever:
    bm25_retriever = get_bm25_retriever(documents, k=k)
    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever], weights=[VECTOR_WEIGHT, BM25_WEIGHT]
    )


def describe_retrieval_contribution(
    retriever: Any, query: str, candidates: list[Document]
) -> list[dict[str, str]]:
    """For each candidate document, label whether it came from the vector
    sub-retriever, the BM25 sub-retriever, both, or neither - for tracing.
    Falls back to 'unknown' when retriever isn't a two-retriever ensemble
    (e.g. a directly-injected fake retriever in tests)."""
    sub_retrievers = getattr(retriever, "retrievers", None)
    if not sub_retrievers or len(sub_retrievers) != 2:
        return [{"content": doc.page_content, "source": "unknown"} for doc in candidates]

    vector_retriever, bm25_retriever = sub_retrievers
    vector_contents = {doc.page_content for doc in vector_retriever.invoke(query)}
    bm25_contents = {doc.page_content for doc in bm25_retriever.invoke(query)}

    contributions = []
    for doc in candidates:
        in_vector = doc.page_content in vector_contents
        in_bm25 = doc.page_content in bm25_contents
        if in_vector and in_bm25:
            source = "both"
        elif in_vector:
            source = "vector"
        elif in_bm25:
            source = "bm25"
        else:
            source = "neither"
        contributions.append({"content": doc.page_content, "source": source})
    return contributions
