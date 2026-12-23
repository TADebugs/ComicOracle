"""Retrieval configurations for the v2 ablation: what does each piece actually buy?

- vector: semantic search only (catches rewordings, can miss exact terms)
- bm25: keyword search only (exact terms like "Electric-type", misses rewordings)
- hybrid: both, merged with reciprocal rank fusion, no reranker
- hybrid_rerank: the production pipeline (hybrid + cross-encoder rerank + confidence gate)
"""

from typing import Any

from langchain_core.documents import Document

from src.retrieval.hybrid_retriever import get_bm25_retriever, get_hybrid_retriever

RETRIEVAL_MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")


def build_retriever(mode: str, vector_store: Any, documents: list[Document], k: int) -> Any:
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"unknown retrieval mode: {mode!r} (expected one of {RETRIEVAL_MODES})")
    if mode == "vector":
        return vector_store.as_retriever(search_kwargs={"k": k})
    if mode == "bm25":
        return get_bm25_retriever(documents, k=k)
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": k})
    return get_hybrid_retriever(vector_retriever, documents, k=k)


def uses_reranker(mode: str) -> bool:
    return mode == "hybrid_rerank"
