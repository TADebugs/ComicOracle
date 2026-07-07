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
