from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker_model(model_name: str = DEFAULT_MODEL_NAME) -> "CrossEncoder":
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank(
    query: str,
    documents: list[Document],
    model: Any = None,
    top_k: int = 5,
) -> list[tuple[Document, float]]:
    if not documents:
        return []
    model = model or get_reranker_model()
    pairs = [(query, doc.page_content) for doc in documents]
    scores = model.predict(pairs)
    scored = sorted(zip(documents, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]
