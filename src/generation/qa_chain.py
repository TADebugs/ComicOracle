from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI

from src.retrieval.hybrid_retriever import get_hybrid_retriever, load_all_documents
from src.retrieval.reranker import rerank

PROMPT_DIR = Path("prompts")
PROMPT_VERSION = "v2"
PROMPT_PATH = PROMPT_DIR / f"qa_prompt_{PROMPT_VERSION}.txt"
RETRIEVAL_K = 15
RERANK_K = 5

# Empirically calibrated: real relevant queries against our corpus score roughly 2-8+ on
# cross-encoder/ms-marco-MiniLM-L-6-v2, while clearly out-of-corpus queries score roughly
# -10 to -11. 0.0 sits cleanly in the gap between the two.
RERANK_CONFIDENCE_THRESHOLD = 0.0
LOW_CONFIDENCE_ANSWER = "I don't have enough information to answer that."


def _format_context(chunks: list[Document]) -> str:
    lines = []
    for index, chunk in enumerate(chunks, start=1):
        source_name = chunk.metadata.get("name") or chunk.metadata.get("title", "Unknown")
        lines.append(f"[{index}] {source_name}: {chunk.page_content}")
    return "\n".join(lines)


def _sources(chunks: list[Document]) -> list[dict[str, Any]]:
    seen = set()
    sources = []
    for chunk in chunks:
        source_url = chunk.metadata.get("source_url", "")
        name = chunk.metadata.get("name") or chunk.metadata.get("title", "Unknown")
        key = (name, source_url)
        if key in seen:
            continue
        seen.add(key)
        sources.append({"name": name, "source_url": source_url})
    return sources


def _default_retriever(vector_store: VectorStore, k: int) -> Runnable[str, list[Document]]:
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": k})
    documents = load_all_documents(vector_store)
    return get_hybrid_retriever(vector_retriever, documents, k=k)


def answer_question(
    vector_store: VectorStore,
    question: str,
    llm: BaseChatModel | None = None,
    retriever: Runnable[str, list[Document]] | BaseRetriever | None = None,
    reranker_model: Any = None,
    retrieval_k: int = RETRIEVAL_K,
    rerank_k: int = RERANK_K,
) -> dict[str, Any]:
    retriever = retriever or _default_retriever(vector_store, retrieval_k)
    candidates = retriever.invoke(question)
    reranked = rerank(question, candidates, model=reranker_model, top_k=rerank_k)

    if not any(score >= RERANK_CONFIDENCE_THRESHOLD for _document, score in reranked):
        return {"answer": LOW_CONFIDENCE_ANSWER, "sources": []}

    chunks = [document for document, _score in reranked]

    llm = llm or ChatOpenAI(model="gpt-4o-mini")
    prompt = PromptTemplate.from_template(PROMPT_PATH.read_text())
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({"context": _format_context(chunks), "question": question})
    return {"answer": answer, "sources": _sources(chunks)}
