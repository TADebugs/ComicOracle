import time
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI

from src.observability.metrics import compute_cost_usd, record_qa_metrics
from src.observability.tracing import trace_qa_request
from src.retrieval.hybrid_retriever import (
    describe_retrieval_contribution,
    get_hybrid_retriever,
    load_all_documents,
)
from src.retrieval.reranker import rerank

PROMPT_DIR = Path("prompts")
PROMPT_VERSION = "v2"
PROMPT_PATH = PROMPT_DIR / f"qa_prompt_{PROMPT_VERSION}.txt"
GENERATION_MODEL = "gpt-4o-mini"
RETRIEVAL_K = 15
RERANK_K = 5
DEFAULT_METRICS_LOG_PATH = Path("data/metrics/qa_metrics.jsonl")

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
    langfuse_client: Any = None,
    metrics_log_path: Path | None = None,
    use_reranker: bool = True,
) -> dict[str, Any]:
    metrics_log_path = metrics_log_path or DEFAULT_METRICS_LOG_PATH
    start_time = time.perf_counter()

    try:
        retriever = retriever or _default_retriever(vector_store, retrieval_k)
        candidates = retriever.invoke(question)
        if use_reranker:
            reranked = rerank(question, candidates, model=reranker_model, top_k=rerank_k)
        else:
            # Ablation mode: keep the retriever's own order and skip the confidence gate
            # (there are no rerank scores to gate on). None marks "not reranked".
            reranked = [(document, None) for document in candidates[:rerank_k]]
        contributions = (
            describe_retrieval_contribution(retriever, question, candidates)
            if langfuse_client is not None
            else []
        )

        # Exposed in the return value so offline evaluation (RAGAS, hit@k) can see
        # exactly what the generator saw and how confident the reranker was.
        top_rerank_score = float(reranked[0][1]) if use_reranker and reranked else None

        if use_reranker:
            low_confidence = not any(
                score >= RERANK_CONFIDENCE_THRESHOLD for _document, score in reranked
            )
        else:
            low_confidence = not reranked

        if low_confidence:
            trace_qa_request(
                langfuse_client,
                question,
                contributions,
                reranked,
                "",
                LOW_CONFIDENCE_ANSWER,
                None,
                True,
            )
            record_qa_metrics(
                metrics_log_path,
                question,
                (time.perf_counter() - start_time) * 1000,
                None,
                None,
                True,
                False,
            )
            return {
                "answer": LOW_CONFIDENCE_ANSWER,
                "sources": [],
                "contexts": [],
                "top_rerank_score": top_rerank_score,
            }

        chunks = [document for document, _score in reranked]

        llm = llm or ChatOpenAI(model=GENERATION_MODEL)
        prompt_template = PromptTemplate.from_template(PROMPT_PATH.read_text())
        prompt_text = prompt_template.format(context=_format_context(chunks), question=question)
        chain = prompt_template | llm

        ai_message = chain.invoke({"context": _format_context(chunks), "question": question})
    except Exception:
        record_qa_metrics(
            metrics_log_path,
            question,
            (time.perf_counter() - start_time) * 1000,
            None,
            None,
            False,
            True,
        )
        raise

    answer = ai_message.content
    token_usage = getattr(ai_message, "usage_metadata", None)
    cost_usd = compute_cost_usd(token_usage)

    trace_qa_request(
        langfuse_client,
        question,
        contributions,
        reranked,
        prompt_text,
        answer,
        token_usage,
        False,
        model=GENERATION_MODEL,
    )
    record_qa_metrics(
        metrics_log_path,
        question,
        (time.perf_counter() - start_time) * 1000,
        token_usage,
        cost_usd,
        False,
        False,
    )
    return {
        "answer": answer,
        "sources": _sources(chunks),
        "contexts": [chunk.page_content for chunk in chunks],
        "top_rerank_score": top_rerank_score,
    }
