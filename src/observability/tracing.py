import logging
from typing import Any

from langchain_core.documents import Document

TRACE_NAME = "answer_question"

logger = logging.getLogger(__name__)


def get_langfuse_client(public_key: str | None, secret_key: str | None, host: str) -> Any | None:
    if not public_key or not secret_key:
        return None
    from langfuse import Langfuse

    return Langfuse(public_key=public_key, secret_key=secret_key, host=host)


def trace_qa_request(
    langfuse_client: Any,
    question: str,
    contributions: list[dict[str, str]],
    reranked: list[tuple[Document, float]],
    prompt_text: str,
    answer: str,
    token_usage: dict[str, int] | None,
    low_confidence: bool,
    model: str | None = None,
) -> None:
    """Best-effort tracing: never let an observability failure break the
    actual answer being returned to the user."""
    if langfuse_client is None:
        return

    try:
        with langfuse_client.start_as_current_observation(
            name=TRACE_NAME,
            as_type="chain",
            input={"question": question},
            output={"answer": answer},
            metadata={"low_confidence": low_confidence},
        ):
            with langfuse_client.start_as_current_observation(
                name="hybrid_retrieval",
                as_type="retriever",
                input={"question": question},
                output={"contributions": contributions},
            ):
                pass

            with langfuse_client.start_as_current_observation(
                name="rerank",
                as_type="span",
                output={
                    "scores": [
                        {"content": doc.page_content[:200], "score": score}
                        for doc, score in reranked
                    ]
                },
            ):
                pass

            if not low_confidence:
                with langfuse_client.start_as_current_observation(
                    name="generation",
                    as_type="generation",
                    input=prompt_text,
                    output=answer,
                    usage_details=token_usage,
                    model=model,
                ):
                    pass
    except Exception:
        logger.warning("Langfuse tracing failed; continuing without a trace", exc_info=True)
