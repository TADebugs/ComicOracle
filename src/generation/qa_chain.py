from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI

from src.retrieval.retriever import retrieve

PROMPT_PATH = Path("prompts/qa_prompt.txt")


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


def answer_question(
    vector_store: VectorStore,
    question: str,
    llm: BaseChatModel | None = None,
    k: int = 5,
) -> dict[str, Any]:
    chunks = retrieve(vector_store, question, k=k)
    llm = llm or ChatOpenAI(model="gpt-4o-mini")
    prompt = PromptTemplate.from_template(PROMPT_PATH.read_text())
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({"context": _format_context(chunks), "question": question})
    return {"answer": answer, "sources": _sources(chunks)}
