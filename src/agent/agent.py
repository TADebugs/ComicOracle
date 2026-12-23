"""v2 agent mode: gpt-4o-mini chooses between search_pokedex and query_stats.

The loop is plain LangChain tool calling, not a framework: bind the tool schemas, call the
model, run whatever tools it asked for, feed the results back, stop when it answers or after
MAX_MODEL_CALLS.

Gather, then answer: the agent loop only gathers evidence. Once it stops calling tools, its
own draft is discarded and the answer is written by a separate call with the classic
pipeline's strict QA prompt (qa_prompt_v2) over the gathered evidence alone, with no tool
instructions and no conversation. Agent prompt v2 failed the decline floor in 1 of 2 runs
because the model, mid-conversation, treated related facts as answers; the strict prompt
declined the same questions in every classic run.

Two decline layers, as in the classic pipeline:
1. Code guard: if no tool returned data (or the loop hit MAX_MODEL_CALLS), the answer is the
   decline sentence and no answer call is made. search_pokedex reranks against the user's
   own question, so the reranker confidence gate still applies when the model rewrites it.
2. Prompt: the strict answer prompt replies with the same sentence when the evidence
   doesn't answer the question.
"""

import time
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI

from src.agent.stats_table import load_stats_rows
from src.agent.tools import TOOL_SCHEMAS, ToolResult, query_stats, search_pokedex
from src.generation.qa_chain import (
    DEFAULT_METRICS_LOG_PATH,
    GENERATION_MODEL,
    LOW_CONFIDENCE_ANSWER,
    PROMPT_PATH,
    PROMPT_VERSION,
    RETRIEVAL_K,
    _default_retriever,
)
from src.observability.metrics import compute_cost_usd, record_qa_metrics
from src.observability.tracing import trace_agent_request
from src.retrieval.reranker import get_reranker_model

AGENT_PROMPT_VERSION = "v2"
AGENT_PROMPT_PATH = Path("prompts") / f"agent_prompt_{AGENT_PROMPT_VERSION}.txt"
# Recorded in eval results: the gathering prompt plus the strict answer prompt.
AGENT_CONFIG_VERSION = f"agent_{AGENT_PROMPT_VERSION}+answer_{PROMPT_VERSION}"
# One call to pick a tool, one or two follow-ups (multi-hop), one to answer, plus a spare.
# Past this the model is looping; declining is cheaper and more honest than a sixth guess.
MAX_MODEL_CALLS = 5
_USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens")


def _add_usage(total: dict[str, int] | None, message: Any) -> dict[str, int] | None:
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return total
    total = total or dict.fromkeys(_USAGE_KEYS, 0)
    for key in _USAGE_KEYS:
        total[key] += int(usage.get(key, 0) or 0)
    return total


class _Evidence:
    """Every context any tool returned, numbered once across the whole conversation so the
    model's [n] citations point at one thing even after several tool calls."""

    def __init__(self) -> None:
        self.contexts: list[str] = []
        self.sources: list[dict[str, Any]] = []
        # One block per tool call that returned data: what was asked, then its numbered
        # results. The strict answer call reads these blocks, not bare rows, so it can tell
        # "all 5 matches" from "a sample of 5".
        self.blocks: list[str] = []
        self._index: dict[str, int] = {}
        self._source_keys: set[tuple[str, str]] = set()

    def render(self, tool_name: str, result: ToolResult, args: dict[str, Any] | None = None) -> str:
        if not result["has_data"]:
            return result["text"]
        lines = []
        if tool_name == "query_stats":
            lines.append(result["text"].splitlines()[0])  # "N Pokémon matched; showing M."
        for context in result["contexts"]:
            if context not in self._index:
                self.contexts.append(context)
                self._index[context] = len(self.contexts)
            lines.append(f"[{self._index[context]}] {context}")
        for source in result["sources"]:
            key = (source["name"], source["source_url"])
            if key not in self._source_keys:
                self._source_keys.add(key)
                self.sources.append(source)
        rendered = "\n".join(lines)
        call = ", ".join(f"{key}={value!r}" for key, value in (args or {}).items())
        self.blocks.append(f"Result of {tool_name}({call}):\n{rendered}")
        return rendered


def _run_tool(
    name: str,
    args: dict[str, Any],
    *,
    question: str,
    retriever: Any,
    reranker_model: Any,
    stats_rows: list[dict[str, Any]],
) -> ToolResult:
    try:
        if name == "query_stats":
            return query_stats(stats_rows, **args)
        if name == "search_pokedex":
            return search_pokedex(
                **args, original_question=question, retriever=retriever, reranker_model=reranker_model
            )
        message = f"unknown tool '{name}'; use search_pokedex or query_stats"
    except (TypeError, ValueError, AttributeError) as exc:
        # Wrong, missing or null arguments: tell the model what went wrong so it can retry,
        # instead of failing the whole request (or a whole eval run).
        message = f"bad arguments for {name}: {exc}"
    return {"text": f"Error: {message}", "contexts": [], "sources": [], "has_data": False,
            "error": message, "top_score": None}  # fmt: skip


def answer_with_agent(
    vector_store: VectorStore | None,
    question: str,
    *,
    llm: Any = None,
    retriever: Any = None,
    reranker_model: Any = None,
    stats_rows: list[dict[str, Any]] | None = None,
    langfuse_client: Any = None,
    metrics_log_path: Path | None = None,
) -> dict[str, Any]:
    metrics_log_path = metrics_log_path or DEFAULT_METRICS_LOG_PATH
    start_time = time.perf_counter()
    token_usage: dict[str, int] | None = None
    tool_calls: list[dict[str, Any]] = []
    evidence = _Evidence()
    top_scores: list[float] = []

    try:
        retriever = retriever or _default_retriever(vector_store, RETRIEVAL_K)
        reranker_model = reranker_model or get_reranker_model()
        stats_rows = stats_rows if stats_rows is not None else load_stats_rows()
        base_llm = llm or ChatOpenAI(model=GENERATION_MODEL)
        model = base_llm.bind_tools(TOOL_SCHEMAS)

        messages: list[BaseMessage] = [
            SystemMessage(AGENT_PROMPT_PATH.read_text()),
            HumanMessage(question),
        ]
        final_text: str | None = None
        for _ in range(MAX_MODEL_CALLS):
            ai_message = model.invoke(messages)
            token_usage = _add_usage(token_usage, ai_message)
            messages.append(ai_message)
            if not ai_message.tool_calls:
                final_text = ai_message.content  # the agent's draft: only a "done" signal
                break
            for call in ai_message.tool_calls:
                args = call.get("args") or {}
                result = _run_tool(
                    call["name"],
                    args,
                    question=question,
                    retriever=retriever,
                    reranker_model=reranker_model,
                    stats_rows=stats_rows,
                )
                if result["top_score"] is not None:
                    top_scores.append(result["top_score"])
                tool_calls.append({"name": call["name"], "args": args, "has_data": result["has_data"]})
                content = evidence.render(call["name"], result, args)
                messages.append(ToolMessage(content=content, tool_call_id=call["id"]))

        # Decline when the model never finished (hit MAX_MODEL_CALLS) or no tool found
        # anything: an answer with no evidence behind it is a guess, however confident.
        guard_declined = final_text is None or not evidence.contexts
        if guard_declined:
            answer = LOW_CONFIDENCE_ANSWER
        else:
            context = "\n\n".join(evidence.blocks)
            prompt = PROMPT_PATH.read_text().format(context=context, question=question)
            answer_message = base_llm.invoke([HumanMessage(prompt)])
            token_usage = _add_usage(token_usage, answer_message)
            answer = answer_message.content
    except Exception:
        record_qa_metrics(
            metrics_log_path, question, (time.perf_counter() - start_time) * 1000,
            token_usage, compute_cost_usd(token_usage), False, True,
        )  # fmt: skip
        raise

    declined = guard_declined or answer.strip().strip('"') == LOW_CONFIDENCE_ANSWER

    trace_agent_request(langfuse_client, question, tool_calls, answer, token_usage, model=GENERATION_MODEL)
    record_qa_metrics(
        metrics_log_path, question, (time.perf_counter() - start_time) * 1000,
        token_usage, compute_cost_usd(token_usage), declined, False,
    )  # fmt: skip
    return {
        "answer": answer,
        "sources": [] if guard_declined else evidence.sources,
        "contexts": [] if guard_declined else evidence.contexts,
        "top_rerank_score": max(top_scores) if top_scores else None,
        "tool_calls": tool_calls,
    }
