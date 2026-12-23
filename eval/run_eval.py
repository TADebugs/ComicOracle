"""Run the golden-dataset evaluation against the real ingested corpus.

Two layers of scoring:
  1. Deterministic, no extra API cost: keyword accuracy, decline accuracy (citation
     enforcement on unanswerable questions), false-decline rate, retrieval hit@k,
     plus latency/cost from the same metrics log the app uses.
  2. RAGAS (LLM-as-judge, costs a few cents): faithfulness (are the answer's claims
     supported by the retrieved chunks?), context recall (did retrieval surface the
     facts in the reference?), and factual correctness (answer vs reference, F1).

Usage:
  python -m eval.run_eval                     # full run, writes eval/results/
  python -m eval.run_eval --no-ragas          # deterministic layer only
  python -m eval.run_eval --gate eval/gate.json   # exit 1 if a metric is below its floor
  python -m eval.run_eval --pipeline agent        # v2 tool-calling agent instead of classic RAG
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.scoring import (
    check_gate,
    is_decline,
    keywords_present,
    retrieval_hit,
    summarize,
)
from src.agent.agent import AGENT_CONFIG_VERSION, answer_with_agent
from src.agent.stats_table import load_stats_rows
from src.generation import qa_chain
from src.observability.metrics import compute_summary, load_metrics
from src.retrieval.modes import RETRIEVAL_MODES, build_retriever, uses_reranker

DEFAULT_DATASET = Path("eval/golden_dataset.json")
DEFAULT_OUTPUT_DIR = Path("eval/results")
DEFAULT_JUDGE_MODEL = "gpt-4o-mini"


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_resources() -> dict[str, Any]:
    """Load the real index and reranker once per run (shared by every question)."""
    from src.config import get_settings
    from src.retrieval.hybrid_retriever import load_all_documents
    from src.retrieval.reranker import get_reranker_model
    from src.retrieval.vector_store import get_vector_store

    settings = get_settings()
    vector_store = get_vector_store(settings.chroma_persist_dir)
    documents = load_all_documents(vector_store)
    if not documents:
        raise SystemExit(
            "The vector store is empty. Run `python -m src.ingestion.run_ingestion` first."
        )
    return {
        "vector_store": vector_store,
        "documents": documents,
        "reranker_model": get_reranker_model(),
        "stats_rows": load_stats_rows(),
    }


def results_filename(run_id: str, pipeline: str, retrieval_mode: str, dataset: Path) -> str:
    return f"run_{run_id}_{pipeline}_{retrieval_mode}_{dataset.stem}.json"


def generate_answers(
    dataset: list[dict[str, Any]],
    metrics_log_path: Path,
    langfuse_client: Any = None,
    retrieval_mode: str = "hybrid_rerank",
    resources: dict[str, Any] | None = None,
    pipeline: str = "classic",
) -> list[dict[str, Any]]:
    """Ask every golden question through the real pipeline. retrieval_mode selects the
    ablation configuration; hybrid_rerank is the production pipeline the app uses."""
    resources = resources or load_resources()
    vector_store = resources["vector_store"]
    retriever = build_retriever(
        retrieval_mode, vector_store, resources["documents"], qa_chain.RETRIEVAL_K
    )
    reranker_model = resources["reranker_model"]

    rows = []
    for index, item in enumerate(dataset, start=1):
        if pipeline == "agent":
            # The agent always reranks inside search_pokedex; retrieval_mode only picks
            # the candidate retriever it searches with (hybrid by default).
            result = answer_with_agent(
                vector_store,
                item["question"],
                retriever=retriever,
                reranker_model=reranker_model,
                stats_rows=resources.get("stats_rows") or load_stats_rows(),
                langfuse_client=langfuse_client,
                metrics_log_path=metrics_log_path,
            )
        else:
            result = qa_chain.answer_question(
                vector_store,
                item["question"],
                retriever=retriever,
                reranker_model=reranker_model,
                langfuse_client=langfuse_client,
                metrics_log_path=metrics_log_path,
                use_reranker=uses_reranker(retrieval_mode),
            )
        declined = is_decline(result["answer"])
        rows.append(
            {
                **item,
                "answer": result["answer"],
                "contexts": result["contexts"],
                "top_rerank_score": result["top_rerank_score"],
                "declined": declined,
                "keyword_hit": (not declined)
                and keywords_present(result["answer"], item["expected_keywords"]),
                "retrieval_hit": retrieval_hit(result["contexts"], item["target_pokemon"])
                if not item["should_decline"]
                else None,
                "faithfulness": None,
                "context_recall": None,
                "factual_correctness": None,
                "ragas_errors": [],
                **({"tool_calls": result["tool_calls"]} if "tool_calls" in result else {}),
            }
        )
        status = "DECLINED" if declined else ("ok" if rows[-1]["keyword_hit"] else "miss")
        print(f"[{index:>3}/{len(dataset)}] {status:<8} {item['question']}", flush=True)
    return rows


def attach_request_metrics(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> None:
    """Copy each question's latency, token usage and cost from the metrics log onto its row,
    so cost and token claims can be traced to a committed result file. Every question writes
    exactly one metrics record, in order; if the counts differ, attach nothing rather than
    mis-pairing them."""
    if len(rows) != len(records):
        print(f"warning: {len(records)} metrics records for {len(rows)} rows; not attaching")
        return
    for row, record in zip(rows, records, strict=True):
        row["latency_ms"] = record.get("latency_ms")
        row["token_usage"] = record.get("token_usage")
        row["cost_usd"] = record.get("cost_usd")


async def _score_row(row: dict[str, Any], metrics: dict[str, Any], semaphore) -> None:
    """Which RAGAS metrics apply depends on the row:
    - unanswerable: none (decline accuracy covers it; there are no claims to judge)
    - answerable but declined: factual_correctness = 0 (it answered nothing), no
      faithfulness (no claims); context recall still measures retrieval
    - answerable and answered: all three
    """
    if row["should_decline"]:
        return

    async def run(name: str, coro_factory) -> None:
        async with semaphore:
            try:
                result = await coro_factory()
                row[name] = float(result.value)
            except Exception as exc:  # noqa: BLE001 - one judge failure must not kill the run
                row["ragas_errors"].append(f"{name}: {type(exc).__name__}: {exc}")

    tasks = []
    if row["contexts"]:
        tasks.append(
            run(
                "context_recall",
                lambda: metrics["context_recall"].ascore(
                    user_input=row["question"],
                    retrieved_contexts=row["contexts"],
                    reference=row["reference"],
                ),
            )
        )
    else:
        row["context_recall"] = 0.0

    if row["declined"]:
        row["factual_correctness"] = 0.0
    else:
        tasks.append(
            run(
                "faithfulness",
                lambda: metrics["faithfulness"].ascore(
                    user_input=row["question"],
                    response=row["answer"],
                    retrieved_contexts=row["contexts"],
                ),
            )
        )
        tasks.append(
            run(
                "factual_correctness",
                lambda: metrics["factual_correctness"].ascore(
                    response=row["answer"], reference=row["reference"]
                ),
            )
        )
    await asyncio.gather(*tasks)


async def score_with_ragas(rows: list[dict[str, Any]], judge_model: str, concurrency: int) -> None:
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        ContextRecall,
        FactualCorrectness,
        Faithfulness,
    )

    judge = llm_factory(judge_model, client=AsyncOpenAI())
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        "factual_correctness": FactualCorrectness(llm=judge),
    }
    semaphore = asyncio.Semaphore(concurrency)
    await asyncio.gather(*(_score_row(row, metrics, semaphore) for row in rows))


def _fmt(value: float | None, pct: bool = False) -> str:
    if value is None:
        return "  -  "
    return f"{value * 100:5.1f}%" if pct else f"{value:5.3f}"


def print_report(summary: dict[str, Any], perf: dict[str, Any]) -> None:
    overall = summary["overall"]
    print("\n=== ComicOracle eval ===")
    print(f"items: {overall['n']} ({overall['n_answerable']} answerable, "
          f"{overall['n_unanswerable']} unanswerable)")
    for key, pct in [
        ("faithfulness", False),
        ("context_recall", False),
        ("factual_correctness", False),
        ("keyword_accuracy", True),
        ("retrieval_hit_rate", True),
        ("decline_accuracy", True),
        ("false_decline_rate", True),
    ]:
        print(f"  {key:<22} {_fmt(overall[key], pct)}")
    print(f"  p50 / p95 latency      {perf['p50_latency_ms']:.0f} / {perf['p95_latency_ms']:.0f} ms")
    print(f"  avg cost / request     ${perf['avg_cost_usd']:.6f}")
    if "avg_tool_calls" in overall:
        print(f"  avg tool calls         {overall['avg_tool_calls']:.2f}")

    print("\nby category:          n  keyword  hit@k  faith  recall  factual  declined-ok")
    for name, group in summary["by_category"].items():
        print(
            f"  {name:<20}{group['n']:>3}  {_fmt(group['keyword_accuracy'], True)}  "
            f"{_fmt(group['retrieval_hit_rate'], True)}  {_fmt(group['faithfulness'])}  "
            f"{_fmt(group['context_recall'])}  {_fmt(group['factual_correctness'])}    "
            f"{_fmt(group['decline_accuracy'], True)}"
        )


def write_github_summary(
    summary: dict[str, Any], perf: dict[str, Any], failures: list[str], title: str = ""
):
    """Render the headline numbers on the GitHub Actions run page (no-op locally)."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    overall = summary["overall"]
    lines = [
        f"## ComicOracle RAG eval{' — ' + title if title else ''}",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for key, pct in [
        ("faithfulness", False),
        ("context_recall", False),
        ("factual_correctness", False),
        ("keyword_accuracy", True),
        ("retrieval_hit_rate", True),
        ("decline_accuracy", True),
        ("false_decline_rate", True),
    ]:
        lines.append(f"| {key} | {_fmt(overall[key], pct).strip()} |")
    lines.append(
        f"| p50 / p95 latency | {perf['p50_latency_ms']:.0f} / {perf['p95_latency_ms']:.0f} ms |"
    )
    lines.append(f"| avg cost / request | ${perf['avg_cost_usd']:.6f} |")
    if "avg_tool_calls" in overall:
        lines.append(f"| avg tool calls | {overall['avg_tool_calls']:.2f} |")
    lines.append("")
    lines.append(
        "**Gate failed:** " + "; ".join(failures) if failures else "**Gate passed.**"
    )
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None, help="only the first N items")
    parser.add_argument("--no-ragas", action="store_true", help="skip LLM-judged metrics")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--gate", type=Path, default=None, help="JSON of metric floors")
    parser.add_argument("--trace", action="store_true", help="send Langfuse traces if configured")
    parser.add_argument("--retrieval-mode", choices=RETRIEVAL_MODES, default="hybrid_rerank")
    parser.add_argument("--pipeline", choices=("classic", "agent"), default="classic")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(".env")
    dataset = json.loads(args.dataset.read_text())
    if args.limit:
        dataset = dataset[: args.limit]

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_log_path = args.output_dir / f"run_{run_id}_qa_metrics.jsonl"

    langfuse_client = None
    if args.trace:
        from src.config import get_settings
        from src.observability.tracing import get_langfuse_client

        settings = get_settings()
        langfuse_client = get_langfuse_client(
            settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_host
        )

    started = time.perf_counter()
    rows = generate_answers(
        dataset,
        metrics_log_path,
        langfuse_client,
        retrieval_mode=args.retrieval_mode,
        pipeline=args.pipeline,
    )
    if not args.no_ragas:
        print(f"\nScoring with RAGAS (judge: {args.judge_model})...", flush=True)
        asyncio.run(score_with_ragas(rows, args.judge_model, args.concurrency))
    if langfuse_client is not None:
        langfuse_client.flush()

    records = load_metrics(metrics_log_path)
    attach_request_metrics(rows, records)
    summary = summarize(rows)
    perf = compute_summary(records)
    metrics_log_path.unlink(missing_ok=True)  # folded into the results file below

    output = {
        "run_id": run_id,
        "git_sha": _git_sha(),
        "duration_s": round(time.perf_counter() - started, 1),
        "config": {
            "dataset": str(args.dataset),
            "pipeline": args.pipeline,
            "retrieval_mode": args.retrieval_mode,
            "generator_model": qa_chain.GENERATION_MODEL,
            "judge_model": None if args.no_ragas else args.judge_model,
            "prompt_version": (
                AGENT_CONFIG_VERSION if args.pipeline == "agent" else qa_chain.PROMPT_VERSION
            ),
            "retrieval_k": qa_chain.RETRIEVAL_K,
            "rerank_k": qa_chain.RERANK_K,
            "rerank_confidence_threshold": qa_chain.RERANK_CONFIDENCE_THRESHOLD,
        },
        "summary": summary,
        "performance": perf,
        "ragas_error_count": sum(len(r["ragas_errors"]) for r in rows),
        "rows": rows,
    }
    out_path = args.output_dir / results_filename(
        run_id, args.pipeline, args.retrieval_mode, args.dataset
    )
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    (args.output_dir / "latest.json").write_text(out_path.read_text())

    print_report(summary, perf)
    print(f"\nRAGAS judge errors: {output['ragas_error_count']}")
    print(f"Results: {out_path}")

    failures: list[str] = []
    if args.gate:
        floors = json.loads(args.gate.read_text())
        failures = check_gate(summary["overall"], floors)
    write_github_summary(summary, perf, failures, title=f"{args.pipeline}, {args.dataset.stem}")
    if args.gate:
        if failures:
            print("\nQUALITY GATE FAILED:")
            for failure in failures:
                print(f"  - {failure}")
            return 1
        print("\nQuality gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
