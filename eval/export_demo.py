"""Export chosen eval rows for the website's replay walkthrough (website/runs_v2.json).

The page must only ever show recorded output: every answer, passage, tool call and score
is copied from a committed result file in eval/results/. The only text written here is
each question's note, which explains what the recorded output shows.

    python -m eval.export_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("eval/results")
OUTPUT_PATH = Path("website/runs_v2.json")

# Classic: the hybrid_rerank ablation runs (the production config).
# Agent: the first run of the shipped config (agent_v2+answer_v2) on each set.
SOURCES: dict[str, dict[str, str]] = {
    "golden": {
        "classic": "run_20261223T001601Z_classic_hybrid_rerank_golden_dataset.json",
        "agent": "run_20261223T013940Z_agent_hybrid_rerank_golden_dataset.json",
    },
    "hard": {
        "classic": "run_20261222T235237Z_classic_hybrid_rerank_golden_hard.json",
        "agent": "run_20261223T015104Z_agent_hybrid_rerank_golden_hard.json",
    },
}

GROUPS = {
    "both_right": "Both get it right",
    "agent_wins": "Only the agent gets it right",
    "both_decline": "Both correctly decline",
    "agent_misses": "Where the agent goes wrong",
}

PICKS: list[dict[str, str]] = [
    {
        "id": "q006",
        "dataset": "golden",
        "group": "both_right",
        "note": (
            "A plain lookup that names the Pokémon and the fact. Both pipelines find "
            "Weedle's entry and give the same answer."
        ),
    },
    {
        "id": "h012",
        "dataset": "hard",
        "group": "agent_wins",
        "note": (
            "Classic picked the highest HP it could see in its five passages: Snorlax, at "
            "160. Chansey has 250, but it wasn't in those passages. The judge scored the "
            "answer faithful to its evidence and factually wrong. The agent sorted every "
            "Generation I Normal-type by HP instead."
        ),
    },
    {
        "id": "h005",
        "dataset": "hard",
        "group": "agent_wins",
        "note": (
            "A filter needs every match, and five passages rarely hold them all. Classic "
            "found Golem and nothing else that qualifies. The agent's stats query returned "
            "exactly the five Rock-types with Defense above 110."
        ),
    },
    {
        "id": "h016",
        "dataset": "hard",
        "group": "agent_wins",
        "note": (
            "Answering means comparing three weights at once. Classic's passages didn't "
            "cover the whole line, so its strict prompt declined. The agent pulled the "
            "whole evolution family in one query."
        ),
    },
    {
        "id": "h020",
        "dataset": "hard",
        "group": "agent_wins",
        "note": (
            "A reworded question. To the reranker, \u201ctip the scales\u201d doesn't look "
            "like weight, so classic's best passage scored below zero and it declined "
            "without calling the model. The agent's search didn't pass the relevance check "
            "either, so it looked Gengar up in the stats table."
        ),
    },
    {
        "id": "q079",
        "dataset": "golden",
        "group": "both_decline",
        "note": (
            "Nothing in the Pokédex comes close. Classic's best passage scored about "
            "\u221211, so it declined before calling the model. The agent declined without "
            "calling a tool."
        ),
    },
    {
        "id": "h026",
        "dataset": "hard",
        "group": "both_decline",
        "note": (
            "Mewtwo is in the data, so classic's passages scored well, but none of them "
            "mention a favorite color, and its strict prompt declined. The agent declined "
            "straight away."
        ),
    },
    {
        "id": "q083",
        "dataset": "golden",
        "group": "agent_misses",
        "note": (
            "The agent's targeted search found a Pokédex line about Pikachu roasting hard "
            "berries, and the answer turned \u201ceats\u201d into \u201cfavorite\u201d. "
            "Classic's passages never included that line, so it declined. It's the one "
            "unanswerable question in the 88-question set that the agent answers, in "
            "every run."
        ),
    },
    {
        "id": "h001",
        "dataset": "hard",
        "group": "agent_misses",
        "note": (
            "The stats query returned exactly the right five Pokémon, and the answer "
            "step listed only three of them, in both runs. Exact data doesn't help if the "
            "model copies it imperfectly. Classic did worse: it found only Rapidash."
        ),
    },
    {
        "id": "h019",
        "dataset": "hard",
        "group": "agent_misses",
        "note": (
            "The agent searched for Pikachu's weaknesses, which is the right idea. But its "
            "search results are checked against the original question, so it can't rephrase "
            "its way past the relevance check, and the reranker doesn't know kryptonite "
            "means weakness. Here that safeguard blocked a fair rephrase."
        ),
    },
]

_SHARED_FIELDS = ("answer", "declined", "keyword_hit", "faithfulness", "factual_correctness")


def _load(results_dir: Path, filename: str) -> dict[str, Any]:
    return json.loads((results_dir / filename).read_text())


def _pipeline_view(row: dict[str, Any], pipeline: str) -> dict[str, Any]:
    view = {field: row.get(field) for field in _SHARED_FIELDS}
    view["contexts"] = list(row.get("contexts") or [])
    if pipeline == "classic":
        view["top_rerank_score"] = row.get("top_rerank_score")
    else:
        view["tool_calls"] = [
            {"name": call["name"], "args": call.get("args", {}), "has_data": call.get("has_data")}
            for call in row.get("tool_calls") or []
        ]
    return view


def build_demo(
    results_dir: Path = RESULTS_DIR,
    picks: list[dict[str, str]] = PICKS,
    sources: dict[str, dict[str, str]] = SOURCES,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    runs: dict[str, dict[str, Any]] = {}
    rows: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for dataset, by_pipeline in sources.items():
        runs[dataset] = {}
        for pipeline, filename in by_pipeline.items():
            run = _load(results_dir, filename)
            runs[dataset][pipeline] = {
                "file": filename,
                "git_sha": run.get("git_sha"),
                "prompt_version": run.get("config", {}).get("prompt_version"),
                "overall": run["summary"]["overall"],
                "p50_latency_ms": run.get("performance", {}).get("p50_latency_ms"),
                "avg_cost_usd": run.get("performance", {}).get("avg_cost_usd"),
            }
            rows[(dataset, pipeline)] = {row["id"]: row for row in run["rows"]}

    questions = []
    for pick in picks:
        dataset = pick["dataset"]
        found = {}
        for pipeline in ("classic", "agent"):
            by_id = rows[(dataset, pipeline)]
            if pick["id"] not in by_id:
                raise KeyError(f"{pick['id']} is not in the {dataset} {pipeline} run")
            found[pipeline] = by_id[pick["id"]]
        source = found["classic"]
        questions.append(
            {
                "id": pick["id"],
                "dataset": dataset,
                "category": source.get("category"),
                "question": source["question"],
                "reference": source.get("reference"),
                "group": pick["group"],
                "note": pick["note"],
                "classic": _pipeline_view(found["classic"], "classic"),
                "agent": _pipeline_view(found["agent"], "agent"),
            }
        )
    return {"groups": GROUPS, "runs": runs, "questions": questions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    demo = build_demo()
    args.output.write_text(json.dumps(demo, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {len(demo['questions'])} questions to {args.output}")


if __name__ == "__main__":
    main()
