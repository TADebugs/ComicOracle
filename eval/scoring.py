"""Deterministic (no-LLM) scoring and aggregation for the golden-dataset eval.

Kept separate from run_eval.py so it can be unit-tested without API keys: the
LLM-judged RAGAS scores are just numbers fed into summarize() like everything else.
"""

import re
from statistics import mean
from typing import Any

from src.generation.qa_chain import LOW_CONFIDENCE_ANSWER

LLM_METRICS = ("faithfulness", "context_recall", "factual_correctness")


def _normalize(text: str) -> str:
    return " ".join(text.replace("\u2019", "'").replace("\u2018", "'").split()).lower()


def keywords_present(answer: str, keywords: list[str]) -> bool:
    """True if every keyword appears as a whole token (case-insensitive).

    Boundaries depend on the keyword's edge characters so that "85" does not match
    "185", "0.4" does not match "10.4" or "0.45", and "Generation I" does not match
    "Generation II" — while "0.4" still matches "0.4m".
    """
    text = _normalize(answer)
    for keyword in keywords:
        kw = _normalize(keyword)
        before = r"(?<![0-9.])" if kw[0].isdigit() else r"(?<![a-z])"
        after = r"(?![0-9]|\.[0-9])" if kw[-1].isdigit() else r"(?![a-z])"
        if not re.search(before + re.escape(kw) + after, text):
            return False
    return True


def is_decline(answer: str) -> bool:
    return _normalize(LOW_CONFIDENCE_ANSWER) in _normalize(answer)


def retrieval_hit(contexts: list[str], target_pokemon: str | list[str] | None) -> bool | None:
    """hit@k: did any chunk handed to the generator belong to the target Pokémon?

    Chunks start with "<name>: " (profile) or "<name> (<version> Pokedex entry): ",
    so we match on that prefix, not anywhere in the text — a mention of "raichu"
    inside Pikachu's evolution sentence is not a Raichu chunk.
    """
    if target_pokemon is None:
        return None
    if isinstance(target_pokemon, list):
        # Multi-document questions (comparisons) need every target retrieved.
        return all(retrieval_hit(contexts, name) for name in target_pokemon)
    pattern = re.compile(rf"^{re.escape(target_pokemon.lower())}(:| \()")
    return any(pattern.match(context.lower()) for context in contexts)


def _rate(values: list[bool]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _mean_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if not r["should_decline"]]
    unanswerable = [r for r in rows if r["should_decline"]]
    hits = [r["retrieval_hit"] for r in answerable if r["retrieval_hit"] is not None]
    summary = {
        "n": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "keyword_accuracy": _rate([r["keyword_hit"] for r in answerable]),
        "false_decline_rate": _rate([r["declined"] for r in answerable]),
        "decline_accuracy": _rate([r["declined"] for r in unanswerable]),
        "retrieval_hit_rate": _rate(hits),
    }
    for metric in LLM_METRICS:
        summary[metric] = _mean_or_none([r.get(metric) for r in rows])
    # Agent runs only: how many tools the agent called per question (cost and latency driver).
    tool_counts = [len(r["tool_calls"]) for r in rows if "tool_calls" in r]
    if tool_counts:
        summary["avg_tool_calls"] = sum(tool_counts) / len(tool_counts)
    return summary


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)
    return {
        "overall": _summarize_group(rows),
        "by_category": {name: _summarize_group(group) for name, group in by_category.items()},
    }


def check_gate(overall: dict[str, Any], floors: dict[str, float]) -> list[str]:
    """CI regression gate: one human-readable failure per metric below its floor.
    A metric that was never computed counts as a failure, so a broken eval run
    can't silently pass the gate."""
    failures = []
    for metric, floor in floors.items():
        value = overall.get(metric)
        if value is None:
            failures.append(f"{metric}: missing (floor {floor:.2f})")
        elif value < floor:
            failures.append(f"{metric}: {value:.3f} < floor {floor:.2f}")
    return failures
