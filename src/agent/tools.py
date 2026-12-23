"""The agent's two tools: free-text Pokédex search and exact structured stat queries.

Both return a ToolResult instead of raising. A tool error is something the model
should read and recover from ("unknown stat 'luck'"), not a crash of the request.
"""

from typing import Any, TypedDict

from src.agent.stats_table import STAT_NAMES, format_row
from src.generation.qa_chain import RERANK_CONFIDENCE_THRESHOLD, RERANK_K, _sources
from src.retrieval.reranker import rerank

POKEMON_TYPES = (
    "normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison", "ground",
    "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy",
)  # fmt: skip
SORTABLE_FIELDS = (*STAT_NAMES, "height_m", "weight_kg")
MAX_LIMIT = 20
NO_SEARCH_RESULTS = "No relevant Pokédex entries found."
NO_STATS_MATCHES = "No Pokémon in the table matched those filters."


class ToolResult(TypedDict):
    text: str
    contexts: list[str]
    sources: list[dict[str, Any]]
    has_data: bool
    error: str | None
    # Ruling (Task 5): search_pokedex also reports its best rerank score so the agent can
    # surface top_rerank_score like the classic pipeline. query_stats leaves it None.
    top_score: float | None


def _result(
    text: str,
    contexts: list[str] | None = None,
    sources: list[dict[str, Any]] | None = None,
    error: str | None = None,
    top_score: float | None = None,
) -> ToolResult:
    contexts = contexts or []
    return {
        "text": text,
        "contexts": contexts,
        "sources": sources or [],
        "has_data": bool(contexts) and error is None,
        "error": error,
        "top_score": top_score,
    }


def _error(message: str) -> ToolResult:
    return _result(f"Error: {message}", error=message)


def _normalize_field(name: Any) -> str:
    # Models write "special_attack", "Special Attack" or "sp-atk"; accept the obvious spellings.
    text = str(name).strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {"sp-atk": "special-attack", "spatk": "special-attack", "sp-def": "special-defense",
               "spdef": "special-defense", "atk": "attack", "def": "defense", "spe": "speed",
               "height": "height_m", "weight": "weight_kg", "height-m": "height_m",
               "weight-kg": "weight_kg"}  # fmt: skip
    return aliases.get(text, text)


def _parse_bound(bound: Any, label: str) -> tuple[str, float] | str:
    if not isinstance(bound, dict) or "stat" not in bound or "value" not in bound:
        return f"{label} must look like {{'stat': 'speed', 'value': 90}}"
    stat = _normalize_field(bound["stat"])
    if stat not in SORTABLE_FIELDS:
        return f"unknown stat '{bound['stat']}' in {label}; use one of {', '.join(SORTABLE_FIELDS)}"
    try:
        return stat, float(bound["value"])
    except (TypeError, ValueError):
        return f"{label} value must be a number, got {bound['value']!r}"


def query_stats(
    rows: list[dict[str, Any]],
    *,
    type: str | None = None,  # mirrors the tool argument name the model sees
    generation: int | None = None,
    habitat: str | None = None,
    egg_group: str | None = None,
    evolution_family_of: str | None = None,
    names: list[str] | None = None,
    min_stat: dict[str, Any] | None = None,
    max_stat: dict[str, Any] | None = None,
    sort_by: str | None = None,
    descending: bool = True,
    limit: int = 10,
) -> ToolResult:
    """Filter, sort and limit the stats table. Every row checked, not a top-k sample."""
    if isinstance(descending, str):
        # Models sometimes send JSON strings; bool("false") would be True.
        descending = descending.strip().lower() not in ("false", "0", "no")
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return _error(f"limit must be an integer from 1 to {MAX_LIMIT}")
    if not 1 <= limit <= MAX_LIMIT:
        return _error(f"limit must be from 1 to {MAX_LIMIT}, got {limit}")

    selected = list(rows)
    if type is not None:
        wanted = str(type).strip().lower()
        if wanted not in POKEMON_TYPES:
            return _error(f"unknown type '{type}'; use one of {', '.join(POKEMON_TYPES)}")
        selected = [r for r in selected if wanted in r["types"]]
    if generation is not None:
        try:
            generation = int(generation)
        except (TypeError, ValueError):
            return _error(f"generation must be an integer, got {generation!r}")
        selected = [r for r in selected if r["generation"] == generation]
    if habitat is not None:
        wanted = str(habitat).strip().lower()
        selected = [r for r in selected if (r["habitat"] or "").lower() == wanted]
    if egg_group is not None:
        wanted = str(egg_group).strip().lower()
        selected = [r for r in selected if wanted in r["egg_groups"]]
    if evolution_family_of is not None:
        anchor = str(evolution_family_of).strip().lower()
        family = next((r["family"] for r in rows if r["name"] == anchor), None)
        if family is None:
            return _result(f"'{evolution_family_of}' is not in the stats table.")
        selected = [r for r in selected if r["name"] in family]
    if names:
        wanted_names = {str(n).strip().lower() for n in names}
        selected = [r for r in selected if r["name"] in wanted_names]

    for bound, label, keep in ((min_stat, "min_stat", float.__gt__), (max_stat, "max_stat", float.__lt__)):
        if bound is None:
            continue
        parsed = _parse_bound(bound, label)
        if isinstance(parsed, str):
            return _error(parsed)
        stat, value = parsed
        # Strict comparison: "Speed above 90" excludes 90. The tool description says so.
        selected = [r for r in selected if r[stat] is not None and keep(float(r[stat]), value)]

    if sort_by is not None:
        field = _normalize_field(sort_by)
        if field not in SORTABLE_FIELDS:
            return _error(f"unknown sort_by '{sort_by}'; use one of {', '.join(SORTABLE_FIELDS)}")
        selected = [r for r in selected if r[field] is not None]
        selected.sort(key=lambda r: (r[field], -r["id"]) if descending else (-r[field], -r["id"]), reverse=True)
    else:
        selected.sort(key=lambda r: r["id"])

    if not selected:
        return _result(NO_STATS_MATCHES)
    shown = selected[:limit]
    contexts = [format_row(r) for r in shown]
    sources = [
        {"name": r["name"], "source_url": f"https://pokeapi.co/api/v2/pokemon-species/{r['id']}"} for r in shown
    ]
    header = (
        f"{len(selected)} Pokémon matched; all {len(selected)} are listed."
        if len(shown) == len(selected)
        else f"{len(selected)} Pokémon matched; showing the first {len(shown)}."
    )
    return _result("\n".join([header, *contexts]), contexts, sources)


def search_pokedex(query: str, *, original_question: str, retriever: Any, reranker_model: Any) -> ToolResult:
    """Hybrid retrieval with the model's query, reranked against the user's own question.

    Reranking against the original question (not the model's rewrite) keeps the confidence
    gate honest: the model can't talk its way past it by rephrasing an unanswerable question.
    """
    candidates = retriever.invoke(query)
    if not candidates:
        return _result(NO_SEARCH_RESULTS)
    reranked = rerank(original_question, candidates, model=reranker_model, top_k=RERANK_K)
    top_score = float(reranked[0][1])
    if top_score < RERANK_CONFIDENCE_THRESHOLD:
        return _result(NO_SEARCH_RESULTS, top_score=top_score)
    chunks = [doc for doc, _ in reranked]
    contexts = [doc.page_content for doc in chunks]
    text = "\n".join(f"[{i}] {context}" for i, context in enumerate(contexts, start=1))
    return _result(text, contexts, _sources(chunks), top_score=top_score)


_STAT_ENUM = list(SORTABLE_FIELDS)
_BOUND_SCHEMA = {
    "type": "object",
    "properties": {"stat": {"type": "string", "enum": _STAT_ENUM}, "value": {"type": "number"}},
    "required": ["stat", "value"],
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_pokedex",
            "description": (
                "Search the Pokédex text: flavor text, descriptions, abilities, evolution notes and "
                "profiles. Use for questions about what a Pokémon is like or about one named Pokémon."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to search for."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_stats",
            "description": (
                "Exact filters over a table of all 200 Pokémon: types, generation, base stats, height (m), "
                "weight (kg), habitat, egg groups and evolution family. Use for filters ('Ice-types with "
                "Defense above 80'), superlatives ('lowest Weight'), counts, and exact numbers. min_stat and "
                "max_stat are strict (above/below, not equal)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(POKEMON_TYPES)},
                    "generation": {"type": "integer", "minimum": 1, "maximum": 9},
                    "habitat": {"type": "string"},
                    "egg_group": {"type": "string"},
                    "evolution_family_of": {
                        "type": "string",
                        "description": "A Pokémon name; returns every member of its evolution line.",
                    },
                    "names": {"type": "array", "items": {"type": "string"}},
                    "min_stat": _BOUND_SCHEMA,
                    "max_stat": _BOUND_SCHEMA,
                    "sort_by": {"type": "string", "enum": _STAT_ENUM},
                    "descending": {"type": "boolean", "default": True},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT, "default": 10},
                },
                "required": [],
            },
        },
    },
]
