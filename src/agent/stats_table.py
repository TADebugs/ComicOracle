"""A structured, queryable table of Pokémon facts built from the cached PokeAPI JSON.

Why a table and not more chunks: questions like "which Generation I Fire-types have Speed
above 90?" are filters over every Pokémon. Retrieval hands the LLM 5 chunks; a table can
check all 200 rows exactly. The agent's query_stats tool runs over these rows.
"""

from pathlib import Path
from typing import Any

from src.ingestion.pokemon_client import (
    extract_evolution_chain_id,
    extract_pokemon_egg_groups,
    extract_pokemon_generation,
    extract_pokemon_habitat,
    extract_pokemon_height_m,
    extract_pokemon_stats,
    extract_pokemon_types,
    extract_pokemon_weight_kg,
)

STAT_NAMES = ("hp", "attack", "defense", "special-attack", "special-defense", "speed")
STAT_LABELS = {
    "hp": "HP",
    "attack": "Attack",
    "defense": "Defense",
    "special-attack": "Special Attack",
    "special-defense": "Special Defense",
    "speed": "Speed",
}
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9}


def _generation_number(generation: str | None) -> int | None:
    if not generation:
        return None
    return _ROMAN.get(generation.split("-")[-1])


def _chain_members(node: dict[str, Any]) -> list[str]:
    members = [node["species"]["name"]]
    for child in node.get("evolves_to", []):
        members.extend(_chain_members(child))
    return members


def build_stats_rows(raw: dict[str, Any]) -> list[dict[str, Any]]:
    names_in_corpus = {p["name"] for p in raw["pokemon"]}
    rows = []
    for pokemon in raw["pokemon"]:
        pid, name = pokemon["id"], pokemon["name"]
        details, species = raw["details"][pid], raw["species"][pid]
        # Some species records carry no evolution_chain link; treat them as single-member families.
        chain_id = extract_evolution_chain_id(species) if species.get("evolution_chain") else None
        chain = raw["chains"].get(chain_id) if chain_id is not None else None
        # Family is limited to Pokémon actually in the corpus, so the table never claims
        # facts it can't back with a row.
        family = (
            [m for m in _chain_members(chain["chain"]) if m in names_in_corpus]
            if chain
            else [name]
        )
        stats = extract_pokemon_stats(details)
        rows.append(
            {
                "name": name,
                "id": pid,
                "types": extract_pokemon_types(details),
                "generation": _generation_number(extract_pokemon_generation(species)),
                **{stat: stats.get(stat) for stat in STAT_NAMES},
                "height_m": extract_pokemon_height_m(details),
                "weight_kg": extract_pokemon_weight_kg(details),
                "habitat": extract_pokemon_habitat(species),
                "egg_groups": extract_pokemon_egg_groups(species),
                "family": family or [name],
            }
        )
    return rows


def _roman(number: int | None) -> str:
    if number is None:
        return "unknown"
    return {v: k for k, v in _ROMAN.items()}[number].upper()


def format_row(row: dict[str, Any]) -> str:
    """One line per Pokémon, starting with "<name>: " like corpus chunks do, so the
    eval's retrieval-hit scoring treats a stats row as the target's evidence."""
    types = "/".join(t.capitalize() for t in row["types"])
    stats = ", ".join(f"{STAT_LABELS[s]} {row[s]}" for s in STAT_NAMES)
    parts = [
        f"{row['name']}: {types}-type, Generation {_roman(row['generation'])}",
        f"base stats {stats}",
        f"{row['height_m']}m tall, {row['weight_kg']}kg",
        f"habitat {row['habitat'] or 'unknown'}",
        f"evolution line {' -> '.join(row['family'])}",
    ]
    return "; ".join(parts) + "."


def load_stats_rows(raw_dir: Path = Path("data/raw")) -> list[dict[str, Any]]:
    from eval.build_golden_dataset import _load_raw

    return build_stats_rows(_load_raw(raw_dir))


def try_load_stats_rows(raw_dir: Path = Path("data/raw")) -> list[dict[str, Any]] | None:
    """The stats table, or None when the raw PokeAPI cache isn't there (for example a
    deployment that ships only the vector index). Callers turn agent mode off instead of
    crashing."""
    try:
        rows = load_stats_rows(raw_dir)
    except (FileNotFoundError, ValueError, KeyError):
        return None
    return rows or None
