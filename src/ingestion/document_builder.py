from typing import Any

from langchain_core.documents import Document

from src.ingestion.pokemon_client import (
    extract_pokemon_abilities,
    extract_pokemon_height_m,
    extract_pokemon_moves,
    extract_pokemon_stats,
    extract_pokemon_types,
    extract_pokemon_weight_kg,
)

_STAT_LABELS = {
    "hp": "HP",
    "attack": "Attack",
    "defense": "Defense",
    "special-attack": "Special Attack",
    "special-defense": "Special Defense",
    "speed": "Speed",
}
_STAT_ORDER = list(_STAT_LABELS)


def _clean_flavor_text(text: str) -> str:
    return " ".join(text.replace("\n", " ").replace("\f", " ").split())


def _english_flavor_texts(species: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        entry
        for entry in species.get("flavor_text_entries", [])
        if entry.get("language", {}).get("name") == "en"
    ]


def _type_sentence(name: str, types: list[str]) -> str:
    if not types:
        return ""
    type_str = "/".join(t.capitalize() for t in types)
    article = "an" if type_str[0].lower() in "aeiou" else "a"
    return f"{name} is {article} {type_str}-type Pokémon."


def _physical_sentence(name: str, height_m: float | None, weight_kg: float | None) -> str:
    if height_m is None or weight_kg is None:
        return ""
    return f"{name} is {height_m}m tall and weighs {weight_kg}kg."


def _abilities_sentence(name: str, abilities: list[str]) -> str:
    if not abilities:
        return ""
    formatted = [ability.replace("-", " ").title() for ability in abilities]
    if len(formatted) == 1:
        return f"{name}'s ability is {formatted[0]}."
    if len(formatted) == 2:
        ability_str = " and ".join(formatted)
    else:
        ability_str = ", ".join(formatted[:-1]) + f", and {formatted[-1]}"
    return f"{name}'s abilities are {ability_str}."


def _stats_sentence(name: str, stats: dict[str, int]) -> str:
    parts = [f"{_STAT_LABELS[key]} {stats[key]}" for key in _STAT_ORDER if key in stats]
    if not parts:
        return ""
    return f"{name}'s base stats are {', '.join(parts)}."


def _moves_sentence(name: str, moves: list[str]) -> str:
    if not moves:
        return ""
    formatted = [move.replace("-", " ").title() for move in moves]
    if len(formatted) == 1:
        return f"{name}'s notable move is {formatted[0]}."
    if len(formatted) == 2:
        move_str = " and ".join(formatted)
    else:
        move_str = ", ".join(formatted[:-1]) + f", and {formatted[-1]}"
    return f"{name}'s notable moves are {move_str}."


def _evolution_sentence(name: str, evolution_info: dict[str, Any]) -> str:
    parts = []
    evolves_from = evolution_info.get("evolves_from")
    evolves_to = evolution_info.get("evolves_to") or []

    if evolves_from:
        parts.append(f"{name} evolves from {evolves_from['name']} ({evolves_from['trigger']}).")

    if evolves_to:
        descriptions = [f"{evo['name']} ({evo['trigger']})" for evo in evolves_to]
        if len(descriptions) == 1:
            parts.append(f"{name} evolves into {descriptions[0]}.")
        elif len(descriptions) == 2:
            parts.append(f"{name} can evolve into {descriptions[0]} or {descriptions[1]}.")
        else:
            joined = ", ".join(descriptions[:-1])
            parts.append(f"{name} can evolve into {joined}, or {descriptions[-1]}.")

    return " ".join(parts)


def build_character_documents(
    pokemon_species: list[dict[str, Any]],
    pokemon_details_by_id: dict[int, dict[str, Any]],
    evolution_by_id: dict[int, dict[str, Any]],
) -> list[Document]:
    documents = []
    for species in pokemon_species:
        entries = _english_flavor_texts(species)
        if not entries:
            continue
        description = _clean_flavor_text(entries[0]["flavor_text"])
        if not description:
            continue
        name = species["name"]
        pokemon_data = pokemon_details_by_id.get(species["id"], {})
        types = extract_pokemon_types(pokemon_data)
        abilities = extract_pokemon_abilities(pokemon_data)
        stats = extract_pokemon_stats(pokemon_data)
        height_m = extract_pokemon_height_m(pokemon_data)
        weight_kg = extract_pokemon_weight_kg(pokemon_data)
        moves = extract_pokemon_moves(pokemon_data)
        evolution_info = evolution_by_id.get(species["id"], {})

        page_content = f"{name}: {description}"
        for sentence in (
            _type_sentence(name, types),
            _physical_sentence(name, height_m, weight_kg),
            _abilities_sentence(name, abilities),
            _stats_sentence(name, stats),
            _moves_sentence(name, moves),
            _evolution_sentence(name, evolution_info),
        ):
            if sentence:
                page_content = f"{page_content} {sentence}"

        metadata = {
            "type": "character",
            "id": species["id"],
            "name": name,
            "source_url": f"https://pokeapi.co/api/v2/pokemon-species/{species['id']}",
        }
        if types:
            metadata["pokemon_types"] = types
        if abilities:
            metadata["pokemon_abilities"] = abilities
        if height_m is not None:
            metadata["height_m"] = height_m
        if weight_kg is not None:
            metadata["weight_kg"] = weight_kg
        if moves:
            metadata["pokemon_moves"] = moves
        documents.append(Document(page_content=page_content, metadata=metadata))
    return documents


def build_comic_documents(
    character_name: str, species: dict[str, Any], max_entries: int | None = None
) -> list[Document]:
    documents = []
    entries = _english_flavor_texts(species)
    if max_entries is not None:
        entries = entries[:max_entries]
    for entry in entries:
        description = _clean_flavor_text(entry["flavor_text"])
        if not description:
            continue
        version_name = entry.get("version", {}).get("name", "unknown")
        title = f"{character_name} ({version_name} Pokedex entry)"
        documents.append(
            Document(
                page_content=f"{title}: {description}",
                metadata={
                    "type": "comic",
                    "id": f"{species['id']}-{version_name}",
                    "title": title,
                    "character_name": character_name,
                    "source_url": f"https://pokeapi.co/api/v2/pokemon-species/{species['id']}",
                },
            )
        )
    return documents
