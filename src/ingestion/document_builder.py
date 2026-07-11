from typing import Any

from langchain_core.documents import Document

from src.ingestion.pokemon_client import (
    extract_pokemon_abilities,
    extract_pokemon_egg_groups,
    extract_pokemon_generation,
    extract_pokemon_habitat,
    extract_pokemon_height_m,
    extract_pokemon_moves,
    extract_pokemon_stats,
    extract_pokemon_types,
    extract_pokemon_weight_kg,
    select_notable_moves,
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


def _indefinite_article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def _type_sentence(name: str, types: list[str]) -> str:
    if not types:
        return ""
    type_str = "/".join(t.capitalize() for t in types)
    return f"{name} is {_indefinite_article(type_str)} {type_str}-type Pokémon."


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


def _habitat_sentence(name: str, habitat: str | None) -> str:
    if not habitat:
        return ""
    return f"{name} is found in {habitat} habitats."


def _egg_groups_sentence(name: str, egg_groups: list[str]) -> str:
    if not egg_groups:
        return ""
    formatted = [group.replace("-", " ").title() for group in egg_groups]
    if len(formatted) == 1:
        return f"{name} belongs to the {formatted[0]} egg group."
    return f"{name} belongs to the {' and '.join(formatted)} egg groups."


def _generation_label(generation: str) -> str:
    parts = generation.split("-")
    if len(parts) == 2:
        return f"Generation {parts[1].upper()}"
    return generation.replace("-", " ").title()


def _generation_sentence(name: str, generation: str | None) -> str:
    if not generation:
        return ""
    return f"{name} is from {_generation_label(generation)}."


def _type_matchup_sentence(
    name: str, types: list[str], type_effectiveness_by_type: dict[str, dict[str, list[str]]]
) -> str:
    parts = []
    for type_name in types:
        matchups = type_effectiveness_by_type.get(type_name, {})
        weak_to = matchups.get("weak_to", [])
        strong_against = matchups.get("strong_against", [])
        type_label = type_name.capitalize()
        article = _indefinite_article(type_label)
        if weak_to:
            formatted = "/".join(t.capitalize() for t in weak_to)
            parts.append(
                f"As {article} {type_label}-type, {name} takes extra damage from "
                f"{formatted}-type moves."
            )
        if strong_against:
            formatted = "/".join(t.capitalize() for t in strong_against)
            parts.append(
                f"As {article} {type_label}-type, {name} deals extra damage to "
                f"{formatted}-type Pokémon."
            )
    return " ".join(parts)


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
    type_effectiveness_by_type: dict[str, dict[str, list[str]]],
    move_power_by_name: dict[str, int | None],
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
        candidate_moves = extract_pokemon_moves(pokemon_data)
        moves = select_notable_moves(candidate_moves, move_power_by_name)
        egg_groups = extract_pokemon_egg_groups(species)
        habitat = extract_pokemon_habitat(species)
        generation = extract_pokemon_generation(species)
        evolution_info = evolution_by_id.get(species["id"], {})

        page_content = f"{name}: {description}"
        for sentence in (
            _type_sentence(name, types),
            _physical_sentence(name, height_m, weight_kg),
            _abilities_sentence(name, abilities),
            _stats_sentence(name, stats),
            _moves_sentence(name, moves),
            _habitat_sentence(name, habitat),
            _egg_groups_sentence(name, egg_groups),
            _generation_sentence(name, generation),
            _type_matchup_sentence(name, types, type_effectiveness_by_type),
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
        if egg_groups:
            metadata["egg_groups"] = egg_groups
        if habitat:
            metadata["habitat"] = habitat
        if generation:
            metadata["generation"] = generation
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
