import json
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.ingestion.chunker import chunk_documents
from src.ingestion.document_builder import (
    build_character_documents,
    build_comic_documents,
)
from src.ingestion.pokemon_client import (
    PokemonClient,
    extract_evolution_chain_id,
    extract_evolution_info,
    extract_move_power,
    extract_pokemon_moves,
    extract_pokemon_types,
    extract_type_matchups,
)
from src.retrieval.vector_store import get_vector_store


def run(
    settings: Settings | None = None,
    client: PokemonClient | None = None,
    vector_store: Any = None,
) -> int:
    settings = settings or get_settings()
    client = client or PokemonClient()
    vector_store = vector_store or get_vector_store(settings.chroma_persist_dir)
    vector_store.reset_collection()

    raw_dir = Path(settings.raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    pokemon_list = client.fetch_pokemon(settings.character_limit)
    (raw_dir / "pokemon.json").write_text(json.dumps(pokemon_list))

    species_by_id: dict[int, dict[str, Any]] = {}
    for pokemon in pokemon_list:
        species_by_id[pokemon["id"]] = client.get_pokemon_species(pokemon["id"])
    (raw_dir / "species.json").write_text(json.dumps(species_by_id))

    pokemon_details_by_id: dict[int, dict[str, Any]] = {}
    for pokemon in pokemon_list:
        pokemon_details_by_id[pokemon["id"]] = client.get_pokemon(pokemon["id"])
    (raw_dir / "pokemon_details.json").write_text(json.dumps(pokemon_details_by_id))

    evolution_chain_cache: dict[int, dict[str, Any]] = {}
    evolution_by_id: dict[int, dict[str, Any]] = {}
    for pokemon in pokemon_list:
        chain_id = extract_evolution_chain_id(species_by_id[pokemon["id"]])
        if chain_id is None:
            evolution_by_id[pokemon["id"]] = {"evolves_from": None, "evolves_to": []}
            continue
        if chain_id not in evolution_chain_cache:
            evolution_chain_cache[chain_id] = client.get_evolution_chain(chain_id)
        evolution_by_id[pokemon["id"]] = extract_evolution_info(
            evolution_chain_cache[chain_id], pokemon["name"]
        )
    (raw_dir / "evolution_chains.json").write_text(json.dumps(evolution_chain_cache))

    type_effectiveness_by_type: dict[str, dict[str, list[str]]] = {}
    for pokemon in pokemon_list:
        for type_name in extract_pokemon_types(pokemon_details_by_id[pokemon["id"]]):
            if type_name not in type_effectiveness_by_type:
                type_data = client.get_type(type_name)
                type_effectiveness_by_type[type_name] = extract_type_matchups(type_data)
    (raw_dir / "type_effectiveness.json").write_text(json.dumps(type_effectiveness_by_type))

    move_power_by_name: dict[str, int | None] = {}
    for pokemon in pokemon_list:
        for move_name in extract_pokemon_moves(pokemon_details_by_id[pokemon["id"]]):
            if move_name not in move_power_by_name:
                move_data = client.get_move(move_name)
                move_power_by_name[move_name] = extract_move_power(move_data)
    (raw_dir / "move_power.json").write_text(json.dumps(move_power_by_name))

    all_documents = build_character_documents(
        list(species_by_id.values()),
        pokemon_details_by_id,
        evolution_by_id,
        type_effectiveness_by_type,
        move_power_by_name,
    )
    for pokemon in pokemon_list:
        all_documents.extend(
            build_comic_documents(
                pokemon["name"],
                species_by_id[pokemon["id"]],
                max_entries=settings.comics_per_character,
            )
        )

    chunks = chunk_documents(all_documents)
    vector_store.add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    chunk_count = run()
    print(f"Ingested {chunk_count} chunks into Chroma.")
