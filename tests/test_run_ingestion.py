from unittest.mock import MagicMock

from langchain_community.embeddings import FakeEmbeddings

from src.config import Settings
from src.ingestion.run_ingestion import run
from src.retrieval.vector_store import get_vector_store


def test_run_ingests_pokemon_and_species_into_vector_store(tmp_path):
    settings = Settings(
        openai_api_key="sk-test",
        raw_data_dir=str(tmp_path / "raw"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        character_limit=1,
        comics_per_character=5,
        _env_file=None,
    )
    client = MagicMock()
    client.fetch_pokemon.return_value = [{"id": 1, "name": "bulbasaur"}]
    client.get_pokemon_species.return_value = {
        "id": 1,
        "name": "bulbasaur",
        "flavor_text_entries": [
            {
                "flavor_text": "A strange seed was planted on its back.",
                "language": {"name": "en"},
                "version": {"name": "red"},
            }
        ],
    }
    client.get_pokemon.return_value = {
        "id": 1,
        "name": "bulbasaur",
        "types": [
            {"slot": 1, "type": {"name": "grass"}},
            {"slot": 2, "type": {"name": "poison"}},
        ],
    }
    client.get_type.return_value = {
        "damage_relations": {
            "double_damage_from": [],
            "double_damage_to": [],
            "half_damage_from": [],
            "half_damage_to": [],
            "no_damage_from": [],
            "no_damage_to": [],
        }
    }
    vector_store = get_vector_store(
        settings.chroma_persist_dir, embedding_function=FakeEmbeddings(size=32)
    )

    chunk_count = run(settings=settings, client=client, vector_store=vector_store)

    assert chunk_count == 2
    assert (tmp_path / "raw" / "pokemon.json").exists()
    assert (tmp_path / "raw" / "species.json").exists()
    assert (tmp_path / "raw" / "pokemon_details.json").exists()
    results = vector_store.similarity_search("bulbasaur", k=2)
    assert any("Grass/Poison-type" in result.page_content for result in results)


def test_run_rebuilds_instead_of_appending_on_rerun(tmp_path):
    settings = Settings(
        openai_api_key="sk-test",
        raw_data_dir=str(tmp_path / "raw"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        character_limit=1,
        comics_per_character=5,
        _env_file=None,
    )
    client = MagicMock()
    client.fetch_pokemon.return_value = [{"id": 1, "name": "bulbasaur"}]
    client.get_pokemon_species.return_value = {
        "id": 1,
        "name": "bulbasaur",
        "flavor_text_entries": [
            {
                "flavor_text": "A strange seed was planted on its back.",
                "language": {"name": "en"},
                "version": {"name": "red"},
            }
        ],
    }
    client.get_pokemon.return_value = {
        "id": 1,
        "name": "bulbasaur",
        "types": [{"slot": 1, "type": {"name": "grass"}}],
    }
    client.get_type.return_value = {
        "damage_relations": {
            "double_damage_from": [],
            "double_damage_to": [],
            "half_damage_from": [],
            "half_damage_to": [],
            "no_damage_from": [],
            "no_damage_to": [],
        }
    }
    vector_store = get_vector_store(
        settings.chroma_persist_dir, embedding_function=FakeEmbeddings(size=32)
    )

    run(settings=settings, client=client, vector_store=vector_store)
    second_run_count = run(settings=settings, client=client, vector_store=vector_store)

    assert vector_store._collection.count() == second_run_count


def test_run_includes_evolution_data_in_character_documents(tmp_path):
    settings = Settings(
        openai_api_key="sk-test",
        raw_data_dir=str(tmp_path / "raw"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        character_limit=1,
        comics_per_character=5,
        _env_file=None,
    )
    client = MagicMock()
    client.fetch_pokemon.return_value = [{"id": 1, "name": "bulbasaur"}]
    client.get_pokemon_species.return_value = {
        "id": 1,
        "name": "bulbasaur",
        "flavor_text_entries": [
            {
                "flavor_text": "A strange seed was planted on its back.",
                "language": {"name": "en"},
                "version": {"name": "red"},
            }
        ],
        "evolution_chain": {"url": "https://pokeapi.co/api/v2/evolution-chain/1/"},
    }
    client.get_pokemon.return_value = {"id": 1, "name": "bulbasaur", "types": []}
    client.get_evolution_chain.return_value = {
        "chain": {
            "species": {"name": "bulbasaur"},
            "evolution_details": [],
            "evolves_to": [
                {
                    "species": {"name": "ivysaur"},
                    "evolution_details": [
                        {"trigger": {"name": "level-up"}, "min_level": 16, "item": None}
                    ],
                    "evolves_to": [],
                }
            ],
        }
    }
    vector_store = get_vector_store(
        settings.chroma_persist_dir, embedding_function=FakeEmbeddings(size=32)
    )

    run(settings=settings, client=client, vector_store=vector_store)

    assert (tmp_path / "raw" / "evolution_chains.json").exists()
    results = vector_store.similarity_search("bulbasaur", k=2)
    assert any(
        "bulbasaur evolves into ivysaur (leveling up to level 16)." in result.page_content
        for result in results
    )


def test_run_includes_type_matchup_data_in_character_documents(tmp_path):
    settings = Settings(
        openai_api_key="sk-test",
        raw_data_dir=str(tmp_path / "raw"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        character_limit=1,
        comics_per_character=5,
        _env_file=None,
    )
    client = MagicMock()
    client.fetch_pokemon.return_value = [{"id": 25, "name": "pikachu"}]
    client.get_pokemon_species.return_value = {
        "id": 25,
        "name": "pikachu",
        "flavor_text_entries": [
            {
                "flavor_text": "Sparks fly from its cheeks.",
                "language": {"name": "en"},
                "version": {"name": "red"},
            }
        ],
    }
    client.get_pokemon.return_value = {
        "id": 25,
        "name": "pikachu",
        "types": [{"slot": 1, "type": {"name": "electric"}}],
    }
    client.get_type.return_value = {
        "damage_relations": {
            "double_damage_from": [{"name": "ground"}],
            "double_damage_to": [{"name": "flying"}, {"name": "water"}],
            "half_damage_from": [],
            "half_damage_to": [],
            "no_damage_from": [],
            "no_damage_to": [],
        }
    }
    vector_store = get_vector_store(
        settings.chroma_persist_dir, embedding_function=FakeEmbeddings(size=32)
    )

    run(settings=settings, client=client, vector_store=vector_store)

    assert (tmp_path / "raw" / "type_effectiveness.json").exists()
    client.get_type.assert_called_once_with("electric")
    results = vector_store.similarity_search("pikachu", k=2)
    assert any(
        "takes extra damage from Ground-type moves" in result.page_content
        for result in results
    )
