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
    vector_store = get_vector_store(
        settings.chroma_persist_dir, embedding_function=FakeEmbeddings(size=32)
    )

    chunk_count = run(settings=settings, client=client, vector_store=vector_store)

    assert chunk_count == 2
    assert (tmp_path / "raw" / "pokemon.json").exists()
    assert (tmp_path / "raw" / "species.json").exists()
    results = vector_store.similarity_search("strange seed", k=1)
    assert len(results) == 1
