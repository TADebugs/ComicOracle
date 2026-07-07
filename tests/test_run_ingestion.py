from unittest.mock import MagicMock

from langchain_community.embeddings import FakeEmbeddings

from src.config import Settings
from src.ingestion.run_ingestion import run
from src.retrieval.vector_store import get_vector_store


def test_run_ingests_characters_and_comics_into_vector_store(tmp_path):
    settings = Settings(
        marvel_public_key="pub",
        marvel_private_key="priv",
        openai_api_key="sk-test",
        raw_data_dir=str(tmp_path / "raw"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        character_limit=1,
        comics_per_character=1,
        _env_file=None,
    )
    client = MagicMock()
    client.fetch_characters.return_value = [
        {
            "id": 1,
            "name": "Iron Man",
            "description": "Genius billionaire.",
            "resourceURI": "http://x/1",
        }
    ]
    client.get_comics_for_character.return_value = {
        "data": {
            "results": [
                {
                    "id": 10,
                    "title": "Iron Man #1",
                    "description": "Tony builds a suit.",
                    "resourceURI": "http://x/10",
                }
            ]
        }
    }
    vector_store = get_vector_store(
        settings.chroma_persist_dir, embedding_function=FakeEmbeddings(size=32)
    )

    chunk_count = run(settings=settings, client=client, vector_store=vector_store)

    assert chunk_count == 2
    assert (tmp_path / "raw" / "characters.json").exists()
    assert (tmp_path / "raw" / "comics.json").exists()
    results = vector_store.similarity_search("Tony builds a suit", k=1)
    assert len(results) == 1
