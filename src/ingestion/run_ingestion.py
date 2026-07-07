import json
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.ingestion.chunker import chunk_documents
from src.ingestion.document_builder import build_character_documents, build_comic_documents
from src.ingestion.marvel_client import MarvelClient
from src.retrieval.vector_store import get_vector_store


def run(
    settings: Settings | None = None,
    client: MarvelClient | None = None,
    vector_store: Any = None,
) -> int:
    settings = settings or get_settings()
    client = client or MarvelClient(settings.marvel_public_key, settings.marvel_private_key)
    vector_store = vector_store or get_vector_store(settings.chroma_persist_dir)

    raw_dir = Path(settings.raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    characters = client.fetch_characters(settings.character_limit)
    (raw_dir / "characters.json").write_text(json.dumps(characters))

    all_documents = build_character_documents(characters)
    comics_by_character: dict[int, list[dict[str, Any]]] = {}
    for character in characters:
        comics_data = client.get_comics_for_character(
            character["id"], limit=settings.comics_per_character
        )
        comics = comics_data["data"]["results"]
        comics_by_character[character["id"]] = comics
        all_documents.extend(build_comic_documents(character["name"], comics))

    (raw_dir / "comics.json").write_text(json.dumps(comics_by_character))

    chunks = chunk_documents(all_documents)
    vector_store.add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    chunk_count = run()
    print(f"Ingested {chunk_count} chunks into Chroma.")
