from typing import Any

from langchain_core.documents import Document


def _clean_flavor_text(text: str) -> str:
    return " ".join(text.replace("\n", " ").replace("\f", " ").split())


def _english_flavor_texts(species: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        entry
        for entry in species.get("flavor_text_entries", [])
        if entry.get("language", {}).get("name") == "en"
    ]


def build_character_documents(pokemon_species: list[dict[str, Any]]) -> list[Document]:
    documents = []
    for species in pokemon_species:
        entries = _english_flavor_texts(species)
        if not entries:
            continue
        description = _clean_flavor_text(entries[0]["flavor_text"])
        if not description:
            continue
        name = species["name"]
        documents.append(
            Document(
                page_content=f"{name}: {description}",
                metadata={
                    "type": "character",
                    "id": species["id"],
                    "name": name,
                    "source_url": f"https://pokeapi.co/api/v2/pokemon-species/{species['id']}",
                },
            )
        )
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
