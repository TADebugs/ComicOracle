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


def _type_sentence(name: str, types: list[str]) -> str:
    if not types:
        return ""
    type_str = "/".join(t.capitalize() for t in types)
    article = "an" if type_str[0].lower() in "aeiou" else "a"
    return f"{name} is {article} {type_str}-type Pokémon."


def build_character_documents(
    pokemon_species: list[dict[str, Any]], types_by_id: dict[int, list[str]]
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
        types = types_by_id.get(species["id"], [])
        page_content = f"{name}: {description}"
        type_sentence = _type_sentence(name, types)
        if type_sentence:
            page_content = f"{page_content} {type_sentence}"
        metadata = {
            "type": "character",
            "id": species["id"],
            "name": name,
            "source_url": f"https://pokeapi.co/api/v2/pokemon-species/{species['id']}",
        }
        if types:
            metadata["pokemon_types"] = types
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
