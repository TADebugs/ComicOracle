from typing import Any

from langchain_core.documents import Document


def build_character_documents(characters: list[dict[str, Any]]) -> list[Document]:
    documents = []
    for character in characters:
        description = (character.get("description") or "").strip()
        if not description:
            continue
        name = character["name"]
        documents.append(
            Document(
                page_content=f"{name}: {description}",
                metadata={
                    "type": "character",
                    "id": character["id"],
                    "name": name,
                    "source_url": character.get("resourceURI", ""),
                },
            )
        )
    return documents


def build_comic_documents(character_name: str, comics: list[dict[str, Any]]) -> list[Document]:
    documents = []
    for comic in comics:
        description = (comic.get("description") or "").strip()
        if not description:
            continue
        title = comic["title"]
        documents.append(
            Document(
                page_content=f"{title}: {description}",
                metadata={
                    "type": "comic",
                    "id": comic["id"],
                    "title": title,
                    "character_name": character_name,
                    "source_url": comic.get("resourceURI", ""),
                },
            )
        )
    return documents
