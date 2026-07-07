from src.ingestion.document_builder import build_character_documents, build_comic_documents


def test_build_character_documents_skips_empty_description():
    characters = [
        {
            "id": 1,
            "name": "Iron Man",
            "description": "Genius billionaire.",
            "resourceURI": "http://gateway.marvel.com/v1/public/characters/1",
        },
        {
            "id": 2,
            "name": "No Bio Hero",
            "description": "",
            "resourceURI": "http://gateway.marvel.com/v1/public/characters/2",
        },
    ]

    documents = build_character_documents(characters)

    assert len(documents) == 1
    assert documents[0].page_content == "Iron Man: Genius billionaire."
    assert documents[0].metadata == {
        "type": "character",
        "id": 1,
        "name": "Iron Man",
        "source_url": "http://gateway.marvel.com/v1/public/characters/1",
    }


def test_build_comic_documents_skips_empty_description():
    comics = [
        {
            "id": 10,
            "title": "Iron Man #1",
            "description": "Tony builds a suit.",
            "resourceURI": "http://gateway.marvel.com/v1/public/comics/10",
        },
        {
            "id": 11,
            "title": "Iron Man #2",
            "description": None,
            "resourceURI": "http://gateway.marvel.com/v1/public/comics/11",
        },
    ]

    documents = build_comic_documents("Iron Man", comics)

    assert len(documents) == 1
    assert documents[0].metadata["character_name"] == "Iron Man"
    assert documents[0].page_content == "Iron Man #1: Tony builds a suit."
