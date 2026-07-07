from src.ingestion.document_builder import build_character_documents, build_comic_documents


def _species(pokemon_id, name, flavor_texts):
    return {
        "id": pokemon_id,
        "name": name,
        "flavor_text_entries": [
            {"flavor_text": text, "language": {"name": lang}, "version": {"name": version}}
            for text, lang, version in flavor_texts
        ],
    }


def test_build_character_documents_uses_first_english_flavor_text():
    species_list = [
        _species(
            1,
            "bulbasaur",
            [
                ("A strange seed\nwas planted on its back.", "en", "red"),
                ("Une graine étrange.", "fr", "red"),
            ],
        ),
        _species(2, "no-text-mon", []),
    ]

    documents = build_character_documents(species_list)

    assert len(documents) == 1
    assert documents[0].page_content == "bulbasaur: A strange seed was planted on its back."
    assert documents[0].metadata == {
        "type": "character",
        "id": 1,
        "name": "bulbasaur",
        "source_url": "https://pokeapi.co/api/v2/pokemon-species/1",
    }


def test_build_comic_documents_creates_one_document_per_english_flavor_text():
    species = _species(
        1,
        "bulbasaur",
        [
            ("A strange seed was planted on its back.", "en", "red"),
            ("It can go for days without eating.", "en", "blue"),
            ("Une graine étrange.", "fr", "red"),
        ],
    )

    documents = build_comic_documents("bulbasaur", species)

    assert len(documents) == 2
    assert documents[0].metadata["character_name"] == "bulbasaur"
    assert documents[0].metadata["type"] == "comic"
    assert documents[0].metadata["source_url"] == "https://pokeapi.co/api/v2/pokemon-species/1"
    assert "red Pokedex entry" in documents[0].metadata["title"]
    assert documents[1].page_content.startswith("bulbasaur (blue Pokedex entry)")


def test_build_comic_documents_respects_max_entries():
    species = _species(
        1,
        "bulbasaur",
        [
            ("Entry one.", "en", "red"),
            ("Entry two.", "en", "blue"),
            ("Entry three.", "en", "yellow"),
        ],
    )

    documents = build_comic_documents("bulbasaur", species, max_entries=2)

    assert len(documents) == 2
