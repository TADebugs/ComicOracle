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
    types_by_id = {1: ["grass", "poison"]}

    documents = build_character_documents(species_list, types_by_id)

    assert len(documents) == 1
    assert documents[0].page_content == (
        "bulbasaur: A strange seed was planted on its back. "
        "bulbasaur is a Grass/Poison-type Pokémon."
    )
    assert documents[0].metadata == {
        "type": "character",
        "id": 1,
        "name": "bulbasaur",
        "pokemon_types": ["grass", "poison"],
        "source_url": "https://pokeapi.co/api/v2/pokemon-species/1",
    }


def test_build_character_documents_uses_an_article_for_vowel_leading_type():
    species_list = [_species(25, "pikachu", [("Sparks fly from its cheeks.", "en", "red")])]
    types_by_id = {25: ["electric"]}

    documents = build_character_documents(species_list, types_by_id)

    assert documents[0].page_content.endswith("pikachu is an Electric-type Pokémon.")


def test_build_character_documents_omits_type_sentence_when_types_missing():
    species_list = [_species(1, "bulbasaur", [("A strange seed.", "en", "red")])]

    documents = build_character_documents(species_list, {})

    assert documents[0].page_content == "bulbasaur: A strange seed."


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
