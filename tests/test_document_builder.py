from src.ingestion.document_builder import (
    build_character_documents,
    build_comic_documents,
)


def _species(
    pokemon_id, name, flavor_texts, egg_groups=None, habitat=None, generation=None
):
    species = {
        "id": pokemon_id,
        "name": name,
        "flavor_text_entries": [
            {"flavor_text": text, "language": {"name": lang}, "version": {"name": version}}
            for text, lang, version in flavor_texts
        ],
    }
    if egg_groups is not None:
        species["egg_groups"] = [{"name": g} for g in egg_groups]
    if habitat is not None:
        species["habitat"] = {"name": habitat}
    if generation is not None:
        species["generation"] = {"name": generation}
    return species


def _pokemon_detail(types=None, abilities=None, stats=None, height=None, weight=None, moves=None):
    detail = {}
    if types is not None:
        detail["types"] = [
            {"slot": i + 1, "type": {"name": t}} for i, t in enumerate(types)
        ]
    if abilities is not None:
        detail["abilities"] = [
            {"ability": {"name": a}, "is_hidden": False, "slot": i + 1}
            for i, a in enumerate(abilities)
        ]
    if stats is not None:
        detail["stats"] = [
            {"base_stat": value, "effort": 0, "stat": {"name": stat_name}}
            for stat_name, value in stats.items()
        ]
    if height is not None:
        detail["height"] = height
    if weight is not None:
        detail["weight"] = weight
    if moves is not None:
        detail["moves"] = [
            {
                "move": {"name": move_name},
                "version_group_details": [
                    {
                        "level_learned_at": level,
                        "move_learn_method": {"name": "level-up"},
                        "version_group": {"name": "red-blue"},
                    }
                ],
            }
            for move_name, level in moves
        ]
    return detail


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
    pokemon_details_by_id = {1: _pokemon_detail(types=["grass", "poison"])}

    documents = build_character_documents(species_list, pokemon_details_by_id, {}, {}, {})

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
    pokemon_details_by_id = {25: _pokemon_detail(types=["electric"])}

    documents = build_character_documents(species_list, pokemon_details_by_id, {}, {}, {})

    assert "pikachu is an Electric-type Pokémon." in documents[0].page_content


def test_build_character_documents_omits_type_sentence_when_types_missing():
    species_list = [_species(1, "bulbasaur", [("A strange seed.", "en", "red")])]

    documents = build_character_documents(species_list, {}, {}, {}, {})

    assert documents[0].page_content == "bulbasaur: A strange seed."


def test_build_character_documents_includes_height_and_weight_sentence():
    species_list = [_species(25, "pikachu", [("Sparks fly.", "en", "red")])]
    pokemon_details_by_id = {25: _pokemon_detail(height=4, weight=60)}

    documents = build_character_documents(species_list, pokemon_details_by_id, {}, {}, {})

    assert "pikachu is 0.4m tall and weighs 6.0kg." in documents[0].page_content


def test_build_character_documents_includes_single_ability_sentence():
    species_list = [_species(25, "pikachu", [("Sparks fly.", "en", "red")])]
    pokemon_details_by_id = {25: _pokemon_detail(abilities=["static"])}

    documents = build_character_documents(species_list, pokemon_details_by_id, {}, {}, {})

    assert "pikachu's ability is Static." in documents[0].page_content
    assert documents[0].metadata["pokemon_abilities"] == ["static"]


def test_build_character_documents_includes_multiple_abilities_sentence():
    species_list = [_species(25, "pikachu", [("Sparks fly.", "en", "red")])]
    pokemon_details_by_id = {25: _pokemon_detail(abilities=["static", "lightning-rod"])}

    documents = build_character_documents(species_list, pokemon_details_by_id, {}, {}, {})

    assert "pikachu's abilities are Static and Lightning Rod." in documents[0].page_content


def test_build_character_documents_includes_stats_sentence():
    species_list = [_species(25, "pikachu", [("Sparks fly.", "en", "red")])]
    pokemon_details_by_id = {
        25: _pokemon_detail(
            stats={
                "hp": 35,
                "attack": 55,
                "defense": 40,
                "special-attack": 50,
                "special-defense": 50,
                "speed": 90,
            }
        )
    }

    documents = build_character_documents(species_list, pokemon_details_by_id, {}, {}, {})

    assert (
        "pikachu's base stats are HP 35, Attack 55, Defense 40, "
        "Special Attack 50, Special Defense 50, Speed 90." in documents[0].page_content
    )


def test_build_character_documents_includes_moves_sentence():
    species_list = [_species(25, "pikachu", [("Sparks fly.", "en", "red")])]
    pokemon_details_by_id = {
        25: _pokemon_detail(
            moves=[("growl", 1), ("thunder-shock", 1), ("quick-attack", 6)],
        )
    }
    move_power_by_name = {"growl": None, "thunder-shock": 40, "quick-attack": 40}

    documents = build_character_documents(
        species_list, pokemon_details_by_id, {}, {}, move_power_by_name
    )

    assert (
        "pikachu's notable moves are Quick Attack and Thunder Shock."
        in documents[0].page_content
    )
    assert documents[0].metadata["pokemon_moves"] == ["quick-attack", "thunder-shock"]


def test_build_character_documents_excludes_status_moves_from_notable_moves():
    species_list = [_species(25, "pikachu", [("Sparks fly.", "en", "red")])]
    pokemon_details_by_id = {
        25: _pokemon_detail(moves=[("growl", 1), ("tail-whip", 1)]),
    }
    move_power_by_name = {"growl": None, "tail-whip": None}

    documents = build_character_documents(
        species_list, pokemon_details_by_id, {}, {}, move_power_by_name
    )

    assert "notable moves" not in documents[0].page_content
    assert "pokemon_moves" not in documents[0].metadata


def test_build_character_documents_includes_habitat_sentence():
    species_list = [
        _species(1, "bulbasaur", [("A strange seed.", "en", "red")], habitat="grassland")
    ]

    documents = build_character_documents(species_list, {}, {}, {}, {})

    assert "bulbasaur is found in grassland habitats." in documents[0].page_content


def test_build_character_documents_includes_single_egg_group_sentence():
    species_list = [
        _species(25, "pikachu", [("Sparks fly.", "en", "red")], egg_groups=["fairy"])
    ]

    documents = build_character_documents(species_list, {}, {}, {}, {})

    assert "pikachu belongs to the Fairy egg group." in documents[0].page_content


def test_build_character_documents_includes_multiple_egg_groups_sentence():
    species_list = [
        _species(1, "bulbasaur", [("A strange seed.", "en", "red")], egg_groups=["monster", "plant"])
    ]

    documents = build_character_documents(species_list, {}, {}, {}, {})

    assert "bulbasaur belongs to the Monster and Plant egg groups." in documents[0].page_content


def test_build_character_documents_includes_generation_sentence():
    species_list = [
        _species(1, "bulbasaur", [("A strange seed.", "en", "red")], generation="generation-i")
    ]

    documents = build_character_documents(species_list, {}, {}, {}, {})

    assert "bulbasaur is from Generation I." in documents[0].page_content


def test_build_character_documents_formats_multi_letter_generation_numeral():
    species_list = [
        _species(1, "arceus", [("The alpha.", "en", "red")], generation="generation-viii")
    ]

    documents = build_character_documents(species_list, {}, {}, {}, {})

    assert "arceus is from Generation VIII." in documents[0].page_content


def test_build_character_documents_omits_habitat_egg_group_generation_when_missing():
    species_list = [_species(1, "bulbasaur", [("A strange seed.", "en", "red")])]

    documents = build_character_documents(species_list, {}, {}, {}, {})

    assert documents[0].page_content == "bulbasaur: A strange seed."


def test_build_character_documents_includes_single_type_matchup_sentence():
    species_list = [_species(25, "pikachu", [("Sparks fly.", "en", "red")])]
    pokemon_details_by_id = {25: _pokemon_detail(types=["electric"])}
    type_effectiveness_by_type = {
        "electric": {"weak_to": ["ground"], "strong_against": ["flying", "water"]}
    }

    documents = build_character_documents(
        species_list, pokemon_details_by_id, {}, type_effectiveness_by_type, {}
    )

    assert (
        "As an Electric-type, pikachu takes extra damage from Ground-type moves."
        in documents[0].page_content
    )
    assert (
        "As an Electric-type, pikachu deals extra damage to Flying/Water-type Pokémon."
        in documents[0].page_content
    )


def test_build_character_documents_includes_matchup_sentence_per_dual_type():
    species_list = [_species(1, "bulbasaur", [("A strange seed.", "en", "red")])]
    pokemon_details_by_id = {1: _pokemon_detail(types=["grass", "poison"])}
    type_effectiveness_by_type = {
        "grass": {"weak_to": ["fire", "ice"], "strong_against": ["water"]},
        "poison": {"weak_to": ["ground"], "strong_against": ["grass"]},
    }

    documents = build_character_documents(
        species_list, pokemon_details_by_id, {}, type_effectiveness_by_type, {}
    )

    assert (
        "As a Grass-type, bulbasaur takes extra damage from Fire/Ice-type moves."
        in documents[0].page_content
    )
    assert (
        "As a Poison-type, bulbasaur takes extra damage from Ground-type moves."
        in documents[0].page_content
    )


def test_build_character_documents_omits_matchup_sentence_when_missing():
    species_list = [_species(25, "pikachu", [("Sparks fly.", "en", "red")])]
    pokemon_details_by_id = {25: _pokemon_detail(types=["electric"])}

    documents = build_character_documents(species_list, pokemon_details_by_id, {}, {}, {})

    assert "extra damage" not in documents[0].page_content


def test_build_character_documents_omits_all_detail_sentences_when_details_empty():
    species_list = [_species(1, "bulbasaur", [("A strange seed.", "en", "red")])]

    documents = build_character_documents(species_list, {1: {}}, {}, {}, {})

    assert documents[0].page_content == "bulbasaur: A strange seed."
    assert documents[0].metadata == {
        "type": "character",
        "id": 1,
        "name": "bulbasaur",
        "source_url": "https://pokeapi.co/api/v2/pokemon-species/1",
    }


def test_build_character_documents_includes_evolves_from_sentence():
    species_list = [_species(2, "ivysaur", [("Sprouts a bud.", "en", "red")])]
    evolution_by_id = {
        2: {"evolves_from": {"name": "bulbasaur", "trigger": "leveling up to level 16"}, "evolves_to": []}
    }

    documents = build_character_documents(species_list, {}, evolution_by_id, {}, {})

    assert (
        "ivysaur evolves from bulbasaur (leveling up to level 16)."
        in documents[0].page_content
    )


def test_build_character_documents_includes_single_evolves_to_sentence():
    species_list = [_species(1, "bulbasaur", [("A strange seed.", "en", "red")])]
    evolution_by_id = {
        1: {"evolves_from": None, "evolves_to": [{"name": "ivysaur", "trigger": "leveling up to level 16"}]}
    }

    documents = build_character_documents(species_list, {}, evolution_by_id, {}, {})

    assert "bulbasaur evolves into ivysaur (leveling up to level 16)." in documents[0].page_content


def test_build_character_documents_includes_branching_evolves_to_sentence():
    species_list = [_species(133, "eevee", [("Its genes are unstable.", "en", "red")])]
    evolution_by_id = {
        133: {
            "evolves_from": None,
            "evolves_to": [
                {"name": "vaporeon", "trigger": "using a water stone"},
                {"name": "jolteon", "trigger": "using a thunder stone"},
                {"name": "flareon", "trigger": "using a fire stone"},
            ],
        }
    }

    documents = build_character_documents(species_list, {}, evolution_by_id, {}, {})

    assert (
        "eevee can evolve into vaporeon (using a water stone), "
        "jolteon (using a thunder stone), or flareon (using a fire stone)."
        in documents[0].page_content
    )


def test_build_character_documents_omits_evolution_sentence_when_missing():
    species_list = [_species(1, "bulbasaur", [("A strange seed.", "en", "red")])]

    documents = build_character_documents(species_list, {}, {}, {}, {})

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
