from unittest.mock import MagicMock

from src.ingestion.pokemon_client import (
    PokeAPIError,
    PokemonClient,
    extract_evolution_chain_id,
    extract_evolution_info,
    extract_move_power,
    extract_pokemon_abilities,
    extract_pokemon_egg_groups,
    extract_pokemon_generation,
    extract_pokemon_habitat,
    extract_pokemon_height_m,
    extract_pokemon_moves,
    extract_pokemon_stats,
    extract_pokemon_types,
    extract_pokemon_weight_kg,
    extract_type_matchups,
    select_notable_moves,
)


def _fake_response(status_code, json_data):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = json_data
    response.raise_for_status.return_value = None
    return response


def test_get_pokemon_list_sends_no_auth_and_parses_response():
    session = MagicMock()
    session.get.return_value = _fake_response(
        200, {"results": [{"name": "bulbasaur", "url": "https://pokeapi.co/api/v2/pokemon/1/"}]}
    )
    client = PokemonClient(session=session)

    result = client.get_pokemon_list(limit=10, offset=0)

    assert result["results"][0]["name"] == "bulbasaur"
    called_params = session.get.call_args.kwargs["params"]
    assert called_params == {"limit": 10, "offset": 0}


def test_get_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    session = MagicMock()
    session.get.side_effect = [
        _fake_response(429, {}),
        _fake_response(200, {"results": []}),
    ]
    client = PokemonClient(session=session)

    result = client.get_pokemon_list()

    assert result == {"results": []}
    assert session.get.call_count == 2


def test_get_raises_after_max_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    session = MagicMock()
    session.get.return_value = _fake_response(500, {})
    client = PokemonClient(session=session)

    try:
        client.get_pokemon_list()
        assert False, "expected PokeAPIError"
    except PokeAPIError:
        pass


def test_fetch_pokemon_paginates_until_limit_reached_and_extracts_id_from_url():
    session = MagicMock()
    session.get.side_effect = [
        _fake_response(
            200,
            {
                "results": [
                    {"name": f"pokemon-{i}", "url": f"https://pokeapi.co/api/v2/pokemon/{i}/"}
                    for i in range(1, 101)
                ]
            },
        ),
        _fake_response(
            200,
            {
                "results": [
                    {"name": f"pokemon-{i}", "url": f"https://pokeapi.co/api/v2/pokemon/{i}/"}
                    for i in range(101, 151)
                ]
            },
        ),
    ]
    client = PokemonClient(session=session)

    pokemon = client.fetch_pokemon(total_limit=150)

    assert len(pokemon) == 150
    assert pokemon[0] == {"id": 1, "name": "pokemon-1"}
    assert session.get.call_count == 2


def test_get_pokemon_species_returns_flavor_text_entries():
    session = MagicMock()
    session.get.return_value = _fake_response(
        200,
        {
            "id": 1,
            "name": "bulbasaur",
            "flavor_text_entries": [
                {
                    "flavor_text": "A strange seed was planted on its back.",
                    "language": {"name": "en"},
                    "version": {"name": "red"},
                }
            ],
        },
    )
    client = PokemonClient(session=session)

    result = client.get_pokemon_species(1)

    assert result["flavor_text_entries"][0]["flavor_text"] == "A strange seed was planted on its back."


def test_get_pokemon_returns_types():
    session = MagicMock()
    session.get.return_value = _fake_response(
        200,
        {
            "id": 1,
            "name": "bulbasaur",
            "types": [
                {"slot": 1, "type": {"name": "grass", "url": "https://pokeapi.co/api/v2/type/12/"}},
                {"slot": 2, "type": {"name": "poison", "url": "https://pokeapi.co/api/v2/type/4/"}},
            ],
        },
    )
    client = PokemonClient(session=session)

    result = client.get_pokemon(1)

    assert result["types"][0]["type"]["name"] == "grass"


def test_extract_pokemon_types_returns_ordered_type_names():
    pokemon_data = {
        "types": [
            {"slot": 1, "type": {"name": "grass"}},
            {"slot": 2, "type": {"name": "poison"}},
        ]
    }

    assert extract_pokemon_types(pokemon_data) == ["grass", "poison"]


def test_extract_pokemon_types_handles_single_type():
    pokemon_data = {"types": [{"slot": 1, "type": {"name": "electric"}}]}

    assert extract_pokemon_types(pokemon_data) == ["electric"]


def test_extract_pokemon_abilities_returns_names_in_slot_order():
    pokemon_data = {
        "abilities": [
            {"ability": {"name": "lightning-rod"}, "is_hidden": True, "slot": 3},
            {"ability": {"name": "static"}, "is_hidden": False, "slot": 1},
        ]
    }

    assert extract_pokemon_abilities(pokemon_data) == ["static", "lightning-rod"]


def test_extract_pokemon_abilities_handles_missing_key():
    assert extract_pokemon_abilities({}) == []


def test_extract_pokemon_stats_maps_stat_name_to_base_stat():
    pokemon_data = {
        "stats": [
            {"base_stat": 35, "effort": 0, "stat": {"name": "hp"}},
            {"base_stat": 55, "effort": 0, "stat": {"name": "attack"}},
            {"base_stat": 90, "effort": 2, "stat": {"name": "speed"}},
        ]
    }

    assert extract_pokemon_stats(pokemon_data) == {"hp": 35, "attack": 55, "speed": 90}


def test_extract_pokemon_height_m_converts_decimetres_to_metres():
    assert extract_pokemon_height_m({"height": 4}) == 0.4


def test_extract_pokemon_height_m_handles_missing_key():
    assert extract_pokemon_height_m({}) is None


def test_extract_pokemon_weight_kg_converts_hectograms_to_kilograms():
    assert extract_pokemon_weight_kg({"weight": 60}) == 6.0


def test_extract_pokemon_weight_kg_handles_missing_key():
    assert extract_pokemon_weight_kg({}) is None


def test_extract_evolution_chain_id_parses_id_from_species_url():
    species_data = {"evolution_chain": {"url": "https://pokeapi.co/api/v2/evolution-chain/1/"}}

    assert extract_evolution_chain_id(species_data) == 1


def test_extract_evolution_chain_id_handles_missing_key():
    assert extract_evolution_chain_id({}) is None


def _level_up_detail(min_level=None):
    return {"trigger": {"name": "level-up"}, "min_level": min_level, "item": None}


def _use_item_detail(item_name):
    return {"trigger": {"name": "use-item"}, "min_level": None, "item": {"name": item_name}}


def test_extract_evolution_info_for_middle_of_linear_chain():
    chain_data = {
        "chain": {
            "species": {"name": "bulbasaur"},
            "evolution_details": [],
            "evolves_to": [
                {
                    "species": {"name": "ivysaur"},
                    "evolution_details": [_level_up_detail(min_level=16)],
                    "evolves_to": [
                        {
                            "species": {"name": "venusaur"},
                            "evolution_details": [_level_up_detail(min_level=32)],
                            "evolves_to": [],
                        }
                    ],
                }
            ],
        }
    }

    result = extract_evolution_info(chain_data, "ivysaur")

    assert result["evolves_from"] == {
        "name": "bulbasaur",
        "trigger": "leveling up to level 16",
    }
    assert result["evolves_to"] == [{"name": "venusaur", "trigger": "leveling up to level 32"}]


def test_extract_evolution_info_for_base_form_has_no_evolves_from():
    chain_data = {
        "chain": {
            "species": {"name": "bulbasaur"},
            "evolution_details": [],
            "evolves_to": [
                {
                    "species": {"name": "ivysaur"},
                    "evolution_details": [_level_up_detail(min_level=16)],
                    "evolves_to": [],
                }
            ],
        }
    }

    result = extract_evolution_info(chain_data, "bulbasaur")

    assert result["evolves_from"] is None
    assert result["evolves_to"] == [{"name": "ivysaur", "trigger": "leveling up to level 16"}]


def test_extract_evolution_info_handles_branching_item_evolutions():
    chain_data = {
        "chain": {
            "species": {"name": "eevee"},
            "evolution_details": [],
            "evolves_to": [
                {
                    "species": {"name": "vaporeon"},
                    "evolution_details": [_use_item_detail("water-stone")],
                    "evolves_to": [],
                },
                {
                    "species": {"name": "jolteon"},
                    "evolution_details": [_use_item_detail("thunder-stone")],
                    "evolves_to": [],
                },
            ],
        }
    }

    result = extract_evolution_info(chain_data, "eevee")

    assert result["evolves_from"] is None
    assert result["evolves_to"] == [
        {"name": "vaporeon", "trigger": "using a water stone"},
        {"name": "jolteon", "trigger": "using a thunder stone"},
    ]


def test_extract_evolution_info_for_final_form_has_no_evolves_to():
    chain_data = {
        "chain": {
            "species": {"name": "bulbasaur"},
            "evolution_details": [],
            "evolves_to": [
                {
                    "species": {"name": "ivysaur"},
                    "evolution_details": [_level_up_detail(min_level=16)],
                    "evolves_to": [
                        {
                            "species": {"name": "venusaur"},
                            "evolution_details": [_level_up_detail(min_level=32)],
                            "evolves_to": [],
                        }
                    ],
                }
            ],
        }
    }

    result = extract_evolution_info(chain_data, "venusaur")

    assert result["evolves_from"] == {"name": "ivysaur", "trigger": "leveling up to level 32"}
    assert result["evolves_to"] == []


def test_get_evolution_chain_fetches_by_id():
    session = MagicMock()
    session.get.return_value = _fake_response(
        200, {"id": 1, "chain": {"species": {"name": "bulbasaur"}, "evolves_to": []}}
    )
    client = PokemonClient(session=session)

    result = client.get_evolution_chain(1)

    assert result["chain"]["species"]["name"] == "bulbasaur"
    called_url = session.get.call_args.args[0]
    assert called_url == "https://pokeapi.co/api/v2/evolution-chain/1"


def _move_entry(name, learn_details):
    return {
        "move": {"name": name},
        "version_group_details": [
            {
                "level_learned_at": level,
                "move_learn_method": {"name": method},
                "version_group": {"name": "red-blue"},
            }
            for method, level in learn_details
        ],
    }


def test_extract_pokemon_moves_filters_to_level_up_method():
    pokemon_data = {
        "moves": [
            _move_entry("thunder-shock", [("level-up", 1)]),
            _move_entry("thunderbolt", [("machine", 0)]),
            _move_entry("quick-attack", [("level-up", 6)]),
        ]
    }

    assert extract_pokemon_moves(pokemon_data) == ["thunder-shock", "quick-attack"]


def test_extract_pokemon_moves_returns_all_candidates_uncapped():
    pokemon_data = {
        "moves": [
            _move_entry("move-a", [("level-up", 1)]),
            _move_entry("move-b", [("level-up", 2)]),
            _move_entry("move-c", [("level-up", 3)]),
        ]
    }

    assert extract_pokemon_moves(pokemon_data) == ["move-a", "move-b", "move-c"]


def test_extract_pokemon_moves_uses_lowest_level_across_version_groups():
    pokemon_data = {
        "moves": [
            _move_entry("thunder-shock", [("level-up", 9), ("level-up", 1)]),
        ]
    }

    assert extract_pokemon_moves(pokemon_data) == ["thunder-shock"]


def test_extract_pokemon_moves_handles_missing_key():
    assert extract_pokemon_moves({}) == []


def test_get_move_fetches_by_name():
    session = MagicMock()
    session.get.return_value = _fake_response(
        200, {"name": "thunderbolt", "power": 90, "damage_class": {"name": "special"}}
    )
    client = PokemonClient(session=session)

    result = client.get_move("thunderbolt")

    assert result["power"] == 90
    called_url = session.get.call_args.args[0]
    assert called_url == "https://pokeapi.co/api/v2/move/thunderbolt"


def test_extract_move_power_returns_power():
    assert extract_move_power({"name": "thunderbolt", "power": 90}) == 90


def test_extract_move_power_returns_none_for_status_moves():
    assert extract_move_power({"name": "growl", "power": None}) is None


def test_select_notable_moves_filters_out_status_moves():
    candidate_moves = ["growl", "tackle", "tail-whip"]
    move_power_by_name = {"growl": None, "tackle": 40, "tail-whip": None}

    assert select_notable_moves(candidate_moves, move_power_by_name, limit=5) == ["tackle"]


def test_select_notable_moves_sorts_by_power_descending():
    candidate_moves = ["tackle", "thunderbolt", "quick-attack"]
    move_power_by_name = {"tackle": 40, "thunderbolt": 90, "quick-attack": 40}

    result = select_notable_moves(candidate_moves, move_power_by_name, limit=5)

    assert result[0] == "thunderbolt"
    assert set(result[1:]) == {"tackle", "quick-attack"}


def test_select_notable_moves_respects_limit():
    candidate_moves = ["move-a", "move-b", "move-c"]
    move_power_by_name = {"move-a": 90, "move-b": 80, "move-c": 70}

    assert select_notable_moves(candidate_moves, move_power_by_name, limit=2) == [
        "move-a",
        "move-b",
    ]


def test_select_notable_moves_handles_no_attacking_moves():
    candidate_moves = ["growl", "tail-whip"]
    move_power_by_name = {"growl": None, "tail-whip": None}

    assert select_notable_moves(candidate_moves, move_power_by_name, limit=5) == []


def test_extract_pokemon_egg_groups_returns_names():
    species_data = {
        "egg_groups": [
            {"name": "monster", "url": "https://pokeapi.co/api/v2/egg-group/1/"},
            {"name": "plant", "url": "https://pokeapi.co/api/v2/egg-group/7/"},
        ]
    }

    assert extract_pokemon_egg_groups(species_data) == ["monster", "plant"]


def test_extract_pokemon_egg_groups_handles_missing_key():
    assert extract_pokemon_egg_groups({}) == []


def test_extract_pokemon_habitat_returns_name():
    species_data = {"habitat": {"name": "grassland", "url": "https://pokeapi.co/api/v2/pokemon-habitat/3/"}}

    assert extract_pokemon_habitat(species_data) == "grassland"


def test_extract_pokemon_habitat_handles_null_habitat():
    assert extract_pokemon_habitat({"habitat": None}) is None


def test_extract_pokemon_habitat_handles_missing_key():
    assert extract_pokemon_habitat({}) is None


def test_extract_pokemon_generation_returns_name():
    species_data = {"generation": {"name": "generation-i", "url": "https://pokeapi.co/api/v2/generation/1/"}}

    assert extract_pokemon_generation(species_data) == "generation-i"


def test_extract_pokemon_generation_handles_missing_key():
    assert extract_pokemon_generation({}) is None


def test_get_type_fetches_by_name():
    session = MagicMock()
    session.get.return_value = _fake_response(
        200,
        {
            "name": "electric",
            "damage_relations": {
                "double_damage_from": [{"name": "ground"}],
                "double_damage_to": [{"name": "flying"}, {"name": "water"}],
                "half_damage_from": [],
                "half_damage_to": [],
                "no_damage_from": [],
                "no_damage_to": [{"name": "ground"}],
            },
        },
    )
    client = PokemonClient(session=session)

    result = client.get_type("electric")

    assert result["name"] == "electric"
    called_url = session.get.call_args.args[0]
    assert called_url == "https://pokeapi.co/api/v2/type/electric"


def test_extract_type_matchups_returns_weak_to_and_strong_against():
    type_data = {
        "damage_relations": {
            "double_damage_from": [{"name": "ground"}],
            "double_damage_to": [{"name": "flying"}, {"name": "water"}],
            "half_damage_from": [{"name": "flying"}, {"name": "steel"}],
            "half_damage_to": [{"name": "grass"}, {"name": "dragon"}],
            "no_damage_from": [],
            "no_damage_to": [{"name": "ground"}],
        }
    }

    result = extract_type_matchups(type_data)

    assert result == {"weak_to": ["ground"], "strong_against": ["flying", "water"]}


def test_extract_type_matchups_handles_missing_key():
    assert extract_type_matchups({}) == {"weak_to": [], "strong_against": []}
