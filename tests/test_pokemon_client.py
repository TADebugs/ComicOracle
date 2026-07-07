from unittest.mock import MagicMock

from src.ingestion.pokemon_client import (
    PokeAPIError,
    PokemonClient,
    extract_pokemon_abilities,
    extract_pokemon_height_m,
    extract_pokemon_stats,
    extract_pokemon_types,
    extract_pokemon_weight_kg,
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
