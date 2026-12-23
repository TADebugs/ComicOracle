from src.agent.stats_table import STAT_NAMES, build_stats_rows, format_row


def _stats(hp, atk, de, spa, spd, spe):
    values = dict(zip(STAT_NAMES, (hp, atk, de, spa, spd, spe), strict=True))
    return [{"stat": {"name": k}, "base_stat": v} for k, v in values.items()]


def _raw():
    chain = {
        "chain": {
            "species": {"name": "charmander"},
            "evolution_details": [],
            "evolves_to": [
                {
                    "species": {"name": "charmeleon"},
                    "evolution_details": [{"trigger": {"name": "level-up"}, "min_level": 16}],
                    "evolves_to": [],
                }
            ],
        }
    }
    return {
        "pokemon": [{"id": 4, "name": "charmander"}, {"id": 5, "name": "charmeleon"},
                    {"id": 132, "name": "ditto"}],
        "species": {
            4: {"id": 4, "name": "charmander", "generation": {"name": "generation-i"},
                "habitat": {"name": "mountain"}, "egg_groups": [{"name": "monster"}],
                "evolution_chain": {"url": "https://pokeapi.co/api/v2/evolution-chain/2/"}},
            5: {"id": 5, "name": "charmeleon", "generation": {"name": "generation-i"},
                "habitat": {"name": "mountain"}, "egg_groups": [{"name": "monster"}],
                "evolution_chain": {"url": "https://pokeapi.co/api/v2/evolution-chain/2/"}},
            132: {"id": 132, "name": "ditto", "generation": {"name": "generation-i"},
                  "habitat": None, "egg_groups": [{"name": "ditto"}], "evolution_chain": None},
        },
        "details": {
            4: {"types": [{"slot": 1, "type": {"name": "fire"}}], "stats": _stats(39, 52, 43, 60, 50, 65),
                "height": 6, "weight": 85},
            5: {"types": [{"slot": 1, "type": {"name": "fire"}}], "stats": _stats(58, 64, 58, 80, 65, 80),
                "height": 11, "weight": 190},
            132: {"types": [{"slot": 1, "type": {"name": "normal"}}],
                  "stats": _stats(48, 48, 48, 48, 48, 48), "height": 3, "weight": 40},
        },
        "chains": {2: chain},
    }


def test_build_stats_rows_extracts_types_generation_stats_and_family():
    rows = {r["name"]: r for r in build_stats_rows(_raw())}
    charmander = rows["charmander"]
    assert charmander["types"] == ["fire"]
    assert charmander["generation"] == 1
    assert charmander["speed"] == 65
    assert charmander["special-attack"] == 60
    assert charmander["height_m"] == 0.6
    assert charmander["weight_kg"] == 8.5
    assert charmander["habitat"] == "mountain"
    assert charmander["family"] == ["charmander", "charmeleon"]


def test_row_without_evolution_chain_or_habitat_still_builds():
    ditto = {r["name"]: r for r in build_stats_rows(_raw())}["ditto"]
    assert ditto["family"] == ["ditto"]
    assert ditto["habitat"] is None
    assert format_row(ditto).startswith("ditto: ")


def test_format_row_starts_with_name_prefix_for_hit_scoring():
    row = {r["name"]: r for r in build_stats_rows(_raw())}["charmeleon"]
    text = format_row(row)
    assert text.startswith("charmeleon: ")
    assert "Fire" in text and "Generation I" in text
    assert "Speed 80" in text and "1.1m" in text and "19.0kg" in text


def test_try_load_stats_rows_returns_none_when_raw_cache_is_missing(tmp_path):
    # A deployment built from chroma_db alone has no data/raw; the app must disable agent
    # mode instead of crashing with a traceback.
    from src.agent.stats_table import try_load_stats_rows

    assert try_load_stats_rows(tmp_path / "missing") is None
    (tmp_path / "empty").mkdir()
    assert try_load_stats_rows(tmp_path / "empty") is None
