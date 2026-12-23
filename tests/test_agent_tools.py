from langchain_core.documents import Document

from src.agent.tools import TOOL_SCHEMAS, query_stats, search_pokedex


def _row(name, pid, types, gen, hp, atk, df, spa, spd, spe, family=None, habitat="grassland"):
    return {
        "name": name,
        "id": pid,
        "types": types,
        "generation": gen,
        "hp": hp,
        "attack": atk,
        "defense": df,
        "special-attack": spa,
        "special-defense": spd,
        "speed": spe,
        "height_m": 1.0,
        "weight_kg": 10.0,
        "habitat": habitat,
        "egg_groups": ["monster"],
        "family": family or [name],
    }


ROWS = [
    _row("charmander", 4, ["fire"], 1, 39, 52, 43, 60, 50, 65, ["charmander", "charmeleon", "charizard"]),
    _row("charmeleon", 5, ["fire"], 1, 58, 64, 58, 80, 65, 80, ["charmander", "charmeleon", "charizard"]),
    _row("charizard", 6, ["fire", "flying"], 1, 78, 84, 78, 109, 85, 100, ["charmander", "charmeleon", "charizard"]),
    _row("arcanine", 59, ["fire"], 1, 90, 110, 80, 100, 80, 95),
    _row("cyndaquil", 155, ["fire"], 2, 39, 52, 43, 60, 50, 65),
    _row("pikachu", 25, ["electric"], 1, 35, 55, 40, 50, 50, 90),
]


def _names(result):
    return [context.split(":", 1)[0] for context in result["contexts"]]


def test_query_stats_filters_by_type_generation_and_min_stat():
    result = query_stats(ROWS, type="fire", generation=1, min_stat={"stat": "speed", "value": 90})
    assert result["has_data"] is True
    assert result["error"] is None
    assert sorted(_names(result)) == ["arcanine", "charizard"]
    assert all(context.startswith(name + ": ") for context, name in zip(result["contexts"], _names(result)))


def test_query_stats_sorts_and_limits():
    result = query_stats(ROWS, type="fire", sort_by="attack", limit=2)
    assert _names(result) == ["arcanine", "charizard"]
    ascending = query_stats(ROWS, type="fire", sort_by="speed", descending=False, limit=1)
    assert _names(ascending) in (["charmander"], ["cyndaquil"])


def test_query_stats_evolution_family_of():
    result = query_stats(ROWS, evolution_family_of="Charmeleon")
    assert sorted(_names(result)) == ["charizard", "charmander", "charmeleon"]


def test_query_stats_unknown_stat_returns_error_not_exception():
    result = query_stats(ROWS, min_stat={"stat": "luck", "value": 5})
    assert result["has_data"] is False
    assert "luck" in result["error"]
    bad_sort = query_stats(ROWS, sort_by="charisma")
    assert bad_sort["has_data"] is False and "charisma" in bad_sort["error"]


def test_query_stats_limit_out_of_range_returns_error():
    for limit in (0, 21):
        result = query_stats(ROWS, type="fire", limit=limit)
        assert result["has_data"] is False
        assert "limit" in result["error"]


def test_query_stats_unknown_type_returns_error():
    result = query_stats(ROWS, type="cosmic")
    assert result["has_data"] is False
    assert "cosmic" in result["error"]


def test_query_stats_no_matches_has_data_false():
    result = query_stats(ROWS, type="electric", min_stat={"stat": "attack", "value": 200})
    assert result["has_data"] is False
    assert result["error"] is None
    assert result["contexts"] == []


class _RecordingReranker:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = []

    def predict(self, pairs):
        self.pairs.extend(pairs)
        return self.scores[: len(pairs)]


class _RecordingRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return self.docs


def _doc(name, text):
    return Document(
        page_content=f"{name}: {text}",
        metadata={"name": name, "source_url": f"https://pokeapi.co/api/v2/pokemon-species/{name}"},
    )


def test_search_pokedex_reranks_against_original_question_not_query():
    retriever = _RecordingRetriever([_doc("pikachu", "Electric mouse."), _doc("raichu", "Evolves from Pikachu.")])
    reranker = _RecordingReranker([3.0, 1.0])
    result = search_pokedex(
        "pikachu electric", original_question="What type is Pikachu?", retriever=retriever, reranker_model=reranker
    )
    assert retriever.queries == ["pikachu electric"]
    assert {query for query, _ in reranker.pairs} == {"What type is Pikachu?"}
    assert result["has_data"] is True
    assert result["contexts"][0].startswith("pikachu: ")
    assert result["sources"][0]["name"] == "pikachu"


def test_search_pokedex_all_below_threshold_returns_no_data():
    retriever = _RecordingRetriever([_doc("mew", "Mythical psychic."), _doc("abra", "Teleports.")])
    reranker = _RecordingReranker([-3.0, -5.0])
    result = search_pokedex(
        "mewtwo", original_question="What is Mewtwo's favorite color?", retriever=retriever, reranker_model=reranker
    )
    assert result["has_data"] is False
    assert result["contexts"] == []
    assert result["sources"] == []
    assert result["text"] == "No relevant Pokédex entries found."


def test_tool_schemas_hide_original_question():
    names = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    assert names == {"search_pokedex", "query_stats"}
    for schema in TOOL_SCHEMAS:
        assert "original_question" not in schema["function"]["parameters"]["properties"]
    stats = next(s for s in TOOL_SCHEMAS if s["function"]["name"] == "query_stats")
    props = stats["function"]["parameters"]["properties"]
    assert {"type", "generation", "min_stat", "max_stat", "sort_by", "limit", "evolution_family_of"} <= set(props)


def test_query_stats_header_says_whether_the_list_is_complete():
    complete = query_stats(ROWS, type="fire", generation=1, min_stat={"stat": "speed", "value": 90})
    assert complete["text"].splitlines()[0] == "2 Pokémon matched; all 2 are listed."
    partial = query_stats(ROWS, type="fire", sort_by="speed", limit=1)
    assert partial["text"].splitlines()[0] == "5 Pokémon matched; showing the first 1."


def test_query_stats_reads_string_booleans_for_descending():
    # Models sometimes send JSON strings; bool("false") would be True and silently flip the sort.
    lowest = query_stats(ROWS, type="fire", sort_by="speed", descending="false", limit=1)
    assert _names(lowest) in (["charmander"], ["cyndaquil"])
    highest = query_stats(ROWS, type="fire", sort_by="speed", descending="true", limit=1)
    assert _names(highest) == ["charizard"]
