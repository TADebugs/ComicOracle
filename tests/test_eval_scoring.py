import pytest

from eval.scoring import (
    check_gate,
    is_decline,
    keywords_present,
    retrieval_hit,
    summarize,
)


@pytest.mark.parametrize(
    ("answer", "keywords", "expected"),
    [
        ("Pikachu is an Electric-type Pokémon. [1]", ["Electric"], True),
        ("pikachu is ELECTRIC type", ["Electric"], True),
        ("Rhydon is Ground/Rock-type.", ["Ground", "Rock"], True),
        ("Rhydon is Ground-type.", ["Ground", "Rock"], False),
        ("It is 0.4m tall and weighs 6.0kg.", ["0.4", "6.0"], True),
        ("It is 10.4m tall.", ["0.4"], False),
        ("It is 0.45m tall.", ["0.4"], False),
        ("Its base stat is 185.", ["85"], False),
        ("Its base stat is 85.", ["85"], True),
        ("It is from Generation II.", ["Generation I"], False),
        ("It is from Generation I. [1]", ["Generation I"], True),
        ("Anything at all", [], True),
    ],
)
def test_keywords_present_matches_whole_tokens_case_insensitively(answer, keywords, expected):
    assert keywords_present(answer, keywords) is expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("I don't have enough information to answer that.", True),
        ("I don\u2019t have enough information to answer that.", True),
        ('"I don\'t have enough information to answer that."', True),
        ("Pikachu is Electric-type. [1]", False),
    ],
)
def test_is_decline_detects_the_exact_decline_sentence(answer, expected):
    assert is_decline(answer) is expected


def test_retrieval_hit_matches_profile_and_pokedex_chunks_for_the_target():
    contexts = [
        "bulbasaur: A strange seed...",
        "pikachu (red Pokedex entry): When several of these...",
    ]
    assert retrieval_hit(contexts, "pikachu") is True
    assert retrieval_hit(contexts, "charmander") is False
    # "raichu" must not match a chunk that merely mentions raichu inside pikachu's text
    assert retrieval_hit(["pikachu: ... evolves into raichu"], "raichu") is False
    assert retrieval_hit(contexts, None) is None


def test_retrieval_hit_for_multi_document_questions_needs_every_target():
    contexts = ["pikachu: Electric", "bulbasaur: Grass"]
    assert retrieval_hit(contexts, ["pikachu", "bulbasaur"]) is True
    assert retrieval_hit(contexts, ["pikachu", "snorlax"]) is False


def _row(**overrides):
    row = {
        "category": "type",
        "should_decline": False,
        "declined": False,
        "keyword_hit": True,
        "retrieval_hit": True,
        "faithfulness": None,
        "context_recall": None,
        "factual_correctness": None,
    }
    row.update(overrides)
    return row


def test_summarize_computes_rates_and_means_ignoring_missing_scores():
    rows = [
        _row(faithfulness=1.0, context_recall=1.0, factual_correctness=0.5),
        _row(keyword_hit=False, retrieval_hit=False, faithfulness=0.5, context_recall=0.0),
        _row(declined=True, keyword_hit=False, factual_correctness=0.0),
        _row(category="unanswerable", should_decline=True, declined=True, retrieval_hit=None),
        _row(category="unanswerable", should_decline=True, declined=False, retrieval_hit=None),
    ]

    summary = summarize(rows)

    overall = summary["overall"]
    assert overall["n"] == 5
    assert overall["n_answerable"] == 3
    assert overall["n_unanswerable"] == 2
    assert overall["keyword_accuracy"] == pytest.approx(1 / 3)
    assert overall["false_decline_rate"] == pytest.approx(1 / 3)
    assert overall["decline_accuracy"] == pytest.approx(1 / 2)
    assert overall["retrieval_hit_rate"] == pytest.approx(2 / 3)
    assert overall["faithfulness"] == pytest.approx(0.75)
    assert overall["context_recall"] == pytest.approx(0.5)
    assert overall["factual_correctness"] == pytest.approx(0.25)
    assert summary["by_category"]["type"]["n"] == 3
    assert summary["by_category"]["unanswerable"]["decline_accuracy"] == pytest.approx(0.5)


def test_summarize_reports_none_when_a_metric_was_never_scored():
    summary = summarize([_row()])
    assert summary["overall"]["faithfulness"] is None
    assert summary["overall"]["decline_accuracy"] is None


def test_check_gate_lists_every_metric_below_its_floor():
    overall = {"faithfulness": 0.82, "decline_accuracy": 0.6, "keyword_accuracy": None}
    floors = {"faithfulness": 0.8, "decline_accuracy": 0.7, "keyword_accuracy": 0.9}

    failures = check_gate(overall, floors)

    assert len(failures) == 2
    assert any("decline_accuracy" in failure for failure in failures)
    assert any("keyword_accuracy" in failure and "missing" in failure for failure in failures)


def test_check_gate_passes_when_all_metrics_meet_floors():
    assert check_gate({"faithfulness": 0.8}, {"faithfulness": 0.8}) == []
