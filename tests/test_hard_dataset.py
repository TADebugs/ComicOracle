import json
import re
from collections import Counter
from pathlib import Path

DATASET = json.loads(Path("eval/golden_hard.json").read_text())


def test_hard_set_categories_and_sizes():
    counts = Counter(item["category"] for item in DATASET)
    assert set(counts) == {"filter", "superlative", "multi_hop", "paraphrase", "unanswerable"}
    assert counts["filter"] == 6
    assert counts["superlative"] == 6
    assert counts["multi_hop"] == 6
    assert counts["paraphrase"] == 6
    assert counts["unanswerable"] == 4
    assert 25 <= len(DATASET) <= 32


def test_ids_unique_and_prefixed_h():
    ids = [item["id"] for item in DATASET]
    assert all(re.fullmatch(r"h\d{3}", item_id) for item_id in ids)
    assert len(set(ids)) == len(ids)
    assert len({item["question"] for item in DATASET}) == len(DATASET)


def test_filter_and_superlative_items_are_scoped_to_generation_i_or_a_family():
    # The corpus has all 151 Generation I Pokémon but only part of Generation II, so an
    # unscoped "which Fire-types..." question would have answers outside the data.
    for item in DATASET:
        if item["category"] in {"filter", "superlative"}:
            assert "Generation I " in item["question"] or "evolution line" in item["question"]


def test_filter_answers_are_small_sets():
    for item in DATASET:
        if item["category"] == "filter":
            assert 2 <= len(item["expected_keywords"]) <= 6, item["id"]


def test_unanswerable_items_have_no_keywords_and_decline():
    for item in DATASET:
        if item["category"] == "unanswerable":
            assert item["should_decline"] is True
            assert item["expected_keywords"] == []
        else:
            assert item["should_decline"] is False
            assert item["expected_keywords"], item["id"]
