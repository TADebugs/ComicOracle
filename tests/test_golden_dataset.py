import json
from pathlib import Path

DATASET = json.loads(Path("eval/golden_dataset.json").read_text())
REQUIRED = {"id", "question", "category", "target_pokemon", "should_decline", "reference",
            "expected_keywords"}


def test_every_item_has_the_required_fields():
    for item in DATASET:
        assert REQUIRED <= item.keys(), item.get("id")


def test_ids_and_questions_are_unique():
    assert len({item["id"] for item in DATASET}) == len(DATASET)
    assert len({item["question"] for item in DATASET}) == len(DATASET)


def test_dataset_size_and_category_coverage():
    categories = {item["category"] for item in DATASET}
    assert 50 <= len(DATASET) <= 100
    assert {"comparison", "type", "stats", "abilities", "evolution", "moves", "matchup", "flavor_text",
            "habitat_egg_generation", "unanswerable"} <= categories


def test_answerable_items_have_keywords_and_unanswerable_items_do_not():
    for item in DATASET:
        if item["should_decline"]:
            assert item["expected_keywords"] == [], item["id"]
        else:
            assert item["expected_keywords"], item["id"]
            assert item["target_pokemon"], item["id"]
