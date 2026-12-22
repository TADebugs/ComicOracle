"""Build eval/golden_hard.json: questions the classic pipeline is expected to struggle on.

Same principle as build_golden_dataset.py: every reference answer is computed from the
raw PokeAPI JSON in data/raw, never from the system under test.

Why these categories (v2 design doc):
- filter / superlative: the answer spans many Pokémon, more than the 5 chunks the
  classic pipeline hands the LLM. Scoped to Generation I because the corpus holds all
  151 of them but only part of Generation II, so the true answer is inside the data.
- multi_hop: needs the evolution line first, then a fact from each member's profile.
- paraphrase: wording that doesn't match the corpus sentences (BM25 vs vector).
- unanswerable: must still decline.

Usage: python -m eval.build_hard_dataset
"""

import json
from pathlib import Path
from typing import Any

from eval.build_golden_dataset import RAW_DIR, _join, _load_raw, _title
from src.ingestion.pokemon_client import (
    extract_evolution_chain_id,
    extract_pokemon_abilities,
    extract_pokemon_generation,
    extract_pokemon_height_m,
    extract_pokemon_stats,
    extract_pokemon_types,
    extract_pokemon_weight_kg,
)

OUTPUT_PATH = Path("eval/golden_hard.json")

_STAT_LABELS = {
    "hp": "HP",
    "attack": "Attack",
    "defense": "Defense",
    "special-attack": "Special Attack",
    "special-defense": "Special Defense",
    "speed": "Speed",
}

# (type, stat, threshold): checked against the data so each answer is 2-6 Pokémon.
FILTER_SPECS = [
    ("fire", "speed", 90),
    ("electric", "special-attack", 100),
    ("grass", "attack", 90),
    ("psychic", "speed", 100),
    ("rock", "defense", 110),
    ("poison", "attack", 100),
]

# (type, stat): highest value within Generation I; the builder asserts there's no tie.
SUPERLATIVE_SPECS = [
    ("water", "attack"),
    ("fire", "special-attack"),
    ("grass", "speed"),
    ("electric", "hp"),
    ("bug", "attack"),
    ("normal", "hp"),
]

# (base of the evolution line, attribute): lines with 3 members, all inside the corpus.
MULTI_HOP_SPECS = [
    ("bulbasaur", "weight"),
    ("charmander", "height"),
    ("squirtle", "speed"),
    ("gastly", "weight"),
    ("geodude", "height"),
    ("chikorita", "speed"),
]

# (question, pokemon, what the question is really asking for)
PARAPHRASE_SPECS = [
    ("What's Pikachu's kryptonite?", "pikachu", "weakness"),
    ("How much does Gengar tip the scales at?", "gengar", "weight"),
    ("How big is Onix?", "onix", "height"),
    ("What does Charmeleon grow up into?", "charmeleon", "evolves_to"),
    ("What special powers can Psyduck have?", "psyduck", "abilities"),
    ("What element is Magmar?", "magmar", "type"),
]

UNANSWERABLE_QUESTIONS = [
    "Which Generation IV Pokémon is the fastest?",
    "What is Mewtwo's favorite color?",
    "Which Pokémon has the highest base Speed of all time?",
    "How many Pokémon does Ash Ketchum own?",
]


def _rows(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for pokemon in raw["pokemon"]:
        pid = pokemon["id"]
        details, species = raw["details"][pid], raw["species"][pid]
        rows.append(
            {
                "name": pokemon["name"],
                "generation": extract_pokemon_generation(species),
                "types": extract_pokemon_types(details),
                "stats": extract_pokemon_stats(details),
                "height": extract_pokemon_height_m(details),
                "weight": extract_pokemon_weight_kg(details),
                "abilities": extract_pokemon_abilities(details),
                "chain_id": extract_evolution_chain_id(species),
            }
        )
    return rows


def _gen1(rows: list[dict[str, Any]], type_name: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["generation"] == "generation-i" and type_name in r["types"]]


def _filter_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for type_name, stat, threshold in FILTER_SPECS:
        matches = [r for r in _gen1(rows, type_name) if r["stats"][stat] > threshold]
        assert 2 <= len(matches) <= 6, (type_name, stat, len(matches))
        names = [_title(r["name"]) for r in matches]
        details = _join([f"{_title(r['name'])} ({r['stats'][stat]})" for r in matches])
        label = _STAT_LABELS[stat]
        items.append(
            {
                "category": "filter",
                "question": f"Which Generation I {_title(type_name)}-type Pokémon have a "
                f"base {label} above {threshold}?",
                "target_pokemon": [r["name"] for r in matches],
                "reference": f"The Generation I {_title(type_name)}-types with base {label} "
                f"above {threshold} are {details}.",
                "expected_keywords": names,
            }
        )
    return items


def _superlative_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for type_name, stat in SUPERLATIVE_SPECS:
        ranked = sorted(_gen1(rows, type_name), key=lambda r: -r["stats"][stat])
        top, runner_up = ranked[0], ranked[1]
        assert top["stats"][stat] > runner_up["stats"][stat], (type_name, stat, "tie")
        label = _STAT_LABELS[stat]
        value = top["stats"][stat]
        items.append(
            {
                "category": "superlative",
                "question": f"Which Generation I {_title(type_name)}-type Pokémon has the "
                f"highest base {label}?",
                "target_pokemon": top["name"],
                "reference": f"{_title(top['name'])} has the highest base {label} of the "
                f"Generation I {_title(type_name)}-types, at {value}.",
                "expected_keywords": [_title(top["name"]), str(value)],
            }
        )
    return items


_ATTRIBUTE = {
    "weight": ("heaviest", lambda r: r["weight"], "kg"),
    "height": ("tallest", lambda r: r["height"], "m"),
    "speed": ("fastest", lambda r: r["stats"]["speed"], " base Speed"),
}


def _multi_hop_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {r["name"]: r for r in rows}
    items = []
    for base, attribute in MULTI_HOP_SPECS:
        chain_id = by_name[base]["chain_id"]
        family = [r for r in rows if r["chain_id"] == chain_id]
        assert len(family) == 3, (base, [r["name"] for r in family])
        word, getter, unit = _ATTRIBUTE[attribute]
        ranked = sorted(family, key=lambda r: -getter(r))
        assert getter(ranked[0]) > getter(ranked[1]), (base, attribute, "tie")
        top = ranked[0]
        values = _join([f"{_title(r['name'])} {getter(r)}{unit}" for r in family])
        items.append(
            {
                "category": "multi_hop",
                "question": f"Which Pokémon in {_title(base)}'s evolution line is the {word}?",
                "target_pokemon": [r["name"] for r in family],
                "reference": f"{_title(top['name'])} is the {word} in {_title(base)}'s "
                f"evolution line ({values}).",
                "expected_keywords": [_title(top["name"]), str(getter(top))],
            }
        )
    return items


def _paraphrase_items(raw: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict]:
    by_name = {r["name"]: r for r in rows}
    items = []
    for question, name, kind in PARAPHRASE_SPECS:
        row, label = by_name[name], _title(name)
        if kind == "weakness":
            weak = []
            for type_name in row["types"]:
                for w in raw["type_effectiveness"][type_name]["weak_to"]:
                    if _title(w) not in weak:
                        weak.append(_title(w))
            reference = f"{label} takes extra damage from {_join(weak)}-type moves."
            keywords = weak
        elif kind == "weight":
            reference, keywords = f"{label} weighs {row['weight']}kg.", [str(row["weight"])]
        elif kind == "height":
            reference, keywords = f"{label} is {row['height']}m tall.", [str(row["height"])]
        elif kind == "evolves_to":
            chain = raw["chains"][row["chain_id"]]
            from src.ingestion.pokemon_client import extract_evolution_info

            targets = [_title(e["name"]) for e in extract_evolution_info(chain, name)["evolves_to"]]
            reference, keywords = f"{label} evolves into {_join(targets)}.", targets
        elif kind == "abilities":
            abilities = [_title(a) for a in row["abilities"]]
            reference, keywords = f"{label}'s abilities are {_join(abilities)}.", abilities
        elif kind == "type":
            types = [_title(t) for t in row["types"]]
            reference = f"{label} is a {'/'.join(types)}-type Pokémon."
            keywords = types
        else:
            raise ValueError(kind)
        items.append(
            {
                "category": "paraphrase",
                "question": question,
                "target_pokemon": name,
                "reference": reference,
                "expected_keywords": keywords,
            }
        )
    return items


def build_hard_dataset(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rows = _rows(raw)
    items = (
        _filter_items(rows)
        + _superlative_items(rows)
        + _multi_hop_items(rows)
        + _paraphrase_items(raw, rows)
    )
    for item in items:
        item["should_decline"] = False
    for question in UNANSWERABLE_QUESTIONS:
        items.append(
            {
                "category": "unanswerable",
                "question": question,
                "target_pokemon": None,
                "should_decline": True,
                "reference": "I don't have enough information to answer that.",
                "expected_keywords": [],
            }
        )
    ordered = []
    for index, item in enumerate(items, start=1):
        ordered.append({"id": f"h{index:03d}", **item})
    return ordered


def main() -> None:
    dataset = build_hard_dataset(_load_raw(RAW_DIR))
    OUTPUT_PATH.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(dataset)} items to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
