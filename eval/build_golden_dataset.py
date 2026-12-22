"""Build eval/golden_dataset.json from the raw PokeAPI responses cached by ingestion.

Why generate instead of hand-typing 80 answers: every reference answer here is read
straight out of PokeAPI's own JSON (data/raw/*.json), so ground truth never comes
from the RAG system being evaluated. Sampling is seeded, so re-running this script
on the same raw data produces the same dataset. Flavor-text and unanswerable
questions are hand-written below because they need human judgment.

Usage: python -m eval.build_golden_dataset   (after python -m src.ingestion.run_ingestion)
"""

import json
import random
from pathlib import Path
from typing import Any

from src.ingestion.pokemon_client import (
    extract_evolution_chain_id,
    extract_evolution_info,
    extract_pokemon_abilities,
    extract_pokemon_egg_groups,
    extract_pokemon_generation,
    extract_pokemon_habitat,
    extract_pokemon_height_m,
    extract_pokemon_moves,
    extract_pokemon_stats,
    extract_pokemon_types,
    extract_pokemon_weight_kg,
    select_notable_moves,
)

RAW_DIR = Path("data/raw")
OUTPUT_PATH = Path("eval/golden_dataset.json")
SEED = 42
PER_CATEGORY = 8

_STAT_LABELS = {
    "hp": "HP",
    "attack": "Attack",
    "defense": "Defense",
    "special-attack": "Special Attack",
    "special-defense": "Special Defense",
    "speed": "Speed",
}

# Hand-written: Pokédex entries are free text, so the question and the keywords that
# prove the answer used the entry were picked by reading the actual entry text.
FLAVOR_TEXT_ITEMS = [
    {
        "question": "According to the Pokédex, what can happen when several Pikachu gather?",
        "target_pokemon": "pikachu",
        "reference": "When several Pikachu gather, their electricity could build and cause "
        "lightning storms.",
        "expected_keywords": ["lightning"],
    },
    {
        "question": "According to the Pokédex, what does the flame on Charmander's tail show?",
        "target_pokemon": "charmander",
        "reference": "The flame on Charmander's tail shows the strength of its life force. "
        "If it is weak, the flame also burns weakly.",
        "expected_keywords": ["life"],
    },
    {
        "question": "According to the Pokédex, what is on Bulbasaur's back?",
        "target_pokemon": "bulbasaur",
        "reference": "A strange seed was planted on Bulbasaur's back at birth. The plant "
        "sprouts and grows with this Pokémon.",
        "expected_keywords": ["seed"],
    },
    {
        "question": "According to the Pokédex, what does Squirtle do when it feels threatened?",
        "target_pokemon": "squirtle",
        "reference": "When it feels threatened, Squirtle draws its legs inside its shell and "
        "sprays water from its mouth.",
        "expected_keywords": ["shell"],
    },
    {
        "question": "According to the Pokédex, how does Jigglypuff make its foes fall asleep?",
        "target_pokemon": "jigglypuff",
        "reference": "Jigglypuff sings a mysteriously soothing melody that lulls its enemies "
        "to sleep.",
        # "melody", not "sing": answers say "sings"/"singing", and keywords match whole words.
        "expected_keywords": ["melody"],
    },
    {
        "question": "According to the Pokédex, what is Snorlax's daily routine like?",
        "target_pokemon": "snorlax",
        "reference": "Snorlax's typical day consists of nothing more than eating and "
        "sleeping.",
        "expected_keywords": ["eating", "sleeping"],
    },
]

# Hand-written: questions the corpus genuinely cannot answer. Includes real Pokémon
# that were never ingested (ids > 200) — the hardest case, because the LLM knows the
# answer from pretraining and must still decline.
UNANSWERABLE_ITEMS = [
    {"question": "What is the capital of France?", "target_pokemon": None},
    {"question": "Explain quantum computing.", "target_pokemon": None},
    {"question": "Who won the 2022 FIFA World Cup?", "target_pokemon": None},
    {"question": "Who is similar to Pikachu?", "target_pokemon": "pikachu"},
    {"question": "What is Pikachu's favorite food?", "target_pokemon": "pikachu"},
    {"question": "Who voices Pikachu in the anime?", "target_pokemon": "pikachu"},
    {"question": "What type is Garchomp?", "target_pokemon": "garchomp"},
    {"question": "What are Lucario's abilities?", "target_pokemon": "lucario"},
    {"question": "What does Riolu evolve into?", "target_pokemon": "riolu"},
    {"question": "How many Pokémon games have been released in total?", "target_pokemon": None},
]


def _title(name: str) -> str:
    return name.replace("-", " ").title()


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _load_raw(raw_dir: Path) -> dict[str, Any]:
    def load(name: str) -> Any:
        return json.loads((raw_dir / name).read_text())

    return {
        "pokemon": load("pokemon.json"),
        "species": {int(k): v for k, v in load("species.json").items()},
        "details": {int(k): v for k, v in load("pokemon_details.json").items()},
        "chains": {int(k): v for k, v in load("evolution_chains.json").items()},
        "type_effectiveness": load("type_effectiveness.json"),
        "move_power": load("move_power.json"),
    }


def _evolution_info(raw: dict[str, Any], pokemon_id: int, name: str) -> dict[str, Any]:
    chain_id = extract_evolution_chain_id(raw["species"][pokemon_id])
    if chain_id is None or chain_id not in raw["chains"]:
        return {"evolves_from": None, "evolves_to": []}
    return extract_evolution_info(raw["chains"][chain_id], name)


def _item_for(category: str, raw: dict[str, Any], pokemon_id: int, name: str) -> dict | None:
    """One question + PokeAPI-derived reference for a Pokémon, or None if the
    Pokémon has no data for that category (e.g. no evolution)."""
    details = raw["details"][pokemon_id]
    species = raw["species"][pokemon_id]
    label = _title(name)

    if category == "type":
        types = [_title(t) for t in extract_pokemon_types(details)]
        type_str = "/".join(types)
        return {
            "question": f"What type is {label}?",
            "reference": f"{label} is a {type_str}-type Pokémon.",
            "expected_keywords": types,
        }
    if category == "stats":
        stats = extract_pokemon_stats(details)
        stat_key = random.Random(f"{SEED}-{name}").choice(list(_STAT_LABELS))
        value = stats[stat_key]
        return {
            "question": f"What is {label}'s base {_STAT_LABELS[stat_key]} stat?",
            "reference": f"{label}'s base {_STAT_LABELS[stat_key]} stat is {value}.",
            "expected_keywords": [str(value)],
        }
    if category == "abilities":
        abilities = [_title(a) for a in extract_pokemon_abilities(details)]
        return {
            "question": f"What abilities can {label} have?",
            "reference": f"{label}'s abilities are {_join(abilities)}.",
            "expected_keywords": abilities,
        }
    if category == "physical":
        height = extract_pokemon_height_m(details)
        weight = extract_pokemon_weight_kg(details)
        return {
            "question": f"How tall is {label} and how much does it weigh?",
            "reference": f"{label} is {height}m tall and weighs {weight}kg.",
            "expected_keywords": [str(height), str(weight)],
        }
    if category == "evolution":
        info = _evolution_info(raw, pokemon_id, name)
        if info["evolves_to"]:
            targets = [_title(evo["name"]) for evo in info["evolves_to"]]
            triggers = [f"{_title(e['name'])} ({e['trigger']})" for e in info["evolves_to"]]
            return {
                "question": f"What does {label} evolve into?",
                "reference": f"{label} evolves into {_join(triggers)}.",
                "expected_keywords": targets,
            }
        if info["evolves_from"]:
            source = info["evolves_from"]
            return {
                "question": f"What does {label} evolve from?",
                "reference": f"{label} evolves from {_title(source['name'])} "
                f"({source['trigger']}).",
                "expected_keywords": [_title(source["name"])],
            }
        return None
    if category == "moves":
        moves = select_notable_moves(extract_pokemon_moves(details), raw["move_power"])
        if len(moves) < 3:
            return None
        titled = [_title(m) for m in moves]
        return {
            "question": f"What are some of {label}'s strongest moves?",
            "reference": f"{label}'s notable moves are {_join(titled)}.",
            # Top 3 by power: an answer listing the notable moves should name these.
            "expected_keywords": titled[:3],
        }
    if category == "matchup":
        weak_to: list[str] = []
        for type_name in extract_pokemon_types(details):
            for weakness in raw["type_effectiveness"].get(type_name, {}).get("weak_to", []):
                if _title(weakness) not in weak_to:
                    weak_to.append(_title(weakness))
        if not weak_to:
            return None
        return {
            "question": f"What types of moves deal extra damage to {label}?",
            "reference": f"{label} takes extra damage from {_join(weak_to)}-type moves.",
            "expected_keywords": weak_to[:3],
        }
    if category == "habitat_egg_generation":
        variant = random.Random(f"{SEED}-heg-{name}").choice(["habitat", "egg", "generation"])
        if variant == "habitat" and extract_pokemon_habitat(species):
            habitat = extract_pokemon_habitat(species)
            return {
                "question": f"What kind of habitat is {label} found in?",
                "reference": f"{label} is found in {habitat} habitats.",
                "expected_keywords": [habitat],
            }
        if variant == "egg" and extract_pokemon_egg_groups(species):
            groups = [_title(g) for g in extract_pokemon_egg_groups(species)]
            return {
                "question": f"Which egg groups does {label} belong to?",
                "reference": f"{label} belongs to the {_join(groups)} egg group(s).",
                "expected_keywords": groups,
            }
        generation = extract_pokemon_generation(species)
        if not generation:
            return None
        roman = generation.split("-")[-1].upper()
        return {
            "question": f"Which generation was {label} introduced in?",
            "reference": f"{label} is from Generation {roman}.",
            "expected_keywords": [f"Generation {roman}"],
        }
    raise ValueError(f"unknown category: {category}")


_COMPARISON_ATTRIBUTES = [
    ("base Speed stat", "higher", lambda d: extract_pokemon_stats(d).get("speed"), ""),
    ("base HP stat", "higher", lambda d: extract_pokemon_stats(d).get("hp"), ""),
    ("base Attack stat", "higher", lambda d: extract_pokemon_stats(d).get("attack"), ""),
    ("weight", "heavier", extract_pokemon_weight_kg, "kg"),
    ("height", "taller", extract_pokemon_height_m, "m"),
]


def _comparison_items(
    raw: dict[str, Any], candidates: list[dict], rng: random.Random, count: int
) -> list[dict]:
    """Two-document questions: the answer needs a fact from each Pokémon's profile,
    so a retriever that only surfaces one of them can't get it right. This is the
    category single-fact lookups can't exercise."""
    pool = candidates[:]
    rng.shuffle(pool)
    items = []
    for index in range(0, len(pool) - 1, 2):
        if len(items) == count:
            break
        first, second = pool[index], pool[index + 1]
        label, comparative, getter, unit = _COMPARISON_ATTRIBUTES[
            len(items) % len(_COMPARISON_ATTRIBUTES)
        ]
        value_a = getter(raw["details"][first["id"]])
        value_b = getter(raw["details"][second["id"]])
        if value_a is None or value_b is None or value_a == value_b:
            continue
        name_a, name_b = _title(first["name"]), _title(second["name"])
        winner = name_a if value_a > value_b else name_b
        if label == "weight":
            question = f"Which is heavier, {name_a} or {name_b}, and how much does each weigh?"
        elif label == "height":
            question = f"Which is taller, {name_a} or {name_b}, and how tall is each?"
        else:
            question = (
                f"Which has the higher {label}, {name_a} or {name_b}, and what are both values?"
            )
        items.append(
            {
                "category": "comparison",
                "target_pokemon": [first["name"], second["name"]],
                "should_decline": False,
                "question": question,
                "reference": f"{winner} has the {comparative} {label}: {name_a} has "
                f"{value_a}{unit} and {name_b} has {value_b}{unit}.",
                # Both values: proves the answer actually retrieved both profiles.
                "expected_keywords": [str(value_a), str(value_b)],
            }
        )
    return items


SAMPLED_CATEGORIES = [
    "type",
    "stats",
    "abilities",
    "physical",
    "evolution",
    "moves",
    "matchup",
    "habitat_egg_generation",
]


def build_dataset(raw: dict[str, Any], per_category: int = PER_CATEGORY) -> list[dict]:
    # Hyphenated names (mr-mime, nidoran-f) are skipped: their spelling in a question
    # is ambiguous ("Mr. Mime" vs "Mr Mime"), which would test name matching, not RAG.
    candidates = [p for p in raw["pokemon"] if "-" not in p["name"]]
    rng = random.Random(SEED)
    items: list[dict] = []

    for category in SAMPLED_CATEGORIES:
        pool = candidates[:]
        rng.shuffle(pool)
        picked = 0
        for pokemon in pool:
            if picked == per_category:
                break
            item = _item_for(category, raw, pokemon["id"], pokemon["name"])
            if item is None:
                continue
            items.append(
                {
                    "category": category,
                    "target_pokemon": pokemon["name"],
                    "should_decline": False,
                    **item,
                }
            )
            picked += 1

    items.extend(_comparison_items(raw, candidates, rng, per_category))

    for item in FLAVOR_TEXT_ITEMS:
        items.append({"category": "flavor_text", "should_decline": False, **item})

    for item in UNANSWERABLE_ITEMS:
        items.append(
            {
                "category": "unanswerable",
                "should_decline": True,
                "reference": "I don't have enough information to answer that.",
                "expected_keywords": [],
                **item,
            }
        )

    for index, item in enumerate(items, start=1):
        item["id"] = f"q{index:03d}"
    return items


def main() -> None:
    raw = _load_raw(RAW_DIR)
    dataset = build_dataset(raw)
    OUTPUT_PATH.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for item in dataset:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    print(f"Wrote {len(dataset)} items to {OUTPUT_PATH}")
    for category, count in counts.items():
        print(f"  {category:<24} {count}")


if __name__ == "__main__":
    main()
