import time
from typing import Any

import requests

BASE_URL = "https://pokeapi.co/api/v2"


class PokeAPIError(Exception):
    pass


class PokemonClient:
    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session or requests.Session()

    def _get(
        self, path: str, params: dict[str, Any] | None = None, max_retries: int = 3
    ) -> dict[str, Any]:
        url = f"{BASE_URL}{path}"
        query = params or {}
        last_error: Exception | None = None
        for attempt in range(max_retries):
            response = self.session.get(url, params=query, timeout=10)
            if response.status_code == 429:
                time.sleep(2**attempt)
                last_error = PokeAPIError(f"Rate limited on {path}")
                continue
            if response.status_code >= 500:
                time.sleep(2**attempt)
                last_error = PokeAPIError(f"Server error {response.status_code} on {path}")
                continue
            response.raise_for_status()
            return response.json()
        raise last_error or PokeAPIError(f"Failed to fetch {path}")

    def get_pokemon_list(self, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        return self._get("/pokemon", {"limit": limit, "offset": offset})

    def get_pokemon_species(self, pokemon_id: int) -> dict[str, Any]:
        return self._get(f"/pokemon-species/{pokemon_id}")

    def get_pokemon(self, pokemon_id: int) -> dict[str, Any]:
        return self._get(f"/pokemon/{pokemon_id}")

    def get_evolution_chain(self, chain_id: int) -> dict[str, Any]:
        return self._get(f"/evolution-chain/{chain_id}")

    def get_type(self, type_name: str) -> dict[str, Any]:
        return self._get(f"/type/{type_name}")

    def get_move(self, move_name: str) -> dict[str, Any]:
        return self._get(f"/move/{move_name}")

    def fetch_pokemon(self, total_limit: int) -> list[dict[str, Any]]:
        pokemon: list[dict[str, Any]] = []
        offset = 0
        page_size = 100
        while len(pokemon) < total_limit:
            remaining = total_limit - len(pokemon)
            batch_size = min(page_size, remaining)
            data = self.get_pokemon_list(limit=batch_size, offset=offset)
            results = data["results"]
            if not results:
                break
            for entry in results:
                pokemon_id = int(entry["url"].rstrip("/").split("/")[-1])
                pokemon.append({"id": pokemon_id, "name": entry["name"]})
            offset += batch_size
        return pokemon


def extract_pokemon_types(pokemon_data: dict[str, Any]) -> list[str]:
    types = sorted(pokemon_data.get("types", []), key=lambda entry: entry["slot"])
    return [entry["type"]["name"] for entry in types]


def extract_pokemon_abilities(pokemon_data: dict[str, Any]) -> list[str]:
    abilities = sorted(pokemon_data.get("abilities", []), key=lambda entry: entry["slot"])
    return [entry["ability"]["name"] for entry in abilities]


def extract_pokemon_stats(pokemon_data: dict[str, Any]) -> dict[str, int]:
    return {entry["stat"]["name"]: entry["base_stat"] for entry in pokemon_data.get("stats", [])}


def extract_pokemon_height_m(pokemon_data: dict[str, Any]) -> float | None:
    height = pokemon_data.get("height")
    return None if height is None else round(height / 10, 1)


def extract_pokemon_weight_kg(pokemon_data: dict[str, Any]) -> float | None:
    weight = pokemon_data.get("weight")
    return None if weight is None else round(weight / 10, 1)


def extract_pokemon_moves(pokemon_data: dict[str, Any]) -> list[str]:
    """All level-up move names, deduped by lowest level learned. Not capped or
    ranked by usefulness - see select_notable_moves for that."""
    lowest_level_by_move: dict[str, int] = {}
    for entry in pokemon_data.get("moves", []):
        name = entry["move"]["name"]
        for detail in entry.get("version_group_details", []):
            if detail["move_learn_method"]["name"] != "level-up":
                continue
            level = detail["level_learned_at"]
            if name not in lowest_level_by_move or level < lowest_level_by_move[name]:
                lowest_level_by_move[name] = level
    ordered = sorted(lowest_level_by_move.items(), key=lambda item: (item[1], item[0]))
    return [name for name, _level in ordered]


def extract_move_power(move_data: dict[str, Any]) -> int | None:
    return move_data.get("power")


def select_notable_moves(
    candidate_moves: list[str], move_power_by_name: dict[str, int | None], limit: int = 6
) -> list[str]:
    """Drops status moves (power is None, e.g. Growl, Tail Whip) and ranks the
    rest by power descending, so 'notable' means a real attack, not just an
    early move every Pokemon happens to share."""
    attacking_moves = [name for name in candidate_moves if move_power_by_name.get(name) is not None]
    ordered = sorted(attacking_moves, key=lambda name: (-move_power_by_name[name], name))
    return ordered[:limit]


def extract_evolution_chain_id(species_data: dict[str, Any]) -> int | None:
    url = species_data.get("evolution_chain", {}).get("url")
    if not url:
        return None
    return int(url.rstrip("/").split("/")[-1])


def _describe_evolution_trigger(evolution_details: list[dict[str, Any]]) -> str:
    if not evolution_details:
        return "certain conditions"
    detail = evolution_details[0]
    trigger_name = detail.get("trigger", {}).get("name")
    if trigger_name == "level-up":
        min_level = detail.get("min_level")
        return f"leveling up to level {min_level}" if min_level else "leveling up"
    if trigger_name == "use-item":
        item = detail.get("item") or {}
        item_name = item.get("name")
        return f"using a {item_name.replace('-', ' ')}" if item_name else "using an item"
    if trigger_name == "trade":
        return "trading"
    return "certain conditions"


def _find_evolution_node(
    chain_link: dict[str, Any], name: str, parent: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    if chain_link["species"]["name"] == name:
        return chain_link, parent
    for child in chain_link.get("evolves_to", []):
        found = _find_evolution_node(child, name, chain_link)
        if found:
            return found
    return None


def extract_evolution_info(chain_data: dict[str, Any], name: str) -> dict[str, Any]:
    found = _find_evolution_node(chain_data.get("chain", {}), name)
    if not found:
        return {"evolves_from": None, "evolves_to": []}
    node, parent = found

    evolves_from = None
    if parent is not None:
        trigger = _describe_evolution_trigger(node.get("evolution_details", []))
        evolves_from = {"name": parent["species"]["name"], "trigger": trigger}

    evolves_to = [
        {
            "name": child["species"]["name"],
            "trigger": _describe_evolution_trigger(child.get("evolution_details", [])),
        }
        for child in node.get("evolves_to", [])
    ]

    return {"evolves_from": evolves_from, "evolves_to": evolves_to}


def extract_pokemon_egg_groups(species_data: dict[str, Any]) -> list[str]:
    return [group["name"] for group in species_data.get("egg_groups", [])]


def extract_pokemon_habitat(species_data: dict[str, Any]) -> str | None:
    habitat = species_data.get("habitat")
    return habitat["name"] if habitat else None


def extract_pokemon_generation(species_data: dict[str, Any]) -> str | None:
    generation = species_data.get("generation")
    return generation["name"] if generation else None


def extract_type_matchups(type_data: dict[str, Any]) -> dict[str, list[str]]:
    relations = type_data.get("damage_relations", {})
    return {
        "weak_to": [t["name"] for t in relations.get("double_damage_from", [])],
        "strong_against": [t["name"] for t in relations.get("double_damage_to", [])],
    }
