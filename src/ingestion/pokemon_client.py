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
