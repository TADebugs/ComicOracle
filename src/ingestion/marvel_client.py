import hashlib
import time
from typing import Any

import requests

BASE_URL = "https://gateway.marvel.com/v1/public"


class MarvelAPIError(Exception):
    pass


class MarvelClient:
    def __init__(
        self,
        public_key: str,
        private_key: str,
        session: requests.Session | None = None,
    ) -> None:
        self.public_key = public_key
        self.private_key = private_key
        self.session = session or requests.Session()

    def _auth_params(self) -> dict[str, str]:
        ts = str(time.time())
        to_hash = f"{ts}{self.private_key}{self.public_key}".encode()
        hashed = hashlib.md5(to_hash).hexdigest()
        return {"ts": ts, "apikey": self.public_key, "hash": hashed}

    def _get(self, path: str, params: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
        url = f"{BASE_URL}{path}"
        query = {**self._auth_params(), **params}
        last_error: Exception | None = None
        for attempt in range(max_retries):
            response = self.session.get(url, params=query, timeout=10)
            if response.status_code == 429:
                time.sleep(2**attempt)
                last_error = MarvelAPIError(f"Rate limited on {path}")
                continue
            if response.status_code >= 500:
                time.sleep(2**attempt)
                last_error = MarvelAPIError(f"Server error {response.status_code} on {path}")
                continue
            response.raise_for_status()
            return response.json()
        raise last_error or MarvelAPIError(f"Failed to fetch {path}")

    def get_characters(self, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        return self._get("/characters", {"limit": limit, "offset": offset, "orderBy": "name"})

    def get_comics_for_character(self, character_id: int, limit: int = 20) -> dict[str, Any]:
        return self._get(
            "/comics", {"characters": character_id, "limit": limit, "orderBy": "-modified"}
        )

    def fetch_characters(self, total_limit: int) -> list[dict[str, Any]]:
        characters: list[dict[str, Any]] = []
        offset = 0
        page_size = 100
        while len(characters) < total_limit:
            remaining = total_limit - len(characters)
            batch_size = min(page_size, remaining)
            data = self.get_characters(limit=batch_size, offset=offset)
            results = data["data"]["results"]
            if not results:
                break
            characters.extend(results)
            offset += batch_size
        return characters
