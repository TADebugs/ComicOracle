from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    marvel_public_key: str
    marvel_private_key: str
    openai_api_key: str
    chroma_persist_dir: str = "chroma_db"
    character_limit: int = 200
    comics_per_character: int = 20
    raw_data_dir: str = "data/raw"


@lru_cache
def get_settings() -> Settings:
    return Settings()
