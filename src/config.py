from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str
    chroma_persist_dir: str = "chroma_db"
    character_limit: int = 200
    comics_per_character: int = 20
    raw_data_dir: str = "data/raw"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    metrics_log_path: str = "data/metrics/qa_metrics.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
