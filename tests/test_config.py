import pytest
from pydantic import ValidationError

from src.config import Settings


def test_settings_only_requires_openai_key_no_marvel_keys_needed(monkeypatch):
    monkeypatch.delenv("MARVEL_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("MARVEL_PRIVATE_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    settings = Settings(_env_file=None)

    assert settings.chroma_persist_dir == "chroma_db"
    assert settings.character_limit == 200
    assert settings.comics_per_character == 20
    assert settings.raw_data_dir == "data/raw"
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None
    assert settings.langfuse_host == "https://cloud.langfuse.com"
    assert settings.metrics_log_path == "data/metrics/qa_metrics.jsonl"


def test_settings_raises_when_openai_key_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_langfuse_host_accepts_the_newer_langfuse_base_url_name(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com")

    assert Settings(_env_file=None).langfuse_host == "https://us.cloud.langfuse.com"


def test_langfuse_host_still_accepts_langfuse_host(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.setenv("LANGFUSE_HOST", "https://self-hosted.example")

    assert Settings(_env_file=None).langfuse_host == "https://self-hosted.example"
