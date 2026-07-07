import pytest

from src.config import Settings


def test_settings_uses_defaults_when_optional_env_vars_missing(monkeypatch):
    monkeypatch.setenv("MARVEL_PUBLIC_KEY", "pub")
    monkeypatch.setenv("MARVEL_PRIVATE_KEY", "priv")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    settings = Settings(_env_file=None)

    assert settings.chroma_persist_dir == "chroma_db"
    assert settings.character_limit == 200
    assert settings.comics_per_character == 20
    assert settings.raw_data_dir == "data/raw"


def test_settings_raises_when_required_key_missing(monkeypatch):
    monkeypatch.delenv("MARVEL_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("MARVEL_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(Exception):
        Settings(_env_file=None)
