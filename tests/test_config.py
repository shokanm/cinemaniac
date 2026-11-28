"""SPEC C-28–C-30: настройки и создание клиента без сети."""

import importlib
from types import SimpleNamespace

import openai
import pytest


@pytest.fixture
def config():
    return importlib.import_module("config")


def test_ollama_defaults_without_env_file(config, tmp_path):
    settings = config.load_settings(tmp_path / ".env")
    assert settings.provider == "ollama"
    assert settings.model == "qwen3.5:4b"
    assert settings.base_url == "http://127.0.0.1:11434/v1"
    assert settings.api_key == "ollama"


def test_env_file_and_environment_priority(config, tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_MODEL=file-model\nOPENAI_BASE_URL=http://localhost:1234/v1\n")
    monkeypatch.setenv("OPENAI_MODEL", "environment-model")
    settings = config.load_settings(env_file)
    assert settings.model == "environment-model"
    assert settings.base_url == "http://localhost:1234/v1"


def test_reads_only_explicit_env_file_without_changing_environment(config, tmp_path, monkeypatch):
    import os

    (tmp_path / ".env").write_text("KINO_PROVIDER=invalid-neighbour\n")
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    before = dict(os.environ)
    settings = config.load_settings(child / ".env")
    assert settings.provider == "ollama"
    assert dict(os.environ) == before


def test_explicit_cloud_settings(config, tmp_path, monkeypatch):
    monkeypatch.setenv("KINO_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_MODEL", "chosen-cloud-model")
    monkeypatch.setenv("OPENAI_API_KEY", "unit-secret-value")
    settings = config.load_settings(tmp_path / ".env")
    assert settings.provider == "openai"
    assert settings.model == "chosen-cloud-model"
    assert settings.api_key == "unit-secret-value"
    assert settings.base_url == "https://api.openai.com/v1"


@pytest.mark.parametrize("values", [
    {"KINO_PROVIDER": "unknown"},
    {"KINO_PROVIDER": "openai"},
    {"KINO_PROVIDER": "openai", "OPENAI_MODEL": "model"},
    {"KINO_PROVIDER": "openai", "OPENAI_API_KEY": "unit-secret-value"},
    {"OPENAI_MODEL": "   "},
    {"OPENAI_API_KEY": "   "},
    {"OPENAI_BASE_URL": "file:///tmp/api"},
    {"OPENAI_BASE_URL": "not-a-url"},
])
def test_bad_settings_fail_without_secret_in_error(config, tmp_path, monkeypatch, values):
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError) as caught:
        config.load_settings(tmp_path / ".env")
    assert "unit-secret-value" not in str(caught.value)


def test_client_uses_settings_with_no_retries(config, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:9898/v1")
    settings = config.load_settings(tmp_path / ".env")
    calls = []
    expected_client = SimpleNamespace()

    def factory(**kwargs):
        calls.append(kwargs)
        return expected_client

    monkeypatch.setattr(openai, "OpenAI", factory)
    assert config.create_client(settings) is expected_client
    assert calls == [{"base_url": settings.base_url, "api_key": settings.api_key,
                      "timeout": 180.0, "max_retries": 0}]
