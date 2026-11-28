"""Явная загрузка настроек. Импорт не читает .env и не создаёт клиент."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import openai
from dotenv import dotenv_values


@dataclass(frozen=True)
class Settings:
    provider: str
    base_url: str
    model: str
    api_key: str = field(repr=False)


def load_settings(env_file: Path) -> Settings:
    # Явный путь исключает поиск .env в родительских/соседних проектах.
    # Без интерполяции: ключи и адреса читаются буквально.
    values = {**dotenv_values(env_file, interpolate=False), **os.environ}
    provider = (values.get("KINO_PROVIDER", "ollama") or "").strip()
    if provider not in {"ollama", "openai"}:
        raise ValueError("KINO_PROVIDER должен быть ollama или openai.")

    local = provider == "ollama"
    base_url = (values.get("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"
                          if local else "https://api.openai.com/v1") or "").strip()
    model = (values.get("OPENAI_MODEL", "qwen3.5:4b" if local else "") or "").strip()
    api_key = (values.get("OPENAI_API_KEY", "ollama" if local else "") or "").strip()
    if not model:
        raise ValueError("Не задана модель OPENAI_MODEL.")
    if not api_key:
        raise ValueError("Не задан ключ OPENAI_API_KEY.")
    try:
        url = urlsplit(base_url)
        valid_url = url.scheme in {"http", "https"} and bool(url.hostname)
        # Обращение к port выявляет некорректный номер порта.
        url.port
    except ValueError:
        valid_url = False
    if not valid_url:
        raise ValueError("OPENAI_BASE_URL должен быть корректным HTTP(S)-адресом.")
    return Settings(provider=provider, base_url=base_url, model=model, api_key=api_key)


def create_client(settings: Settings):
    client = openai.OpenAI(base_url=settings.base_url, api_key=settings.api_key,
                           timeout=180.0, max_retries=0)
    client.kino_provider = settings.provider
    return client
