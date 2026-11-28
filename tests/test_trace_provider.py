"""SPEC C-41: нулевая API-плата выводится из явного провайдера, не имени модели."""

import json
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

from conftest import StubClient, payload


def test_factory_marks_client_with_provider(tmp_path, monkeypatch):
    import config

    settings = config.load_settings(tmp_path / ".env")
    client = SimpleNamespace()
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
    assert config.create_client(settings).kino_provider == "ollama"


@pytest.mark.parametrize("provider,known_price", [("ollama", 0.0), ("openai", None)])
def test_pick_records_explicit_provider_without_usage(kino, films, provider, known_price):
    client = StubClient(payload("test-1"), usage=False)
    client.kino_provider = provider
    assert kino.pick(client, "same-model", "unit-query", films) == ("ok", ["test-1"])
    row = json.loads(Path("calls.jsonl").read_text())
    assert row["provider"] == provider
    assert row.get("usd") == known_price


def test_unmarked_client_does_not_imply_local_price(kino, films):
    client = StubClient(payload("test-1"))
    kino.pick(client, "qwen3.5:4b", "unit-query", films)
    row = json.loads(Path("calls.jsonl").read_text())
    assert row.get("usd") is None
