"""SPEC C-31–C-32: вход CLI, проверка каталога и передача аргументов в pick."""

import json
from types import SimpleNamespace

import pytest


def write_catalog(path, films):
    path.write_text(json.dumps(films, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("args,exit_code", [([], 2), (["--help"], 0), (["  "], 2)])
def test_usage_does_not_create_client(kino, capsys, args, exit_code):
    # autouse-фикстура запрещает создание OpenAI.
    with pytest.raises(SystemExit) as caught:
        kino.main(args)
    assert caught.value.code == exit_code
    output = capsys.readouterr()
    assert (output.out + output.err).strip()


@pytest.mark.parametrize("content", [None, "{broken", "[]", "{}", '[{"id":"x"}]'])
def test_unusable_catalog_prevents_client_creation(kino, tmp_path, capsys, content):
    path = tmp_path / "catalog.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert kino.main(["вечернее кино", "--catalog", str(path)]) == 2
    output = capsys.readouterr()
    assert "каталог" in (output.out + output.err).lower()
    assert "Traceback" not in output.out + output.err


@pytest.mark.parametrize("change", ["duplicate", "minutes", "year", "languages", "id"])
def test_catalog_fields_validated_before_api(kino, films, tmp_path, change):
    if change == "duplicate":
        films[1]["id"] = films[0]["id"]
    elif change == "minutes":
        films[0]["minutes"] = 0
    elif change == "year":
        films[0]["year"] = "2001"
    elif change == "languages":
        films[0]["languages"] = "казахский"
    else:
        films[0]["id"] = 5  # каталог проекта использует строковые ID
    path = tmp_path / "films.json"
    write_catalog(path, films)
    assert kino.main(["вечернее кино", "--catalog", str(path)]) == 2


@pytest.mark.parametrize("outcome,exit_code", [("ok", 0), ("no_match", 0),
                                               ("invalid", 1), ("no_connection", 1)])
def test_cli_passes_arguments_and_closes_client(kino, films, tmp_path, monkeypatch,
                                              outcome, exit_code):
    write_catalog(tmp_path / "films.json", films)
    monkeypatch.setattr(kino, "ROOT", tmp_path)
    settings = SimpleNamespace(model="selected-by-settings")
    calls = []
    closed = []
    client = SimpleNamespace(close=lambda: closed.append(True))

    def load_settings(path):
        assert path == tmp_path / ".env"
        return settings

    def create_client(received_settings):
        assert received_settings is settings
        return client

    def pick(*args):
        calls.append(args)
        return outcome, [films[0]["id"]] if outcome == "ok" else []

    monkeypatch.setattr(kino, "load_settings", load_settings)
    monkeypatch.setattr(kino, "create_client", create_client)
    monkeypatch.setattr(kino, "pick", pick)
    assert kino.main(["Қазақша кино"]) == exit_code
    assert calls == [(client, settings.model, "Қазақша кино", films)]
    assert closed == [True]


def test_settings_error_is_handled_without_traceback(kino, films, tmp_path, monkeypatch, capsys):
    path = tmp_path / "films.json"
    write_catalog(path, films)

    def bad_settings(path):
        raise ValueError("Не задана модель")

    monkeypatch.setattr(kino, "load_settings", bad_settings)
    assert kino.main(["кино", "--catalog", str(path)]) == 2
    output = capsys.readouterr()
    assert "Не задана модель" in output.out + output.err
    assert "Traceback" not in output.out + output.err


def test_client_is_closed_even_if_pick_raises(kino, films, tmp_path, monkeypatch):
    path = tmp_path / "films.json"
    write_catalog(path, films)
    closed = []
    monkeypatch.setattr(kino, "load_settings", lambda path: SimpleNamespace(model="test"))
    monkeypatch.setattr(kino, "create_client",
                        lambda settings: SimpleNamespace(close=lambda: closed.append(True)))

    def broken_pick(*args):
        raise RuntimeError("Тестовая неожиданная ошибка")

    monkeypatch.setattr(kino, "pick", broken_pick)
    with pytest.raises(RuntimeError):
        kino.main(["кино", "--catalog", str(path)])
    assert closed == [True]
