"""Контракт Common: SPEC C-09–C-20, C-24. Только заглушка и временный журнал."""

import json
from datetime import datetime
from pathlib import Path

import openai
import pytest
from pydantic import BaseModel

try:
    import httpx2 as httpx
except ImportError:
    import httpx

from conftest import StubClient, payload


MODEL = "arbitrary-unit-model"
QUERY = "Қазақша фильм, без ужасов"


def journal():
    return [json.loads(line) for line in Path("calls.jsonl").read_text().splitlines()]


def run(kino, films, client):
    result = kino.pick(client, MODEL, QUERY, films)
    rows = journal()
    assert len(client.calls) in {1, 2}
    assert len(rows) == len(client.calls), "Одна строка журнала на попытку вызова"
    assert [r["step"] for r in rows] == ["filters", "choice"][:len(rows)]
    row = rows[-1]
    assert row["model"] == MODEL
    assert row["outcome"] == result[0]
    assert QUERY in row["request"]
    if row["step"] == "choice":
        assert all(f["id"] in row["request"] for f in films)
    assert datetime.fromisoformat(row["time"]).tzinfo is not None
    assert row["seconds"] >= 0
    if result[0] != "ok":
        assert result[1] == []
    return result, row


@pytest.mark.parametrize("count", [1, 3])
def test_success_prints_catalog_facts_and_why(kino, films, capsys, count):
    ids = [f["id"] for f in films[:count]]
    client = StubClient(payload(*ids))
    result, row = run(kino, films, client)
    assert result == ("ok", ids)
    output = capsys.readouterr().out
    for film in films[:count]:
        for field in ("title", "year", "minutes", "description"):
            assert str(film[field]) in output
        assert f"Причина для {film['id']}" in output
    assert films[-1]["title"] not in output
    assert row["usage"]["total_tokens"] == 150


@pytest.mark.parametrize("data", [
    payload("test-1", "alien"), payload("test-1", "test-1"),
    payload("test-1", "test-2", "test-3", "test-4"), payload(),
    payload("test-1", status="no_match"),
])
def test_invalid_rejects_entire_answer(kino, films, capsys, data):
    result, row = run(kino, films, StubClient(data))
    assert result == ("invalid", [])
    output = capsys.readouterr().out
    assert all(f["title"] not in output for f in films)
    if any(p["film_id"] == "alien" for p in data["picks"]):
        assert "alien" in row["rejected"]


def test_no_match(kino, films, capsys):
    assert run(kino, films, StubClient(payload(status="no_match")))[0] == ("no_match", [])
    output = capsys.readouterr().out
    assert output.strip()
    assert all(f["title"] not in output for f in films)


@pytest.mark.parametrize("options,outcome", [
    ({"refusal": "Отказ"}, "refusal"),
    ({"finish": "length"}, "length"),
    ({"missing_parsed": True}, "invalid"),
])
def test_unusable_completion(kino, films, capsys, options, outcome):
    assert run(kino, films, StubClient(payload("test-1"), **options))[0] == (outcome, [])
    output = capsys.readouterr().out
    assert output.strip()
    assert all(f["title"] not in output for f in films)


@pytest.mark.parametrize("kind", ["connection", "timeout", 429, 500, 503])
def test_api_errors(kino, films, capsys, kind):
    request = httpx.Request("POST", "http://unit.invalid/v1/chat/completions")
    if kind == "connection":
        error = openai.APIConnectionError(request=request)
        outcome = "no_connection"
    elif kind == "timeout":
        error = openai.APITimeoutError(request=request)
        outcome = "no_connection"
    else:
        error = openai.APIStatusError("Тестовая ошибка", body=None,
                                     response=httpx.Response(kind, request=request))
        outcome = f"error_{kind}"
    assert run(kino, films, StubClient(error=error))[0] == (outcome, [])
    output = capsys.readouterr().out
    assert output.strip()
    assert all(f["title"] not in output for f in films)


@pytest.mark.parametrize("data", [
    {"status": "unexpected", "reason": "", "picks": []},
    {"status": "ok", "reason": "", "picks": [{"why": "нет ID"}]},
])
def test_pydantic_validation_error(kino, films, capsys, data):
    assert run(kino, films, StubClient(data))[0] == ("invalid", [])
    output = capsys.readouterr().out
    assert all(f["title"] not in output for f in films)


def test_missing_usage_is_not_invented(kino, films):
    result, row = run(kino, films, StubClient(payload("test-2"), usage=False))
    assert result == ("ok", ["test-2"])
    assert row.get("usage") is None


def test_model_schema_and_full_prompt_use_arguments(kino, films):
    client = StubClient(payload("test-3"))
    run(kino, films, client)
    call = client.calls[-1]
    assert call["model"] == MODEL
    assert issubclass(call["response_format"], BaseModel)
    messages = call["messages"]
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    prompt = "\n".join(m["content"] for m in messages)
    assert "Пример" in system
    assert "данные" in system.lower()
    assert f"<каталог>{json.dumps(films, ensure_ascii=False)}</каталог>" in prompt
    assert f"<запрос>{QUERY}</запрос>" in prompt
    assert call["reasoning_effort"] == "none"


def test_foreign_catalog_is_used_without_reading_films_json(kino, films, capsys):
    Path("films.json").write_text("Этот файл нельзя использовать", encoding="utf-8")
    films[0]["id"] = "foreign-id-913"
    films[0]["title"] = "Другое кино из аргумента"
    result, _ = run(kino, films, StubClient(payload("foreign-id-913")))
    assert result == ("ok", ["foreign-id-913"])
    assert films[0]["title"] in capsys.readouterr().out


def test_journal_appends_for_each_call(kino, films):
    client = StubClient(payload("test-1"))
    kino.pick(client, MODEL, "первый запрос", films)
    kino.pick(client, MODEL, "второй запрос", films)
    rows = journal()
    assert len(rows) == 4
    assert "первый запрос" in rows[0]["request"]
    assert "второй запрос" in rows[2]["request"]
