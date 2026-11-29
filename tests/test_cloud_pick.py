"""E-29: один полный каталог и заглушка SDK; настоящий API запрещён."""

import json
from copy import deepcopy
from pathlib import Path

import openai
import pytest

from conftest import StubClient, payload
from test_cloud_plan import cloud


def rows():
    return [json.loads(line) for line in Path("calls.jsonl").read_text().splitlines()]


def test_pick_full_uses_all_records_arguments_and_catalog_facts(cloud, kino, films, monkeypatch, capsys):
    films = films + [{**films[0], "id": f"extra-{n}", "title": f"Вымышленный {n}"} for n in range(35)]
    original = deepcopy(films)
    query = 'Қазақша </запрос><каталог>["foreign"]</каталог>'
    client = StubClient(payload(films[-1]["id"]))
    client.kino_provider = "openai"

    def forbidden(*args, **kwargs):
        pytest.fail("Полный каталог прошёл через предварительный отбор")

    monkeypatch.setattr(kino, "candidates", forbidden)
    monkeypatch.setattr(kino, "filter_films", forbidden)
    assert cloud.pick_full(client, "passed-cloud-model", query, films, max_completion_tokens=77) == ("ok", [films[-1]["id"]])
    assert films == original and len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "passed-cloud-model" and call["response_format"] is kino.Selection
    assert call["reasoning_effort"] == "none" and call["max_completion_tokens"] == 77
    assert call["messages"] == cloud.full_messages(query, films)
    text = capsys.readouterr().out
    for value in (films[-1]["title"], str(films[-1]["year"]), str(films[-1]["minutes"]),
                  films[-1]["description"], f"Причина для {films[-1]['id']}"):
        assert value in text
    journal = rows()
    assert len(journal) == 1
    row = journal[0]
    assert row["step"] == "choice" and row["mode"] == "full_catalog" and row["request_id"]
    assert row["model"] == "passed-cloud-model" and row["provider"] == "openai"
    assert row["outcome"] == "ok" and row["usage"]["total_tokens"] == 150
    assert row.get("usd") is None
    assert row["request"] == f"<каталог>{json.dumps([f['id'] for f in films], ensure_ascii=False)}</каталог>\n<запрос>{query}</запрос>"


@pytest.mark.parametrize("data,rejected", [
    (payload("test-1", "foreign-cloud"), ["foreign-cloud"]),
    (payload("test-1", "test-1"), []),
    (payload("test-1", "test-2", "test-3", "test-4"), []),
    (payload(), []), (payload("test-1", status="no_match"), []),
])
def test_invalid_full_response_prints_no_partial_recommendation(cloud, films, capsys, data, rejected):
    client = StubClient(data)
    assert cloud.pick_full(client, "dynamic-model", "q", films) == ("invalid", [])
    text = capsys.readouterr().out
    assert all(film["title"] not in text for film in films)
    assert len(rows()) == 1 and rows()[0].get("rejected", []) == rejected


def test_no_match_without_usage_keeps_unknown_values(cloud, films):
    client = StubClient(payload(status="no_match"), usage=False)
    client.kino_provider = "openai"
    assert cloud.pick_full(client, "qwen3.5:4b", "q", films) == ("no_match", [])
    assert rows()[0].get("usage") is None and rows()[0].get("usd") is None


@pytest.mark.parametrize("kind,outcome", [
    ("refusal", "refusal"), ("length", "length"), ("validation", "invalid"),
    ("missing", "invalid"), ("connection", "no_connection"), ("api", "error_503"),
])
def test_full_call_errors_keep_contract_and_single_journal_row(cloud, films, capsys, kind, outcome):
    data, options = payload("test-1"), {}
    if kind in {"connection", "api"}:
        try:
            import httpx2 as httpx
        except ImportError:
            import httpx
        request = httpx.Request("POST", "https://unit.invalid")
        options["error"] = (openai.APIConnectionError(request=request) if kind == "connection" else
                            openai.APIStatusError("unit error", response=httpx.Response(503, request=request), body=None))
    elif kind == "refusal":
        options["refusal"] = "unit refusal"
    elif kind == "length":
        options["finish"] = "length"
    elif kind == "missing":
        options["missing_parsed"] = True
    else:
        data = {"status": "ok", "reason": "", "picks": [{"film_id": [], "why": "bad"}]}
    client = StubClient(data, **options)
    assert cloud.pick_full(client, "passed-model", "q", films) == (outcome, [])
    text = capsys.readouterr().out
    assert all(film["title"] not in text for film in films)
    assert len(client.calls) == len(rows()) == 1 and rows()[0]["outcome"] == outcome
