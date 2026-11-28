"""E-09/E-10: один вызов выбора, граница кандидатов и атомарная печать."""

import json
from copy import deepcopy
from pathlib import Path

import openai
import pytest

from conftest import StubClient, payload


@pytest.fixture
def candidate_stub(kino, monkeypatch):
    assert callable(getattr(kino, "pick_big", None)), "E-09: требуется pick_big"
    assert callable(getattr(kino, "candidates", None)), "E-08: требуется candidates"
    calls = []

    def select(query, films, k=30):
        calls.append((query, deepcopy(films), k))
        return [film["id"] for film in films[:2]]

    monkeypatch.setattr(kino, "candidates", select)
    return calls


def journal():
    return [json.loads(line) for line in Path("calls.jsonl").read_text().splitlines()]


def test_pick_big_passes_only_candidates_and_prints_catalog_facts(kino, films, candidate_stub, capsys):
    original = deepcopy(films)
    client = StubClient(payload(films[0]["id"]))
    client.kino_provider = "ollama"
    query = "Сложный запрос на русском: отбасы, без ужасов"
    assert kino.pick_big(client, "arbitrary-epic-model", query, films) == ("ok", [films[0]["id"]])
    assert candidate_stub == [(query, original, 30)]
    assert films == original
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "arbitrary-epic-model"
    assert call["reasoning_effort"] == "none"
    assert "picks" in call["response_format"].model_fields
    prompt = "\n".join(m["content"] for m in call["messages"])
    assert f"<каталог>{json.dumps(films[:2], ensure_ascii=False)}</каталог>" in prompt
    assert f"<запрос>{query}</запрос>" in prompt
    assert films[2]["title"] not in prompt and films[3]["title"] not in prompt
    assert "данные" in prompt.lower() and "Пример" in prompt
    output = capsys.readouterr().out
    for value in (films[0]["title"], str(films[0]["year"]), str(films[0]["minutes"]),
                  films[0]["description"], f"Причина для {films[0]['id']}"):
        assert value in output
    rows = journal()
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "arbitrary-epic-model"
    assert row["step"] == "choice" and row["mode"] == "candidates"
    assert row["outcome"] == "ok" and row["request_id"]
    assert row["usage"]["total_tokens"] == 150 and row["usd"] == 0.0
    ids = json.loads(row["request"].split("<каталог>")[1].split("</каталог>")[0])
    assert ids == [f["id"] for f in films[:2]]
    assert query in row["request"]


@pytest.mark.parametrize("known_but_outside", [False, True])
def test_id_must_belong_to_candidates_not_just_big_catalog(kino, films, candidate_stub, capsys,
                                                          known_but_outside):
    bad = films[2]["id"] if known_but_outside else "foreign-epic-id"
    client = StubClient(payload(films[0]["id"], bad))
    assert kino.pick_big(client, "model", "query", films) == ("invalid", [])
    output = capsys.readouterr().out
    assert all(f["title"] not in output for f in films)
    row = journal()[0]
    assert row["rejected"] == ([] if known_but_outside else [bad])
    if known_but_outside:
        assert row["outside_candidates"] == [bad]


@pytest.mark.parametrize("data", [
    payload("test-1", "test-1"), payload("test-1", "test-2", "test-3", "test-4"),
    payload(), payload("test-1", status="no_match"),
])
def test_invalid_selection_has_no_partial_output(kino, films, candidate_stub, capsys, monkeypatch, data):
    monkeypatch.setattr(kino, "candidates", lambda query, catalog, k=30: [f["id"] for f in catalog])
    client = StubClient(data)
    assert kino.pick_big(client, "model", "query", films) == ("invalid", [])
    output = capsys.readouterr().out
    assert all(f["title"] not in output for f in films)
    assert journal()[0]["outcome"] == "invalid"


def test_no_match_with_empty_candidates_still_makes_one_real_choice(kino, films, candidate_stub, monkeypatch):
    monkeypatch.setattr(kino, "candidates", lambda query, catalog, k=30: [])
    client = StubClient(payload(status="no_match"))
    assert kino.pick_big(client, "model", "query", films) == ("no_match", [])
    assert len(client.calls) == 1
    assert any("<каталог>[]</каталог>" in m["content"] for m in client.calls[0]["messages"])
    assert len(journal()) == 1


@pytest.mark.parametrize("kind,outcome", [
    ("refusal", "refusal"), ("length", "length"), ("missing", "invalid"),
    ("validation", "invalid"), ("connection", "no_connection"), ("api", "error_503"),
])
def test_choice_errors_keep_contract_and_single_log(kino, films, candidate_stub, capsys, kind, outcome):
    options = {}
    data = payload("test-1")
    if kind in {"connection", "api"}:
        try:
            import httpx2 as httpx
        except ImportError:
            import httpx
        request = httpx.Request("POST", "http://unit.invalid")
        options["error"] = (openai.APIConnectionError(request=request) if kind == "connection" else
                            openai.APIStatusError("unit error", response=httpx.Response(503, request=request), body=None))
    elif kind == "refusal":
        options["refusal"] = "Тестовый отказ"
    elif kind == "length":
        options["finish"] = "length"
    elif kind == "missing":
        options["missing_parsed"] = True
    else:
        data = {"status": "ok", "reason": "", "picks": [{"film_id": [], "why": "bad"}]}
    client = StubClient(data, **options)
    assert kino.pick_big(client, "model", "query", films) == (outcome, [])
    output = capsys.readouterr().out
    assert all(f["title"] not in output for f in films)
    assert len(client.calls) == 1
    assert len(journal()) == 1 and journal()[0]["outcome"] == outcome


def test_unavailable_local_retrieval_makes_no_fake_api_call(kino, films, candidate_stub, monkeypatch, capsys):
    def unavailable(*args, **kwargs):
        raise RuntimeError("Локальный индекс не подготовлен")

    monkeypatch.setattr(kino, "candidates", unavailable)
    client = StubClient(payload("test-1"))
    assert kino.pick_big(client, "model", "query", films) == ("invalid", [])
    assert client.calls == []
    assert not Path("calls.jsonl").exists()
    assert capsys.readouterr().out.strip()
