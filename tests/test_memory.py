"""C-25: год и минуты по памяти, без утечки эталонных значений в запрос."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import StubClient


@pytest.fixture
def memory():
    return importlib.import_module("memory")


@pytest.fixture
def ten_films(films):
    return [{**films[0], "id": f"memory-{i}", "title": f"Вымышленный фильм {i}",
             "year": 1970 + i, "minutes": 93 + i} for i in range(10)]


def predictions(films):
    return [{"film_id": f["id"], "year": f["year"], "minutes": f["minutes"]}
            for f in films]


def test_exact_match_is_a_valid_experiment(memory, ten_films):
    result = memory.compare(ten_films, predictions(ten_films))
    assert result["mismatched_films"] == result["mismatched_fields"] == 0
    assert result["unknown_fields"] == 0
    assert len(result["comparisons"]) == 10


def test_counts_field_and_film_mismatches_separately(memory, ten_films):
    response = predictions(ten_films)
    response[0]["year"] += 1
    response[0]["minutes"] += 2
    response[1]["minutes"] -= 1
    result = memory.compare(ten_films, response)
    assert result["mismatched_films"] == 2
    assert result["mismatched_fields"] == 3
    first = result["comparisons"][0]
    assert first["film_id"] == ten_films[0]["id"]
    assert first["expected"] == {"year": 1970, "minutes": 93}
    assert first["reported"] == {"year": 1971, "minutes": 95}


def test_unknown_values_are_not_mismatches(memory, ten_films):
    response = predictions(ten_films)
    response[0].update(year=None, minutes=None)
    result = memory.compare(ten_films, response)
    assert result["unknown_fields"] == 2
    assert result["mismatched_fields"] == result["mismatched_films"] == 0


@pytest.mark.parametrize("problem", ["foreign", "duplicate", "missing"])
def test_wrong_id_set_cannot_produce_accuracy(memory, ten_films, problem):
    response = predictions(ten_films)
    if problem == "foreign":
        response[0]["film_id"] = "unknown"
    elif problem == "duplicate":
        response[0]["film_id"] = response[1]["film_id"]
    else:
        response.pop()
    with pytest.raises(ValueError):
        memory.compare(ten_films, response)


def test_request_has_only_ten_titles_and_ids_and_response_is_saved(memory, ten_films):
    response = predictions(ten_films)
    client = StubClient({"memories": response})
    extra = {**ten_films[0], "id": "not-selected", "title": "Не отправлять"}
    report = memory.run_experiment(client, "chosen-memory-model", ten_films + [extra])
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "chosen-memory-model"
    assert call["reasoning_effort"] == "none"
    request = json.loads(next(m["content"] for m in call["messages"] if m["role"] == "user"))
    assert request == [{"id": f["id"], "title": f["title"]} for f in ten_films]
    assert report["outcome"] == "ok"
    assert report["model"] == "chosen-memory-model"
    assert report["response"] == response
    assert report["comparison"]["mismatched_fields"] == 0
    row = json.loads(Path("calls.jsonl").read_text(encoding="utf-8"))
    assert row["step"] == "memory" and row["model"] == "chosen-memory-model"
    assert row["usage"]["total_tokens"] == 150
    assert json.loads(row["request"]) == request


@pytest.mark.parametrize("kind,outcome", [
    ("refusal", "refusal"), ("length", "length"),
    ("validation", "invalid"), ("foreign", "invalid"),
])
def test_failed_response_has_no_comparison(memory, ten_films, kind, outcome):
    data = {"memories": predictions(ten_films)}
    options = {}
    if kind == "refusal":
        options["refusal"] = "Отказ"
    elif kind == "length":
        options["finish"] = "length"
    elif kind == "validation":
        data = {"unexpected": []}
    else:
        data["memories"][0]["film_id"] = "foreign"
    report = memory.run_experiment(StubClient(data, **options), "model", ten_films)
    assert report["outcome"] == outcome
    assert report["comparison"] is None
    assert json.loads(Path("calls.jsonl").read_text())["outcome"] == outcome


def test_connection_error_is_recorded(memory, ten_films):
    from openai import APIConnectionError
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    error = APIConnectionError(request=httpx.Request("POST", "http://unit.invalid"))
    report = memory.run_experiment(StubClient(error=error), "model", ten_films)
    assert report["outcome"] == "no_connection"
    assert report["comparison"] is None
    assert json.loads(Path("calls.jsonl").read_text())["outcome"] == "no_connection"


def test_fewer_than_ten_films_is_rejected_without_api(memory, films):
    client = StubClient()
    with pytest.raises(ValueError):
        memory.run_experiment(client, "model", films)
    assert client.calls == []
    assert not Path("calls.jsonl").exists()


def test_cli_saves_report_and_closes_client(memory, ten_films, tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "ROOT", tmp_path)
    (tmp_path / "films.json").write_text(json.dumps(ten_films), encoding="utf-8")
    client = StubClient({"memories": predictions(ten_films)})
    closed = []
    client.close = lambda: closed.append(True)
    monkeypatch.setattr(memory, "load_settings", lambda path: SimpleNamespace(model="local-unit"))
    monkeypatch.setattr(memory, "create_client", lambda settings: client)
    report_path = tmp_path / "memory.json"
    assert memory.main(["--report", str(report_path)]) == 0
    saved = json.loads(report_path.read_text())
    assert saved["model"] == "local-unit"
    assert saved["comparison"]["mismatched_fields"] == 0
    assert closed == [True]
