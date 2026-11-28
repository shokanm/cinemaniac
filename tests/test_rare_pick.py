"""Rare R-06, R-08–R-10: настоящий контракт pick, два ответа-заглушки."""

import json
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

from conftest import StubClient, payload
from test_rare_filters import catalog  # noqa: F401 общая вымышленная фикстура


class RareClient:
    def __init__(self, filters=None, picks=None, *, filter_options=None, choice_options=None):
        self.filters = StubClient(filter_data=filters, **(filter_options or {}))
        self.choice = StubClient(picks if picks is not None else payload("test-1"),
                                 **(choice_options or {}))
        self.calls = []
        self.kino_provider = "ollama"
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if "max_minutes" in kwargs["response_format"].model_fields:
            return self.filters.parse(**kwargs)
        return self.choice.parse(**kwargs)


def rows():
    return [json.loads(line) for line in Path("calls.jsonl").read_text().splitlines()]


def test_pick_extracts_filters_then_sends_only_candidates(kino, catalog):
    client = RareClient({"max_minutes": 100}, payload("test-1", "test-4"))
    query = "Семейное кино до ста минут, но не ужасы"
    assert kino.pick(client, "arbitrary-rare-model", query, catalog) == ("ok", ["test-1", "test-4"])
    assert len(client.calls) == 2
    first, second = client.calls
    assert issubclass(first["response_format"], kino.Filters)
    assert "picks" in second["response_format"].model_fields
    for call in client.calls:
        assert call["model"] == "arbitrary-rare-model"
        assert call["reasoning_effort"] == "none"
    prompt = "\n".join(m["content"] for m in first["messages"])
    assert f"<запрос>{query}</запрос>" in prompt
    assert "данные" in prompt.lower() and "Пример" in prompt
    for field in ("genres", "languages"):
        for value in {value for film in catalog for value in film[field]}:
            assert value in prompt
    selection_prompt = "\n".join(m["content"] for m in second["messages"])
    candidates = [catalog[0], catalog[3]]
    assert f"<каталог>{json.dumps(candidates, ensure_ascii=False)}</каталог>" in selection_prompt
    assert all(f["title"] not in selection_prompt for f in catalog if f not in candidates)
    journal = rows()
    assert [r["step"] for r in journal] == ["filters", "choice"]
    assert journal[0]["request_id"] == journal[1]["request_id"]
    assert isinstance(journal[0]["request_id"], str) and journal[0]["request_id"]
    assert journal[0]["filters"]["max_minutes"] == 100
    assert journal[1]["filters"]["max_minutes"] == 100
    for row in journal:
        assert row["model"] == "arbitrary-rare-model"
        assert row["usage"]["total_tokens"] == 150
        assert row["usd"] == 0.0


def test_empty_candidates_are_sent_as_empty_catalog(kino, catalog):
    client = RareClient({"max_minutes": 1}, payload(status="no_match"))
    assert kino.pick(client, "model", "До минуты", catalog) == ("no_match", [])
    assert len(client.calls) == 2
    prompt = "\n".join(m["content"] for m in client.calls[-1]["messages"])
    assert "<каталог>[]</каталог>" in prompt
    assert len(rows()) == 2


def test_known_id_outside_filters_is_not_a_foreign_id(kino, catalog, capsys):
    client = RareClient({"max_minutes": 100}, payload("test-1", "test-3"))
    assert kino.pick(client, "model", "До ста минут", catalog) == ("invalid", [])
    output = capsys.readouterr().out
    assert all(f["title"] not in output for f in catalog)
    last = rows()[-1]
    assert last["violations"] == ["test-3"]
    assert last["rejected"] == []


def allowed_items(schema, field):
    """Значения, которые реально уйдут серверу в JSON Schema."""
    document = schema.model_json_schema()
    array = next(part for part in document["properties"][field]["anyOf"]
                 if part.get("type") == "array")
    item = array["items"]
    if "$ref" in item:
        item = document["$defs"][item["$ref"].split("/")[-1]]
    if "enum" in item:
        return set(item["enum"])
    if "const" in item:
        return {item["const"]}
    return None


@pytest.mark.parametrize("field,catalog_field", [
    ("languages", "languages"), ("must_genres", "genres"), ("exclude_genres", "genres"),
])
def test_outgoing_schema_restricts_words_to_catalog(kino, catalog, field, catalog_field):
    from pydantic import ValidationError

    client = RareClient()
    assert kino.pick(client, "model", "кино", catalog)[0] == "ok"
    schema = client.calls[0]["response_format"]
    expected = {value for film in catalog for value in film[catalog_field]}
    assert allowed_items(schema, field) == expected
    assert all(value is None for value in schema().model_dump().values())
    with pytest.raises(ValidationError):
        schema.model_validate({field: ["слово вне словаря"]})


def test_schema_vocabulary_depends_on_each_passed_catalog(kino, catalog):
    first = RareClient()
    kino.pick(first, "model", "кино", catalog)
    other = [{**film, "languages": ["другой язык"], "genres": ["другой жанр"]}
             for film in catalog]
    second = RareClient()
    kino.pick(second, "model", "кино", other)
    original_schema = first.calls[0]["response_format"]
    other_schema = second.calls[0]["response_format"]
    assert allowed_items(other_schema, "languages") == {"другой язык"}
    assert allowed_items(other_schema, "must_genres") == {"другой жанр"}
    assert allowed_items(original_schema, "languages") == {
        value for film in catalog for value in film["languages"]}


def test_empty_catalog_schema_cannot_invent_words(kino):
    from pydantic import ValidationError

    client = RareClient(picks=payload(status="no_match"))
    assert kino.pick(client, "model", "кино", []) == ("no_match", [])
    schema = client.calls[0]["response_format"]
    assert schema.model_validate({"languages": [], "must_genres": []})
    with pytest.raises(ValidationError):
        schema.model_validate({"languages": ["несуществующий язык"]})


def test_foreign_and_constraint_violating_ids_are_distinguished(kino, catalog, capsys):
    client = RareClient({"max_minutes": 100}, payload("test-1", "test-3", "alien"))
    assert kino.pick(client, "model", "До ста минут", catalog) == ("invalid", [])
    output = capsys.readouterr().out
    assert all(f["title"] not in output for f in catalog)
    assert rows()[-1]["rejected"] == ["alien"]
    assert rows()[-1]["violations"] == ["test-3"]


@pytest.mark.parametrize("filters", [
    {"languages": ["kazakh"]}, {"max_minutes": -1},
    {"year_from": 2020, "year_to": 1990},
])
def test_bad_filters_do_not_trigger_selection(kino, catalog, filters):
    client = RareClient(filters, payload("test-1"))
    assert kino.pick(client, "model", "кино", catalog) == ("invalid", [])
    assert len(client.calls) == len(rows()) == 1
    assert rows()[0]["step"] == "filters"


@pytest.mark.parametrize("stage", ["filters", "choice"])
@pytest.mark.parametrize("kind,outcome", [
    ("refusal", "refusal"), ("length", "length"),
    ("missing_parsed", "invalid"), ("connection", "no_connection"), ("status", "error_503"),
])
def test_errors_at_either_stage_do_not_print_films(kino, catalog, capsys, stage, kind, outcome):
    if kind in {"connection", "status"}:
        try:
            import httpx2 as httpx
        except ImportError:
            import httpx
        request = httpx.Request("POST", "http://unit.invalid")
        error = (openai.APIConnectionError(request=request) if kind == "connection" else
                 openai.APIStatusError("unit error", response=httpx.Response(503, request=request), body=None))
        options = {"error": error}
    else:
        options = {"refusal": "Отказ"} if kind == "refusal" else (
            {"finish": "length"} if kind == "length" else {"missing_parsed": True})
    client = RareClient(filter_options=options if stage == "filters" else None,
                        choice_options=options if stage == "choice" else None)
    assert kino.pick(client, "model", "кино", catalog) == (outcome, [])
    expected_calls = 1 if stage == "filters" else 2
    assert len(client.calls) == len(rows()) == expected_calls
    assert rows()[-1]["step"] == stage
    output = capsys.readouterr().out
    assert all(f["title"] not in output for f in catalog)
