"""E-32–E-36: настройка облачного effort, без сети и настоящих результатов."""

import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest

from conftest import StubClient, payload
from test_cloud_plan import Tokenizer, cloud, fingerprint, profile, queries
from test_epic_runner import append_choice


def journal():
    return [json.loads(line) for line in Path("calls.jsonl").read_text().splitlines()]


def test_absent_effort_keeps_legacy_profile_and_exact_request_hash(cloud, kino, films, queries, profile):
    original = deepcopy(profile)
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    assert profile == plan["profile"] == original and "reasoning_effort" not in plan["profile"]
    assert plan["profile_sha256"] == fingerprint(original)
    for item, row in zip(queries, plan["results"]):
        assert row["request_sha256"] == fingerprint({
            "model": profile["model"], "messages": cloud.full_messages(item["query"], films),
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "Selection", "strict": True, "schema": kino.Selection.model_json_schema()}},
            "max_completion_tokens": profile["max_completion_tokens"], "reasoning_effort": "none"})


@pytest.mark.parametrize("effort", ["none", "minimal"])
def test_explicit_profile_effort_is_bound_into_request_and_profile_hash(cloud, kino, films, queries, profile, effort):
    profile = {**profile, "model": "arbitrary-passed-model", "reasoning_effort": effort}
    original = deepcopy(profile)
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    assert plan["profile"] == profile == original
    assert plan["profile_sha256"] == fingerprint(profile)
    for item, row in zip(queries, plan["results"]):
        assert row["request_sha256"] == fingerprint({
            "model": profile["model"], "messages": cloud.full_messages(item["query"], films),
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "Selection", "strict": True, "schema": kino.Selection.model_json_schema()}},
            "max_completion_tokens": profile["max_completion_tokens"], "reasoning_effort": effort})


def test_minimal_changes_identity_without_adding_extra_paid_token_allowance(cloud, films, queries, profile):
    none = cloud.plan_full_catalog(films, queries, profile, Tokenizer(), runs=2)
    minimal = cloud.plan_full_catalog(films, queries, {**profile, "reasoning_effort": "minimal"}, Tokenizer(), runs=2)
    assert none["profile_sha256"] != minimal["profile_sha256"]
    assert all(a["request_sha256"] != b["request_sha256"] for a, b in zip(none["results"], minimal["results"]))
    assert [row["input_tokens_estimate"] for row in none["results"]] == [row["input_tokens_estimate"] for row in minimal["results"]]
    assert none["catalog_tokens"] == minimal["catalog_tokens"]
    assert none["estimated_usd"] == minimal["estimated_usd"]
    assert none["ceiling_usd"] == minimal["ceiling_usd"]
    assert minimal["profile"]["max_completion_tokens"] == profile["max_completion_tokens"]


@pytest.mark.parametrize("effort", [None, True, 0, "", "low", "MINIMAL"])
def test_invalid_profile_effort_fails_before_tokenization(cloud, films, queries, profile, effort):
    tokenizer = Tokenizer()
    with pytest.raises(ValueError):
        cloud.plan_full_catalog(films, queries, {**profile, "reasoning_effort": effort}, tokenizer)
    assert tokenizer.seen == [] and not Path("calls.jsonl").exists()


@pytest.mark.parametrize("effort", ["none", "minimal"])
def test_shared_completion_passes_explicit_effort_and_limit(kino, effort):
    client = StubClient(payload("test-1"))
    messages = [{"role": "user", "content": "arbitrary input"}]
    completion, outcome = kino._complete(client, "passed-model", messages, kino.Selection,
                                          max_completion_tokens=99, reasoning_effort=effort)
    assert outcome is None and completion is not None
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "passed-model" and call["messages"] == messages
    assert call["response_format"] is kino.Selection
    assert call["reasoning_effort"] == effort and call["max_completion_tokens"] == 99


@pytest.mark.parametrize("effort", [None, True, "low"])
def test_shared_completion_rejects_effort_before_sdk(kino, effort):
    client = StubClient(payload("test-1"))
    with pytest.raises(ValueError):
        kino._complete(client, "model", [], kino.Selection, reasoning_effort=effort)
    assert client.calls == [] and not Path("calls.jsonl").exists()


@pytest.mark.parametrize("data,outcome,ids", [
    (payload("test-1"), "ok", ["test-1"]),
    (payload(status="no_match"), "no_match", []),
    (payload("test-1", "foreign"), "invalid", []),
    (payload("test-1", "test-1"), "invalid", []),
])
def test_pick_full_minimal_keeps_contract_and_records_actual_effort(cloud, films, capsys, data, outcome, ids):
    client = StubClient(data)
    client.kino_provider = "openai"
    assert cloud.pick_full(client, "arbitrary-model", "q", films,
                           max_completion_tokens=55, reasoning_effort="minimal") == (outcome, ids)
    assert len(client.calls) == 1 and client.calls[0]["reasoning_effort"] == "minimal"
    assert client.calls[0]["max_completion_tokens"] == 55
    row = journal()[0]
    assert len(journal()) == 1 and row["reasoning_effort"] == "minimal"
    assert row["mode"] == "full_catalog" and row["outcome"] == outcome
    text = capsys.readouterr().out
    if outcome != "ok":
        assert all(film["title"] not in text for film in films)


@pytest.mark.parametrize("options,outcome", [({"refusal": "unit refusal"}, "refusal"), ({"finish": "length"}, "length")])
def test_failed_minimal_call_still_has_effort_in_journal(cloud, films, options, outcome):
    client = StubClient(payload("test-1"), **options)
    assert cloud.pick_full(client, "model", "q", films, reasoning_effort="minimal") == (outcome, [])
    assert len(client.calls) == len(journal()) == 1
    assert journal()[0]["reasoning_effort"] == "minimal" and journal()[0]["outcome"] == outcome


@pytest.mark.parametrize("effort", [None, True, "low"])
def test_invalid_pick_effort_creates_neither_api_call_nor_log(cloud, films, effort):
    client = StubClient(payload("test-1"))
    with pytest.raises(ValueError):
        cloud.pick_full(client, "model", "q", films, reasoning_effort=effort)
    assert client.calls == [] and not Path("calls.jsonl").exists()


def test_run_full_uses_minimal_from_plan_and_preserves_budget(cloud, films, queries, profile, monkeypatch):
    profile = {**profile, "reasoning_effort": "minimal"}
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    original = deepcopy(plan)
    client, calls = object(), []

    def pick(actual_client, model, query, catalog, *, max_completion_tokens=2000, reasoning_effort="none"):
        assert actual_client is client and model == profile["model"] and catalog == films
        calls.append((query, reasoning_effort, max_completion_tokens))
        outcome, ids = ("ok", ["test-1"]) if query == queries[0]["query"] else ("no_match", [])
        append_choice(model, query, [f["id"] for f in films], outcome, mode="full_catalog", provider="openai",
                      reasoning_effort=reasoning_effort, request_id=f"request-{len(calls)}")
        return outcome, ids

    monkeypatch.setattr(cloud, "pick_full", pick)
    report = cloud.run_full(client, profile["model"], films, queries, plan,
                            budget_usd=plan["ceiling_usd"], approved=True)
    assert calls == [(q["query"], "minimal", profile["max_completion_tokens"]) for q in queries]
    assert report["plan"] == plan == original
    assert report["expectations"] == {"passed": 2, "total": 2, "rate": 1.0}
    assert report["api"]["calls"] == len(calls) == 2
    assert Decimal(report["estimated_usage_usd"]) == Decimal("0.000072")


def test_effort_tampering_with_rehashed_profile_fails_before_api(cloud, films, queries, profile, monkeypatch):
    plan = cloud.plan_full_catalog(films, queries, {**profile, "reasoning_effort": "minimal"}, Tokenizer())
    plan["profile"]["reasoning_effort"] = "none"
    plan["profile_sha256"] = fingerprint(plan["profile"])

    def forbidden(*args, **kwargs):
        pytest.fail("Изменённый effort дошёл до API")

    monkeypatch.setattr(cloud, "pick_full", forbidden)
    with pytest.raises(ValueError):
        cloud.run_full(object(), profile["model"], films, queries, plan,
                       budget_usd=plan["ceiling_usd"], approved=True)
    assert not Path("calls.jsonl").exists()


@pytest.mark.parametrize("logged", [None, "none", True])
def test_minimal_trace_requires_matching_explicit_effort(cloud, films, queries, profile, monkeypatch, logged):
    plan = cloud.plan_full_catalog(films, queries, {**profile, "reasoning_effort": "minimal"}, Tokenizer())

    def pick(client, model, query, catalog, **kwargs):
        fields = {} if logged is None else {"reasoning_effort": logged}
        append_choice(model, query, [f["id"] for f in films], mode="full_catalog", provider="openai", **fields)
        return "ok", ["test-1"]

    monkeypatch.setattr(cloud, "pick_full", pick)
    with pytest.raises(ValueError):
        cloud.run_full(object(), profile["model"], films, queries, plan,
                       budget_usd=plan["ceiling_usd"], approved=True)


def test_none_stays_compatible_with_old_pick_signature_and_journal(cloud, films, profile, monkeypatch):
    queries = [{"query": "q", "expect": {"must": ["test-1"]}}]
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())

    def legacy_pick(client, model, query, catalog, *, max_completion_tokens=2000):
        append_choice(model, query, [f["id"] for f in films], mode="full_catalog", provider="openai")
        return "ok", ["test-1"]

    monkeypatch.setattr(cloud, "pick_full", legacy_pick)
    report = cloud.run_full(object(), profile["model"], films, queries, plan,
                            budget_usd=plan["ceiling_usd"], approved=True)
    assert report["expectations"]["passed"] == 1


def test_minimal_cloud_call_does_not_change_later_local_calls(cloud, kino, films):
    remote = StubClient(payload("test-1"))
    cloud.pick_full(remote, "remote-model", "q", films, reasoning_effort="minimal")
    local = StubClient(payload("test-1"))
    assert kino.pick(local, "arbitrary-local-model", "q", films) == ("ok", ["test-1"])
    assert len(local.calls) == 2
    assert all(call["reasoning_effort"] == "none" for call in local.calls)
    assert journal()[0]["reasoning_effort"] == "minimal"
    assert all("reasoning_effort" not in row for row in journal()[1:])
