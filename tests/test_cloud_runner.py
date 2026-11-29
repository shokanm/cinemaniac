"""E-30: расход разрешён лишь для совпадающего плана; API — заглушка."""

import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest

from test_cloud_plan import Tokenizer, cloud, profile, queries
from test_epic_runner import append_choice


def test_full_runner_repeats_once_per_case_and_reads_only_matching_new_rows(cloud, films, queries, profile,
                                                                          monkeypatch, capsys):
    client, calls = object(), []
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer(), runs=2)
    append_choice(profile["model"], "old", [f["id"] for f in films], "invalid",
                  mode="full_catalog", provider="openai", rejected=["old-foreign"])

    def pick(actual_client, model, query, catalog, *, max_completion_tokens=2000):
        assert actual_client is client and model == profile["model"] and catalog == films
        assert max_completion_tokens == profile["max_completion_tokens"]
        calls.append(query)
        outcome, ids = ("ok", ["test-1"]) if query == queries[0]["query"] else ("no_match", [])
        append_choice(model, query, [f["id"] for f in films], outcome,
                      request_id=f"full-{len(calls)}", mode="full_catalog", provider="openai")
        append_choice("another-model", query, [], "invalid", mode="full_catalog", rejected=["noise"])
        append_choice(model, query, [], "invalid", rejected=["noise"])
        print(films[0]["title"])
        return outcome, ids

    monkeypatch.setattr(cloud, "pick_full", pick)
    report = cloud.run_full(client, profile["model"], films, queries, plan,
                            budget_usd=plan["ceiling_usd"], approved=True, runs=2)
    assert calls == [q["query"] for q in queries]*2
    assert report["mode"] == "full_catalog" and report["model"] == profile["model"]
    assert (report["runs"], report["cases"], report["total"]) == (2, 2, 4)
    assert report["expectations"] == {"passed": 4, "total": 4, "rate": 1.0}
    assert report["outcomes"] == {"ok": 2, "no_match": 2} and report["errors"] == 0
    assert report.get("retrieval") is None and report["rejected_ids"] == 0
    assert report["api"]["calls"] == report["api"]["requests"] == 4
    assert report["api"]["tokens"]["total_tokens"] == {"known_total": 48, "unknown_calls": 0}
    assert report["api"]["usd"] == {"known_total": 0, "unknown_calls": 4}
    assert Decimal(report["estimated_usage_usd"]) == Decimal("0.000144")
    assert report["plan"] == plan and report["seconds"] >= 0
    assert all(row["passed"] is True and row["seconds"] >= 0 for row in report["results"])
    assert len(Path("calls.jsonl").read_text().splitlines()) == 13
    assert films[0]["title"] not in capsys.readouterr().out
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("change", ["approval", "budget", "catalog", "query", "expect", "model", "runs", "limit", "context", "price", "ceiling"])
def test_changed_or_unapproved_plan_never_reaches_pick(cloud, films, queries, profile, monkeypatch, change):
    films, queries = deepcopy(films), deepcopy(queries)
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    model, runs, approved, budget = profile["model"], 1, True, plan["ceiling_usd"]
    if change == "approval":
        approved = False
    elif change == "budget":
        budget = plan["estimated_usd"]
    elif change == "catalog":
        films[0]["description"] += " Изменение."
    elif change == "query":
        queries[0]["query"] += " Изменение."
    elif change == "expect":
        queries[0]["expect"] = {"must": ["test-2"]}
    elif change == "model":
        model = "changed-cloud-model"
    elif change == "runs":
        runs = 2
    elif change == "limit":
        plan["profile"]["max_completion_tokens"] += 1
    elif change == "context":
        plan["profile"]["context_window"] = 1
    elif change == "price":
        plan["profile"]["input_usd_per_million"] = "500"
    else:
        plan["ceiling_usd"] = "0"

    def forbidden(*args, **kwargs):
        pytest.fail("Вызов до проверки согласования, входов, контекста и бюджета")

    monkeypatch.setattr(cloud, "pick_full", forbidden)
    with pytest.raises((ValueError, PermissionError)):
        cloud.run_full(object(), model, films, queries, plan, budget_usd=budget, approved=approved, runs=runs)
    assert not Path("calls.jsonl").exists()


def test_api_failure_continues_without_retry_and_missing_usage_keeps_cost_unknown(cloud, films, queries, profile, monkeypatch):
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    seen = []

    def pick(client, model, query, catalog, **kwargs):
        seen.append(query)
        append_choice(model, query, [f["id"] for f in films], "no_connection",
                      mode="full_catalog", provider="openai", usage=None,
                      request_id=f"request-{len(seen)}")
        return "no_connection", []

    monkeypatch.setattr(cloud, "pick_full", pick)
    report = cloud.run_full(object(), profile["model"], films, queries, plan,
                            budget_usd=plan["ceiling_usd"], approved=True)
    assert seen == [q["query"] for q in queries]
    assert report["errors"] == 2 and report["expectations"]["passed"] == 0
    assert report["api"]["tokens"]["total_tokens"]["unknown_calls"] == 2
    assert report["api"]["usd"]["unknown_calls"] == 2 and report["estimated_usage_usd"] is None


@pytest.mark.parametrize("kind", ["missing", "duplicate", "broken", "subset", "wrong_query", "outcome"])
def test_full_trace_errors_do_not_fabricate_metrics(cloud, films, queries, profile, monkeypatch, kind):
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())

    def pick(client, model, query, catalog, **kwargs):
        ids = [f["id"] for f in catalog]
        if kind == "broken":
            Path("calls.jsonl").write_text("broken JSON\n")
        elif kind != "missing":
            append_choice(model, "wrong" if kind == "wrong_query" else query,
                          ids[:-1] if kind == "subset" else ids,
                          "no_match" if kind == "outcome" else "ok", mode="full_catalog", provider="openai")
            if kind == "duplicate":
                append_choice(model, query, ids, mode="full_catalog", provider="openai")
        return "ok", ["test-1"]

    monkeypatch.setattr(cloud, "pick_full", pick)
    with pytest.raises(ValueError):
        cloud.run_full(object(), profile["model"], films, queries, plan,
                       budget_usd=plan["ceiling_usd"], approved=True)


def test_full_runner_has_no_thirty_record_limit_and_counts_only_foreign_rejections(cloud, films, profile, monkeypatch):
    films = films + [{**films[0], "id": f"extra-{n}"} for n in range(35)]
    queries = [{"query": "q", "expect": {"must": [films[-1]["id"]]}}]
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())

    def pick(client, model, query, catalog, **kwargs):
        append_choice(model, query, [f["id"] for f in catalog], "invalid", mode="full_catalog",
                      provider="openai", rejected=["foreign", "test-1"])
        return "invalid", []

    monkeypatch.setattr(cloud, "pick_full", pick)
    report = cloud.run_full(object(), profile["model"], films, queries, plan,
                            budget_usd=plan["ceiling_usd"], approved=True)
    assert report["rejected_ids"] == 1 and report["errors"] == 1
    assert report["api"]["calls"] == 1 and report["expectations"]["passed"] == 0
