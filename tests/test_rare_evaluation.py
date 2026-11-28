"""Rare R-11–R-12: запросы и API-вызовы считаются раздельно."""

import json
from pathlib import Path


def entry(step, **fields):
    return {"model": "unit-model", "request": "unit-query", "outcome": "ok",
            "step": step, **fields}


def test_summary_counts_requests_across_two_steps_and_legacy_calls():
    from show import summarize

    rows = [entry("choice"), entry("filters", request_id="q1"),
            entry("choice", request_id="q1"),
            entry("filters", request_id="q2", outcome="no_connection"), entry("memory")]
    summary = summarize(rows)
    assert summary["calls"] == 5
    assert summary["requests"] == 3
    assert summary["steps"] == {"filters": 2, "choice": 2, "memory": 1}


def test_evaluation_counts_constraints_separately_from_foreign_ids(films, monkeypatch):
    import check

    def fake_pick(client, model, query, catalog):
        rows = [entry("filters", request_id=query),
                entry("choice", request_id=query, outcome="invalid",
                      rejected=["alien"], violations=["test-2"])]
        with Path("calls.jsonl").open("a", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")
        return "invalid", []

    monkeypatch.setattr(check, "pick", fake_pick)
    report = check.run_suite(object(), "unit-model", films,
                             [{"query": "q", "expect": {"must": ["test-1"]}}], runs=2)
    assert report["total"] == 2
    assert report["constraint_violations"] == 2
    assert report["rejected_ids"] == 2
    assert report["expectations"]["total"] == 2


def test_rare_query_set_has_thirty_labelled_cases():
    from check import load_queries
    from kino import load_films

    root = Path(__file__).resolve().parents[1]
    cases = load_queries(root / "queries.json", load_films(root / "films.json"))
    baseline = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
    assert cases[:18] == [{"query": row["query"], "expect": row["expect"]}
                         for row in baseline["results"]]
    assert len(cases) >= 30
    assert all(case.get("expect") for case in cases)
