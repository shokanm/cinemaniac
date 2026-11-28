"""SPEC C-33–C-37: качество подбора отдельно от успешности API."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def evaluation():
    return importlib.import_module("check")


@pytest.mark.parametrize("outcome,ids,expect,passed", [
    ("ok", ["a"], {"must": ["a", "b"]}, True),
    ("ok", ["b"], {"must": ["a", "b"]}, True),
    ("ok", ["c"], {"must": ["a", "b"]}, False),
    ("ok", ["a", "x"], {"must": ["a"], "forbid": ["x"]}, False),
    ("ok", ["a"], {"forbid": ["x"]}, True),
    ("ok", [], {"forbid": ["x"]}, False),
    ("no_match", [], {"no_match": True}, True),
    ("no_match", ["a"], {"no_match": True}, False),
    ("ok", ["a"], {"no_match": True}, False),
    ("no_match", [], {"must": ["a"]}, False),
    ("invalid", [], {"no_match": True}, False),
    ("no_connection", [], {"no_match": True}, False),
    ("error_503", [], {"forbid": ["x"]}, False),
    ("refusal", [], {"must": ["a"]}, False),
    ("ok", ["a"], None, None),
    ("ok", ["a"], {}, None),
])
def test_evaluate_expectation(evaluation, outcome, ids, expect, passed):
    assert evaluation.evaluate(outcome, ids, expect) is passed


def test_load_queries_allows_unlabelled_cases(evaluation, films, tmp_path):
    cases = [{"query": "без ожидания"},
             {"query": "с ожиданием", "expect": {"must": ["test-1"]}}]
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(cases), encoding="utf-8")
    assert evaluation.load_queries(path, films) == cases


@pytest.mark.parametrize("cases", [
    [], {}, [{"query": "   "}], [{"query": 12}],
    [{"query": "одинаковый"}, {"query": "одинаковый"}],
    [{"query": "q", "expect": {"must": ["unknown"]}}],
    [{"query": "q", "expect": {"must": ["test-1"], "forbid": ["test-1"]}}],
    [{"query": "q", "expect": {"must": ["test-1", "test-1"]}}],
    [{"query": "q", "expect": {"must": "test-1"}}],
    [{"query": "q", "expect": {"must": [1]}}],
    [{"query": "q", "expect": {"no_match": "true"}}],
    [{"query": "q", "expect": {"no_match": True, "must": ["test-1"]}}],
    [{"query": "q", "expect": {"typo": True}}],
])
def test_bad_queries_rejected_before_api(evaluation, films, tmp_path, cases):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(cases), encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.load_queries(path, films)


@pytest.mark.parametrize("content", [None, "{broken"])
def test_missing_or_broken_query_file(evaluation, films, tmp_path, content):
    path = tmp_path / "queries.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.load_queries(path, films)


def test_run_suite_uses_arguments_and_only_new_rejections(evaluation, films, monkeypatch):
    path = Path("calls.jsonl")
    old = {"model": "old", "request": "old", "outcome": "invalid", "rejected": ["old-id"]}
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    queries = [{"query": "good", "expect": {"must": ["test-1"]}},
               {"query": "none", "expect": {"no_match": True}},
               {"query": "alien", "expect": {"must": ["test-2"]}},
               {"query": "duplicate", "expect": {"must": ["test-2"]}},
               {"query": "network", "expect": {"no_match": True}}]
    answers = {"good": ("ok", ["test-1"]), "none": ("no_match", []),
               "alien": ("invalid", []), "duplicate": ("invalid", []),
               "network": ("no_connection", [])}
    client = object()
    received = []

    def fake_pick(actual_client, model, query, actual_films):
        assert actual_client is client and actual_films is films
        assert model == "arbitrary-eval-model"
        received.append(query)
        outcome, ids = answers[query]
        row = {"model": model, "request": query, "outcome": outcome,
               "rejected": ["alien-1", "alien-2"] if query == "alien" else []}
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
        return outcome, ids

    monkeypatch.setattr(evaluation, "pick", fake_pick)
    report = evaluation.run_suite(client, "arbitrary-eval-model", films, queries, runs=2)
    assert report["model"] == "arbitrary-eval-model"
    assert report["total"] == 10
    assert report["outcomes"] == {"ok": 2, "no_match": 2, "invalid": 4, "no_connection": 2}
    assert report["rejected_ids"] == 4  # старые ID и повторы не прибавляются
    assert report["expectations"] == {"passed": 4, "total": 10, "rate": pytest.approx(0.4)}
    assert len(received) == 10
    assert all(received.count(q["query"]) == 2 for q in queries)
    assert len(path.read_text().splitlines()) == 11  # run_suite не дублирует журнал
    assert len(report["results"]) == 10
    for q in queries:
        entries = [r for r in report["results"] if r["query"] == q["query"]]
        assert {r["run"] for r in entries} == {1, 2}
        for row in entries:
            assert (row["outcome"], row["ids"]) == answers[q["query"]]
            assert row["passed"] is (q["query"] in {"good", "none"})
    json.dumps(report)


def test_no_expectations_have_no_quality_percentage(evaluation, films, monkeypatch):
    monkeypatch.setattr(evaluation, "pick", lambda *args: ("ok", ["test-1"]))
    report = evaluation.run_suite(object(), "model", films, [{"query": "q"}])
    assert report["expectations"] == {"passed": 0, "total": 0, "rate": None}
    assert report["results"][0]["passed"] is None


@pytest.mark.parametrize("runs", [0, -1, True, 1.5])
def test_invalid_repeat_count_does_not_call_pick(evaluation, films, monkeypatch, runs):
    def forbidden(*args):
        pytest.fail("Некорректное число повторов вызвало pick")

    monkeypatch.setattr(evaluation, "pick", forbidden)
    with pytest.raises(ValueError):
        evaluation.run_suite(object(), "model", films, [{"query": "q"}], runs=runs)


@pytest.mark.parametrize("outcome,ids,exit_code", [
    ("ok", ["test-1"], 0), ("ok", ["test-2"], 1), ("no_connection", [], 1),
])
def test_check_cli_saves_report_and_closes_client(evaluation, films, tmp_path, monkeypatch,
                                                 capsys, outcome, ids, exit_code):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    (tmp_path / "films.json").write_text(json.dumps(films), encoding="utf-8")
    (tmp_path / "queries.json").write_text(json.dumps([
        {"query": "first", "expect": {"must": ["test-1"]}},
        {"query": "second", "expect": {"must": ["test-1"]}},
    ]), encoding="utf-8")
    closed = []
    monkeypatch.setattr(evaluation, "load_settings", lambda path: SimpleNamespace(model="cli-model"))
    monkeypatch.setattr(evaluation, "create_client",
                        lambda settings: SimpleNamespace(close=lambda: closed.append(True)))
    calls = []

    def fake_pick(client, model, query, actual_films):
        calls.append(query)
        assert actual_films == films and model == "cli-model"
        return outcome, ids

    monkeypatch.setattr(evaluation, "pick", fake_pick)
    report_path = tmp_path / "custom-report.json"
    assert evaluation.main(["--runs", "2", "--report", str(report_path)]) == exit_code
    saved = json.loads(report_path.read_text())
    assert saved["total"] == 4
    assert saved["model"] == "cli-model"
    assert saved["outcomes"] == {outcome: 4}
    assert calls.count("first") == calls.count("second") == 2
    assert closed == [True]
    output = capsys.readouterr().out.lower()
    assert outcome in output
    assert "отклон" in output and "ожидан" in output


def test_check_cli_bad_input_does_not_create_client(evaluation, tmp_path, capsys):
    assert evaluation.main(["--queries", str(tmp_path / "missing.json")]) == 2
    output = capsys.readouterr()
    assert (output.out + output.err).strip()
    assert "Traceback" not in output.out + output.err


@pytest.mark.parametrize("args,code", [(["--help"], 0), (["--runs", "0"], 2)])
def test_check_cli_usage_without_api(evaluation, args, code):
    with pytest.raises(SystemExit) as caught:
        evaluation.main(args)
    assert caught.value.code == code
