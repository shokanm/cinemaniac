"""E-19/E-23: CLI оценки Epic на временных файлах, без encoder и сети."""

import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_epic_runner import append_choice


@pytest.fixture
def evaluation(tmp_path, films, monkeypatch):
    module = importlib.import_module("epic_check")
    assert callable(getattr(module, "main", None)), "E-19: нужен main CLI оценки Epic"
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "films_big.json").write_text(json.dumps(films, ensure_ascii=False))
    (tmp_path / "queries_epic.json").write_text(json.dumps([
        {"query": "first", "expect": {"must": ["test-1"]}},
        {"query": "none", "expect": {"no_match": True}},
    ]))
    return module


def forbidden(*args, **kwargs):
    pytest.fail("CLI дошла до неразрешённой работы")


def test_default_retrieval_needs_no_api_settings_and_hashes_actual_inputs(evaluation, films, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluation, "load_settings", forbidden)
    monkeypatch.setattr(evaluation, "create_client", forbidden)
    seen = []

    def candidates(query, catalog, k=30):
        assert catalog == films and k == 30
        seen.append(query)
        return ["test-1"] if query == "first" else []

    monkeypatch.setattr(evaluation, "candidates", candidates)
    report_path = tmp_path / "retrieval-new.json"
    assert evaluation.main(["--runs", "2", "--report", str(report_path)]) == 0
    report = json.loads(report_path.read_text())
    assert report["mode"] == "retrieval" and report["total"] == 4
    assert report["retrieval"] == {"passed": 2, "total": 2, "rate": 1.0}
    assert seen == ["first", "none", "first", "none"]
    for key, name in [("catalog", "films_big.json"), ("queries", "queries_epic.json")]:
        assert report["inputs"][key]["sha256"] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    assert "отбор" in capsys.readouterr().out.lower()
    assert not Path("calls.jsonl").exists()


def test_cli_uses_explicit_catalog_and_queries_instead_of_own_files(evaluation, films, tmp_path, monkeypatch):
    custom = [{**films[0], "id": "external-film"}]
    catalog, queries = tmp_path / "custom-films.json", tmp_path / "custom-queries.json"
    catalog.write_text(json.dumps(custom))
    queries.write_text(json.dumps([{"query": "external-query", "expect": {"must": ["external-film"]}}]))
    (tmp_path / "films_big.json").write_text("invalid")
    (tmp_path / "queries_epic.json").write_text("invalid")

    def candidates(query, actual_films, k=30):
        assert query == "external-query" and actual_films == custom
        return ["external-film"]

    monkeypatch.setattr(evaluation, "candidates", candidates)
    output = tmp_path / "custom-report.json"
    assert evaluation.main(["--catalog", str(catalog), "--queries", str(queries), "--report", str(output)]) == 0
    assert json.loads(output.read_text())["results"][0]["candidate_ids"] == ["external-film"]


@pytest.mark.parametrize("kind", ["miss", "error"])
def test_retrieval_failure_has_report_and_exit_one(evaluation, tmp_path, monkeypatch, kind):
    def candidates(*args, **kwargs):
        if kind == "error":
            raise RuntimeError("unit missing index")
        return []

    monkeypatch.setattr(evaluation, "candidates", candidates)
    output = tmp_path / "failed-retrieval.json"
    assert evaluation.main(["--report", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["retrieval"]["passed"] == 0
    assert report["errors"] == (2 if kind == "error" else 0)


@pytest.mark.parametrize("outcome,ids,exit_code", [
    ("ok", ["test-1"], 0), ("ok", ["test-2"], 1), ("no_connection", [], 1),
])
def test_pipeline_cli_uses_model_arguments_closes_client_and_saves_outcomes(evaluation, films, tmp_path, monkeypatch,
                                                                          capsys, outcome, ids, exit_code):
    (tmp_path / "queries_epic.json").write_text(json.dumps([
        {"query": "first", "expect": {"must": ["test-1"]}},
    ]))
    closed = []
    secret = "unit-pipeline-private-key"
    client = SimpleNamespace(close=lambda: closed.append(True))

    def settings(path):
        assert path == tmp_path / ".env"
        return SimpleNamespace(model="dynamic-cli-model", provider="ollama", api_key=secret,
                               base_url="http://unit.invalid/v1")

    monkeypatch.setattr(evaluation, "load_settings", settings)
    monkeypatch.setattr(evaluation, "create_client", lambda value: client)

    def pick(actual_client, model, query, actual_films):
        assert actual_client is client and model == "dynamic-cli-model" and actual_films == films
        append_choice(model, query, ["test-1", "test-2"], outcome)
        return outcome, ids

    monkeypatch.setattr(evaluation, "pick_big", pick)
    monkeypatch.setattr(evaluation, "candidates", forbidden)
    output = tmp_path / "pipeline-new.json"
    assert evaluation.main(["--mode", "pipeline", "--report", str(output)]) == exit_code
    report = json.loads(output.read_text())
    assert closed == [True] and report["model"] == "dynamic-cli-model"
    assert report["mode"] == "pipeline" and report["outcomes"] == {outcome: 1}
    assert report["api"]["calls"] == 1
    text = capsys.readouterr().out.lower()
    assert "отбор" in text and "ожидан" in text and "токен" in text
    assert secret not in text and secret not in output.read_text()


def test_pipeline_client_is_closed_if_trace_evaluation_fails(evaluation, tmp_path, monkeypatch, capsys):
    closed = []
    monkeypatch.setattr(evaluation, "load_settings", lambda path: SimpleNamespace(model="model", provider="ollama"))
    monkeypatch.setattr(evaluation, "create_client", lambda settings: SimpleNamespace(close=lambda: closed.append(True)))

    def fail(*args, **kwargs):
        raise ValueError("unit corrupt trace")

    monkeypatch.setattr(evaluation, "run_pipeline", fail)
    output = tmp_path / "not-completed.json"
    assert evaluation.main(["--mode", "pipeline", "--report", str(output)]) == 1
    assert closed == [True] and not output.exists()
    assert capsys.readouterr().out.strip()


@pytest.mark.parametrize("mode", ["retrieval", "pipeline"])
def test_existing_report_is_rejected_before_any_work(evaluation, tmp_path, monkeypatch, mode):
    output = tmp_path / "old-report.json"
    output.write_bytes(b"unchanged old result\n")
    monkeypatch.setattr(evaluation, "candidates", forbidden)
    monkeypatch.setattr(evaluation, "load_settings", forbidden)
    monkeypatch.setattr(evaluation, "create_client", forbidden)
    assert evaluation.main(["--mode", mode, "--report", str(output)]) == 2
    assert output.read_bytes() == b"unchanged old result\n"


def test_new_calls_jsonl_cannot_be_used_as_report(evaluation, monkeypatch):
    monkeypatch.setattr(evaluation, "candidates", forbidden)
    assert not Path("calls.jsonl").exists()
    assert evaluation.main(["--report", "calls.jsonl"]) == 2
    assert not Path("calls.jsonl").exists()


def test_invalid_output_parent_is_rejected_before_candidates(evaluation, tmp_path, monkeypatch):
    parent = tmp_path / "not-a-directory"
    parent.write_text("old file")
    monkeypatch.setattr(evaluation, "candidates", forbidden)
    assert evaluation.main(["--report", str(parent / "result.json")]) == 2
    assert parent.read_text() == "old file"


@pytest.mark.parametrize("name", ["films_big.json", "queries_epic.json"])
def test_missing_input_prevents_client_and_retrieval(evaluation, tmp_path, monkeypatch, name):
    (tmp_path / name).unlink()
    monkeypatch.setattr(evaluation, "candidates", forbidden)
    monkeypatch.setattr(evaluation, "load_settings", forbidden)
    monkeypatch.setattr(evaluation, "create_client", forbidden)
    output = tmp_path / "unused.json"
    assert evaluation.main(["--mode", "pipeline", "--report", str(output)]) == 2
    assert not output.exists()


@pytest.mark.parametrize("expect", [None, {}, {"no_match": False}])
def test_unlabelled_query_file_prevents_work(evaluation, tmp_path, monkeypatch, expect):
    case = {"query": "q"}
    if expect is not None:
        case["expect"] = expect
    (tmp_path / "queries_epic.json").write_text(json.dumps([case]))
    monkeypatch.setattr(evaluation, "candidates", forbidden)
    assert evaluation.main(["--report", str(tmp_path / "unused.json")]) == 2


def test_configuration_failure_does_not_expose_secret(evaluation, tmp_path, monkeypatch, capsys):
    secret = "unit-sensitive-credential"

    def settings(path):
        raise ValueError(secret)

    monkeypatch.setattr(evaluation, "load_settings", settings)
    monkeypatch.setattr(evaluation, "create_client", forbidden)
    output = tmp_path / "unused.json"
    assert evaluation.main(["--mode", "pipeline", "--report", str(output)]) == 2
    text = capsys.readouterr()
    assert secret not in text.out + text.err
    assert not output.exists()


@pytest.mark.parametrize("args,code", [
    (["--help"], 0), (["--report", "x.json", "--runs", "0"], 2),
    (["--report", "x.json", "--mode", "full-catalog"], 2), ([], 2),
])
def test_cli_usage_needs_no_model(evaluation, monkeypatch, args, code):
    monkeypatch.setattr(evaluation, "candidates", forbidden)
    monkeypatch.setattr(evaluation, "create_client", forbidden)
    with pytest.raises(SystemExit) as result:
        evaluation.main(args)
    assert result.value.code == code
