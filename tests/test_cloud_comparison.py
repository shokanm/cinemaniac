"""E-31: сравнение только совместимых отчётов, без файлов и API."""

import importlib
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from show import summarize
from test_cloud_plan import cloud


@pytest.fixture
def reports():
    results = [{"query": "q", "run": 1, "expect": {"must": ["test-1"]},
                "outcome": "ok", "ids": ["test-1"], "passed": True, "seconds": 1}]
    common = {"inputs": {"catalog": {"sha256": "a"*64, "path": "/unit/films.json"},
                         "queries": {"sha256": "b"*64, "path": "/unit/queries.json"}},
              "runs": 1, "cases": 1, "total": 1, "seconds": 1,
              "expectations": {"passed": 1, "total": 1, "rate": 1.0},
              "api": summarize([{"model": "unit-model", "outcome": "ok", "step": "choice",
                                  "request_id": "unit-request"}]), "results": results}
    local, remote = deepcopy(common), deepcopy(common)
    local.update(mode="pipeline", model="unit-local", retrieval={"passed": 1, "total": 1, "rate": 1.0})
    remote.update(mode="full_catalog", model="unit-cloud")
    remote["inputs"]["catalog"]["path"] = "/unit/other-path.json"
    return local, remote


def test_comparison_recomputes_quality_and_keeps_unknown_cost(cloud, reports):
    local, remote = reports
    remote["results"][0].update(outcome="no_match", ids=[])
    # summary/старый passed намеренно неверны: качество считают по outcome/ids/expect.
    remote["api"] = summarize([{"model": "unit-cloud", "outcome": "no_match", "step": "choice"}])
    original = deepcopy(reports)
    result = cloud.compare_reports(local, remote)
    assert result["local"]["model"] == "unit-local" and result["cloud"]["model"] == "unit-cloud"
    assert result["local"]["expectations"] == {"passed": 1, "total": 1, "rate": 1.0}
    assert result["cloud"]["expectations"] == {"passed": 0, "total": 1, "rate": 0.0}
    assert result["local"]["retrieval"] == local["retrieval"] and result["cloud"]["retrieval"] is None
    assert result["cloud"]["api"]["usd"] == {"known_total": 0, "unknown_calls": 1}
    assert result["cloud"]["api"]["tokens"]["total_tokens"]["unknown_calls"] == 1
    assert result["local"]["seconds"] == result["cloud"]["seconds"] == 1
    assert (local, remote) == original


@pytest.mark.parametrize("change", ["catalog", "queries", "runs", "query", "expect", "mode", "total", "empty"])
def test_mismatched_reports_are_not_merged(cloud, reports, change):
    local, remote = reports
    if change in {"catalog", "queries"}:
        remote["inputs"][change]["sha256"] = "c"*64
    elif change in {"runs", "total"}:
        remote[change] = 2
    elif change == "query":
        remote["results"][0]["query"] += " changed"
    elif change == "expect":
        remote["results"][0]["expect"] = {"must": ["test-2"]}
    elif change == "mode":
        remote["mode"] = "pipeline"
    else:
        local["results"], remote["results"] = [], []
    with pytest.raises(ValueError):
        cloud.compare_reports(local, remote)


def test_cloud_module_import_has_no_files_clients_tokenizers_or_output(monkeypatch, capsys):
    # Общие зависимости прогреты только импортом, без вызова моделей.
    import config
    import epic_check
    import kino

    def forbidden(*args, **kwargs):
        pytest.fail("Импорт cloud_compare начал работу с данными, настройками или моделями")

    for method in ("open", "read_text", "read_bytes"):
        monkeypatch.setattr(Path, method, forbidden)
    monkeypatch.setattr(config, "load_settings", forbidden)
    monkeypatch.setattr(config, "create_client", forbidden)
    monkeypatch.setattr(kino, "candidates", forbidden)
    monkeypatch.delitem(sys.modules, "cloud_compare", raising=False)
    importlib.import_module("cloud_compare")
    assert capsys.readouterr().out == ""
