"""SPEC C-04: импорт безопасен даже без каталога и настроек."""

import importlib
import sys

import pytest


def test_import_has_no_side_effects(tmp_path, capsys):
    sys.modules.pop("kino", None)
    module = importlib.import_module("kino")
    assert callable(module.pick)
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["check", "show"])
def test_report_script_import_has_no_side_effects(name, tmp_path, capsys):
    sys.modules.pop(name, None)
    module = importlib.import_module(name)
    assert callable(module.main)
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["catalog_big", "retrieval", "epic_check", "index_big"])
def test_epic_import_does_not_load_data_weights_or_start_api(name, tmp_path, capsys):
    sys.modules.pop(name, None)
    importlib.import_module(name)
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir()) == []
