"""SPEC C-04: импорт безопасен даже без каталога и настроек."""

import importlib
import sys


def test_import_has_no_side_effects(tmp_path, capsys):
    sys.modules.pop("kino", None)
    module = importlib.import_module("kino")
    assert callable(module.pick)
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir()) == []
