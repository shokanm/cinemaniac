"""SPEC C-38–C-40: только сохранённые данные; неизвестное не равно нулю."""

import importlib
import json

import pytest


@pytest.fixture
def show():
    return importlib.import_module("show")


def entry(**fields):
    return {"model": "same-model", "request": "unit-query", "outcome": "ok", **fields}


def test_read_journal_keeps_valid_rows_and_reports_line_numbers(show, tmp_path):
    path = tmp_path / "calls.jsonl"
    good = entry()
    path.write_text(json.dumps(good) + '\n\n{broken\n[]\n{"model":"x"}\n'
                    + json.dumps(entry(outcome="no_match")) + "\n", encoding="utf-8")
    before = path.read_bytes()
    rows, errors = show.read_journal(path)
    assert rows == [good, entry(outcome="no_match")]
    assert [error["line"] for error in errors] == [3, 4, 5]
    assert path.read_bytes() == before


def test_missing_journal_is_empty(show, tmp_path):
    assert show.read_journal(tmp_path / "missing.jsonl") == ([], [])


def test_summary_reports_known_totals_and_unknown_calls(show):
    rows = [
        entry(provider="ollama", seconds=2, usage={"prompt_tokens": 100,
              "completion_tokens": 20, "total_tokens": 120,
              "completion_tokens_details": {"reasoning_tokens": 5}}),
        entry(provider="openai", usd=0.25, seconds=3,
              usage={"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230}),
        entry(provider="openai", outcome="no_connection"),
        entry(outcome="invalid", usd=0.0),
    ]
    summary = show.summarize(rows)
    assert summary["calls"] == 4
    assert summary["outcomes"] == {"ok": 2, "no_connection": 1, "invalid": 1}
    for field, total in [("prompt_tokens", 300), ("completion_tokens", 50), ("total_tokens", 350)]:
        assert summary["tokens"][field] == {"known_total": total, "unknown_calls": 2}
    assert summary["tokens"]["reasoning_tokens"] == {"known_total": 5, "unknown_calls": 3}
    assert summary["seconds"] == {"known_total": 5, "unknown_calls": 2}
    assert summary["usd"] == {"known_total": pytest.approx(0.25), "unknown_calls": 1}


def test_model_name_is_not_a_price_or_provider(show):
    summary = show.summarize([entry(model="qwen3.5:4b")])
    assert summary["usd"] == {"known_total": 0, "unknown_calls": 1}


@pytest.mark.parametrize("value", [-1, True, "120", float("nan"), float("inf")])
def test_invalid_numeric_fields_remain_unknown(show, value):
    summary = show.summarize([entry(seconds=value, usd=value,
                                   usage={"prompt_tokens": value})])
    assert summary["usd"] == {"known_total": 0, "unknown_calls": 1}
    assert summary["seconds"] == {"known_total": 0, "unknown_calls": 1}
    assert summary["tokens"]["prompt_tokens"] == {"known_total": 0, "unknown_calls": 1}


def test_fractional_token_count_is_unknown(show):
    summary = show.summarize([entry(usage={"prompt_tokens": 1.5})])
    assert summary["tokens"]["prompt_tokens"] == {"known_total": 0, "unknown_calls": 1}


def test_empty_summary(show):
    summary = show.summarize([])
    assert summary["calls"] == 0
    assert summary["outcomes"] == {}
    assert summary["usd"] == {"known_total": 0, "unknown_calls": 0}


def test_show_cli_prints_partial_totals_and_read_errors(show, tmp_path, capsys):
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps(entry(usd=0.25)) + "\n{broken\n"
                    + json.dumps(entry(outcome="no_match")) + "\n", encoding="utf-8")
    before = path.read_bytes()
    assert show.main(["--journal", str(path)]) == 1
    output = capsys.readouterr().out.lower()
    assert "ok" in output and "no_match" in output
    assert "неизвест" in output and "0.25" in output
    assert "строка 2" in output  # не число вызовов или цифра в стоимости
    assert path.read_bytes() == before


def test_empty_show_cli_has_clear_message(show, tmp_path, capsys):
    assert show.main(["--journal", str(tmp_path / "absent.jsonl")]) == 0
    assert "пуст" in capsys.readouterr().out.lower()


def test_unreadable_path_has_no_traceback(show, tmp_path, capsys):
    assert show.main(["--journal", str(tmp_path)]) == 1
    output = capsys.readouterr()
    assert (output.out + output.err).strip()
    assert "Traceback" not in output.out + output.err
