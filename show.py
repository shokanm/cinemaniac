"""Сводка сохранённого журнала. API не вызывается, файл не изменяется."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def read_journal(path: Path):
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return [], []
    rows, errors = [], []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            errors.append({"line": number, "message": "некорректный JSON"})
            continue
        if not isinstance(row, dict) or not all(
            isinstance(row.get(field), str) for field in ("model", "request", "outcome")
        ):
            errors.append({"line": number, "message": "нет обязательных строковых полей"})
            continue
        rows.append(row)
    return rows, errors


def _aggregate(values, *, integer=False):
    total, unknown = 0, 0
    for value in values:
        valid = type(value) is int and value >= 0
        if not integer and type(value) is float:
            valid = math.isfinite(value) and value >= 0
        if valid:
            total += value
        else:
            unknown += 1
    return {"known_total": total, "unknown_calls": unknown}


def summarize(rows):
    steps = dict(Counter(row.get("step", "choice") for row in rows))
    selection_rows = [row for row in rows if row.get("step", "choice") in {"filters", "choice"}]
    request_ids = {row["request_id"] for row in selection_rows
                   if isinstance(row.get("request_id"), str) and row["request_id"]}
    legacy_requests = sum(row.get("step", "choice") == "choice" and not row.get("request_id")
                          for row in selection_rows)
    usages = [row.get("usage") if isinstance(row.get("usage"), dict) else {}
              for row in rows]
    tokens = {
        field: _aggregate([usage.get(field) for usage in usages], integer=True)
        for field in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    details = [usage.get("completion_tokens_details") for usage in usages]
    tokens["reasoning_tokens"] = _aggregate([
        detail.get("reasoning_tokens") if isinstance(detail, dict) else None
        for detail in details
    ], integer=True)
    # Имя модели не говорит, где она запущена и какой у неё тариф.
    costs = [0.0 if row.get("usd") is None and row.get("provider") == "ollama"
             else row.get("usd") for row in rows]
    return {
        "calls": len(rows),
        "requests": len(request_ids) + legacy_requests,
        "steps": steps,
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "tokens": tokens,
        "seconds": _aggregate([row.get("seconds") for row in rows]),
        "usd": _aggregate(costs),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Сводка журнала без обращения к модели")
    parser.add_argument("--journal", type=Path, default=Path("calls.jsonl"))
    args = parser.parse_args(argv)
    try:
        rows, errors = read_journal(args.journal)
    except (OSError, UnicodeError):
        print("Не удалось прочитать журнал. Проверьте путь, права и кодировку UTF-8.")
        return 1
    for error in errors:
        print(f"Строка {error['line']}: {error['message']}; пропущена.")
    if not rows:
        print("Журнал пуст: корректных записей нет.")
        return 1 if errors else 0
    summary = summarize(rows)
    print(f"Вызовов: {summary['calls']}")
    print(f"Запросов подбора: {summary['requests']}")
    print("Шаги:", json.dumps(summary["steps"], ensure_ascii=False))
    print("Исходы:", json.dumps(summary["outcomes"], ensure_ascii=False))
    for field, label in (("prompt_tokens", "Вход"), ("completion_tokens", "Выход"),
                         ("total_tokens", "Всего"), ("reasoning_tokens", "Рассуждения")):
        metric = summary["tokens"][field]
        print(f"Токены, {label}: известно {metric['known_total']}; "
              f"неизвестно для {metric['unknown_calls']} вызовов")
    seconds = summary["seconds"]
    print(f"Секунды: сумма известных {seconds['known_total']:.3f}; "
          f"неизвестно для {seconds['unknown_calls']} вызовов")
    usd = summary["usd"]
    print(f"API-плата: сумма известных ${usd['known_total']:.6f}; "
          f"неизвестно для {usd['unknown_calls']} вызовов")
    if usd["unknown_calls"]:
        print("Полная API-плата неизвестна.")
    if any(row.get("provider") == "ollama" for row in rows):
        print("У Ollama нет API-платы; оборудование и вычисления имеют собственные затраты.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
