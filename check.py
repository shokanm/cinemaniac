"""Реальный прогон queries.json. Unit-тесты подставляют заглушку вместо pick."""

import argparse
import contextlib
import io
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import openai

from config import create_client, load_settings
from kino import load_films, pick


ROOT = Path(__file__).resolve().parent


def evaluate(outcome, ids, expect):
    if not expect:
        return None
    if expect.get("no_match"):
        return outcome == "no_match" and not ids
    if outcome != "ok" or not ids:
        return False
    must, forbid = set(expect.get("must", [])), set(expect.get("forbid", []))
    return (not must or bool(must.intersection(ids))) and not forbid.intersection(ids)


def load_queries(path: Path, films):
    try:
        queries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Набор запросов не читается: проверьте путь и JSON.") from error
    if not isinstance(queries, list) or not queries:
        raise ValueError("Набор запросов должен быть непустым списком.")
    known, seen = {f["id"] for f in films}, set()
    for number, item in enumerate(queries, 1):
        message = f"Некорректный запрос или ожидание в записи {number}."
        if not isinstance(item, dict) or not isinstance(item.get("query"), str):
            raise ValueError(message)
        query = item["query"].strip()
        if not query or query in seen:
            raise ValueError(message)
        seen.add(query)
        if "expect" not in item:
            continue
        expect = item["expect"]
        if not isinstance(expect, dict) or set(expect) - {"must", "forbid", "no_match"}:
            raise ValueError(message)
        if "no_match" in expect and type(expect["no_match"]) is not bool:
            raise ValueError(message)
        for field in ("must", "forbid"):
            ids = expect.get(field, [])
            if (not isinstance(ids, list) or not all(type(fid) is str for fid in ids)
                    or len(ids) != len(set(ids)) or not set(ids) <= known):
                raise ValueError(message)
        must, forbid = set(expect.get("must", [])), set(expect.get("forbid", []))
        if must & forbid or (expect.get("no_match") and (must or forbid)):
            raise ValueError(message)
    return queries


def _new_journal_rows(path, offset):
    if not path.exists():
        return []
    with path.open("rb") as file:
        file.seek(offset)
        lines = file.read().decode("utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Новая запись журнала не является объектом.")
    return rows


def run_suite(client, model, films, queries, runs=1):
    if type(runs) is not int or runs < 1:
        raise ValueError("Число повторов должно быть положительным целым.")
    started = time.perf_counter()
    results, outcomes = [], Counter()
    rejected_count, violation_count = 0, 0
    known = {film["id"] for film in films}
    journal = Path("calls.jsonl")
    for run in range(1, runs + 1):
        for item in queries:
            offset = journal.stat().st_size if journal.exists() else 0
            # pick по контракту печатает фильмы; здесь нужен только итог оценки.
            with contextlib.redirect_stdout(io.StringIO()):
                outcome, ids = pick(client, model, item["query"], films)
            rows = _new_journal_rows(journal, offset)
            rejected = [fid for row in rows
                        if row.get("model") == model and row.get("outcome") == "invalid"
                        for fid in row.get("rejected", []) if fid not in known]
            rejected_count += len(rejected)
            violations = [fid for row in rows if row.get("model") == model
                          for fid in row.get("violations", []) if fid in known]
            violation_count += len(violations)
            outcomes[outcome] += 1
            results.append({"query": item["query"], "run": run, "outcome": outcome,
                            "ids": ids, "passed": evaluate(outcome, ids, item.get("expect")),
                            "expect": item.get("expect"), "rejected": rejected,
                            "violations": violations,
                            "filters": next((row["filters"] for row in rows if "filters" in row), None)})
    labelled = [row for row in results if row["passed"] is not None]
    passed = sum(row["passed"] for row in labelled)
    return {"time": datetime.now(timezone.utc).isoformat(), "model": model,
            "runs": runs, "cases": len(queries), "total": len(results),
            "seconds": round(time.perf_counter() - started, 3),
            "outcomes": dict(outcomes), "rejected_ids": rejected_count,
            "constraint_violations": violation_count,
            "expectations": {"passed": passed, "total": len(labelled),
                             "rate": passed / len(labelled) if labelled else None},
            "results": results}


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Число повторов должно быть больше нуля.")
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Прогон запросов через выбранную модель")
    parser.add_argument("--catalog", type=Path, default=ROOT / "films.json")
    parser.add_argument("--queries", type=Path, default=ROOT / "queries.json")
    parser.add_argument("--runs", type=_positive_int, default=1)
    parser.add_argument("--report", type=Path, default=ROOT / "evaluation.json")
    args = parser.parse_args(argv)
    try:
        films = load_films(args.catalog)
        queries = load_queries(args.queries, films)
        settings = load_settings(ROOT / ".env")
        client = create_client(settings)
    except (ValueError, OSError, openai.OpenAIError) as error:
        # Наши ошибки валидации не содержат ключа; ошибки SDK не раскрываем.
        message = "Не удалось создать клиент модели." if isinstance(error, openai.OpenAIError) else str(error)
        print(f"Ошибка входных данных или настроек: {message}")
        return 2
    print(f"Модель: {settings.model}; запросов: {len(queries)}; повторов: {args.runs}", flush=True)
    try:
        try:
            report = run_suite(client, settings.model, films, queries, runs=args.runs)
        finally:
            client.close()
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    except (OSError, UnicodeError, ValueError):
        print("Ошибка чтения журнала или сохранения отчёта. Проверьте файлы и права доступа.")
        return 1
    print("Исходы:", json.dumps(report["outcomes"], ensure_ascii=False))
    print(f"Отклонённых чужих ID: {report['rejected_ids']}")
    print(f"Нарушений условий до проверки: {report['constraint_violations']}")
    expected = report["expectations"]
    score = f"{expected['rate']:.1%}" if expected["rate"] is not None else "нет ожиданий"
    print(f"Пройдено ожиданий: {expected['passed']} из {expected['total']} ({score})")
    print(f"Секунд: {report['seconds']}; отчёт: {args.report}")
    failed = expected["passed"] != expected["total"]
    errors = any(outcome not in {"ok", "no_match"} for outcome in report["outcomes"])
    return 1 if failed or errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
