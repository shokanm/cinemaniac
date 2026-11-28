"""Раздельная оценка отбора и полного пути Epic; безопасный импорт."""

import argparse
import contextlib
import hashlib
import io
import json
import time
from collections import Counter
from pathlib import Path

import openai

from check import _new_journal_rows, _positive_int, evaluate, load_queries
from config import create_client, load_settings
from kino import candidates, load_films, pick_big
from show import summarize


ROOT = Path(__file__).resolve().parent


def candidate_hit(ids, expect):
    """Попадание хотя бы одного must; None исключает случай из знаменателя.

    no_match не определяет качество отбора: неподходящие кандидаты может
    отклонить следующий шаг. Конечную выдачу проверяет check.evaluate.
    """
    if not expect or expect.get("no_match") or not expect.get("must"):
        return None
    return bool(set(ids).intersection(expect["must"]))


def ensure_context(input_tokens, output_tokens, context_window):
    """Проверяет уже посчитанный промпт и резерв ответа, ничего не отправляет.

    input_tokens должен включать весь промпт выбранной модели, а не только
    JSON каталога. Подсчёт tokenizer и выбор бюджета выполняются до вызова.
    """
    if any(type(value) is not int for value in (input_tokens, output_tokens, context_window)):
        raise ValueError("Размеры контекста и числа токенов должны быть целыми.")
    if input_tokens < 0 or output_tokens < 0 or context_window <= 0:
        raise ValueError("Числа токенов неотрицательны, размер контекста положителен.")
    if input_tokens + output_tokens > context_window:
        raise ValueError("Промпт и резерв ответа превышают контекст выбранной модели.")


def _validate_suite(films, queries, runs):
    if type(runs) is not int or runs < 1:
        raise ValueError("Число повторов должно быть положительным целым.")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Нужен непустой набор запросов с ожиданиями.")
    known = {film["id"] for film in films}
    seen = set()
    for item in queries:
        if not isinstance(item, dict) or not isinstance(item.get("query"), str):
            raise ValueError("Некорректный запрос.")
        query, expect = item["query"].strip(), item.get("expect")
        if not query or query in seen or not isinstance(expect, dict):
            raise ValueError("Нужны разные непустые запросы с ожиданиями.")
        seen.add(query)
        if set(expect) - {"must", "forbid", "no_match"}:
            raise ValueError("Неизвестное поле ожидания.")
        if "no_match" in expect and type(expect["no_match"]) is not bool:
            raise ValueError("no_match должен быть логическим значением.")
        for field in ("must", "forbid"):
            ids = expect.get(field, [])
            if (not isinstance(ids, list) or not all(type(fid) in (str, int) for fid in ids)
                    or len(ids) != len(set(ids)) or not set(ids) <= known):
                raise ValueError("Ожидаемые ID должны быть уникальными и известными каталогу.")
        must, forbid = set(expect.get("must", [])), set(expect.get("forbid", []))
        if (not (must or forbid or expect.get("no_match")) or must & forbid
                or (expect.get("no_match") and (must or forbid))):
            raise ValueError("Пустое или противоречивое ожидание.")
    return known


def _validate_candidates(ids, known):
    if (not isinstance(ids, list) or len(ids) > 30
            or not all(type(fid) in (str, int) for fid in ids)
            or len(ids) != len(set(ids)) or not set(ids) <= known):
        raise ValueError("Недопустимый список кандидатов.")
    return ids


def _metric(values):
    labelled = [value for value in values if value is not None]
    passed = sum(labelled)
    return {"passed": passed, "total": len(labelled),
            "rate": passed / len(labelled) if labelled else None}


def run_retrieval(films, queries, runs=1):
    """Только отбор: не читает настройки API и журнал вызовов."""
    known = _validate_suite(films, queries, runs)
    started = time.perf_counter()
    results, errors = [], 0
    for run in range(1, runs + 1):
        for item in queries:
            attempt = time.perf_counter()
            try:
                ids = _validate_candidates(candidates(item["query"], films, 30), known)
                outcome = "ok"
            except (RuntimeError, OSError, ValueError):
                ids, outcome = None, "invalid"
                errors += 1
            results.append({"query": item["query"], "run": run, "expect": item["expect"],
                            "candidate_ids": ids, "hit": candidate_hit(ids or [], item["expect"]),
                            "outcome": outcome, "seconds": time.perf_counter() - attempt})
    return {"mode": "retrieval", "runs": runs, "cases": len(queries), "total": len(results),
            "seconds": time.perf_counter() - started, "errors": errors,
            "retrieval": _metric(row["hit"] for row in results), "results": results}


def _trace_candidates(rows, model, query, outcome, known):
    matching = [row for row in rows if row.get("step") == "choice"
                and row.get("mode") == "candidates" and row.get("model") == model]
    if not matching and outcome == "invalid":
        return None, []  # pick_big мог завершиться до обращения к API.
    if len(matching) != 1:
        raise ValueError("Ожидалась одна новая строка API для попытки Epic.")
    row = matching[0]
    if (not isinstance(row.get("request_id"), str) or not row["request_id"].strip()
            or row.get("outcome") != outcome):
        raise ValueError("Журнал не соответствует исходу попытки.")
    request = row.get("request")
    prefix = "<каталог>"
    if not isinstance(request, str) or not request.startswith(prefix):
        raise ValueError("В журнале нет списка кандидатов.")
    # Декодируем только JSON в начале: сам запрос тоже может содержать теги.
    ids, end = json.JSONDecoder().raw_decode(request, len(prefix))
    if request[end:] != f"</каталог>\n<запрос>{query}</запрос>":
        raise ValueError("Журнал содержит другой запрос.")
    return _validate_candidates(ids, known), matching


def run_pipeline(client, model, films, queries, runs=1):
    """Один pick_big на случай, метрика отбора — по его фактическому журналу."""
    known = _validate_suite(films, queries, runs)
    started = time.perf_counter()
    results, api_rows, outcomes = [], [], Counter()
    rejected, outside = 0, 0
    journal = Path("calls.jsonl")
    for run in range(1, runs + 1):
        for item in queries:
            attempt = time.perf_counter()
            offset = journal.stat().st_size if journal.exists() else 0
            with contextlib.redirect_stdout(io.StringIO()):
                outcome, ids = pick_big(client, model, item["query"], films)
            seconds = time.perf_counter() - attempt
            shortlisted, rows = _trace_candidates(
                _new_journal_rows(journal, offset), model, item["query"], outcome, known)
            api_rows.extend(rows)
            for row in rows:
                rejected += sum(fid not in known for fid in row.get("rejected", []))
                outside += sum(fid in known and fid not in shortlisted
                               for fid in row.get("outside_candidates", []))
            outcomes[outcome] += 1
            results.append({"query": item["query"], "run": run, "expect": item["expect"],
                            "outcome": outcome, "ids": ids, "candidate_ids": shortlisted,
                            "hit": candidate_hit(shortlisted or [], item["expect"]),
                            "passed": evaluate(outcome, ids, item["expect"]), "seconds": seconds})
    return {"mode": "pipeline", "model": model, "runs": runs, "cases": len(queries),
            "total": len(results), "seconds": time.perf_counter() - started,
            "outcomes": dict(outcomes),
            "errors": sum(count for outcome, count in outcomes.items() if outcome not in {"ok", "no_match"}),
            "retrieval": _metric(row["hit"] for row in results),
            "expectations": _metric(row["passed"] for row in results),
            "rejected_ids": rejected, "outside_candidates": outside,
            "api": summarize(api_rows), "results": results}


def _check_output(path, sources):
    resolved = path.resolve()
    protected = {source.resolve() for source in sources} | {Path("calls.jsonl").resolve()}
    if (resolved in protected or path.exists() or path.is_symlink()
            or not path.parent.is_dir()):
        raise ValueError("Нужен новый путь отчёта в существующей папке, отдельно от исходников и журнала.")


def _print_summary(report):
    for field, label in (("retrieval", "Отбор"), ("expectations", "Ожидания")):
        if field in report:
            metric = report[field]
            rate = f"{metric['rate']:.1%}" if metric["rate"] is not None else "нет применимых ожиданий"
            print(f"{label}: {metric['passed']} из {metric['total']} ({rate})")
    print(f"Ошибок: {report['errors']}; секунд всего: {report['seconds']:.3f}")
    if report["mode"] == "pipeline":
        print("Исходы:", json.dumps(report["outcomes"], ensure_ascii=False))
        print(f"Чужих ID: {report['rejected_ids']}; известных вне кандидатов: {report['outside_candidates']}")
        api = report["api"]
        for field, metric in api["tokens"].items():
            print(f"Токены {field}: известно {metric['known_total']}; "
                  f"неизвестно для {metric['unknown_calls']} вызовов")
        print(f"Секунды API: известно {api['seconds']['known_total']:.3f}; "
              f"неизвестно для {api['seconds']['unknown_calls']} вызовов")
        print(f"API-плата: известно ${api['usd']['known_total']:.6f}; "
              f"неизвестно для {api['usd']['unknown_calls']} вызовов")
        print("Нулевая API-плата Ollama не учитывает затраты оборудования и вычислений.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Оценка отбора и полного пути Epic")
    parser.add_argument("--mode", choices=("retrieval", "pipeline"), default="retrieval")
    parser.add_argument("--catalog", type=Path, default=ROOT / "films_big.json")
    parser.add_argument("--queries", type=Path, default=ROOT / "queries_epic.json")
    parser.add_argument("--runs", type=_positive_int, default=1)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _check_output(args.report, (args.catalog, args.queries))
        inputs = {key: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for key, path in (("catalog", args.catalog), ("queries", args.queries))}
        films = load_films(args.catalog)
        queries = load_queries(args.queries, films)
        _validate_suite(films, queries, args.runs)
        for key, path in (("catalog", args.catalog), ("queries", args.queries)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != inputs[key]["sha256"]:
                raise ValueError("Входной файл изменился во время чтения.")
    except (OSError, UnicodeError, ValueError):
        print("Ошибка входных файлов или пути отчёта: проверьте каталог, ожидания и новый выходной путь.")
        return 2
    if args.mode == "pipeline":
        try:
            settings = load_settings(ROOT / ".env")
            client = create_client(settings)
        except (ValueError, OSError, openai.OpenAIError):
            print("Ошибка настроек или создания клиента модели.")
            return 2
    try:
        if args.mode == "retrieval":
            report = run_retrieval(films, queries, args.runs)
        else:
            try:
                report = run_pipeline(client, settings.model, films, queries, args.runs)
            finally:
                client.close()
        report["inputs"] = inputs
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        # Повторная проверка и режим x защищают от появления файла за время прогона.
        _check_output(args.report, (args.catalog, args.queries))
        with args.report.open("x", encoding="utf-8") as file:
            file.write(payload)
    except (RuntimeError, OSError, UnicodeError, ValueError, openai.OpenAIError):
        print("Ошибка оценки, чтения журнала или сохранения нового отчёта.")
        return 1
    _print_summary(report)
    print(f"Отчёт: {args.report}")
    metrics = [report[key] for key in ("retrieval", "expectations") if key in report]
    return int(bool(report["errors"]) or any(metric["passed"] != metric["total"] for metric in metrics))


if __name__ == "__main__":
    raise SystemExit(main())
