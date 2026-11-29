"""Облачное сравнение Epic: чистая подготовка, явное разрешение, один выбор.

Импорт ничего не запускает. Tokenizer и проверенный профиль передаёт вызывающий
код; он же создаёт/закрывает клиент и сохраняет новые файлы после согласования.
"""

import contextlib
import hashlib
import io
import json
import re
import time
from collections import Counter
from copy import deepcopy
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import api_limits
from check import _new_journal_rows, evaluate
from epic_check import _metric, _validate_suite, ensure_context
from kino import INSTRUCTIONS, Selection, _complete, _log, _validate_reasoning_effort
from show import summarize


def full_messages(query, films):
    """Тот же промпт выбора, но весь переданный каталог, без предварительного отбора."""
    return [{"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content":
             f"<каталог>{json.dumps(films, ensure_ascii=False)}</каталог>\n<запрос>{query}</запрос>"}]


def _response_format():
    return {"type": "json_schema", "json_schema": {
        "name": Selection.__name__, "strict": True, "schema": Selection.model_json_schema()}}


def _request(model, query, films, limit, *, reasoning_effort="none"):
    _validate_reasoning_effort(reasoning_effort)
    return {"model": model, "messages": full_messages(query, films),
            "response_format": _response_format(), "max_completion_tokens": limit,
            "reasoning_effort": reasoning_effort}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fingerprint(value):
    return _sha(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _positive_int(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Ожидалось положительное целое без bool.")
    return value


def _money(value):
    if not isinstance(value, str):
        raise ValueError("Денежная величина должна быть десятичной строкой.")
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Некорректная денежная величина.") from error
    if not amount.is_finite() or amount < 0:
        raise ValueError("Денежная величина должна быть конечной и неотрицательной.")
    return amount


def _validate_profile(profile):
    text_fields = ("model", "encoding", "model_source", "pricing_source", "checked_on")
    integer_fields = ("context_window", "max_completion_tokens", "framing_tokens", "safety_tokens")
    rates = ("input_usd_per_million", "output_usd_per_million")
    required = set(text_fields + integer_fields + rates)
    if (not isinstance(profile, dict) or not required <= set(profile)
            or set(profile) - required - {"reasoning_effort"}):
        raise ValueError("В профиле должны быть обязательные поля и только разрешённые настройки.")
    _validate_reasoning_effort(profile.get("reasoning_effort", "none"))
    for field in text_fields:
        if not isinstance(profile[field], str) or not profile[field].strip():
            raise ValueError("В профиле есть пустое или некорректное текстовое поле.")
    for field in integer_fields:
        _positive_int(profile[field])
    for field in rates:
        _money(profile[field])
    for field in ("model_source", "pricing_source"):
        try:
            url = urlsplit(profile[field])
            valid = url.scheme == "https" and bool(url.hostname) and not url.username and not url.password
            url.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Источники профиля должны быть HTTPS-ссылками без учётных данных.")
    try:
        valid_date = date.fromisoformat(profile["checked_on"]).isoformat() == profile["checked_on"]
    except ValueError:
        valid_date = False
    if not valid_date:
        raise ValueError("Дата проверки профиля должна иметь формат YYYY-MM-DD.")


def _cost(input_tokens, output_tokens, profile):
    rates = [_money(profile[field]) for field in ("input_usd_per_million", "output_usd_per_million")]
    # Сохраняем и маленький тариф рядом с большим, не округляя промежуточные суммы.
    precision = sum(len(rate.as_tuple().digits) + abs(rate.as_tuple().exponent) for rate in rates)
    with localcontext() as context:
        context.prec = max(28, precision + len(str(input_tokens + output_tokens)) + 10)
        return (Decimal(input_tokens)*rates[0] + Decimal(output_tokens)*rates[1]) / 1_000_000


def _costs(results, profile, runs):
    total = len(results)*runs
    output_tokens = total*profile["max_completion_tokens"]
    estimated = _cost(sum(row["input_tokens_estimate"] for row in results)*runs, output_tokens, profile)
    ceiling = _cost(total*(profile["context_window"]-profile["max_completion_tokens"]), output_tokens, profile)
    return estimated, ceiling


def _count(tokenizer, text):
    try:
        return len(tokenizer.encode(text))
    except (AttributeError, TypeError) as error:
        raise ValueError("Tokenizer не вернул последовательность токенов.") from error


def plan_full_catalog(films, queries, profile, tokenizer, runs=1):
    """Локальный план: точный JSON, оценка входа с запасом, два уровня цены."""
    _validate_suite(films, queries, runs)
    _validate_profile(profile)
    if getattr(tokenizer, "name", None) != profile["encoding"]:
        raise ValueError("Кодировка tokenizer не совпадает с проверенным профилем.")
    catalog_json = json.dumps(films, ensure_ascii=False)
    catalog_tokens = _count(tokenizer, catalog_json)
    schema_tokens = _count(tokenizer, json.dumps(_response_format(), ensure_ascii=False))
    results = []
    for item in queries:
        request = _request(profile["model"], item["query"], films, profile["max_completion_tokens"],
                           reasoning_effort=profile.get("reasoning_effort", "none"))
        size = sum(_count(tokenizer, message[field]) for message in request["messages"]
                   for field in ("role", "content"))
        size += schema_tokens + profile["framing_tokens"] + profile["safety_tokens"]
        ensure_context(size, profile["max_completion_tokens"], profile["context_window"])
        results.append({"query": item["query"], "input_tokens_estimate": size,
                        "request_sha256": _fingerprint(request)})
    estimated, ceiling = _costs(results, profile, runs)
    return {"mode": "plan", "model": profile["model"], "encoding": profile["encoding"],
            "profile": deepcopy(profile), "profile_sha256": _fingerprint(profile),
            "runs": runs, "cases": len(queries), "total": len(queries)*runs,
            "catalog_tokens": catalog_tokens, "catalog_payload_sha256": _sha(catalog_json),
            "queries_payload_sha256": _fingerprint(queries), "results": results,
            "estimated_usd": str(estimated), "ceiling_usd": str(ceiling)}


def _validate_plan(plan):
    """Проверяем сохранённый план; его хеши связывают входы, но не заменяют разрешение."""
    try:
        profile = plan["profile"]
        _validate_profile(profile)
        if (plan["mode"] != "plan" or plan["model"] != profile["model"]
                or plan["encoding"] != profile["encoding"]
                or plan["profile_sha256"] != _fingerprint(profile)):
            raise ValueError("Модель или профиль плана изменились.")
        runs, cases = _positive_int(plan["runs"]), _positive_int(plan["cases"])
        if type(plan["total"]) is not int or plan["total"] != runs*cases:
            raise ValueError("Неверное число вызовов в плане.")
        if type(plan["catalog_tokens"]) is not int or plan["catalog_tokens"] < 0:
            raise ValueError("Неверное число токенов каталога.")
        for field in ("catalog_payload_sha256", "queries_payload_sha256"):
            if not isinstance(plan[field], str) or not re.fullmatch(r"[0-9a-f]{64}", plan[field]):
                raise ValueError("Неверный отпечаток входных данных.")
        results = plan["results"]
        if not isinstance(results, list) or len(results) != cases:
            raise ValueError("План не покрывает все запросы.")
        seen = set()
        for row in results:
            query = row["query"]
            if not isinstance(query, str) or not query.strip() or query.strip() in seen:
                raise ValueError("Неверные запросы в плане.")
            seen.add(query.strip())
            _positive_int(row["input_tokens_estimate"])
            ensure_context(row["input_tokens_estimate"], profile["max_completion_tokens"], profile["context_window"])
            if not isinstance(row["request_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["request_sha256"]):
                raise ValueError("Неверный отпечаток запроса.")
        estimated, ceiling = _costs(results, profile, runs)
        if _money(plan["estimated_usd"]) != estimated or _money(plan["ceiling_usd"]) != ceiling:
            raise ValueError("Расчёт цены плана изменился.")
    except (KeyError, TypeError) as error:
        raise ValueError("Неполный или некорректный план.") from error


def authorize_plan(plan, budget_usd, approved=False, *, reserved_before_usd="0"):
    if approved is not True:
        raise PermissionError("Нужно отдельное согласование конкретного плана и бюджета.")
    _validate_plan(plan)
    budget = _money(budget_usd)
    reserved, ceiling = _money(reserved_before_usd), _money(plan["ceiling_usd"])
    with localcontext() as context:
        context.prec = max(28, sum(len(value.as_tuple().digits) + abs(value.as_tuple().exponent)
                                   for value in (budget, reserved, ceiling)) + 10)
        if budget <= 0 or budget < reserved + ceiling:
            raise ValueError("Бюджет должен покрывать прежний резерв и потолок нового плана.")


def pick_full(client, model, query, films, *, max_completion_tokens=2000, reasoning_effort="none"):
    """Один выбор по всему каталогу, с теми же проверками и исходами Common."""
    _validate_reasoning_effort(reasoning_effort)
    _positive_int(max_completion_tokens)
    catalog = {film["id"]: film for film in films}
    request = (f"<каталог>{json.dumps([film['id'] for film in films], ensure_ascii=False)}</каталог>\n"
               f"<запрос>{query}</запрос>")
    messages = full_messages(query, films)
    request_id = uuid4().hex
    started = time.perf_counter()
    api_error = {}
    completion, error = _complete(client, model, messages, Selection,
                                  max_completion_tokens=max_completion_tokens, reasoning_effort=reasoning_effort,
                                  error_metadata=api_error)

    def finish(outcome, message, ids=None, rejected=None):
        _log(model, request, outcome, started, completion, rejected or [],
             provider=getattr(client, "kino_provider", None), request_id=request_id, mode="full_catalog",
             reasoning_effort=reasoning_effort, api_error=api_error)
        print(message)
        return outcome, ids if ids is not None else []

    if error:
        return finish(error, f"Не удалось получить рекомендации: {error}.")
    selection = completion.choices[0].message.parsed
    ids = [item.film_id for item in selection.picks]
    rejected = [fid for fid in ids if fid not in catalog]
    if (rejected or len(ids) != len(set(ids)) or len(ids) > 3
            or (selection.status == "ok" and not ids)
            or (selection.status == "no_match" and ids)):
        return finish("invalid", "Ответ модели отклонён проверкой каталога и выдачи.", rejected=rejected)
    if selection.status == "no_match":
        return finish("no_match", f"Подходящих фильмов в каталоге нет. {selection.reason}")
    lines = []
    for item in selection.picks:
        film = catalog[item.film_id]
        lines.append(f"{film['title']} ({film['year']}), {film['minutes']} мин\n"
                     f"{film['description']}\nПочему: {item.why}")
    return finish("ok", "\n\n".join(lines), ids=ids)


def _full_trace(rows, model, query, outcome, film_ids, *, reasoning_effort="none"):
    matching = [row for row in rows if row.get("step") == "choice"
                and row.get("mode") == "full_catalog" and row.get("model") == model]
    if len(matching) != 1:
        raise ValueError("Ожидалась одна новая строка API полного каталога.")
    row = matching[0]
    if (not isinstance(row.get("request_id"), str) or not row["request_id"].strip()
            or row.get("outcome") != outcome):
        raise ValueError("Исход или request_id журнала не соответствует попытке.")
    if row.get("reasoning_effort", "none") != reasoning_effort:
        raise ValueError("reasoning_effort журнала не соответствует плану.")
    request = (f"<каталог>{json.dumps(film_ids, ensure_ascii=False)}</каталог>\n"
               f"<запрос>{query}</запрос>")
    if row.get("request") != request:
        raise ValueError("В журнале другой запрос или неполный каталог.")
    return row


def _usage_cost(rows, profile):
    if not rows:
        return None
    prompt, completion = 0, 0
    for row in rows:
        usage = row.get("usage")
        if not isinstance(usage, dict) or any(type(usage.get(field)) is not int or usage[field] < 0
                                             for field in ("prompt_tokens", "completion_tokens")):
            return None
        prompt += usage["prompt_tokens"]
        completion += usage["completion_tokens"]
    return str(_cost(prompt, completion, profile))


def run_full(client, model, films, queries, plan, *, budget_usd, approved=False, runs=1,
             limiter=None, reserved_before_usd="0"):
    known = _validate_suite(films, queries, runs)
    authorize_plan(plan, budget_usd, approved, reserved_before_usd=reserved_before_usd)
    profile = plan["profile"]
    effort = profile.get("reasoning_effort", "none")
    if (model != plan["model"] or runs != plan["runs"] or len(queries) != plan["cases"]
            or _sha(json.dumps(films, ensure_ascii=False)) != plan["catalog_payload_sha256"]
            or _fingerprint(queries) != plan["queries_payload_sha256"]):
        raise ValueError("Входы прогона не совпадают с согласованным планом.")
    token_reserves = []
    for item, row in zip(queries, plan["results"]):
        if (item["query"] != row["query"] or row["request_sha256"] != _fingerprint(
                _request(model, item["query"], films, profile["max_completion_tokens"], reasoning_effort=effort))):
            raise ValueError("Промпт или лимит запроса изменились после подготовки плана.")
        tokens = row["input_tokens_estimate"] + profile["max_completion_tokens"]
        if limiter is not None and tokens > limiter.tpm:
            raise ValueError("Запрос из плана превышает TPM; прогон не начат.")
        token_reserves.append(tokens)

    pick_options = {"max_completion_tokens": profile["max_completion_tokens"]}
    # Сохраняем прежний вызов для none, включая старые адаптеры pick_full.
    if effort != "none":
        pick_options["reasoning_effort"] = effort
    started = time.perf_counter()
    results, api_rows, outcomes = [], [], Counter()
    rejected_count = 0
    stop_reason = None
    waited_before = limiter.waited_seconds if limiter is not None else 0
    journal = Path("calls.jsonl")
    film_ids = [film["id"] for film in films]
    for run in range(1, runs + 1):
        for index, item in enumerate(queries):
            if stop_reason is None and limiter is not None:
                try:
                    limiter.acquire(token_reserves[index])
                except api_limits.LimitWaitExceeded:
                    stop_reason = "wait_limit"
            if stop_reason is not None:
                outcomes["not_attempted"] += 1
                results.append({"query": item["query"], "run": run, "expect": item["expect"],
                                "outcome": "not_attempted", "ids": [], "passed": False,
                                "seconds": 0, "api_attempted": False})
                continue
            attempt = time.perf_counter()
            offset = journal.stat().st_size if journal.exists() else 0
            with contextlib.redirect_stdout(io.StringIO()):
                outcome, ids = pick_full(client, model, item["query"], films, **pick_options)
            seconds = time.perf_counter() - attempt
            row = _full_trace(_new_journal_rows(journal, offset), model, item["query"], outcome, film_ids,
                              reasoning_effort=effort)
            api_rows.append(row)
            rejected_count += sum(fid not in known for fid in row.get("rejected", []))
            outcomes[outcome] += 1
            results.append({"query": item["query"], "run": run, "expect": item["expect"],
                            "outcome": outcome, "ids": ids,
                            "passed": evaluate(outcome, ids, item["expect"]), "seconds": seconds,
                            "api_attempted": True})
            if outcome == "error_429":
                details = row.get("api_error") or {}
                kind = details.get("kind", "unknown")
                if kind == "rate_limit" and limiter is not None:
                    delays = [details[field] for field in (
                        "retry_after_seconds", "reset_requests_seconds", "reset_tokens_seconds",
                        "reset_project_tokens_seconds") if field in details]
                    limiter.defer(max(delays, default=60))
                else:
                    stop_reason = {"quota": "quota", "rate_limit": "rate_limit"}.get(kind, "unknown_429")
    report = {"mode": "full_catalog", "model": model, "runs": runs, "cases": len(queries),
            "total": len(results), "seconds": time.perf_counter() - started,
            "attempted": len(api_rows), "unattempted": len(results) - len(api_rows), "stop_reason": stop_reason,
            "budget_usd": str(_money(budget_usd)), "reserved_before_usd": str(_money(reserved_before_usd)),
            "outcomes": dict(outcomes),
            "errors": sum(count for outcome, count in outcomes.items() if outcome not in {"ok", "no_match"}),
            "expectations": _metric(row["passed"] for row in results),
            "rejected_ids": rejected_count, "api": summarize(api_rows),
            "estimated_usage_usd": _usage_cost(api_rows, profile), "results": results, "plan": deepcopy(plan)}
    if limiter is not None:
        report["rate_limits"] = {"rpm": limiter.rpm, "tpm": limiter.tpm,
                                 "max_wait_seconds": limiter.max_wait_seconds,
                                 "wait_seconds": limiter.waited_seconds - waited_before}
    return report


def _report_signature(report, mode):
    try:
        runs, cases = _positive_int(report["runs"]), _positive_int(report["cases"])
        results = report["results"]
        if (report["mode"] != mode or type(report["total"]) is not int or report["total"] != runs*cases
                or not isinstance(results, list) or len(results) != report["total"]):
            raise ValueError("Режим или размер отчёта не подходит для сравнения.")
        hashes = [report["inputs"][field]["sha256"] for field in ("catalog", "queries")]
        if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes):
            raise ValueError("Для сравнения нужны SHA-256 фактических входных файлов.")
        sequence = [(row["query"], row["run"], row["expect"]) for row in results]
        identities = [(query, run) for query, run, expect in sequence]
        if (len(set(identities)) != len(identities)
                or any(not isinstance(query, str) or not query.strip() or type(run) is not int
                       or not 1 <= run <= runs or not isinstance(expect, dict) or not expect
                       for query, run, expect in sequence)
                or any(sum(row["run"] == run for row in results) != cases for run in range(1, runs + 1))):
            raise ValueError("В отчёте неполный или повторяющийся набор запросов.")
        return hashes, runs, cases, report["total"], sequence
    except (KeyError, TypeError) as error:
        raise ValueError("Неполный отчёт для сравнения.") from error


def compare_reports(local, cloud):
    """Сопоставление методов и моделей, не причинный эксперимент одного фактора."""
    if _report_signature(local, "pipeline") != _report_signature(cloud, "full_catalog"):
        raise ValueError("Отчёты относятся к разным входам, повторам или ожиданиям.")
    comparison = {"inputs": deepcopy(local["inputs"]),
                  "runs": local["runs"], "cases": local["cases"], "total": local["total"],
                  "note": "Модели и способы передачи каталога различаются; эффект одного отбора не изолирован."}
    for name, report in (("local", local), ("cloud", cloud)):
        try:
            section = {"model": report["model"], "seconds": report["seconds"], "api": deepcopy(report["api"]),
                       "expectations": _metric(evaluate(row["outcome"], row["ids"], row["expect"])
                                               for row in report["results"]),
                       "retrieval": deepcopy(report.get("retrieval")) if name == "local" else None}
        except (KeyError, TypeError) as error:
            raise ValueError("В отчёте отсутствуют результаты или метрики.") from error
        if "estimated_usage_usd" in report:
            section["estimated_usage_usd"] = report["estimated_usage_usd"]
        comparison[name] = section
    return comparison
