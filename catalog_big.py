"""Локальная нормализация и сборка CMU. Импорт не читает файлы и не загружает данные."""

import argparse
import gzip
import hashlib
import json
import re
import zlib
from collections import Counter
from copy import deepcopy
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit


# Только явные соответствия общему словарю films.json. Неизвестное не угадываем.
LANGUAGES = {
    "English Language": "английский",
    "Spanish Language": "испанский",
    "Kazakh Language": "казахский",
    "Korean Language": "корейский",
    "German Language": "немецкий",
    "Persian Language": "персидский",
    "Russian Language": "русский",
    "Northern Sami Language": "северносаамский",
    "French Language": "французский",
    "Japanese Language": "японский",
}

COUNTRIES = {
    "Belarus": "Беларусь",
    "United Kingdom": "Великобритания",
    "Hungary": "Венгрия",
    "Germany": "Германия",
    "Jordan": "Иордания",
    "Iran": "Иран",
    "Spain": "Испания",
    "Kazakhstan": "Казахстан",
    "Canada": "Канада",
    "Luxembourg": "Люксембург",
    "Mexico": "Мексика",
    "Poland": "Польша",
    "Russia": "Россия",
    "United States of America": "США",
    "France": "Франция",
    "Switzerland": "Швейцария",
    "South Korea": "Южная Корея",
    "Japan": "Япония",
}

GENRES = {
    "War film": "военный",
    "Drama": "драма",
    "Historical fiction": "исторический",
    "Comedy": "комедия",
    "Romance Film": "мелодрама",
    "Musical": "музыкальный",
    "Animation": "мультфильм",
    "Adventure": "приключения",
    "Family Film": "семейный",
    "Thriller": "триллер",
    "Horror": "ужасы",
    "Science Fiction": "фантастика",
    "Fantasy": "фэнтези",
}


def _mapped_values(raw: str, mapping: dict[str, str]) -> list[str]:
    values = json.loads(raw)
    if not isinstance(values, dict) or not values:
        raise ValueError("Отсутствует словарь метаданных.")
    result = []
    for value in values.values():
        if not isinstance(value, str) or value not in mapping:
            raise ValueError("Значение отсутствует в таблице соответствий.")
        mapped = mapping[value]
        if mapped not in result:
            result.append(mapped)
    return result


def _source_year(raw: str) -> int:
    # CMU хранит даты с разной точностью: год, год-месяц, полная дата.
    if not re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}(?:-[0-9]{2})?)?", raw):
        raise ValueError("Неверная дата источника.")
    parts = [int(part) for part in raw.split("-")]
    return date(*(parts + [1] * (3 - len(parts)))).year


def _description(summary: str) -> str:
    text = summary.strip()
    if len(text) > 800:
        # Граница после последнего целого слова; никаких дописанных фактов.
        boundary = max((i for i, char in enumerate(text[:801]) if char.isspace()), default=0)
        text = text[:boundary].rstrip()
    if not text:
        raise ValueError("Отсутствует пригодное описание.")
    return text


def normalize_cmu(row: list[str], summary: str) -> dict | None:
    """Преобразует девять TSV-столбцов CMU либо возвращает None для пропуска.

    JSON-словарями являются столбцы languages, countries и genres.
    Сборка каталога, подсчёт пропусков и запись манифеста выполняются отдельно.
    """
    if (not isinstance(row, (list, tuple)) or len(row) != 9
            or not all(isinstance(value, str) for value in row)
            or not isinstance(summary, str)):
        return None
    wikipedia_id, _, title, released, _, runtime, languages, countries, genres = row
    wikipedia_id, title = wikipedia_id.strip(), title.strip()
    if not re.fullmatch(r"[1-9][0-9]*", wikipedia_id) or not title:
        return None
    try:
        minutes = Decimal(runtime.strip())
        if not minutes.is_finite() or minutes <= 0 or minutes != minutes.to_integral_value():
            return None
        return {
            "id": f"cmu-{wikipedia_id}",
            "title": title,
            "year": _source_year(released.strip()),
            "minutes": int(minutes),
            "genres": _mapped_values(genres, GENRES),
            "countries": _mapped_values(countries, COUNTRIES),
            "languages": _mapped_values(languages, LANGUAGES),
            "description": _description(summary),
        }
    except (ValueError, InvalidOperation):
        return None


def _validate_films(films):
    # Проверяем поля, сохраняя исходные записи и дополнительные поля без изменений.
    from pydantic import TypeAdapter
    from kino import Film

    TypeAdapter(list[Film]).validate_python(films)
    ids = [film["id"] for film in films]
    if len(ids) != len(set(ids)):
        raise ValueError("Повтор ID в исходном каталоге.")


def build_catalog(metadata_rows, summaries, base_films, links, new_count=1000):
    """Сохраняет Common и добавляет заданное число пригодных записей CMU."""
    if type(new_count) is not int or new_count <= 0:
        raise ValueError("Число новых фильмов должно быть положительным целым.")
    if not isinstance(summaries, dict) or not isinstance(links, dict):
        raise ValueError("Описания и проверенные связи должны быть словарями.")
    _validate_films(base_films)
    base_ids = {film["id"] for film in base_films}
    rows, skipped, total = {}, Counter(), 0
    for row in metadata_rows:
        total += 1
        if (not isinstance(row, (list, tuple)) or len(row) != 9
                or not all(isinstance(value, str) for value in row)
                or not re.fullmatch(r"[1-9][0-9]*", row[0].strip())):
            skipped["invalid_metadata"] += 1
            continue
        source_id = row[0].strip()
        if source_id in rows:
            if list(row) != rows[source_id]:
                raise ValueError("Конфликт метаданных одного исходного ID.")
            skipped["duplicate_id"] += 1
        else:
            rows[source_id] = list(row)

    for source_id, evidence in links.items():
        if (source_id not in rows or not isinstance(evidence, dict)
                or not isinstance(evidence.get("film_id"), str) or evidence["film_id"] not in base_ids
                or not isinstance(evidence.get("source"), str)):
            raise ValueError("Некорректная связь исходного ID с Common.")
        url = urlsplit(evidence["source"])
        if url.scheme not in {"http", "https"} or not url.netloc:
            raise ValueError("Для связи необходимо свидетельство сверки по HTTP(S).")

    eligible = []
    for source_id in sorted(rows, key=int):
        if source_id in links:
            skipped["linked_common"] += 1
            continue
        summary = summaries.get(source_id)
        if not isinstance(summary, str) or not summary.strip():
            skipped["missing_summary"] += 1
            continue
        film = normalize_cmu(rows[source_id], summary)
        if film is None:
            skipped["invalid_metadata"] += 1
            continue
        if film["id"] in base_ids:
            raise ValueError("ID новой записи сталкивается с ID исходного каталога.")
        eligible.append(film)
    if len(eligible) < new_count:
        raise ValueError("Недостаточно пригодных новых фильмов для заданного размера каталога.")
    if len(eligible) > new_count:
        skipped["not_selected"] = len(eligible) - new_count
    added = eligible[:new_count]
    selection = {"rows_total": total, "base_count": len(base_films), "added": len(added),
                 "selected_ids": [film["id"] for film in added], "skipped": dict(skipped)}
    return deepcopy(base_films) + added, selection


def _output_paths(output_dir, *names):
    paths = tuple(Path(output_dir) / name for name in names)
    if any(path.exists() or path.is_symlink() for path in paths):
        raise FileExistsError("Результат уже существует; выберите новую выходную папку.")
    return paths


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_outputs(paths, payloads):
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for path, payload in zip(paths, payloads):
            # Exclusive create сохраняет чужой файл даже при появлении после проверки.
            with path.open("xb") as file:
                created.append(path)
                file.write(payload)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def _tsv_text(path, raw):
    try:
        return (gzip.decompress(raw) if Path(path).suffix == ".gz" else raw).decode("utf-8")
    except (OSError, EOFError, zlib.error, UnicodeError) as error:
        raise ValueError("Исходный TSV или gzip-файл не читается.") from error


def prepare_catalog(metadata_path, summaries_path, base_path, links_path, output_dir, new_count=1000):
    """Собирает новые файлы только из явно переданных локальных источников."""
    paths = _output_paths(output_dir, "films_big.json", "catalog_manifest.json")
    inputs = {"metadata": Path(metadata_path), "summaries": Path(summaries_path),
              "base": Path(base_path), "links": Path(links_path)}
    raw = {key: path.read_bytes() for key, path in inputs.items()}
    metadata = [line.split("\t") for line in _tsv_text(metadata_path, raw["metadata"]).splitlines()
                if line.strip()]
    summaries = {}
    for line in _tsv_text(summaries_path, raw["summaries"]).splitlines():
        if not line.strip():
            continue
        source_id, separator, summary = line.partition("\t")
        source_id = source_id.strip()
        if not separator or not re.fullmatch(r"[1-9][0-9]*", source_id):
            raise ValueError("Некорректная строка описаний CMU.")
        if source_id in summaries and summaries[source_id] != summary:
            raise ValueError("Конфликт описаний одного исходного ID.")
        summaries[source_id] = summary
    base = json.loads(raw["base"].decode("utf-8"))
    links = json.loads(raw["links"].decode("utf-8"))
    films, selection = build_catalog(metadata, summaries, base, links, new_count)
    catalog_bytes = _json_bytes(films)
    manifest = {
        "source": {"url": "https://www.cs.cmu.edu/~ark/personas/",
                   "license": "https://creativecommons.org/licenses/by-sa/3.0/us/"},
        "inputs": {key: {"file": path.name, "sha256": hashlib.sha256(raw[key]).hexdigest()}
                   for key, path in inputs.items()},
        "selection": selection,
        "links": links,
        "mapping_tables": {"genres": GENRES, "countries": COUNTRIES, "languages": LANGUAGES},
        "description_max_chars": 800,
        "catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
    }
    _write_outputs(paths, (catalog_bytes, _json_bytes(manifest)))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальная сборка большого каталога CMU")
    for name in ("metadata", "summaries", "base", "links", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        paths = prepare_catalog(args.metadata, args.summaries, args.base, args.links, args.output_dir)
    except (OSError, ValueError) as error:
        message = ("Результат уже существует; выберите новую выходную папку."
                   if isinstance(error, FileExistsError) else
                   "Не удалось собрать каталог. Проверьте входные файлы, связи и размер набора.")
        print(message)
        return 2
    print(f"Каталог: {paths[0]}; манифест: {paths[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
