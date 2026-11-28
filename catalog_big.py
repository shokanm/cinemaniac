"""Нормализация одной строки CMU. Импорт не читает файлы и не загружает данные."""

import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation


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
