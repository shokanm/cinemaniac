"""Локальный поиск Epic. Импорт не читает каталог, индекс или веса модели."""

import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_PATH = ROOT / "models" / "multilingual-e5-small"
INDEX_PATH = ROOT / "epic_index.json"


class EncoderUnavailable(RuntimeError):
    """Необязательные ресурсы E5 отсутствуют."""


THEMES = {
    "семья": "family", "отбасы": "family",
    "космос": "space", "ғарыш": "space",
    "суд": "court", "сот": "court",
}

# Это ограниченная грамматика явных условий, а не разбор всего естественного языка.
GENRES = {
    "военный": r"военный",
    "драма": r"драма",
    "исторический": r"исторический",
    "комедия": r"комедия",
    "мелодрама": r"мелодрама",
    "музыкальный": r"музыкальный",
    "мультфильм": r"мультфильм",
    "приключения": r"приключения",
    "семейный": r"семейный",
    "триллер": r"триллер",
    "ужасы": r"ужасы|ужасов|қорқынышты",
    "фантастика": r"фантастика",
    "фэнтези": r"фэнтези",
}


def query_filters(query):
    """Возвращает только явно распознанные поля Filters, без API."""
    text = query.casefold().replace("ё", "е")
    result = {}
    minutes = [int(value) for value in re.findall(
        r"\bдо\s+([0-9]+)\s+минут(?:у|ы)?\b", text)]
    minutes.extend(int(value) for value in re.findall(
        r"\b([0-9]+)\s+минуттан\s+аспайтын\b", text))
    if minutes:
        result["max_minutes"] = min(minutes)
    years = re.findall(r"\bс\s+([0-9]{4})\s+по\s+([0-9]{4})\b", text)
    if years:
        result["year_from"] = max(int(start) for start, _ in years)
        result["year_to"] = min(int(end) for _, end in years)
    if re.search(r"\b(?:на\s+казахском|қазақ\s+тілінде)\b", text):
        result["languages"] = ["казахский"]

    must, exclude = [], []
    for genre, pattern in GENRES.items():
        for match in re.finditer(
                rf"\b(?:(без|кроме|не)\s+)?(?:{pattern})\b(?:\s+(емес)\b)?", text):
            target = exclude if match.group(1) or match.group(2) else must
            if genre not in target:
                target.append(genre)
    if exclude:
        result["exclude_genres"] = exclude
    if must:
        result["must_genres"] = must
    return result


@lru_cache(maxsize=1)
def _encoder():
    """Только заранее подготовленная локальная копия с записанной ревизией."""
    if not MODEL_PATH.exists():
        raise EncoderUnavailable("Локальная модель E5 отсутствует.")
    try:
        provenance = json.loads((MODEL_PATH / "provenance.json").read_text(encoding="utf-8"))
        revision = provenance["revision"]
        if (provenance["model"] != MODEL_NAME or not isinstance(revision, str)
                or not re.fullmatch(r"[0-9a-f]{40}", revision)):
            raise ValueError("Неверная ревизия encoder.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Локальный encoder не подготовлен: нужны веса и provenance.json.") from error
    if not (MODEL_PATH / "model.safetensors").exists():
        raise EncoderUnavailable("Локальные веса E5 отсутствуют.")
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as error:
        if error.name == "sentence_transformers":
            raise EncoderUnavailable("Пакет sentence-transformers отсутствует.") from error
        raise RuntimeError("Нарушены зависимости локального encoder.") from error
    except ImportError as error:
        raise RuntimeError("Не удалось импортировать локальный encoder.") from error
    try:
        encoder = SentenceTransformer(str(MODEL_PATH), device="cpu", local_files_only=True,
                                      trust_remote_code=False, cache_folder=str(ROOT / ".cache" / "encoder"))
        encoder.max_seq_length = 512
    except (OSError, ValueError, RuntimeError) as error:
        raise RuntimeError("Не удалось загрузить локальные веса encoder; скачивание не выполнялось.") from error
    return encoder, revision


def _vector(value):
    try:
        vector = [float(number) for number in value]
    except (TypeError, ValueError, OverflowError) as error:
        raise RuntimeError("Неверный вектор поиска.") from error
    length = math.hypot(*vector)
    if not vector or not math.isfinite(length) or length == 0:
        raise RuntimeError("Вектор поиска пустой, нулевой или содержит нечисловые значения.")
    return [number / length for number in vector]


@lru_cache(maxsize=1)
def _passages(revision):
    """Заранее вычисленные векторы; при чужой ревизии индекс не используется."""
    if not INDEX_PATH.exists():
        raise RuntimeError("Локальный индекс не подготовлен: отсутствует epic_index.json.")
    try:
        document = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        if document["model"] != MODEL_NAME or document["revision"] != revision:
            raise ValueError("Ревизия индекса отличается от encoder.")
        vectors = document["vectors"]
        if not isinstance(vectors, dict):
            raise ValueError("Неверная структура индекса.")
        return {key: _vector(value) for key, value in vectors.items()}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Локальный индекс не читается или не соответствует encoder.") from error


def encode_texts(texts):
    """Точка подмены в unit-тестах. Никаких HTTP-вызовов и записи файлов."""
    encoder, revision = _encoder()
    cache = _passages(revision)
    keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
    missing = {key: text for key, text in zip(keys, texts)
               if not text.startswith("passage: ") or key not in cache}
    encoded = {}
    if missing:
        try:
            values = encoder.encode(list(missing.values()), normalize_embeddings=True,
                                    show_progress_bar=False)
            if len(values) != len(missing):
                raise ValueError("Encoder вернул не все векторы.")
            encoded = {key: _vector(value) for key, value in zip(missing, values)}
        except (OSError, ValueError, RuntimeError) as error:
            raise RuntimeError("Локальный encoder не смог обработать тексты.") from error
    result = []
    for key, text in zip(keys, texts):
        if key in encoded:
            vector = encoded[key]
            if text.startswith("passage: "):
                cache[key] = vector
        else:
            vector = cache[key]
        result.append(vector)
    return result


def _lexical_features(text):
    features = Counter()
    for word in re.findall(r"\w+", text.casefold().replace("ё", "е")):
        word = THEMES.get(word, word)
        features[("word", word)] += 1
        features.update(("tri", word[i:i + 3]) for i in range(len(word) - 2))
    return features


def lexical_ranked_ids(query, films, k):
    """TF-IDF по переданным карточкам, косинус с запросом."""
    if type(k) is not int or k < 0:
        raise ValueError("k должно быть целым неотрицательным числом.")
    if not films or k == 0:
        return []
    documents = [_lexical_features(f"{film['title']}\n{film['description']}") for film in films]
    frequency = Counter()
    for document in documents:
        frequency.update(document.keys())
    query_terms = _lexical_features(query)
    idf = {term: 1 + math.log((1 + len(films)) / (1 + frequency[term]))
           for term in frequency.keys() | query_terms.keys()}
    query_weights = {term: count * idf[term] for term, count in query_terms.items()}
    query_norm = math.hypot(*query_weights.values())

    def similarity(index):
        if not query_norm:
            return 0.0
        document = documents[index]
        norm = math.sqrt(sum((count * idf[term]) ** 2 for term, count in document.items()))
        if not norm:
            return 0.0
        dot = sum(weight * document[term] * idf[term] for term, weight in query_weights.items())
        return dot / (norm * query_norm)

    order = sorted(range(len(films)), key=similarity, reverse=True)
    return [films[index]["id"] for index in order[:min(k, 30)]]


def ranked_ids(query, films, k):
    texts = [f"query: {query}"] + [
        f"passage: {film['title']}\n{film['description']}" for film in films]
    try:
        values = encode_texts(texts)
    except EncoderUnavailable:
        return lexical_ranked_ids(query, films, k)
    if len(values) != len(texts):
        raise RuntimeError("Отсутствуют векторы запроса или описаний.")
    vectors = [_vector(value) for value in values]
    query_vector = vectors[0]
    if any(len(vector) != len(query_vector) for vector in vectors[1:]):
        raise RuntimeError("Размерности векторов поиска различаются.")
    scores = [sum(a * b for a, b in zip(query_vector, vector)) for vector in vectors[1:]]
    # sorted стабилен: равная близость сохраняет порядок переданного каталога.
    order = sorted(range(len(films)), key=lambda index: -scores[index])
    return [films[index]["id"] for index in order[:k]]
