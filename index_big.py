"""Подготовка локального индекса Epic. Импорт не загружает модель или данные."""

import argparse
import hashlib
import json
import math
import re
import time
from numbers import Real
from pathlib import Path

import retrieval
from catalog_big import _json_bytes, _output_paths, _validate_films, _write_outputs


def build_index(films, encoder, revision, batch_size=32):
    """Кодирует уникальные passage переданным encoder без чтения старого индекса."""
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Нужна точная 40-символьная ревизия encoder.")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Размер пакета должен быть положительным целым.")
    ids, texts = set(), {}
    for film in films:
        fid = film["id"]
        if type(fid) not in (str, int) or fid in ids:
            raise ValueError("Некорректный или повторяющийся ID каталога.")
        ids.add(fid)
        if (not isinstance(film["title"], str) or not film["title"].strip()
                or not isinstance(film["description"], str) or not film["description"].strip()):
            raise ValueError("Для индекса нужны название и описание фильма.")
        text = f"passage: {film['title']}\n{film['description']}"
        texts.setdefault(hashlib.sha256(text.encode("utf-8")).hexdigest(), text)
    values = encoder.encode(list(texts.values()), batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=False) if texts else []
    try:
        if len(values) != len(texts):
            raise ValueError("Encoder вернул не все векторы.")
        vectors = {}
        for key, value in zip(texts, values):
            vector = list(value)
            if (len(vector) != 384 or any(not isinstance(number, Real) or isinstance(number, bool)
                                        for number in vector)):
                raise ValueError("Вектор должен содержать 384 числовых значения.")
            vector = [float(number) for number in vector]
            length = math.hypot(*vector)
            if not math.isfinite(length) or length == 0:
                raise ValueError("Нулевой или нечисловой вектор encoder.")
            vectors[key] = [number / length for number in vector]
    except (TypeError, OverflowError) as error:
        raise ValueError("Некорректный формат векторов encoder.") from error
    return {"model": retrieval.MODEL_NAME, "revision": revision, "vectors": vectors}


def prepare_index(catalog_path, output_dir, batch_size=32):
    """Создаёт индекс и манифест, используя только подготовленные локальные веса."""
    paths = _output_paths(output_dir, "epic_index.json", "index_manifest.json")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Размер пакета должен быть положительным целым.")
    catalog_bytes = Path(catalog_path).read_bytes()
    films = json.loads(catalog_bytes.decode("utf-8"))
    _validate_films(films)
    if not films:
        raise ValueError("Каталог для индекса не должен быть пустым.")
    started = time.perf_counter()
    encoder, revision = retrieval._encoder()
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    document = build_index(films, encoder, revision, batch_size)
    encode_seconds = time.perf_counter() - started
    index_bytes = _json_bytes(document)
    manifest = {
        "model": document["model"], "revision": revision,
        "catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "film_ids": [film["id"] for film in films], "film_count": len(films),
        "passage_count": len(document["vectors"]), "dimension": 384,
        "batch_size": batch_size, "max_seq_length": 512, "normalize_embeddings": True,
        "load_seconds": load_seconds, "encode_seconds": encode_seconds,
    }
    _write_outputs(paths, (index_bytes, _json_bytes(manifest)))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description="Сборка индекса Epic локальным encoder")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        paths = prepare_index(args.catalog, args.output_dir)
    except (OSError, ValueError, RuntimeError) as error:
        message = ("Результат уже существует; выберите новую выходную папку."
                   if isinstance(error, FileExistsError) else
                   "Не удалось построить индекс. Проверьте каталог и подготовленные локальные веса.")
        print(message)
        return 2
    print(f"Индекс: {paths[0]}; манифест: {paths[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
