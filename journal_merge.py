"""Добавление уже записанных вызовов при остановленных писателях журнала."""

import hashlib
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile


def _rows(data, *, source):
    required = ("model", "request", "outcome")
    if source:
        required += ("request_id", "time")
    for number, line in enumerate(data.splitlines(keepends=True), 1):
        row = json.loads(line.decode("utf-8"))
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip() for field in required
        ):
            raise ValueError(f"Строка {number}: отсутствует обязательное строковое поле.")
        if source and (row.get("mode") != "full_catalog" or row.get("step") != "choice"):
            raise ValueError(f"Строка {number}: требуется выбор по полному каталогу.")
        key = None
        if "request_id" in row:
            if not all(isinstance(row.get(field), str) for field in ("request_id", "step")):
                raise ValueError(f"Строка {number}: неверный идентификатор или шаг.")
            key = (row["model"], row["request_id"], row["step"])
        yield key, row, line


def append_verified_journal(destination, source, *, expected_sha256):
    destination, source = Path(destination), Path(source)
    if destination.samefile(source):
        raise ValueError("Источник и назначение совпадают.")
    original = source.read_bytes()
    if (not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256)
            or hashlib.sha256(original).hexdigest() != expected_sha256.lower()):
        raise ValueError("SHA-256 исходного журнала не совпадает.")

    before = destination.read_bytes()
    existing = {}
    for key, row, _ in _rows(before, source=False):
        if key is not None and existing.setdefault(key, row) != row:
            raise ValueError("Конфликт записей в журнале назначения.")

    seen = set()
    additions = []
    for key, row, line in _rows(original, source=True):
        if key in seen:
            raise ValueError("Повтор идентификатора в исходном журнале.")
        seen.add(key)
        if key not in existing:
            additions.append(line)
        elif existing[key] != row:
            raise ValueError("Запись с таким идентификатором имеет другое содержимое.")

    after = before
    if additions:
        separator = b"\n" if before and not before.endswith(b"\n") else b""
        after = before + separator + b"".join(additions)
        with NamedTemporaryFile(dir=destination.parent, delete=False, delete_on_close=False) as file:
            temp = Path(file.name)
            try:
                os.fchmod(file.fileno(), stat.S_IMODE(destination.stat().st_mode))
                file.write(after)
                file.flush()
                os.fsync(file.fileno())
                file.close()
                os.replace(temp, destination)
            finally:
                temp.unlink(missing_ok=True)

    return {
        "source_rows": len(seen),
        "appended": len(additions),
        "skipped": len(seen) - len(additions),
        "before_sha256": hashlib.sha256(before).hexdigest(),
        "after_sha256": hashlib.sha256(after).hexdigest(),
    }
