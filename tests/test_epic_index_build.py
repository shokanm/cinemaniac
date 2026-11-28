"""E-16–E-18: индекс на вымышленных текстах и заглушке encoder, без API."""

import hashlib
import importlib
import json
import math
from copy import deepcopy
from pathlib import Path

import pytest


REVISION = "a" * 40  # Фиктивная ревизия только для тестов, не provenance настоящих весов.
MODEL = "intfloat/multilingual-e5-small"


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **options):
        self.calls.append((list(texts), options))
        return [[3.0, 4.0] + [0.0] * 382 for text in texts]


@pytest.fixture
def indexer():
    return importlib.import_module("index_big")


def passage(film):
    return f"passage: {film['title']}\n{film['description']}"


def key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_index_uses_exact_passage_and_normalizes_encoder_vectors(indexer, films):
    encoder = Encoder()
    before = deepcopy(films)
    document = indexer.build_index(films, encoder, REVISION, batch_size=2)
    assert films == before
    assert document["model"] == MODEL and document["revision"] == REVISION
    assert set(document["vectors"]) == {key(passage(f)) for f in films}
    assert encoder.calls == [([passage(f) for f in films],
                              {"batch_size": 2, "normalize_embeddings": True, "show_progress_bar": False})]
    for vector in document["vectors"].values():
        assert len(vector) == 384
        assert vector[:2] == pytest.approx([0.6, 0.8])
        assert math.hypot(*vector) == pytest.approx(1.0)
    assert list(Path.cwd().iterdir()) == []


def test_equal_texts_are_encoded_once_and_changed_description_has_new_key(indexer, films):
    duplicate = {**deepcopy(films[0]), "id": "another-id"}
    changed = {**deepcopy(films[0]), "id": "changed-id", "description": "Жаңа вымышленное описание."}
    encoder = Encoder()
    document = indexer.build_index([films[0], duplicate, changed], encoder, REVISION)
    assert encoder.calls[0][0] == [passage(films[0]), passage(changed)]
    assert len(document["vectors"]) == 2
    assert key(passage(films[0])) != key(passage(changed))


@pytest.mark.parametrize("kind", ["missing", "dimension", "zero", "nan", "inf", "text", "empty"])
def test_invalid_encoder_output_cannot_be_saved_as_success(indexer, films, kind):
    class BrokenEncoder:
        def encode(self, texts, **options):
            values = [[1.0] + [0.0] * 383 for text in texts]
            if kind == "missing":
                return values[:-1]
            if kind == "dimension":
                values[0] = [1.0] * 383
            elif kind == "zero":
                values[0] = [0.0] * 384
            elif kind == "empty":
                values[0] = []
            else:
                values[0][0] = {"nan": float("nan"), "inf": float("inf"), "text": "invalid"}[kind]
            return values

    with pytest.raises(ValueError):
        indexer.build_index(films, BrokenEncoder(), REVISION)


@pytest.mark.parametrize("revision", ["bad", "a" * 39, "g" * 40])
def test_invalid_revision_is_rejected_before_encoding(indexer, films, revision):
    encoder = Encoder()
    with pytest.raises(ValueError):
        indexer.build_index(films, encoder, revision)
    assert encoder.calls == []


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_invalid_batch_size_is_rejected_before_encoding(indexer, films, batch_size):
    encoder = Encoder()
    with pytest.raises(ValueError):
        indexer.build_index(films, encoder, REVISION, batch_size=batch_size)
    assert encoder.calls == []


def test_duplicate_ids_are_not_hidden_by_text_deduplication(indexer, films):
    duplicate = deepcopy(films[0])
    duplicate["description"] = "A different fictional source story."
    with pytest.raises(ValueError):
        indexer.build_index([films[0], duplicate], Encoder(), REVISION)


def test_encoder_failure_is_not_replaced_with_empty_success(indexer, films):
    class UnavailableEncoder:
        def encode(self, texts, **options):
            raise RuntimeError("unit encoder failure")

    with pytest.raises(RuntimeError):
        indexer.build_index(films, UnavailableEncoder(), REVISION)


def prepare_paths(tmp_path, films):
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(films, ensure_ascii=False))
    return catalog, tmp_path / "output"


def test_local_preparation_bootstraps_without_old_index_and_records_manifest(indexer, films, tmp_path, monkeypatch):
    import retrieval

    encoder = Encoder()
    monkeypatch.setattr(retrieval, "_encoder", lambda: (encoder, REVISION))
    monkeypatch.setattr(retrieval, "_passages", lambda revision: pytest.fail("Сборка не должна читать старый индекс"))
    catalog, output = prepare_paths(tmp_path, films)
    before = catalog.read_bytes()
    index_path, manifest_path = indexer.prepare_index(catalog, output)
    assert index_path == output / "epic_index.json"
    assert manifest_path == output / "index_manifest.json"
    assert catalog.read_bytes() == before
    document = json.loads(index_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    assert document["revision"] == manifest["revision"] == REVISION
    assert document["model"] == manifest["model"] == MODEL
    assert manifest["catalog_sha256"] == hashlib.sha256(before).hexdigest()
    assert manifest["index_sha256"] == hashlib.sha256(index_path.read_bytes()).hexdigest()
    assert manifest["film_ids"] == [f["id"] for f in films]
    assert manifest["film_count"] == manifest["passage_count"] == len(films)
    assert manifest["dimension"] == 384 and manifest["batch_size"] == 32
    assert manifest["max_seq_length"] == 512 and manifest["normalize_embeddings"] is True
    assert manifest["load_seconds"] >= 0 and manifest["encode_seconds"] >= 0
    assert not Path("calls.jsonl").exists()


@pytest.mark.parametrize("existing", ["epic_index.json", "index_manifest.json"])
def test_index_preparation_preserves_existing_results(indexer, films, tmp_path, monkeypatch, existing):
    import retrieval

    monkeypatch.setattr(retrieval, "_encoder", lambda: pytest.fail("Сначала нужен отказ от перезаписи"))
    catalog, output = prepare_paths(tmp_path, films)
    output.mkdir()
    old = output / existing
    old.write_bytes(b"old index result\n")
    with pytest.raises(FileExistsError):
        indexer.prepare_index(catalog, output)
    assert old.read_bytes() == b"old index result\n"
    assert sorted(p.name for p in output.iterdir()) == [existing]


def test_missing_local_weights_create_no_output(indexer, films, tmp_path, monkeypatch):
    import retrieval

    def unavailable():
        raise RuntimeError("Веса не подготовлены")

    monkeypatch.setattr(retrieval, "_encoder", unavailable)
    catalog, output = prepare_paths(tmp_path, films)
    with pytest.raises(RuntimeError):
        indexer.prepare_index(catalog, output)
    assert not list(output.glob("*.json"))


def test_broken_encoder_creates_no_index_or_manifest(indexer, films, tmp_path, monkeypatch):
    import retrieval

    class BrokenEncoder:
        def encode(self, texts, **options):
            return []

    monkeypatch.setattr(retrieval, "_encoder", lambda: (BrokenEncoder(), REVISION))
    catalog, output = prepare_paths(tmp_path, films)
    with pytest.raises(ValueError):
        indexer.prepare_index(catalog, output)
    assert not list(output.glob("*.json"))


def test_saved_index_is_compatible_with_existing_candidates(indexer, kino, films, tmp_path, monkeypatch):
    import retrieval

    class SemanticEncoder(Encoder):
        def encode(self, texts, **options):
            self.calls.append((list(texts), options))
            return [([1.0, 0.0] if text.startswith("query: ") or "beta" in text else [0.0, 1.0])
                    + [0.0] * 382 for text in texts]

    sample = [{**films[0], "description": "alpha fictional river story"},
              {**films[1], "description": "beta fictional space story"}]
    encoder = SemanticEncoder()
    monkeypatch.setattr(retrieval, "_encoder", lambda: (encoder, REVISION))
    catalog, output = prepare_paths(tmp_path, sample)
    index_path, _ = indexer.prepare_index(catalog, output)
    before = index_path.read_bytes()
    monkeypatch.setattr(retrieval, "INDEX_PATH", index_path)
    retrieval._passages.cache_clear()
    try:
        count = len(encoder.calls)
        assert kino.candidates("ғарыш туралы оқиға", sample, 2) == [sample[1]["id"], sample[0]["id"]]
        assert len(encoder.calls) == count + 1
        assert encoder.calls[-1][0] == ["query: ғарыш туралы оқиға"]
        assert index_path.read_bytes() == before
    finally:
        retrieval._passages.cache_clear()


@pytest.mark.parametrize("args,code", [(["--help"], 0), ([], 2)])
def test_index_cli_help_and_required_paths(indexer, args, code):
    with pytest.raises(SystemExit) as result:
        indexer.main(args)
    assert result.value.code == code


@pytest.mark.parametrize("error", [ValueError("unit input"), FileExistsError("unit existing")])
def test_index_cli_reports_preparation_errors(indexer, films, tmp_path, monkeypatch, capsys, error):
    catalog, output = prepare_paths(tmp_path, films)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(indexer, "prepare_index", fail)
    assert indexer.main(["--catalog", str(catalog), "--output-dir", str(output)]) == 2
    assert capsys.readouterr().out.strip()
