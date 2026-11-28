"""E-07/E-08: отбор без API. Заглушка векторов не доказывает качество E5."""

import importlib
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def retrieval():
    return importlib.import_module("retrieval")


@pytest.fixture
def epic_films(films):
    settings = [
        ("alpha family on a river", 1990, 90, ["семейный"], ["казахский"]),
        ("beta astronauts in space", 2005, 120, ["фантастика"], ["английский"]),
        ("gamma village friends", 2010, 85, ["комедия"], ["казахский"]),
        ("delta abandoned station", 2020, 100, ["фантастика", "ужасы"], ["русский"]),
    ]
    return [{**films[0], "id": f"epic-{n}", "title": f"Fictional title {n}",
             "description": description, "year": year, "minutes": minutes,
             "genres": genres, "languages": languages}
            for n, (description, year, minutes, genres, languages) in enumerate(settings, 1)]


@pytest.fixture
def encoder(retrieval, monkeypatch):
    seen = []

    def encode(texts):
        seen.extend(texts)
        vectors = []
        for text in texts:
            if text.startswith("query: "):
                vectors.append([1.0, 0.0])
            elif "alpha" in text:
                vectors.append([10.0, 10.0])
            elif "beta" in text:
                vectors.append([1.0, 0.0])
            elif "gamma" in text:
                vectors.append([-1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    monkeypatch.setattr(retrieval, "encode_texts", encode)
    return seen


@pytest.mark.parametrize("query,expected", [
    ("до 90 минут", {"max_minutes": 90}),
    ("90 минуттан аспайтын фильм", {"max_minutes": 90}),
    ("с 2000 по 2010", {"year_from": 2000, "year_to": 2010}),
    ("на казахском без ужасов", {"languages": ["казахский"], "exclude_genres": ["ужасы"]}),
    ("қазақ тілінде, қорқынышты емес", {"languages": ["казахский"], "exclude_genres": ["ужасы"]}),
    ("семейный фильм", {"must_genres": ["семейный"]}),
])
def test_explicit_constraints_in_russian_and_kazakh(retrieval, query, expected):
    assert retrieval.query_filters(query) == expected


def test_cosine_ranking_uses_descriptions_not_vector_magnitude(kino, epic_films, encoder):
    original = deepcopy(epic_films)
    assert kino.candidates("story", epic_films, 4) == ["epic-2", "epic-1", "epic-4", "epic-3"]
    assert epic_films == original
    assert not Path("calls.jsonl").exists()


def test_hard_constraints_apply_together_before_ranking(kino, epic_films, encoder):
    query = "на казахском до 90 минут без ужасов с 1990 по 2010"
    assert kino.candidates(query, epic_films) == ["epic-1", "epic-3"]


@pytest.mark.parametrize("query", ["история о семье у реки", "өзендегі отбасы туралы оқиға"])
def test_original_multilingual_query_and_passages_reach_encoder(kino, epic_films, encoder, query):
    kino.candidates(query, epic_films)
    assert f"query: {query}" in encoder
    for film in epic_films:
        assert any(text.startswith("passage: ") and film["title"] in text
                   and film["description"] in text for text in encoder)


def test_ties_keep_input_order_and_id_types(kino, epic_films, encoder):
    tied = [{**film, "id": n, "description": "beta same description"}
            for n, film in enumerate(epic_films)]
    assert kino.candidates("story", tied, 3) == [0, 1, 2]


def test_limit_never_exceeds_thirty(kino, epic_films, encoder):
    large = [{**epic_films[1], "id": f"large-{n}"} for n in range(45)]
    assert kino.candidates("story", large) == [f"large-{n}" for n in range(30)]
    assert kino.candidates("story", large, 100) == [f"large-{n}" for n in range(30)]
    assert kino.candidates("story", large, 2) == ["large-0", "large-1"]


@pytest.mark.parametrize("k", [-1, True, 1.5, "3"])
def test_invalid_k_is_rejected(kino, epic_films, encoder, k):
    with pytest.raises(ValueError):
        kino.candidates("story", epic_films, k)


@pytest.mark.parametrize("query,empty,k", [
    ("story", True, 30), ("story", False, 0),
    ("до 1 минут", False, 30), ("с 2025 по 1900", False, 30),
])
def test_empty_selection_needs_no_encoder(kino, epic_films, retrieval, monkeypatch, query, empty, k):
    def forbidden(texts):
        pytest.fail("Пустому отбору не нужен encoder")

    monkeypatch.setattr(retrieval, "encode_texts", forbidden)
    assert kino.candidates(query, [] if empty else epic_films, k) == []


def test_passed_catalog_and_changed_description_cannot_use_stale_vectors(kino, epic_films, encoder):
    assert kino.candidates("story", epic_films, 1) == ["epic-2"]
    changed = deepcopy(epic_films)
    changed[0]["description"] = "beta new description"
    changed[1]["description"] = "gamma changed description"
    assert kino.candidates("story", changed, 1) == ["epic-1"]
    assert kino.candidates("story", [changed[3]], 1) == ["epic-4"]
