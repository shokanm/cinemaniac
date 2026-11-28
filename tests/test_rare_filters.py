"""Rare R-05–R-07: фильтрация полей каталога без модели и сети."""

from copy import deepcopy

import pytest
from pydantic import ValidationError


@pytest.fixture
def catalog(films):
    settings = [
        (1990, 90, ["комедия", "семейный"], ["казахский", "русский"]),
        (2005, 120, ["драма"], ["казахский"]),
        (2020, 150, ["ужасы", "триллер"], ["английский"]),
        (2010, 100, ["драма", "семейный"], ["французский"]),
        (2000, 110, ["драма", "приключения"], ["русский"]),
    ]
    return [{**films[0], "id": f"test-{i}", "title": f"Редкое тестовое кино {i}",
             "year": year, "minutes": minutes, "genres": genres, "languages": languages}
            for i, (year, minutes, genres, languages) in enumerate(settings, 1)]


def test_filter_fields_default_to_none(kino):
    schema = kino.Filters
    expected = {"max_minutes", "year_from", "year_to", "languages", "exclude_genres", "must_genres"}
    assert set(schema.model_fields) == expected
    assert schema().model_dump() == dict.fromkeys(expected)


@pytest.mark.parametrize("values,ids", [
    ({}, ["test-1", "test-2", "test-3", "test-4", "test-5"]),
    ({"max_minutes": 100}, ["test-1", "test-4"]),
    ({"year_from": 2000, "year_to": 2010}, ["test-2", "test-4", "test-5"]),
    ({"languages": ["казахский", "французский"]}, ["test-1", "test-2", "test-4"]),
    ({"must_genres": ["семейный", "комедия"]}, ["test-1"]),
    ({"exclude_genres": ["ужасы", "комедия"]}, ["test-2", "test-4", "test-5"]),
    ({"languages": [], "must_genres": [], "exclude_genres": []},
     ["test-1", "test-2", "test-3", "test-4", "test-5"]),
    ({"max_minutes": 120, "year_from": 2000, "year_to": 2010,
      "languages": ["казахский", "русский"], "must_genres": ["драма"],
      "exclude_genres": ["ужасы"]}, ["test-2", "test-5"]),
    ({"max_minutes": 1}, []),
])
def test_filtering_combines_conditions_without_mutating_catalog(kino, catalog, values, ids):
    original = deepcopy(catalog)
    filters = kino.Filters(**values)
    found = kino.filter_films(catalog, filters)
    assert [f["id"] for f in found] == ids
    assert [f["id"] for f in catalog if kino.matches_filters(f, filters)] == ids
    assert catalog == original
    assert found == [f for f in original if f["id"] in ids]


@pytest.mark.parametrize("values", [
    {"max_minutes": 0}, {"max_minutes": -1}, {"max_minutes": True},
    {"max_minutes": "90"}, {"year_from": 2010, "year_to": 2000},
    {"year_from": "2000"}, {"languages": "казахский"},
    {"must_genres": ["драма"], "exclude_genres": ["драма"]},
])
def test_invalid_filter_schema(kino, values):
    with pytest.raises(ValidationError):
        kino.Filters(**values)


@pytest.mark.parametrize("values", [
    {"languages": ["kazakh"]}, {"must_genres": ["family"]},
    {"exclude_genres": ["неизвестный жанр"]},
])
def test_filter_vocabulary_must_come_from_passed_catalog(kino, catalog, values):
    with pytest.raises(ValueError):
        kino.filter_films(catalog, kino.Filters(**values))
