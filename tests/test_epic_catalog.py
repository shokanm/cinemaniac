"""E-05: вымышленные строки формата CMU; настоящий датасет не нужен."""

import importlib
import json
from copy import deepcopy

import pytest


@pytest.fixture
def normalize():
    return importlib.import_module("catalog_big").normalize_cmu


@pytest.fixture
def source_row():
    return ["987654", "/m/unit", "Fictional River", "2001-05-06", "",
            "95.0", json.dumps({"/en": "English Language"}),
            json.dumps({"/us": "United States of America"}),
            json.dumps({"/drama": "Drama"})]


def test_normalization_uses_source_facts_and_common_vocabulary(normalize, source_row):
    original = deepcopy(source_row)
    film = normalize(source_row, "A fictional family crosses a river.")
    assert film == {"id": "cmu-987654", "title": "Fictional River", "year": 2001,
                    "minutes": 95, "genres": ["драма"], "countries": ["США"],
                    "languages": ["английский"],
                    "description": "A fictional family crosses a river."}
    assert source_row == original


@pytest.mark.parametrize("column,value", [
    (0, ""), (2, " "), (3, ""), (3, "not-a-date"),
    (5, ""), (5, "0"), (5, "95.5"), (5, "NaN"),
    (6, "not-json"), (6, "{}"),
    (7, json.dumps({"/x": "Unknown country"})),
    (8, json.dumps({"/x": "Unknown genre"})),
])
def test_incomplete_or_unmappable_rows_are_not_invented(normalize, source_row, column, value):
    source_row[column] = value
    assert normalize(source_row, "Fictional source description.") is None


def test_absent_description_or_wrong_columns_are_skipped(normalize, source_row):
    assert normalize(source_row, " ") is None
    assert normalize(source_row[:-1], "A source description.") is None


def test_mappings_preserve_distinct_values_without_guessing_country(normalize, source_row):
    source_row[6] = json.dumps({"/kk1": "Kazakh Language", "/kk2": "Kazakh Language",
                                "/ru": "Russian Language"})
    source_row[7] = json.dumps({"/kz": "Kazakhstan"})
    source_row[8] = json.dumps({"/d1": "Drama", "/d2": "Drama", "/c": "Comedy"})
    film = normalize(source_row, "A fictional source story.")
    assert film["languages"] == ["казахский", "русский"]
    assert film["countries"] == ["Казахстан"]
    assert film["genres"] == ["драма", "комедия"]


def test_description_is_a_bounded_excerpt_not_generated_facts(normalize, source_row):
    summary = "A fictional source sentence. " * 70
    description = normalize(source_row, summary)["description"]
    assert 0 < len(description) <= 800
    assert summary.startswith(description)
    assert summary[len(description)].isspace()
