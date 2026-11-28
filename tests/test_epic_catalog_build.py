"""E-13–E-15/E-18: вымышленные CMU-файлы и временные результаты, без сети."""

import gzip
import hashlib
import importlib
import json
from copy import deepcopy
from pathlib import Path

import pytest


def row(number):
    return [str(number), f"/m/unit-{number}", f"Fictional film {number}", "2001-05-06", "",
            "95.0", json.dumps({"/en": "English Language"}),
            json.dumps({"/us": "United States of America"}), json.dumps({"/d": "Drama"})]


def summaries(numbers):
    return {str(n): f"Fictional source story {n}." for n in numbers}


def link(film_id):
    # Вымышленное свидетельство только для unit-теста; URL не открывается.
    return {"film_id": film_id, "source": "https://sources.invalid/unit-identity"}


@pytest.fixture
def builder():
    module = importlib.import_module("catalog_big")
    assert callable(getattr(module, "build_catalog", None)), "E-13: требуется build_catalog"
    return module


def inputs(tmp_path, films, compressed=False):
    suffix = ".tsv.gz" if compressed else ".tsv"
    metadata = tmp_path / ("metadata" + suffix)
    plots = tmp_path / ("summaries" + suffix)
    values = {metadata: "\n".join("\t".join(row(n)) for n in (103, 101, 102)) + "\n",
              plots: "\n".join(f"{n}\t{value}" for n, value in summaries((101, 102, 103)).items()) + "\n"}
    for path, value in values.items():
        data = value.encode("utf-8")
        path.write_bytes(gzip.compress(data) if compressed else data)
    base, links_path = tmp_path / "base.json", tmp_path / "links.json"
    base.write_text(json.dumps(films, ensure_ascii=False, indent=2))
    links_path.write_text("{}\n")
    return {"metadata_path": metadata, "summaries_path": plots, "base_path": base,
            "links_path": links_path, "output_dir": tmp_path / "output"}


def test_common_is_preserved_and_only_explicit_source_links_skip_duplicates(builder, films):
    original = deepcopy(films)
    metadata = [row(n) for n in (103, 101, 102)]
    metadata[1][2] = films[1]["title"]  # Совпадение названия само по себе ничего не связывает.
    links = {"102": link(films[0]["id"])}
    snapshot = deepcopy((metadata, links))
    catalog, selection = builder.build_catalog(metadata, summaries((101, 102, 103)), films, links,
                                                new_count=2)
    assert catalog[:len(films)] == original
    assert [f["id"] for f in catalog[len(films):]] == ["cmu-101", "cmu-103"]
    assert catalog[-2]["title"] == films[1]["title"]
    assert selection["selected_ids"] == ["cmu-101", "cmu-103"]
    assert selection["skipped"] == {"linked_common": 1}
    assert (metadata, links) == snapshot and films == original
    other, _ = builder.build_catalog(list(reversed(metadata)), summaries((101, 102, 103)), films,
                                     links, new_count=2)
    assert other == catalog
    catalog[0]["genres"].append("изменение результата")
    assert films == original


def test_default_adds_one_thousand_new_source_ids(builder, films):
    numbers = range(1, 1003)
    catalog, selection = builder.build_catalog([row(n) for n in reversed(numbers)], summaries(numbers), films, {})
    assert len(catalog) == len(films) + 1000
    assert len({f["id"] for f in catalog}) == len(catalog)
    assert selection["added"] == 1000
    assert selection["selected_ids"] == [f"cmu-{n}" for n in range(1, 1001)]
    assert selection["skipped"] == {"not_selected": 2}


def test_selection_accounts_for_every_source_row(builder, films):
    bad = row(105)
    bad[5] = "95.5"
    metadata = [row(101), row(102), row(103), row(104), bad, row(101)]
    _, report = builder.build_catalog(metadata, summaries((101, 102, 103, 105)), films,
                                       {"103": link(films[0]["id"])}, new_count=1)
    assert report["rows_total"] == 6 and report["base_count"] == len(films)
    assert report["added"] == 1
    assert report["skipped"] == {"linked_common": 1, "missing_summary": 1,
                                  "invalid_metadata": 1, "duplicate_id": 1, "not_selected": 1}
    assert report["added"] + sum(report["skipped"].values()) == report["rows_total"]


@pytest.mark.parametrize("links", [
    {"101": link("unknown-common-id")}, {"999": link("test-1")},
    {"101": {"film_id": "test-1"}},
])
def test_unverifiable_source_links_are_rejected(builder, films, links):
    with pytest.raises(ValueError):
        builder.build_catalog([row(101), row(102)], summaries((101, 102)), films, links, new_count=1)


def test_conflicting_metadata_with_same_source_id_is_not_silently_chosen(builder, films):
    conflicting = row(101)
    conflicting[3] = "2002-01-01"
    with pytest.raises(ValueError):
        builder.build_catalog([row(101), conflicting], summaries((101,)), films, {}, new_count=1)


@pytest.mark.parametrize("kind", ["duplicate_common", "collision"])
def test_output_id_collisions_are_rejected(builder, films, kind):
    base = deepcopy(films)
    if kind == "duplicate_common":
        base[1]["id"] = base[0]["id"]
    else:
        base[0]["id"] = "cmu-101"
    with pytest.raises(ValueError):
        builder.build_catalog([row(101)], summaries((101,)), base, {}, new_count=1)


@pytest.mark.parametrize("count", [0, -1, True])
def test_invalid_quota_cannot_produce_a_successful_catalog(builder, films, count):
    with pytest.raises(ValueError):
        builder.build_catalog([row(101)], summaries((101,)), films, {}, new_count=count)


def test_insufficient_new_films_is_an_error_not_partial_success(builder, films):
    with pytest.raises(ValueError):
        builder.build_catalog([row(101)], summaries((101,)), films, {}, new_count=2)


@pytest.mark.parametrize("compressed", [False, True])
def test_file_preparation_records_checksums_license_and_transformations(builder, films, tmp_path, compressed):
    paths = inputs(tmp_path, films, compressed)
    before = {name: path.read_bytes() for name, path in paths.items() if name != "output_dir"}
    catalog_path, manifest_path = builder.prepare_catalog(**paths, new_count=2)
    assert catalog_path == paths["output_dir"] / "films_big.json"
    assert manifest_path == paths["output_dir"] / "catalog_manifest.json"
    catalog = json.loads(catalog_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    assert catalog[:len(films)] == films and len(catalog) == len(films) + 2
    assert manifest["source"]["url"] == "https://www.cs.cmu.edu/~ark/personas/"
    assert manifest["source"]["license"] == "https://creativecommons.org/licenses/by-sa/3.0/us/"
    for key in ("metadata", "summaries", "base", "links"):
        assert manifest["inputs"][key]["sha256"] == hashlib.sha256(before[key + "_path"]).hexdigest()
        assert paths[key + "_path"].read_bytes() == before[key + "_path"]
    assert manifest["catalog_sha256"] == hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    assert manifest["selection"]["selected_ids"] == ["cmu-101", "cmu-102"]
    assert manifest["description_max_chars"] == 800
    assert manifest["mapping_tables"] == {"genres": builder.GENRES, "countries": builder.COUNTRIES,
                                            "languages": builder.LANGUAGES}
    assert not Path("calls.jsonl").exists()


@pytest.mark.parametrize("existing", ["films_big.json", "catalog_manifest.json"])
def test_file_preparation_never_overwrites_existing_results(builder, films, tmp_path, existing):
    paths = inputs(tmp_path, films)
    paths["output_dir"].mkdir()
    old = paths["output_dir"] / existing
    old.write_bytes(b"previous result\n")
    with pytest.raises(FileExistsError):
        builder.prepare_catalog(**paths, new_count=1)
    assert old.read_bytes() == b"previous result\n"
    assert sorted(p.name for p in paths["output_dir"].iterdir()) == [existing]


def test_insufficient_file_data_creates_no_catalog_or_manifest(builder, films, tmp_path):
    paths = inputs(tmp_path, films)
    with pytest.raises(ValueError):
        builder.prepare_catalog(**paths, new_count=4)
    assert not list(paths["output_dir"].glob("*.json"))


def test_conflicting_summaries_are_rejected_before_writing(builder, films, tmp_path):
    paths = inputs(tmp_path, films)
    with paths["summaries_path"].open("a") as file:
        file.write("101\tDifferent fictional source description.\n")
    with pytest.raises(ValueError):
        builder.prepare_catalog(**paths, new_count=1)
    assert not list(paths["output_dir"].glob("*.json"))


def test_malformed_links_file_creates_no_output(builder, films, tmp_path):
    paths = inputs(tmp_path, films)
    paths["links_path"].write_text("not-json")
    with pytest.raises(ValueError):
        builder.prepare_catalog(**paths, new_count=1)
    assert not list(paths["output_dir"].glob("*.json"))


@pytest.mark.parametrize("args,code", [(["--help"], 0), ([], 2)])
def test_catalog_cli_help_and_required_paths(builder, args, code):
    with pytest.raises(SystemExit) as result:
        builder.main(args)
    assert result.value.code == code


@pytest.mark.parametrize("error", [ValueError("unit input"), FileExistsError("unit existing")])
def test_catalog_cli_reports_preparation_errors(builder, films, tmp_path, monkeypatch, capsys, error):
    paths = inputs(tmp_path, films)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(builder, "prepare_catalog", fail)
    args = [value for option, path in paths.items()
            for value in ("--" + option.removesuffix("_path").replace("_", "-"), str(path))]
    assert builder.main(args) == 2
    assert capsys.readouterr().out.strip()
