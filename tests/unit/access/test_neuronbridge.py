"""Tests for NeuronBridge match aggregation (pure functions over the published JSON schema)."""

import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from flyconn.access.neuronbridge import (
    DEFAULT_VERSION,
    _get_json,
    aggregate_cds_matches,
    cached_off_target_count,
    parse_published_name,
)

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "neuronbridge"


def test_parse_published_name_splits_dataset_version_and_id():
    assert parse_published_name("hemibrain:v1.2.1:1912789965") == (
        "hemibrain",
        "v1.2.1",
        "1912789965",
    )
    assert parse_published_name("SS02299") == ("line", "", "SS02299")


def test_aggregate_cds_matches_best_score_per_line_and_library():
    data = json.loads((FIX / "cdsresults_hemibrain_1912789965.json").read_text())
    df = aggregate_cds_matches(data["results"], direction="em_to_lm")
    assert isinstance(df, pd.DataFrame)
    assert set(df.columns) >= {
        "line",
        "library",
        "best_normalized_score",
        "best_matching_pixels",
        "n_images",
        "mirrored_any",
    }
    assert df["line"].is_unique or df.set_index(["line", "library"]).index.is_unique
    top = df.iloc[0]
    assert top["best_normalized_score"] == df["best_normalized_score"].max()
    assert (df["n_images"] >= 1).all()
    assert len(df) < len(data["results"])  # aggregated over images/channels


def test_aggregate_reports_candidate_status_not_ground_truth():
    data = json.loads((FIX / "cdsresults_hemibrain_1912789965.json").read_text())
    df = aggregate_cds_matches(data["results"], direction="em_to_lm")
    assert df.attrs["note"].lower().startswith("candidate")


LINE_PATH = "metadata/by_line/SS1.json"
CDS_PATH = "metadata/cdsresults/img1.json"
LINE_META = {"results": [{"files": {"CDSResults": "img1.json"}}]}
CDS_RESULTS = {
    "results": [{"image": {"publishedName": "hemibrain:v1.2.1:1"}, "normalizedScore": 5.0}]
}


@pytest.fixture
def nb_cache(tmp_path, monkeypatch):
    """Root of the NeuronBridge cache for the default version, inside a temporary cache."""
    monkeypatch.setenv("FLYCONN_CACHE", str(tmp_path))
    return tmp_path / "neuronbridge" / DEFAULT_VERSION


def _put(root, path, text):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def _serve(monkeypatch, body):
    """Stand in for requests.get: every request is answered with ``body``; returns the URLs."""
    urls = []

    def get(url, **_kwargs):
        urls.append(url)
        resp = requests.Response()
        resp.status_code = 200
        resp.encoding = "utf-8"
        resp._content = body.encode()
        return resp

    monkeypatch.setattr(requests, "get", get)
    return urls


@pytest.mark.parametrize("path", [LINE_PATH, CDS_PATH])
@pytest.mark.parametrize("left", [b"", b'{"results": [{"ima', b'{"name": "\xc3'])
def test_get_json_fetches_a_cut_off_cache_file_again_and_replaces_it(
    nb_cache, monkeypatch, path, left
):
    cached = _put(nb_cache, path, "")
    cached.write_bytes(left)
    urls = _serve(monkeypatch, json.dumps(CDS_RESULTS))

    assert _get_json(path, DEFAULT_VERSION) == CDS_RESULTS
    assert json.loads(cached.read_text()) == CDS_RESULTS
    assert _get_json(path, DEFAULT_VERSION) == CDS_RESULTS
    assert len(urls) == 1  # the second call reads the repaired file


@pytest.mark.parametrize("cut", [LINE_PATH, CDS_PATH])
def test_cached_off_target_count_treats_a_cut_off_file_as_not_cached(nb_cache, monkeypatch, cut):
    urls = _serve(monkeypatch, "{}")
    files = {LINE_PATH: json.dumps(LINE_META), CDS_PATH: json.dumps(CDS_RESULTS)}
    for path, text in files.items():
        _put(nb_cache, path, text)
    assert cached_off_target_count("SS1") == 1

    _put(nb_cache, cut, files[cut][:-5])
    assert cached_off_target_count("SS1") is None
    assert urls == []


def test_get_json_leaves_nothing_behind_when_writing_is_cut_off(nb_cache, monkeypatch):
    _serve(monkeypatch, json.dumps(CDS_RESULTS))
    write_text = Path.write_text

    def cut_off(self, data, *args, **kwargs):
        write_text(self, data[:10], *args, **kwargs)
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", cut_off)
    with pytest.raises(OSError, match="disk full"):
        _get_json(CDS_PATH, DEFAULT_VERSION)
    assert list((nb_cache / CDS_PATH).parent.iterdir()) == []


def test_get_json_renames_a_complete_neighbour_to_the_final_name(nb_cache, monkeypatch):
    _serve(monkeypatch, json.dumps(CDS_RESULTS))
    final = nb_cache / CDS_PATH
    renames = []
    replace = Path.replace

    def watched(self, target):
        renames.append((self.parent, Path(target), final.exists(), json.loads(self.read_text())))
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", watched)
    _get_json(CDS_PATH, DEFAULT_VERSION)
    assert renames == [(final.parent, final, False, CDS_RESULTS)]
    assert list(final.parent.iterdir()) == [final]


def test_get_json_never_caches_an_answer_that_is_not_json(nb_cache, monkeypatch):
    _serve(monkeypatch, "<html>try later</html>")
    with pytest.raises(ValueError):
        _get_json(CDS_PATH, DEFAULT_VERSION)
    assert [p for p in nb_cache.rglob("*") if p.is_file()] == []


@pytest.mark.parametrize(
    ("images", "count"),
    [
        ([], 0),
        ([("hemibrain:v1.2.1:1", None), ("hemibrain:v1.2.1:1", "DNa02")], 1),
        ([("hemibrain:v1.2.1:1", "DNa02"), ("hemibrain:v1.2.1:1", "DNa03")], 1),
        ([("hemibrain:v1.2.1:1", None), ("hemibrain:v1.2.1:2", None)], 2),
        ([("hemibrain:v1.2.1:1", "DNa02"), ("manc:v1.2.1:1", "DNa02")], 2),
    ],
)
def test_cached_off_target_count_counts_each_body_of_a_dataset_once(nb_cache, images, count):
    matches = [{"image": {"publishedName": n, "neuronType": t}} for n, t in images]
    _put(nb_cache, LINE_PATH, json.dumps(LINE_META))
    _put(nb_cache, CDS_PATH, json.dumps({"results": matches}))
    assert cached_off_target_count("SS1") == count
