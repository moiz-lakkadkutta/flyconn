"""``flyconn classify run``: wrong input files and datasets give one plain line each."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

import flyconn.compare as compare
from flyconn.cli import classify as cli_classify
from flyconn.cli.main import app
from flyconn.data.store import Store
from tests.unit.compare.conftest import _make

QUERY, REFERENCE = "malecns@1.0", "flywire@783"


BIG_IDS = [7, 720575940600000001, 999999999999999999]


class NeuronsOnly:
    """A dataset of which only the neuron table can be read."""

    def neurons(self, columns=None, where=None):
        return pd.DataFrame({"neuron_id": BIG_IDS, "cell_type": ["T1", "T1", None]})


@pytest.fixture
def stores_open(monkeypatch):
    """Both datasets open; building and classifying are not part of these tests."""
    monkeypatch.setattr(cli_classify.Store, "open", classmethod(lambda cls, ref: NeuronsOnly()))


@pytest.fixture
def stores(tmp_path, monkeypatch):
    """Two small real datasets. Neurons 1 to 48 are in both; 901 and 902 only in the query."""
    s = {
        QUERY: _make(tmp_path, "malecns", "1.0", seed=1, perturb_type="T3"),
        REFERENCE: _make(tmp_path, "flywire", "783", seed=2, perturb_type=None),
    }
    monkeypatch.setattr(cli_classify.Store, "open", classmethod(lambda cls, ref: s[ref]))
    return s


@pytest.fixture
def no_atlas(monkeypatch):
    """Refusals must come before the atlas is built."""

    def build_atlas(*_args, **_kwargs):
        raise AssertionError("the atlas was built")

    monkeypatch.setattr(compare, "build_atlas", build_atlas)


def _run(tmp_path, *extra, query=QUERY, reference=REFERENCE):
    out = str(tmp_path / "x.parquet")
    args = ["classify", "run", query, "--reference", reference, "--out", out]
    return CliRunner().invoke(app, [*args, *(str(e) for e in extra)])


def _only_line(result):
    """The single stderr line of a refused run."""
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1
    assert result.stdout == ""
    lines = result.stderr.splitlines()
    assert len(lines) == 1, lines
    return lines[0]


@pytest.mark.parametrize("bad", ["abc", "1.5", "99999999999999999999"])
def test_a_bad_line_in_the_ids_file_is_named_with_its_number(tmp_path, stores_open, bad):
    ids = tmp_path / "ids.txt"
    ids.write_text(f"12\n\n {bad} \n7\n")
    line = _only_line(_run(tmp_path, "--ids", ids))
    assert line == f"{ids}: line 3: {bad!r} is not a neuron id"


@pytest.mark.parametrize("option", ["--ids", "--groups"])
def test_a_missing_input_file_is_named(tmp_path, stores_open, option):
    missing = tmp_path / "nope.txt"
    extra = ["--type", "T1"] if option == "--groups" else []
    line = _only_line(_run(tmp_path, option, missing, *extra))
    assert line == f"{missing}: No such file or directory"


@pytest.mark.parametrize("option", ["--ids", "--groups"])
def test_an_input_file_that_is_not_text_is_named(tmp_path, stores_open, option):
    binary = tmp_path / "binary"
    binary.write_bytes(b"\xff\xfe\x00")
    extra = ["--type", "T1"] if option == "--groups" else []
    assert _only_line(_run(tmp_path, option, binary, *extra)).startswith(f"{binary}: ")


def test_a_groups_file_that_is_not_json_is_named(tmp_path, stores_open):
    groups = tmp_path / "groups.json"
    groups.write_text("first: 1, 2\n")
    line = _only_line(_run(tmp_path, "--type", "T1", "--groups", groups))
    assert line.startswith(f"{groups}: not JSON: ")


@pytest.mark.parametrize(
    "content", [[1, 2], 5, {"a": 5}, {"a": "12"}, {"a": ["x"]}, {"a": [None]}, {"a": [10**20]}]
)
def test_a_groups_file_of_another_shape_is_named(tmp_path, stores_open, content):
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps(content))
    line = _only_line(_run(tmp_path, "--type", "T1", "--groups", groups))
    assert line.startswith(f"{groups}: ")
    assert "{label: [reference ids]}" in line


@pytest.mark.parametrize(
    "written", ["7.5", "7.0", "1e3", "720575940600000001.0", "true", "false", "null"]
)
def test_a_group_id_that_is_no_whole_number_is_named_as_written(tmp_path, stores_open, written):
    groups = tmp_path / "groups.json"
    groups.write_text(f'{{"good": [12], "odd": [7, {written}]}}')
    line = _only_line(_run(tmp_path, "--type", "T1", "--groups", groups))
    assert line.startswith(f"{groups}: ")
    assert "'odd'" in line
    assert line.replace("'", "").endswith(f" {written} is not a neuron id")


@pytest.mark.parametrize("write", [int, str])
def test_whole_group_ids_reach_the_atlas_exactly(tmp_path, stores_open, monkeypatch, write):
    class ReachedError(Exception):
        pass

    seen = {}

    def build_atlas(*_args, groups, **_kwargs):
        seen.update(groups)
        raise ReachedError

    monkeypatch.setattr(compare, "build_atlas", build_atlas)
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({"a": [write(i) for i in BIG_IDS]}))
    result = _run(tmp_path, "--type", "T1", "--groups", groups)
    assert type(result.exception) is ReachedError
    assert seen == {"a": BIG_IDS}


@pytest.mark.parametrize("role", ["query", "reference"])
@pytest.mark.parametrize("ref", ["nope@1", "malecns", "malecns@1.0"])
def test_a_dataset_that_cannot_be_opened_gives_the_message_of_the_library(
    tmp_path, monkeypatch, role, ref
):
    monkeypatch.setenv("FLYCONN_CACHE", str(tmp_path / "empty"))
    with pytest.raises((KeyError, ValueError, FileNotFoundError)) as why:
        Store.open(ref)
    if role == "query":  # only the query is wrong
        real = Store.open
        monkeypatch.setattr(
            cli_classify.Store,
            "open",
            classmethod(lambda cls, r: object() if r == REFERENCE else real(r)),
        )
    line = _only_line(_run(tmp_path, "--type", "T1", **{role: ref}))
    assert line == why.value.args[0]


@pytest.mark.parametrize("step", ["build_atlas", "classify"])
@pytest.mark.parametrize("error", [ValueError, KeyError, FileNotFoundError])
def test_an_error_inside_the_classification_is_not_hidden(
    tmp_path, stores_open, monkeypatch, step, error
):
    class Atlas:
        provenance: dict[str, int] = {}

    def broken(*_args, **_kwargs):
        raise error("inside")

    monkeypatch.setattr(compare, "build_atlas", lambda *_a, **_k: Atlas())
    monkeypatch.setattr(compare, step, broken)
    result = _run(tmp_path, "--type", "T1")
    assert type(result.exception) is error


def test_ids_that_are_not_in_the_query_dataset_are_named(tmp_path, stores, no_atlas):
    ids = tmp_path / "ids.txt"
    ids.write_text("1\n901\n5000\n")
    line = _only_line(_run(tmp_path, "--ids", ids))
    assert line == f"{ids}: 1 neuron id(s) not in {QUERY}: 5000"


def test_a_long_list_of_ids_that_do_not_fit_is_cut(tmp_path, stores, no_atlas):
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(str(i) for i in range(5000, 5020)))
    line = _only_line(_run(tmp_path, "--ids", ids))
    assert line == f"{ids}: 20 neuron id(s) not in {QUERY}: 5000, 5001, 5002, 5003, 5004, ..."


def test_an_ids_file_without_ids_is_named(tmp_path, stores, no_atlas):
    ids = tmp_path / "ids.txt"
    ids.write_text("\n \n")
    assert _only_line(_run(tmp_path, "--ids", ids)) == f"{ids}: no neuron ids"


@pytest.mark.parametrize("cell_type", ["T99", "t1", ""])
def test_a_type_that_no_query_neuron_has_is_named(tmp_path, stores, no_atlas, cell_type):
    line = _only_line(_run(tmp_path, "--type", cell_type))
    assert line == f"no neurons of type {cell_type!r} in {QUERY}"


@pytest.mark.parametrize(
    ("content", "why"),
    [
        ({"a": [1, 2], "b": [3, 2]}, "neuron 2 is in two groups, 'a' and 'b'"),
        ({}, f"no labelled group has a neuron of {REFERENCE}"),
        ({"a": []}, f"no labelled group has a neuron of {REFERENCE}"),
        ({"a": [901, 5000], "b": [5001]}, f"no labelled group has a neuron of {REFERENCE}"),
        ({"": [1, 2]}, f"no labelled group has a neuron of {REFERENCE}"),
    ],
)
def test_groups_that_do_not_fit_the_reference_are_named(tmp_path, stores, no_atlas, content, why):
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps(content))
    line = _only_line(_run(tmp_path, "--type", "T1", "--groups", groups))
    assert line == f"{groups}: {why}"


@pytest.mark.parametrize("extra", [{}, {"c": [5000]}])
def test_groups_with_some_unknown_ids_still_run_with_the_warning(tmp_path, stores, extra):
    # an id twice in one group, or unknown in two groups, puts no neuron in two groups
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({"a": [7, 7, 8, 5000], "b": [31, 32], **extra}))
    result = _run(tmp_path, "--type", "T1", "--groups", groups)
    assert result.exit_code == 0, repr(result.exception)
    assert f"warning: {1 + len(extra)} group id(s) not in {REFERENCE} were dropped" in result.stdout
    assert set(pd.read_parquet(tmp_path / "x.parquet")["label"].dropna()) <= {"a", "b"}
