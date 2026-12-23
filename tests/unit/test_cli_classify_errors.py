"""``flyconn classify run``: wrong input files and datasets give one plain line each."""

import json

import pytest
from typer.testing import CliRunner

import flyconn.compare as compare
from flyconn.cli import classify as cli_classify
from flyconn.cli.main import app
from flyconn.data.store import Store

QUERY, REFERENCE = "malecns@1.0", "flywire@783"


@pytest.fixture
def stores_open(monkeypatch):
    """Both datasets open; reading them is not part of these tests."""
    monkeypatch.setattr(cli_classify.Store, "open", classmethod(lambda cls, ref: object()))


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


def test_whole_group_ids_reach_the_atlas_exactly(tmp_path, stores_open, monkeypatch):
    class ReachedError(Exception):
        pass

    seen = {}

    def build_atlas(*_args, groups, **_kwargs):
        seen.update(groups)
        raise ReachedError

    monkeypatch.setattr(compare, "build_atlas", build_atlas)
    groups = tmp_path / "groups.json"
    groups.write_text(
        '{"number": [7, 720575940600000001, 999999999999999999],'
        ' "text": ["7", "720575940600000001", "999999999999999999"]}'
    )
    result = _run(tmp_path, "--type", "T1", "--groups", groups)
    assert type(result.exception) is ReachedError
    exact = [7, 720575940600000001, 999999999999999999]
    assert seen == {"number": exact, "text": exact}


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
