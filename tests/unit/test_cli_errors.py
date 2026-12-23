"""``flyconn run``: a spec file that cannot be used gives one plain line, not a traceback."""

import subprocess
import sys

import pytest
from typer.testing import CliRunner

from flyconn.cli.main import app
from flyconn.experiments.spec import load_spec

GOOD = """\
name: demo
dataset: malecns@1.0
readouts:
  - name: out
    select: {cell_type: A}
"""


def _refused(spec, out):
    """Run ``flyconn run`` on ``spec``; it must exit with 1. Returns its only stderr line."""
    result = CliRunner().invoke(app, ["run", str(spec), "--out", str(out)])
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1
    assert result.stdout == ""
    assert not out.exists()
    lines = result.stderr.splitlines()
    assert len(lines) == 1, lines
    return lines[0]


def test_run_with_a_missing_spec_prints_one_line_and_no_traceback(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from flyconn.cli.main import app; app()",
            *("run", "nope.yaml", "--out", "o"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert result.stderr == "nope.yaml: No such file or directory\n"
    assert result.stdout == ""


@pytest.mark.parametrize("text", ["- a\n- b\n", GOOD + "trails: 3\n"])
def test_run_with_an_unusable_spec_prints_file_name_and_load_spec_message(tmp_path, text):
    spec = tmp_path / "bad.yaml"
    spec.write_text(text)
    with pytest.raises(ValueError) as why:
        load_spec(spec)
    assert _refused(spec, tmp_path / "o") == f"{spec}: {why.value}"


@pytest.mark.parametrize(
    ("text", "part"),
    [
        ("name: [unclosed\n", "expected"),  # not YAML; the parser's message has several lines
        (GOOD + "trials: [3]\n", "list"),
        (GOOD + "trials: .inf\n", "infinity"),  # OverflowError, which is not a ValueError
        (GOOD + "controls: {sign_shuffle: .inf}\n", "infinity"),
        (GOOD + "stimulate:\n  - rate_hz: 5\n", "missing key 'select'"),
    ],
)
def test_run_with_other_broken_specs_prints_one_line(tmp_path, text, part):
    spec = tmp_path / "bad.yaml"
    spec.write_text(text)
    line = _refused(spec, tmp_path / "o")
    assert line.startswith(f"{spec}: ")
    assert part in line


def test_run_does_not_hide_an_error_inside_the_simulation(tmp_path, monkeypatch):
    def broken(*_args, **_kwargs):
        raise ValueError("inside the simulation")

    monkeypatch.setattr("flyconn.experiments.runner.run_experiment", broken)
    spec = tmp_path / "good.yaml"
    spec.write_text(GOOD)
    result = CliRunner().invoke(app, ["run", str(spec), "--out", str(tmp_path / "o")])
    assert isinstance(result.exception, ValueError)
    assert str(result.exception) == "inside the simulation"
