"""Tests for the declarative experiment spec (YAML -> ExperimentSpec) and neuron selection."""

import re
from pathlib import Path
from typing import Any

import pytest

from flyconn.data.store import Store
from flyconn.experiments.spec import (
    ExperimentSpec,
    Selection,
    load_spec,
    resolve_selection,
    spec_from_dict,
)

YAML = """
name: activate_motor_probe
dataset: malecns@1.0
network:
  min_weight: 5
  sign_policy: argmax
stimulate:
  - select: {cell_type: "T00*"}
    rate_hz: 100
perturb:
  silence:
    - select: {ids: [10001, 10002]}
readouts:
  - name: motor
    select: {super_class: motor}
  - name: two_cells
    select: {ids: [10005, 10006]}
duration_ms: 200
trials: 4
seed: 3
device: cpu
dtype: float64
controls:
  degree_preserving_rewire: 2
  sign_shuffle: 2
report:
  top_neurons: 20
"""


def test_load_spec_parses_all_sections(tmp_path: Path):
    p = tmp_path / "exp.yaml"
    p.write_text(YAML)
    spec = load_spec(p)
    assert isinstance(spec, ExperimentSpec)
    assert spec.name == "activate_motor_probe"
    assert spec.dataset == "malecns@1.0"
    assert spec.network.min_weight == 5 and spec.network.sign_policy == "argmax"
    assert spec.stimulate[0].rate_hz == 100 and spec.stimulate[0].select.cell_type == "T00*"
    assert spec.perturb is not None and spec.perturb.silence[0].select.ids == [10001, 10002]
    assert [r.name for r in spec.readouts] == ["motor", "two_cells"]
    assert spec.duration_ms == 200 and spec.trials == 4 and spec.seed == 3
    assert spec.controls.degree_preserving_rewire == 2 and spec.controls.sign_shuffle == 2
    assert spec.n_steps == 2000
    assert spec.source_sha256 is not None and len(spec.source_sha256) == 64


def test_controls_default_on_and_validation_errors(tmp_path: Path):
    p = tmp_path / "exp.yaml"
    p.write_text(
        "name: x\ndataset: malecns@1.0\n"
        "stimulate: [{select: {ids: [1]}, rate_hz: 50}]\n"
        "readouts: [{name: r, select: {ids: [2]}}]\n"
    )
    spec = load_spec(p)
    assert spec.controls.degree_preserving_rewire >= 1
    assert spec.controls.sign_shuffle >= 1
    assert spec.trials >= 1
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\ndataset: malecns@1.0\nreadouts: []\n")
    with pytest.raises(ValueError, match="readout"):
        load_spec(bad)


def test_resolve_selection_by_ids_type_glob_and_class(small_store: Store):
    neurons = small_store.neurons()
    ids = resolve_selection(Selection(ids=[10001, 10002]), neurons)
    assert ids.tolist() == [10001, 10002]
    by_type = resolve_selection(Selection(cell_type="T00*"), neurons)
    assert len(by_type) > 0
    assert set(neurons.set_index("neuron_id").loc[by_type, "cell_type"].str.startswith("T00"))
    by_class = resolve_selection(Selection(super_class="motor"), neurons)
    assert (neurons.set_index("neuron_id").loc[by_class, "super_class"] == "motor").all()
    with pytest.raises(KeyError, match="not in dataset"):
        resolve_selection(Selection(ids=[999]), neurons)
    with pytest.raises(ValueError, match="empty"):
        resolve_selection(Selection(cell_type="ZZZ*"), neurons)


def _minimal() -> dict[str, Any]:
    return {
        "name": "x",
        "dataset": "malecns@1.0",
        "stimulate": [{"select": {"cell_type": "LB3*"}, "rate_hz": 100}],
        "perturb": {"silence": [{"select": {"cell_type": "GNG232"}}]},
        "network": {"min_weight": 1},
        "controls": {"sign_shuffle": 1},
        "readouts": [{"name": "MN9", "select": {"cell_type": "MN9"}}],
    }


@pytest.mark.parametrize(
    ("path", "key"),
    [
        ((), "duration"),
        (("stimulate", 0), "rate"),
        (("stimulate", 0, "select"), "celltype"),
        (("perturb",), "silenced"),
        (("perturb", "silence", 0), "rate_hz"),
        (("perturb", "silence", 0, "select"), "type"),
        (("network",), "min_weigth"),
        (("controls",), "sign_shuffles"),
        (("readouts", 0), "label"),
        (("readouts", 0, "select"), "celltype"),
    ],
)
def test_unknown_keys_are_refused_everywhere(path: tuple[str | int, ...], key: str):
    spec_from_dict(_minimal())
    d = _minimal()
    node: Any = d
    for step in path:
        node = node[step]
    node[key] = 1
    with pytest.raises(ValueError, match=f"unknown .*{key}"):
        spec_from_dict(d)


@pytest.mark.parametrize("extra", ["silence_each", "pathway"])
def test_unknown_sweep_keys_are_refused(extra: str):
    d = _minimal()
    del d["perturb"]
    pathway: dict[str, Any] = {"readout": "MN9"}
    se: dict[str, Any] = {"rank_by": "pathway", "pathway": pathway}
    d["sweep"] = {"silence_each": se}
    spec_from_dict(d)
    (se if extra == "silence_each" else pathway)["max_item"] = 3
    with pytest.raises(ValueError, match=r"unknown .*max_item"):
        spec_from_dict(d)


@pytest.mark.parametrize("select", [{}, {"cell_type": None}])
def test_selection_without_criteria_is_refused(select: dict[str, Any]):
    # `cell_type:` left blank in YAML parses as None and used to match every neuron
    d = _minimal()
    d["readouts"][0]["select"] = select
    with pytest.raises(ValueError, match="at least one of"):
        spec_from_dict(d)


INF, NAN = float("inf"), float("nan")


@pytest.mark.parametrize("value", [INF, -INF, NAN, 0, -5, 0.01])
def test_impossible_duration_is_refused(value: float):
    # 0.01 ms is shorter than one 0.1 ms step, so the run would have no steps
    with pytest.raises(ValueError, match=rf"duration_ms .*got {re.escape(repr(value))}$"):
        spec_from_dict({**_minimal(), "duration_ms": value})


@pytest.mark.parametrize("value", [0.1, 300, "250"])
def test_possible_duration_is_kept(value: float | str):
    assert spec_from_dict({**_minimal(), "duration_ms": value}).duration_ms == float(value)


@pytest.mark.parametrize("value", [INF, NAN, -5])
@pytest.mark.parametrize("where", ["background", "perturb"])
def test_impossible_stimulation_rate_is_refused(where: str, value: float):
    d = _minimal()
    entry = {"select": {"cell_type": "LB3*"}, "rate_hz": value}
    if where == "perturb":
        d["perturb"] = {"stimulate": [entry]}
    else:
        d["stimulate"] = [entry]
    with pytest.raises(ValueError, match=rf"rate_hz .*got {value!r}$"):
        spec_from_dict(d)


def test_stimulation_rate_of_zero_stays_allowed():
    d = _minimal()
    d["stimulate"][0]["rate_hz"] = 0
    assert spec_from_dict(d).stimulate[0].rate_hz == 0


@pytest.mark.parametrize("value", [INF, NAN, -5, 0])
def test_impossible_sweep_rate_is_refused(value: float):
    d = _minimal()
    del d["perturb"]
    d["sweep"] = {"rate_hz": [50, value]}
    with pytest.raises(ValueError, match=rf"rate_hz .*{float(value)!r}"):
        spec_from_dict(d)
