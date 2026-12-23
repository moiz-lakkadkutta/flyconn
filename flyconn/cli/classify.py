"""``flyconn classify``: zero-shot cell-type classification by partner profile."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, NoReturn, TypeVar, cast

import typer

from flyconn.data.registry import get_dataset
from flyconn.data.store import Store

app = typer.Typer(
    help="Zero-shot cell-type classification by partner profile.", no_args_is_help=True
)


T = TypeVar("T")

_MAX_ID = 2**63 - 1  # neuron ids are stored as int64


def _neuron_id(value: Any) -> int:
    """``value`` as a neuron id; ValueError if it is not a whole number that fits an id."""
    try:  # int() alone would turn 7.5 into 7 and True into 1
        number = None if isinstance(value, bool | float) else int(value)
    except (ValueError, TypeError):
        number = None
    if number is None or abs(number) > _MAX_ID:
        shown = repr(value) if isinstance(value, str) else json.dumps(value)
        msg = f"{shown} is not a neuron id"
        raise ValueError(msg)
    return number


def read_ids(path: Path) -> list[int]:
    """Neuron ids from a text file, one per line; blanks skipped, duplicates removed.

    A line that is not a neuron id raises ``ValueError`` with its line number.
    """
    ids: set[int] = set()
    for n, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if token := line.strip():
            try:
                ids.add(_neuron_id(token))
            except ValueError as exc:
                msg = f"line {n}: {exc}"
                raise ValueError(msg) from None
    return sorted(ids)


def read_groups(path: Path) -> dict[str, list[int]]:
    """Reference ids per label from a JSON file; ``ValueError`` if it has another shape."""
    text = Path(path).read_text()
    try:
        # decimals stay text: never a neuron id, and the message shows them as written
        data: Any = json.loads(text, parse_float=str)
    except json.JSONDecodeError as exc:
        msg = f"not JSON: {exc}"
        raise ValueError(msg) from None
    shape = "expected {label: [reference ids]}"
    if not isinstance(data, dict):
        raise ValueError(shape)
    groups: dict[str, list[int]] = {}
    for label, members in cast("dict[str, Any]", data).items():
        if not isinstance(members, list):
            msg = f"{shape}, but {label!r} has no list"
            raise ValueError(msg)
        try:
            groups[label] = [_neuron_id(i) for i in cast("list[Any]", members)]
        except ValueError as exc:
            msg = f"{shape}, but in {label!r} {exc}"
            raise ValueError(msg) from None
    return groups


def _refuse(why: str) -> NoReturn:
    """One plain line on stderr, exit code 1."""
    typer.echo(why, err=True)
    raise typer.Exit(code=1)


def _read_or_refuse(read: Callable[[Path], T], path: Path) -> T:
    try:
        return read(path)
    except OSError as exc:
        _refuse(f"{path}: {exc.strerror or exc}")
    except ValueError as exc:
        _refuse(f"{path}: {exc}")


def _open_or_refuse(ref: str) -> Store:
    try:
        get_dataset(ref)
    except (KeyError, ValueError) as exc:
        _refuse(str(exc.args[0]))
    try:
        return Store.open(ref)
    except FileNotFoundError as exc:
        _refuse(str(exc))


def _ids_misfit(ids: list[int], store: Store, ref: str) -> str | None:
    """Why ``ids`` cannot be classified in ``store``; None if they can."""
    if not ids:
        return "no neuron ids"
    known = set(store.neurons(columns=["neuron_id"])["neuron_id"].tolist())
    missing = [i for i in ids if i not in known]
    if not missing:
        return None
    shown = ", ".join(str(i) for i in missing[:5]) + (", ..." if len(missing) > 5 else "")
    return f"{len(missing)} neuron id(s) not in {ref}: {shown}"


def _groups_misfit(groups: dict[str, list[int]], store: Store, ref: str) -> str | None:
    """Why no atlas can be built from ``groups``; None if it can. Unknown ids alone are fine."""
    known = set(store.neurons(columns=["neuron_id"])["neuron_id"].tolist())
    group_of: dict[int, str] = {}
    for label, members in groups.items():
        for i in members:
            if i in known and group_of.setdefault(i, label) != label:
                return f"neuron {i} is in two groups, {group_of[i]!r} and {label!r}"
    if not any(group_of.values()):  # an empty label counts as no label
        return f"no labelled group has a neuron of {ref}"
    return None


@app.command("run")
def run_cmd(
    query: Annotated[str, typer.Argument(help="query dataset, e.g. malecns@1.0")],
    out: Annotated[
        Path, typer.Option("--out", help="output .parquet (a .json sidecar is written too)")
    ],
    reference: str = typer.Option(..., "--reference", help="reference dataset, e.g. flywire@783"),
    cell_type: str | None = typer.Option(None, "--type", help="query cell type to classify"),
    ids: Annotated[
        Path | None, typer.Option("--ids", help="text file, one neuron id per line")
    ] = None,
    groups: Annotated[
        Path | None, typer.Option("--groups", help="JSON {label: [reference ids]}")
    ] = None,
    direction: str = typer.Option("both", "--direction", help="both | out | in"),
    min_weight: int = typer.Option(5, "--min-weight"),
    uncalibrated: bool = typer.Option(False, "--uncalibrated", help="skip calibration"),
) -> None:
    """Classify query neurons against a reference atlas."""
    from flyconn.compare import build_atlas, classify

    if (cell_type is None) == (ids is None):
        raise typer.BadParameter("pass exactly one of --type or --ids")
    if direction not in ("both", "out", "in"):
        raise typer.BadParameter(f"--direction must be both, out or in, not {direction!r}")
    group_map = _read_or_refuse(read_groups, groups) if groups is not None else None
    neuron_ids = _read_or_refuse(read_ids, ids) if ids is not None else None
    reference_store = _open_or_refuse(reference)
    query_store = _open_or_refuse(query)
    if group_map is not None and (why := _groups_misfit(group_map, reference_store, reference)):
        _refuse(f"{groups}: {why}")
    if neuron_ids is not None and (why := _ids_misfit(neuron_ids, query_store, query)):
        _refuse(f"{ids}: {why}")
    if cell_type is not None:
        types = query_store.neurons(columns=["cell_type"])["cell_type"]
        if not (types == cell_type).any():
            _refuse(f"no neurons of type {cell_type!r} in {query}")
    atlas = build_atlas(
        reference_store,
        groups=group_map,
        min_weight=min_weight,
        direction=direction,  # type: ignore[arg-type]
        on_missing="drop" if group_map is not None else "raise",
    )
    dropped = int(atlas.provenance.get("group_ids_dropped", 0))
    if dropped:
        typer.echo(f"warning: {dropped} group id(s) not in {reference} were dropped")
    res = classify(
        query_store,
        atlas,
        cell_type=cell_type,
        neuron_ids=neuron_ids,
        calibration=None if uncalibrated else "default",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    res.per_neuron.to_parquet(out, index=False)
    side = {
        "group": vars(res.group) if res.group is not None else None,
        "calibrated": res.calibrated,
        "caveats": res.caveats,
        "provenance": res.provenance,
    }
    out.with_suffix(".json").write_text(json.dumps(side, indent=1, default=str) + "\n")
    if res.group is not None:
        g = res.group
        typer.echo(
            f"group: {g.call} {g.label or '-'} (s1 {g.s1:.3f}, margin {g.margin:.3f}, "
            f"agreement {g.agreement:.0%} of {g.n_with_partners} neurons with named partners, "
            f"{g.n} selected)"
        )
    typer.echo(res.per_neuron["call"].value_counts().to_string())
    for c in res.caveats:
        typer.echo(f"caveat: {c}")
    typer.echo(f"wrote {out}")


@app.command("bench")
def bench_cmd(
    query: Annotated[
        list[str], typer.Option("--query", help="query dataset(s) with a cross-reference")
    ],
    out: Annotated[Path, typer.Option("--out", help="output directory")],
    reference: str = typer.Option(..., "--reference"),
    truth_column: str = typer.Option("fafb_783_cell_type", "--truth-column"),
    max_types: int = typer.Option(2000, "--max-types"),
    folds: int = typer.Option(5, "--folds"),
    seed: int = typer.Option(0, "--seed"),
    write_calibration: bool = typer.Option(
        False, "--write-calibration", help="write the shipped calibration file for REFERENCE"
    ),
) -> None:
    """Hold-out benchmark: closed- and open-set accuracy, calibration, transfer ECE."""
    from flyconn.compare import build_atlas
    from flyconn.compare.calibrate import calibration_path
    from flyconn.compare.classify_bench import fit_calibration, run_benchmark, write_benchmark
    from flyconn.graph.matrix import ConnectivityMatrix

    atlas = build_atlas(Store.open(reference))
    results = []
    for q in query:
        store = Store.open(q)
        m = ConnectivityMatrix.from_store(store, min_weight=int(atlas.params["min_weight"]))
        results.append(
            run_benchmark(
                m,
                atlas,
                query_ref=store.ref,
                truth_column=truth_column,
                max_types=max_types,
                seed=seed,
            )
        )
        typer.echo(f"{q}: {results[-1].records['type'].nunique()} types benchmarked")
    cal = fit_calibration(results, atlas, n_folds=folds, seed=seed)
    path = write_benchmark(out, results, cal)
    for q, levels in cal.metrics["per_query"].items():
        for level, m in levels.items():
            typer.echo(
                f"{q} {level}: top-1 {m['top1'][0]:.3f} ({m['top1'][1]:.3f}-{m['top1'][2]:.3f}), "
                f"coverage {m['coverage']:.2f}, accuracy covered {m['accuracy_covered']:.3f}, "
                f"open-set false accept {m['false_accept_open']:.3f}"
            )
    if write_calibration:
        cal.to_json(calibration_path(atlas.reference))
        typer.echo(f"calibration {cal.id} -> {calibration_path(atlas.reference)}")
    typer.echo(f"wrote {path}")
