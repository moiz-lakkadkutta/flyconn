"""``flyconn`` command-line interface (typer)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import typer
import yaml

import flyconn
from flyconn.cli.classify import app as classify_app
from flyconn.cli.data import app as data_app

if TYPE_CHECKING:
    from flyconn.experiments.spec import ExperimentSpec

app = typer.Typer(
    name="flyconn",
    help="Research-grade toolkit over public Drosophila connectomes.",
    no_args_is_help=True,
)
app.add_typer(data_app, name="data")
app.add_typer(classify_app, name="classify")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"flyconn {flyconn.__version__}")
        raise typer.Exit()


def _load_spec_or_exit(spec_path: str) -> ExperimentSpec:
    """The spec in ``spec_path``; if it cannot be used, one line on stderr and exit code 1."""
    from flyconn.experiments.spec import load_spec

    try:
        return load_spec(spec_path)
    except OSError as exc:
        why = exc.strerror or str(exc)
    except KeyError as exc:
        why = f"missing key {exc}"
    except (ValueError, TypeError, AttributeError, OverflowError, yaml.YAMLError) as exc:
        why = " ".join(str(exc).split())  # YAML errors span several lines
    typer.echo(f"{spec_path}: {why}", err=True)
    raise typer.Exit(code=1)


@app.command("run")
def run_cmd(
    spec_path: str = typer.Argument(..., help="YAML experiment spec"),
    out: str = typer.Option(..., "--out", help="output directory (must not exist or be empty)"),
) -> None:
    """Run a YAML experiment or sweep (controls on by default); write Parquet + HTML report."""
    from flyconn.experiments.runner import run_experiment
    from flyconn.experiments.sweep import run_sweep

    spec = _load_spec_or_exit(spec_path)
    kind = f" ({spec.sweep.kind} sweep)" if spec.sweep is not None else ""
    typer.echo(
        f"running {spec.name}{kind} on {spec.dataset}: "
        f"{spec.trials} trials x {spec.duration_ms:g} ms"
    )
    if spec.robustness is not None:
        from flyconn.experiments import robustness as rob

        res = rob.run_robust_screen(spec, out_dir=out)
        tiers = res.hits["tier"].value_counts().to_dict() if not res.hits.empty else {}
        typer.echo(f"robustness screen: {len(res.hits)} reference hits; tiers {tiers}")
        typer.echo(f"model prediction; report: {res.out_dir / 'report.html'}")
        return
    if spec.sweep is not None:
        sweep = run_sweep(spec, out_dir=out)
        n_var = int(sweep.variants["simulated"].sum())
        n_sig = int(sweep.sweep["significant"].sum()) if "significant" in sweep.sweep else 0
        typer.echo(
            f"{n_var} variants x {len(spec.readouts)} readouts, {n_sig} rows significant at "
            f"q<{spec.report.alpha} (BH across the whole sweep)"
        )
        typer.echo(f"model prediction; report: {sweep.out_dir / 'report.html'}")
        return
    result = run_experiment(spec, out_dir=out)
    n_sig = int(result.readouts["significant"].sum()) if "significant" in result.readouts else 0
    typer.echo(f"{len(result.readouts)} comparisons, {n_sig} significant at q<{spec.report.alpha}")
    typer.echo(f"model prediction; report: {result.out_dir / 'report.html'}")


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the flyconn version and exit.",
    ),
) -> None:
    """flyconn CLI."""
