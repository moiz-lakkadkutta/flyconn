"""Sweep experiments: one YAML, many variants, one combined result table and report.

Two sweep kinds (exactly one per spec):

``silence_each``
    A silencing screen in the spirit of Shiu et al. 2024: candidate neurons are grouped
    (by cell type, any other neuron column, or one neuron per variant), ranked by their
    summed firing rate in the shared *stimulated* condition, and the ``max_items`` most
    active groups are silenced one at a time. Each variant is compared with the stimulated
    condition. Groups that never fire are not simulated: silencing a neuron zeroes its
    outgoing synapses, which cannot change a run in which it emits no spike.

``rate_hz``
    Every ``stimulate`` entry is set to each listed rate in turn. Each variant is compared
    with the unstimulated baseline (or with the stimulated condition if the baseline is
    disabled), giving readout-vs-rate curves.

The shared conditions (baseline, stimulated, null-connectome controls) run once; each
variant is one batched :func:`~flyconn.sim.engine.simulate` call with the spec's trials and
seeds. Benjamini-Hochberg correction runs across *all* variant x readout rows.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from flyconn.data.store import Store
from flyconn.experiments.runner import (
    Context,
    base_provenance,
    conditions_frame,
    counts_frame,
    prepare,
    readout_stats,
    shared_runs,
    simulate_condition,
    write_provenance,
    write_table,
)
from flyconn.experiments.spec import (
    ExperimentSpec,
    RateSweep,
    Selection,
    SilenceEachSweep,
    resolve_selection,
)
from flyconn.experiments.stats import (
    benjamini_hochberg,
    bootstrap_mean_ci,
    compare_groups,
    compare_paired,
)
from flyconn.graph.paths import find_paths, nodes_on_paths


@dataclass
class SweepResult:
    out_dir: Path
    kind: str
    sweep: pd.DataFrame  # variant x readout: mean, CI, effect vs reference, p, q, rank
    variants: pd.DataFrame  # one row per candidate variant (simulated or skipped)
    conditions: pd.DataFrame  # shared runs and variant runs
    readouts: pd.DataFrame  # shared comparisons (stimulated vs baseline / controls)
    provenance: dict[str, Any] = field(default_factory=dict)
    candidates: list[Candidate] = field(default_factory=list)  # what was simulated, in order
    natural_selection: list[str] = field(default_factory=list)  # the spec's own ranking


_CONDITION_COLUMNS: list[str] = [
    "condition",
    "control",
    "replicate",
    "total_spikes",
    "active_neurons",
]


@dataclass
class _Variant:
    label: str
    stimulate: dict[int, float]
    silence: list[int]
    info: dict[str, Any]


@dataclass(frozen=True)
class Candidate:
    """One silencing group: its label, its neuron ids and its role in the screen."""

    label: str
    neuron_ids: tuple[int, ...]
    role: str = "candidate"


def _extra_candidates(
    ctx: Context, sweep: SilenceEachSweep, extra: Sequence[Selection], taken: set[str]
) -> list[Candidate]:
    """Extra selections grouped like the sweep, always simulated, labelled ``control``."""
    out: list[Candidate] = []
    for sel in extra:
        labels = _group_labels(ctx, sweep, resolve_selection(sel, ctx.neurons))
        for lbl, grp in labels.groupby(labels, sort=True):
            name = str(lbl)
            if name in taken:
                msg = f"extra candidate {name!r} is already a ranked candidate"
                raise ValueError(msg)
            taken.add(name)
            out.append(Candidate(name, tuple(int(i) for i in grp.index), "control"))
    return out


MIN_CONTROL_RATE_HZ = 1.0


def _off_route_controls(
    ctx: Context,
    sweep: SilenceEachSweep,
    primary: str,
    stim_counts: np.ndarray,
    n: int,
    taken: set[str],
) -> tuple[list[Candidate], dict[str, Any]]:
    """Up to ``n`` groups that fire under the stimulus but are on no stimulus -> primary path.

    "Off-route" means no neuron of the group is within reach of both ends: dist(stimulus ->
    neuron) + dist(neuron -> readout) > max_hops at min_weight 1 (pathway.max_hops, else 3).
    Computed by reachability, never by path enumeration, which truncates at max_paths.
    Ranked by summed stimulated rate, ties by label. Such a control can change the readout
    only through longer or weaker routes, so a large effect is a warning about the model,
    not a hit (M14 D4).
    """
    info: dict[str, Any] = {"requested": n, "chosen": [], "reason": "off"}
    if n == 0:
        return [], info
    max_hops = sweep.pathway.max_hops if sweep.pathway is not None else 3
    sources = sorted(ctx.background)
    targets = ctx.readout_ids[primary].tolist()
    on_route = nodes_on_paths(ctx.matrix, sources, targets, max_hops=max_hops, min_weight=1)
    blocked = set(sources) | {int(i) for i in targets}
    ids = np.asarray(
        [i for i in resolve_selection(sweep.select, ctx.neurons).tolist() if i not in blocked],
        dtype=np.int64,
    )
    labels = _group_labels(ctx, sweep, ids)
    rate = stim_counts.mean(axis=0) / ctx.seconds
    df = pd.DataFrame(
        {
            "neuron_id": labels.index.to_numpy(dtype=np.int64),
            "group": labels.to_numpy(),
            "rate": rate[ctx.net.index_of(labels.index.tolist())],
        }
    )
    df["on_route"] = df["neuron_id"].isin(list(on_route))
    g = (
        df.groupby("group", sort=True)
        .agg(rate=("rate", "sum"), on_route=("on_route", "any"))
        .reset_index()
    )
    keep = ~g["on_route"] & (g["rate"] >= MIN_CONTROL_RATE_HZ) & ~g["group"].isin(list(taken))
    g = cast("pd.DataFrame", g.loc[keep])
    g = g.sort_values(["rate", "group"], ascending=[False, True], kind="stable").head(n)
    members = df.groupby("group")["neuron_id"].apply(list).to_dict()
    out = [
        Candidate(str(lbl), tuple(int(i) for i in members[lbl]), "control") for lbl in g["group"]
    ]
    info |= {
        "chosen": [c.label for c in out],
        "reason": "" if out else "no active off-route group",
        "max_hops": max_hops,
        "min_rate_hz": MIN_CONTROL_RATE_HZ,
        "n_on_route_neurons": len(on_route),
    }
    return out, info


def _variants_table(
    natural_df: pd.DataFrame, candidates: list[Candidate], *, fixed: bool
) -> pd.DataFrame:
    controls = [c for c in candidates if c.role != "candidate"] if not fixed else candidates
    extra = pd.DataFrame(
        {
            "variant": [c.label for c in controls],
            "role": [c.role for c in controls],
            "n_neurons": [len(c.neuron_ids) for c in controls],
            "simulated": True,
            "reason": "" if fixed else "extra candidate (control)",
        }
    )
    if fixed:
        cols = [c for c in natural_df.columns if c not in extra.columns]
        if cols and "variant" in natural_df.columns:
            extra = extra.merge(natural_df[["variant", *cols]], on="variant", how="left")
        return extra
    base = natural_df.assign(role="candidate")
    # An extra matching an unsimulated ranked row converts that row in place (no duplicates).
    known = set(base["variant"]) if "variant" in base.columns else set()
    for c in controls:
        if c.label in known:
            m = base["variant"] == c.label
            base.loc[m, ["role", "simulated", "reason", "n_neurons"]] = [
                c.role,
                True,
                "extra candidate (control)",
                len(c.neuron_ids),
            ]
    extra = cast("pd.DataFrame", extra.loc[~extra["variant"].isin(list(known))])
    return pd.concat([base, extra], ignore_index=True) if not extra.empty else base


def _group_labels(ctx: Context, sweep: SilenceEachSweep, ids: np.ndarray) -> pd.Series:
    """Group label per candidate neuron id (index = neuron_id); unlabelled neurons dropped."""
    if sweep.group_by == "neuron":
        return pd.Series(ids.astype(str), index=ids)
    if sweep.group_by not in ctx.neurons.columns:
        msg = f"sweep group_by: dataset has no column {sweep.group_by!r}"
        raise KeyError(msg)
    col = cast("pd.Series", ctx.neurons.set_index("neuron_id")[sweep.group_by])
    labels = col.reindex(ids)
    labels = cast("pd.Series", labels[labels.notna()])
    return labels.astype(str)


def _pathway_scores(ctx: Context, sweep: SilenceEachSweep) -> pd.DataFrame:
    """Per intermediate neuron: summed strength and count of paths stimulated -> readout.

    ``attrs["truncated"]`` is true when enumeration hit its limit and the scores are partial.
    """
    pw = sweep.pathway
    if pw is None:  # pragma: no cover - guarded by spec validation
        msg = "rank_by pathway needs a pathway section"
        raise ValueError(msg)
    sources = sorted(ctx.background)
    targets = ctx.readout_ids[pw.readout].tolist()
    paths = find_paths(
        ctx.matrix,
        sources,
        targets,
        max_hops=pw.max_hops,
        min_weight=pw.min_weight,
        min_edge_fraction=pw.min_edge_fraction,
    )
    excluded = set(sources) | set(targets)
    strength: dict[int, float] = {}
    signed: dict[int, float] = {}
    n_paths: dict[int, int] = {}
    for path, st, sign in zip(paths["path"], paths["strength"], paths["path_sign"], strict=True):
        for nid in set(path[1:-1]) - excluded:
            strength[nid] = strength.get(nid, 0.0) + float(st)
            signed[nid] = signed.get(nid, 0.0) + float(st) * float(sign)
            n_paths[nid] = n_paths.get(nid, 0) + 1
    ids = sorted(strength)
    out = pd.DataFrame(
        {
            "neuron_id": np.asarray(ids, dtype=np.int64),
            "path_strength": [strength[i] for i in ids],
            "signed_path_strength": [signed[i] for i in ids],
            "n_paths": [n_paths[i] for i in ids],
        }
    )
    out.attrs["truncated"] = bool(paths.attrs["truncated"])
    return out


def _silence_candidates(
    ctx: Context, sweep: SilenceEachSweep, stim_counts: np.ndarray
) -> tuple[pd.DataFrame, list[_Variant]]:
    ids = resolve_selection(sweep.select, ctx.neurons)
    if sweep.rank_by == "pathway":
        excluded = set(ctx.background) | set(ctx.readout_ids[sweep.pathway.readout].tolist())  # type: ignore[union-attr]
        ids = np.asarray([i for i in ids.tolist() if i not in excluded], dtype=np.int64)
    rate = stim_counts.mean(axis=0) / ctx.seconds
    labels = _group_labels(ctx, sweep, ids)
    per_neuron = pd.DataFrame(
        {
            "neuron_id": labels.index.to_numpy(dtype=np.int64),
            "group": labels.to_numpy(),
            "rate": rate[ctx.net.index_of(labels.index.tolist())],
        }
    )
    agg: dict[str, tuple[str, str]] = {
        "n_neurons": ("neuron_id", "size"),
        "stimulated_rate_hz": ("rate", "sum"),
    }
    truncated = False
    if sweep.rank_by == "pathway":
        scored = _pathway_scores(ctx, sweep)
        truncated = bool(scored.attrs["truncated"])
        scores = scored.set_index("neuron_id")
        for col in ("path_strength", "signed_path_strength", "n_paths"):
            per_neuron[col] = scores[col].reindex(per_neuron["neuron_id"]).fillna(0).to_numpy()
            agg[col] = (col, "sum")
        sort_cols, eligible_col, skip_reason = (
            ["path_strength", "group"],
            "path_strength",
            "not on a path to the readout",
        )
    else:
        sort_cols, eligible_col, skip_reason = (
            ["stimulated_rate_hz", "group"],
            "stimulated_rate_hz",
            "inactive when stimulated",
        )
    groups = (
        per_neuron.groupby("group", sort=True)
        .agg(**agg)  # type: ignore[call-overload]
        .reset_index()
        .sort_values(sort_cols, ascending=[False, True], kind="stable")
        .reset_index(drop=True)
        .rename(columns={"group": "variant"})
    )
    if "n_paths" in groups.columns:
        groups["n_paths"] = groups["n_paths"].astype(int)
    eligible = groups[eligible_col] > 0
    within = np.cumsum(eligible.to_numpy()) <= sweep.max_items
    groups["simulated"] = eligible & within
    groups["reason"] = np.where(
        groups["simulated"], "", np.where(eligible, "beyond max_items", skip_reason)
    )
    groups.attrs["paths_truncated"] = truncated
    members = per_neuron.groupby("group")["neuron_id"].apply(list).to_dict()
    variants = [
        _Variant(
            label=str(lbl),
            stimulate=dict(ctx.background),
            silence=[int(i) for i in members[lbl]],
            info={"n_silenced": int(n)},
        )
        for lbl, n, sim in zip(
            groups["variant"], groups["n_neurons"], groups["simulated"], strict=True
        )
        if sim
    ]
    return groups, variants


def _rate_variants(ctx: Context, sweep: RateSweep) -> tuple[pd.DataFrame, list[_Variant]]:
    variants = [
        _Variant(
            label=f"{r:g} Hz",
            stimulate=dict.fromkeys(ctx.background, r),
            silence=[],
            info={"rate_hz": r},
        )
        for r in sweep.rates_hz
    ]
    table = pd.DataFrame(
        {
            "variant": [v.label for v in variants],
            "rate_hz": sweep.rates_hz,
            "n_neurons": len(ctx.background),
            "simulated": True,
            "reason": "",
        }
    )
    return table, variants


def run_sweep(
    spec: ExperimentSpec,
    *,
    out_dir: Path | str,
    store: Store | None = None,
    fixed: Sequence[Candidate] | None = None,
    compute_natural: bool = True,
) -> SweepResult:
    """Run a sweep spec; write ``sweep.parquet`` and the usual tables, provenance and report.

    Files: ``sweep.parquet`` (variant x readout), ``variants.parquet`` (every candidate
    variant, including skipped ones and why), ``conditions.parquet`` (all runs),
    ``readouts.parquet`` (shared comparisons against baseline and controls, own BH family),
    ``counts.parquet`` (all non-zero counts of the shared runs; for variant runs only the
    readout neurons, to bound size), ``provenance.json`` and ``report.html``.
    """
    from flyconn.report.html import render_sweep_report  # matplotlib is slow to load

    sweep = spec.sweep
    if sweep is None:
        msg = "spec has no 'sweep' section; use run_experiment"
        raise ValueError(msg)
    ctx = prepare(spec, out_dir, store)
    runs = shared_runs(ctx, spec)
    by_key = {(c, k): counts for c, k, rep, counts in runs if rep == 0}
    stim_counts = by_key[("stimulated", "none")]

    natural: list[str] = []
    candidates: list[Candidate] = []
    paths_truncated = False
    nc_info: dict[str, Any] = {"requested": 0, "chosen": [], "reason": "off"}
    if isinstance(sweep, SilenceEachSweep):
        if compute_natural:
            natural_df, natural_variants = _silence_candidates(ctx, sweep, stim_counts)
            natural = [v.label for v in natural_variants]
            paths_truncated = bool(natural_df.attrs["paths_truncated"])
        else:
            natural_df, natural_variants = pd.DataFrame({"variant": pd.Series(dtype=str)}), []
        if fixed is None:
            candidates = [Candidate(v.label, tuple(v.silence)) for v in natural_variants]
            extra = spec.robustness.extra_candidates if spec.robustness is not None else ()
            candidates += _extra_candidates(ctx, sweep, extra, set(natural))
            rob = spec.robustness
            if rob is not None and rob.negative_controls > 0:
                auto, nc_info = _off_route_controls(
                    ctx,
                    sweep,
                    rob.primary_readout,
                    stim_counts,
                    rob.negative_controls,
                    {c.label for c in candidates},
                )
                candidates += auto
        else:
            candidates = list(fixed)
        stim_rate = stim_counts.mean(axis=0) / ctx.seconds
        variants = [
            _Variant(
                label=c.label,
                stimulate=dict(ctx.background),
                silence=list(c.neuron_ids),
                info={
                    "n_silenced": len(c.neuron_ids),
                    "role": c.role,
                    "stimulated_rate_hz": float(
                        stim_rate[ctx.net.index_of(list(c.neuron_ids))].sum()
                    ),
                },
            )
            for c in candidates
        ]
        variants_df = _variants_table(natural_df, candidates, fixed=fixed is not None)
        reference = "stimulated"
    else:
        if fixed is not None:
            msg = "fixed candidates are only valid for silence_each sweeps"
            raise ValueError(msg)
        variants_df, variants = _rate_variants(ctx, sweep)
        for v in variants:
            v.info["role"] = "candidate"
        reference = "baseline" if ("baseline", "none") in by_key else "stimulated"
    ref_counts = by_key[(reference, "none")]

    paired = spec.report.statistics == "paired"
    compare = compare_paired if paired else compare_groups
    readout_neurons = np.unique(np.concatenate(list(ctx.readout_ids.values())))
    readout_idx = ctx.net.index_of(readout_neurons.tolist())
    rows: list[dict[str, Any]] = []
    variant_conditions: list[dict[str, Any]] = []
    sparse_counts: list[pd.DataFrame] = []
    for v in variants:
        # A rate equal to the spec's own background rate is the shared stimulated run
        # (same network, stimulation and seeds), so it is reused rather than re-simulated.
        same_as_stim = not v.silence and v.stimulate == ctx.background
        counts = (
            stim_counts
            if same_as_stim
            else simulate_condition(ctx.net, spec, v.stimulate, v.silence)
        )
        condition = f"{sweep.kind}:{v.label}"
        variant_conditions.append(
            {
                "condition": condition,
                "control": "none",
                "replicate": 0,
                "total_spikes": int(counts.sum()),
                "active_neurons": int((counts.sum(axis=0) > 0).sum()),
            }
        )
        sub = counts[:, readout_idx]
        t_idx, n_idx = np.nonzero(sub)
        sparse_counts.append(
            pd.DataFrame(
                {
                    "condition": condition,
                    "control": "none",
                    "replicate": 0,
                    "trial": t_idx,
                    "neuron_id": readout_neurons[n_idx],
                    "count": sub[t_idx, n_idx],
                }
            )
        )
        for name, ids in ctx.readout_ids.items():
            test = ctx.group_rates(counts, ids)
            ref = ctx.group_rates(ref_counts, ids)
            lo, hi = bootstrap_mean_ci(test, seed=spec.seed)
            r = compare(test, ref, seed=spec.seed)
            rows.append(
                {
                    "sweep_kind": sweep.kind,
                    "variant": v.label,
                    **v.info,
                    "readout": name,
                    "n_neurons": len(ids),
                    "mean_hz": r["mean_test"],
                    "mean_ci_low": lo,
                    "mean_ci_high": hi,
                    "reference": reference,
                    "mean_reference_hz": r["mean_control"],
                    "difference": r["difference"],
                    "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"],
                    "cohens_d": r["cohens_d"],
                    "p_value": r["p_value"],
                    "n_trials": r["n_test"],
                    "n_trials_reference": r["n_control"],
                }
            )
        del counts

    table = pd.DataFrame(rows)
    if not table.empty:
        table["q_value"] = benjamini_hochberg(table["p_value"].to_numpy())
        table["significant"] = table["q_value"] < spec.report.alpha
        table["rank"] = (
            table.assign(_abs=table["difference"].abs())
            .groupby("readout")["_abs"]
            .rank(ascending=False, method="first")
            .astype(int)
        )
        table = table.sort_values(["readout", "rank"], kind="stable").reset_index(drop=True)

    q_floor: float | None = None
    if paired and not table.empty:
        # exact two-sided Wilcoxon p >= 2 / 2**n; BH's best rank-1 q is n_rows times that
        q_floor = min(1.0, len(table) * 2.0 ** (1 - spec.trials))
        if q_floor >= spec.report.alpha:
            warnings.warn(
                f"paired statistics with {spec.trials} trials and {len(table)} variant x "
                f"readout rows: the smallest attainable q is {q_floor:.3g} >= alpha "
                f"{spec.report.alpha}, so no variant can be significant; raise trials or use "
                "report statistics: unpaired",
                UserWarning,
                stacklevel=2,
            )
    vc = pd.DataFrame(variant_conditions, columns=pd.Index(_CONDITION_COLUMNS))
    variants_df = variants_df.merge(
        vc.assign(variant=[v.label for v in variants])[
            ["variant", "total_spikes", "active_neurons"]
        ],
        on="variant",
        how="left",
    )
    conditions = pd.concat([conditions_frame(runs), vc], ignore_index=True)
    readouts = readout_stats(ctx, spec, runs)
    counts_df = pd.concat([counts_frame(runs, ctx.net), *sparse_counts], ignore_index=True)

    sweep_prov: dict[str, Any] = {"kind": sweep.kind, "reference": reference}
    if isinstance(sweep, SilenceEachSweep):
        sweep_prov |= {
            "select": sweep.select.describe(),
            "group_by": sweep.group_by,
            "max_items": sweep.max_items,
            "natural_selection": natural,
            "paths_truncated": paths_truncated,
            "fixed_candidates": fixed is not None,
            "negative_controls": nc_info,
            "candidates": len(variants_df),
            "simulated": int(variants_df["simulated"].sum()),
            "ranked_by": (
                "summed strength of connectome paths from the stimulated neurons to readout "
                f"{sweep.pathway.readout!r} through each candidate (pathway, max_hops "
                f"{sweep.pathway.max_hops}, min_weight {sweep.pathway.min_weight})"
                if sweep.rank_by == "pathway" and sweep.pathway is not None
                else "summed firing rate in the stimulated condition"
            ),
        }
    else:
        sweep_prov |= {"rates_hz": sweep.rates_hz}
    prov = base_provenance(ctx, spec) | {
        "sweep": sweep_prov,
        "n_variants_simulated": len(variants),
        "multiple_comparisons": "Benjamini-Hochberg across all variant x readout rows",
        "q_floor": q_floor,
        "statistics": (
            "paired: per-trial differences vs the reference run (shared Poisson seed "
            "streams), trial-bootstrap 95% CI, Wilcoxon signed-rank p"
            if paired
            else "unpaired: bootstrap 95% CI, Mann-Whitney p (conservative given shared "
            "Poisson seed streams)"
        ),
    }
    out = ctx.out
    write_table(table, out / "sweep.parquet")
    write_table(variants_df, out / "variants.parquet")
    write_table(conditions, out / "conditions.parquet")
    write_table(readouts, out / "readouts.parquet")
    write_table(counts_df, out / "counts.parquet")
    write_provenance(prov, out)
    result = SweepResult(
        out, sweep.kind, table, variants_df, conditions, readouts, prov, candidates, natural
    )
    (out / "report.html").write_text(render_sweep_report(result, spec, ctx.store))
    return result
