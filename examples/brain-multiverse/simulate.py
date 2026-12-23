"""Simulate each finding in the best-guess brain and in 12 possible sign maps of it.

A brain is (seed, trusted): every neuron's sign is drawn from its transmitter probabilities with
``seed`` (identical to a flyconn spec with ``sign_policy: sampled, sign_seed: seed``), then the
``trusted`` group is set back to the best guess. Finished brains are appended to ``runs.jsonl``
and skipped on a rerun, but only if the settings are the same; otherwise the script stops.

  export FLYCONN_CACHE=$PWD/.cache/flyconn
  uv run python examples/brain-multiverse/simulate.py              # the brains of the page
  uv run python examples/brain-multiverse/simulate.py --silence GNG232 DNge080 --out my-run
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

import flyconn
from flyconn.data.schema import NT_CLASSES
from flyconn.data.store import Store
from flyconn.experiments.stats import compare_paired
from flyconn.graph.matrix import ConnectivityMatrix
from flyconn.graph.signs import SignPolicy, neuron_signs, sign_table
from flyconn.sim.engine import LIFNetwork, simulate
from flyconn.sim.params import default_params
from flyconn.uncertainty.nt import nt_probabilities

DATASET = "malecns@1.0"
SUGAR = ["LB3c", "LB3d"]
RELAYS = ["GNG232", "DNge080", "GNG108", "GNG120", "DNge059", "DNge062", "DNge051", "DNge031"]
SIGN_SEEDS = range(2000, 2012)  # 2000-2007 are the seeds of GOLDEN_RESULTS 6k
TRUSTED = ["none", "sugar", "relays", "after_sugar", "before_mouth", "rest"]
N_NEIGHBOURS = 20  # cell types in each neighbour group, chosen by wiring alone
TRIALS, STEPS, RATE_HZ, SEED = 10, 3000, 100.0, 0
UNSURE = 0.05  # drawn hollow on the page: at least this chance of the other sign
OUT = Path(__file__).resolve().parent / "data"
G: dict[str, Any] = {}
DEFAULT: dict[str, list[str]] = {"stimulate": SUGAR, "silence": RELAYS, "readout": ["MN9"]}


def settings(cfg: dict[str, list[str]]) -> dict[str, Any]:
    """Everything a saved brain depends on, apart from its seed and trusted group."""
    return {
        "dataset": DATASET,
        "input_sha256": sorted(i["sha256"] for i in Store.open(DATASET).provenance["inputs"]),
        **cfg,
        "rate_hz": RATE_HZ,
        "trials": TRIALS,
        "steps_0.1ms": STEPS,
        "seed": SEED,
        "w_syn_mv": default_params(DATASET).w_syn_mv,
        "min_weight": 1,
        "neighbour_types": N_NEIGHBOURS,
    }


def init(cfg: dict[str, list[str]] = DEFAULT) -> None:
    torch.set_num_threads(1)
    m = ConnectivityMatrix.from_store(Store.open(DATASET), min_weight=1)
    types = m.meta["cell_type"].fillna("").to_numpy()
    unknown = {t for ts in cfg.values() for t in ts} - set(types)
    if unknown:
        msg = f"no such cell type in {DATASET}: {sorted(unknown)}"
        raise SystemExit(msg)
    sugar, relays = np.isin(types, cfg["stimulate"]), np.isin(types, cfg["silence"])
    mouth = np.isin(types, cfg["readout"])
    named = ~(sugar | relays | mouth | (types == ""))

    def top(synapses: np.ndarray) -> list[str]:
        """The cell types with the most synapses, ties by name."""
        total: dict[str, int] = {}
        for t, k in zip(types[named], synapses[named], strict=True):
            total[t] = total.get(t, 0) + int(k)
        return sorted(total, key=lambda t: (-total[t], t))[:N_NEIGHBOURS]

    after = top(np.asarray(m.weights[np.flatnonzero(sugar)].sum(axis=0)).ravel())
    before = top(np.asarray(m.weights[:, np.flatnonzero(mouth)].sum(axis=1)).ravel())
    groups = {
        "none": np.zeros(m.n, dtype=bool),
        "sugar": sugar,
        "relays": relays,
        "after_sugar": np.isin(types, after),
        "before_mouth": np.isin(types, before),
        "rest": ~(sugar | relays),
    }
    G.update(m=m, types=types, groups=groups, after=after, before=before, cfg=cfg)


def ids_of(types: list[str]) -> list[int]:
    return [int(i) for i in G["m"].neuron_ids[np.isin(G["types"], types)]]


def signs_for(seed: int | None, trusted: str) -> np.ndarray:
    m: ConnectivityMatrix = G["m"]
    if seed is None:
        return m.signs
    drawn = neuron_signs(m.meta, SignPolicy.SAMPLED, rng=np.random.default_rng(seed))
    return np.where(G["groups"][trusted], m.signs, drawn)


def brain(seed: int | None, trusted: str) -> dict[str, Any]:
    m: ConnectivityMatrix = G["m"]
    cfg = G["cfg"]
    signs = signs_for(seed, trusted)
    net = LIFNetwork.from_matrix(
        ConnectivityMatrix(m.neuron_ids, m.weights, signs, m.meta, m.provenance),
        default_params(DATASET),
    )
    mouth = net.index_of(ids_of(cfg["readout"]))

    def run(off: list[str]) -> tuple[np.ndarray, np.ndarray]:
        c = simulate(
            net,
            stimulate=dict.fromkeys(ids_of(cfg["stimulate"]), RATE_HZ),
            n_steps=STEPS,
            n_trials=TRIALS,
            seed=SEED,
            dtype="float32",
            device="cpu",
            silence=ids_of(off) if off else None,
            record=False,
        ).counts
        return c[:, mouth].mean(axis=1) / (STEPS / 10_000), c

    base, counts = run([])
    fires = counts.sum(axis=0) > 0
    flipped = signs != m.signs
    effects = {}
    for t in cfg["silence"]:
        off, _ = run([t])
        r = compare_paired(off, base, seed=SEED)
        effects[t] = {
            "off_hz": round(r["mean_test"], 2),
            "diff": round(r["difference"], 2),
            "ci": [round(r["ci_low"], 2), round(r["ci_high"], 2)],
        }
    return {
        "seed": seed,
        "trusted": trusted,
        "base_hz": round(float(base.mean()), 2),
        "active": int(fires.sum()),
        "flipped": int(flipped.sum()),
        "flipped_active": int((flipped & fires).sum()),
        "flipped_shown": {
            t: k
            for t in [*cfg["stimulate"], *cfg["silence"]]
            if (k := int(flipped[G["types"] == t].sum()))
        },
        "effects": effects,
    }


def summary(rows: list[dict[str, Any]]) -> None:
    """Print, per silenced type, how many possible brains agree with the best guess."""
    best = next((r for r in rows if r["trusted"] == "all"), None)
    if best is None:
        return
    for t, ref in best["effects"].items():
        lo, hi = ref["ci"]
        note = "" if lo > 0 or hi < 0 else "  (no clear effect in the best guess: nothing to test)"
        print(f"{t}: best guess {ref['diff']:+.1f} Hz ({lo:+.1f} to {hi:+.1f}){note}")
        for g in TRUSTED:
            es = [r["effects"][t] for r in rows if r["trusted"] == g]
            n = sum((e["ci"][0] > 0 or e["ci"][1] < 0) and e["diff"] * ref["diff"] > 0 for e in es)
            if es and not note:
                print(f"    trusting {g:12} {n} of {len(es)} agree")


def main() -> None:
    ap = argparse.ArgumentParser(description="Possible brains: do findings survive sign draws?")
    ap.add_argument("--silence", nargs="+", default=RELAYS, metavar="TYPE")
    ap.add_argument("--stimulate", nargs="+", default=SUGAR, metavar="TYPE")
    ap.add_argument("--readout", nargs="+", default=["MN9"], metavar="TYPE")
    ap.add_argument("--out", type=Path, default=OUT, help="folder for runs.jsonl and meta.json")
    ap.add_argument("--brains", type=int, help="stop after this many new brains")
    a = ap.parse_args()
    cfg = {"stimulate": a.stimulate, "silence": a.silence, "readout": a.readout}
    out: Path = a.out
    log, meta_file = out / "runs.jsonl", out / "meta.json"
    old = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    want = settings(cfg)
    if old:
        have = json.loads(meta_file.read_text()).get("settings", {}) if meta_file.exists() else {}
        differ = [k for k in want if have.get(k) != want[k]]
        if differ:
            msg = (
                f"{log} holds {len(old)} brains made with other settings ({', '.join(differ)}). "
                "Nothing was run. Use --out NEW_FOLDER for these settings."
            )
            raise SystemExit(msg)
    done = {(r["seed"], r["trusted"]) for r in old}
    jobs = [(None, "all"), *[(s, t) for t in TRUSTED for s in SIGN_SEEDS]]
    jobs = [j for j in jobs if j not in done][: a.brains]
    if not jobs:
        print(f"all {len(old)} brains are already in {log}; nothing to run")
        summary(old)
        return
    out.mkdir(parents=True, exist_ok=True)
    init(cfg)
    m: ConnectivityMatrix = G["m"]
    probs, _ = nt_probabilities(m.meta)
    table = sign_table()
    excites = np.array([table[nt] > 0 for nt in NT_CLASSES])
    p_exc = np.nansum(probs[:, excites], axis=1)
    p_other = np.where(m.signs > 0, 1 - p_exc, p_exc)
    unsure = (m.signs == 0) | (p_other >= UNSURE)
    meta = {
        "settings": want,
        "packages": {p: version(p) for p in ("flyconn", "numpy", "torch")},
        "dataset": DATASET,
        "flyconn_version": flyconn.__version__,
        "neurons": m.n,
        "signed_neurons": int((m.signs != 0).sum()),
        "w_syn_mv": default_params(DATASET).w_syn_mv,
        "trials": TRIALS,
        "ms": STEPS / 10,
        "rate_hz": RATE_HZ,
        "seed": SEED,
        "sign_seeds": list(SIGN_SEEDS),
        "counts": {t: int((G["types"] == t).sum()) for ts in cfg.values() for t in ts},
        "best_sign": {t: int(m.signs[G["types"] == t][0]) for t in [*a.stimulate, *a.silence]},
        "groups": {k: int(v.sum()) for k, v in G["groups"].items()},
        "after_sugar_types": G["after"],
        "before_mouth_types": G["before"],
        "unsure_threshold": UNSURE,
        "sure_excite": int((~unsure & (m.signs > 0)).sum()),
        "sure_brake": int((~unsure & (m.signs < 0)).sum()),
        "unsure": int(unsure.sum()),
        "store_inputs": Store.open(DATASET).provenance["inputs"],
    }
    meta_file.write_text(json.dumps(meta, indent=1))
    G.clear()
    with (
        ProcessPoolExecutor(min(6, len(jobs) or 1), get_context("spawn"), init, (cfg,)) as ex,
        log.open("a") as f,
    ):
        for fut in as_completed([ex.submit(brain, *j) for j in jobs]):
            old.append(fut.result())
            f.write(json.dumps(old[-1]) + "\n")
            f.flush()
    summary(old)


if __name__ == "__main__":
    main()
