"""Simulate each finding in the best-guess brain and in 12 possible sign maps of it.

A brain is (seed, trusted): every neuron's sign is drawn from its transmitter probabilities with
``seed`` (identical to a flyconn spec with ``sign_policy: sampled, sign_seed: seed``), then the
``trusted`` group is set back to the best guess. Finished brains are appended to
``data/runs.jsonl`` and skipped on a rerun.

  FLYCONN_CACHE=$PWD/.cache/flyconn uv run python examples/brain-multiverse/simulate.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def init() -> None:
    torch.set_num_threads(1)
    m = ConnectivityMatrix.from_store(Store.open(DATASET), min_weight=1)
    types = m.meta["cell_type"].fillna("").to_numpy()
    sugar, relays = np.isin(types, SUGAR), np.isin(types, RELAYS)
    named = ~(sugar | relays | np.isin(types, ["", "MN9"]))

    def top(synapses: np.ndarray) -> list[str]:
        """The cell types with the most synapses, ties by name."""
        total: dict[str, int] = {}
        for t, k in zip(types[named], synapses[named], strict=True):
            total[t] = total.get(t, 0) + int(k)
        return sorted(total, key=lambda t: (-total[t], t))[:N_NEIGHBOURS]

    after = top(np.asarray(m.weights[np.flatnonzero(sugar)].sum(axis=0)).ravel())
    before = top(np.asarray(m.weights[:, np.flatnonzero(types == "MN9")].sum(axis=1)).ravel())
    groups = {
        "none": np.zeros(m.n, dtype=bool),
        "sugar": sugar,
        "relays": relays,
        "after_sugar": np.isin(types, after),
        "before_mouth": np.isin(types, before),
        "rest": ~(sugar | relays),
    }
    G.update(m=m, types=types, groups=groups, after=after, before=before)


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
    signs = signs_for(seed, trusted)
    net = LIFNetwork.from_matrix(
        ConnectivityMatrix(m.neuron_ids, m.weights, signs, m.meta, m.provenance),
        default_params(DATASET),
    )
    mouth = net.index_of(ids_of(["MN9"]))

    def run(off: list[str]) -> tuple[np.ndarray, np.ndarray]:
        c = simulate(
            net,
            stimulate=dict.fromkeys(ids_of(SUGAR), RATE_HZ),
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
    for t in RELAYS:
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
            t: k for t in [*SUGAR, *RELAYS] if (k := int(flipped[G["types"] == t].sum()))
        },
        "effects": effects,
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    log = OUT / "runs.jsonl"
    old = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    done = {(r["seed"], r["trusted"]) for r in old}
    jobs = [(None, "all"), *[(s, t) for t in TRUSTED for s in SIGN_SEEDS]]
    jobs = [j for j in jobs if j not in done]
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]  # smoke test: only the first N brains
    init()
    m: ConnectivityMatrix = G["m"]
    probs, _ = nt_probabilities(m.meta)
    table = sign_table()
    excites = np.array([table[nt] > 0 for nt in NT_CLASSES])
    p_exc = np.nansum(probs[:, excites], axis=1)
    p_other = np.where(m.signs > 0, 1 - p_exc, p_exc)
    unsure = (m.signs == 0) | (p_other >= UNSURE)
    meta = {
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
        "counts": {t: int((G["types"] == t).sum()) for t in [*SUGAR, *RELAYS, "MN9"]},
        "best_sign": {t: int(m.signs[G["types"] == t][0]) for t in [*SUGAR, *RELAYS]},
        "groups": {k: int(v.sum()) for k, v in G["groups"].items()},
        "after_sugar_types": G["after"],
        "before_mouth_types": G["before"],
        "unsure_threshold": UNSURE,
        "sure_excite": int((~unsure & (m.signs > 0)).sum()),
        "sure_brake": int((~unsure & (m.signs < 0)).sum()),
        "unsure": int(unsure.sum()),
        "store_inputs": Store.open(DATASET).provenance["inputs"],
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    G.clear()
    with (
        ProcessPoolExecutor(min(6, len(jobs) or 1), get_context("spawn"), init) as ex,
        log.open("a") as f,
    ):
        for fut in as_completed([ex.submit(brain, *j) for j in jobs]):
            f.write(json.dumps(fut.result()) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
