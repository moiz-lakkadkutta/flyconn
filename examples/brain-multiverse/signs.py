"""Count excite and brake signs in each possible brain, so the page can draw its dots to scale.

FLYCONN_CACHE=$PWD/.cache/flyconn uv run python examples/brain-multiverse/signs.py
"""

from __future__ import annotations

import json

import numpy as np
from simulate import NT_CLASSES, OUT, SIGN_SEEDS, UNSURE, G, init, sign_table, signs_for
from simulate import nt_probabilities as probabilities


def main() -> None:
    init()
    best = G["m"].signs
    probs, _ = probabilities(G["m"].meta)
    table = sign_table()
    p_exc = np.nansum(probs[:, np.array([table[nt] > 0 for nt in NT_CLASSES])], axis=1)
    unsure = (best == 0) | (np.where(best > 0, 1 - p_exc, p_exc) >= UNSURE)
    rows = []
    for seed in SIGN_SEEDS:
        signs = signs_for(seed, "none")
        differs = signs != best
        rows.append(
            {
                "seed": seed,
                "excite": int((signs > 0).sum()),
                "brake": int((signs < 0).sum()),
                "unknown": int((signs == 0).sum()),
                "differs": int(differs.sum()),
                "differs_unsure": int((differs & unsure).sum()),
                "had_no_best_guess": int((differs & (best == 0)).sum()),
                "to_excite": int((differs & (signs > 0)).sum()),
                "to_brake": int((differs & (signs < 0)).sum()),
            }
        )
    before, mouth = G["groups"]["before_mouth"], np.flatnonzero(G["types"] == "MN9")
    onto = np.asarray(G["m"].weights[:, mouth].sum(axis=1)).ravel()
    synapses = {
        "excite": int(onto[before & (best > 0)].sum()),
        "brake": int(onto[before & (best < 0)].sum()),
        "unknown": int(onto[before & (best == 0)].sum()),
        "all_inputs": int(onto.sum()),
    }
    types, meta = G["types"], G["m"].meta
    mn9 = {
        str(meta["side"].iloc[i]): {
            "status": str(meta["status"].iloc[i]),
            "input_synapses": int(G["m"].weights[:, i].sum()),
        }
        for i in np.flatnonzero(types == "MN9")
    }
    out = {"brains": rows, "before_mouth_synapses": synapses, "mn9": mn9}
    (OUT / "signs.json").write_text(json.dumps(out, indent=1) + "\n")
    print(synapses)
    print(rows[0], rows[7], sep="\n")


if __name__ == "__main__":
    main()
