"""Put the saved simulations into template.html and write a self-contained index.html."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SILENT_HZ = 1.0  # only renames a "no clear effect" brain; never changes a count
GROUPS = ("none", "sugar", "after_sugar", "relays", "before_mouth", "rest")


def clear(effect: dict[str, Any]) -> bool:
    return effect["ci"][0] > 0 or effect["ci"][1] < 0


def main() -> None:
    meta = json.loads((HERE / "data/meta.json").read_text())
    signs = json.loads((HERE / "data/signs.json").read_text())
    runs = [json.loads(x) for x in (HERE / "data/runs.jsonl").read_text().splitlines()]
    best = next(r for r in runs if r["trusted"] == "all")
    runs = sorted((r for r in runs if r["seed"] is not None), key=lambda r: r["seed"])
    have = {(r["seed"], r["trusted"]) for r in runs}
    missing = [(s, g) for s in meta["sign_seeds"] for g in GROUPS if (s, g) not in have]
    if missing:
        msg = f"simulations incomplete, missing {len(missing)}: {missing[:3]}"
        raise SystemExit(msg)
    findings = [t for t, e in best["effects"].items() if clear(e)]
    dropped = [t for t in best["effects"] if t not in findings]
    data = {
        "best": best,
        "runs": runs,
        "signs": signs["brains"],
        "mn9": signs["mn9"],
        "unsigned": signs["brains"][0]["unknown"],
        "settings": meta["settings"],
        "packages": meta["packages"],
        "after_types": meta["after_sugar_types"],
        "before_types": meta["before_mouth_types"],
        "mouth_syn": signs["before_mouth_synapses"],
        "seeds": meta["sign_seeds"],
        "findings": findings,
        "relays": list(best["effects"]),
        "groups": meta["groups"],
        "counts": meta["counts"],
        "best_sign": meta["best_sign"],
        "neurons": meta["neurons"],
        "sure_excite": meta["sure_excite"],
        "sure_brake": meta["sure_brake"],
        "unsure": meta["unsure"],
        "unsure_threshold": meta["unsure_threshold"],
        "no_best": round(
            sum(s["had_no_best_guess"] for s in signs["brains"]) / len(signs["brains"])
        ),
        "trials": meta["trials"],
        "ms": round(meta["ms"]),
        "rate_hz": round(meta["rate_hz"]),
        "silent_hz": SILENT_HZ,
        "max_hz": max(
            max(r["base_hz"], *(e["off_hz"] for e in r["effects"].values())) for r in runs
        ),
        "dropped": f"Left out, no clear effect even in the best guess: {', '.join(dropped)}."
        if dropped
        else "",
    }
    font = base64.b64encode((HERE / "gabarito-latin.woff2").read_bytes()).decode()
    html = (HERE / "template.html").read_text().replace("/*FONT*/", font)
    html = html.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    (HERE / "index.html").write_text(html)
    print("brains of 12 that agree:", ", ".join(GROUPS))
    for t in findings:
        want = best["effects"][t]["diff"]
        held = [
            sum(
                clear(r["effects"][t]) and r["effects"][t]["diff"] * want > 0
                for r in runs
                if r["trusted"] == g
            )
            for g in GROUPS
        ]
        print(f"  {t}: best guess {want:+.1f} Hz; {held}")
    print(len(html), "bytes; left out:", dropped)


if __name__ == "__main__":
    main()
