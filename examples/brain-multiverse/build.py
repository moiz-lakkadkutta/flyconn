"""Put the saved simulations into template.html and write a self-contained index.html."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SILENT_HZ = 1.0  # only renames a "no clear effect" card; never changes a count


def main() -> None:
    meta = json.loads((HERE / "data/meta.json").read_text())
    runs = [json.loads(x) for x in (HERE / "data/runs.jsonl").read_text().splitlines()]
    best = next(r for r in runs if r["trusted"] == "all")
    runs = sorted((r for r in runs if r["seed"] is not None), key=lambda r: r["seed"])
    if len(runs) != 4 * len(meta["sign_seeds"]):
        msg = f"simulations incomplete: {len(runs)} brains"
        raise SystemExit(msg)
    relays = list(best["effects"])
    clear = [
        t for t in relays if best["effects"][t]["ci"][0] > 0 or best["effects"][t]["ci"][1] < 0
    ]
    dropped = [t for t in relays if t not in clear]
    data = {
        "best": best,
        "runs": runs,
        "seeds": meta["sign_seeds"],
        "findings": clear,
        "relays": relays,
        "counts": meta["counts"],
        "best_sign": meta["best_sign"],
        "sugar_n": meta["counts"]["LB3c"] + meta["counts"]["LB3d"],
        "neurons": meta["neurons"],
        "dots": round(meta["signed_neurons"] / 1000),
        "trials": meta["trials"],
        "ms": round(meta["ms"]),
        "rate_hz": round(meta["rate_hz"]),
        "silent_hz": SILENT_HZ,
        "max_hz": max(
            max(r["base_hz"], *(e["off_hz"] for e in r["effects"].values())) for r in runs
        ),
        "dropped": (
            "Left out, no clear effect even in the best guess: " + ", ".join(dropped) + "."
            if dropped
            else ""
        ),
    }
    html = (HERE / "template.html").read_text()
    html = html.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    (HERE / "index.html").write_text(html)
    for t in clear:
        s = [
            sum(
                (r["effects"][t]["ci"][0] > 0 or r["effects"][t]["ci"][1] < 0)
                and r["effects"][t]["diff"] * best["effects"][t]["diff"] > 0
                for r in runs
                if r["trusted"] == g
            )
            for g in ("none", "sugar", "relays", "rest")
        ]
        print(f"{t}: best {best['effects'][t]['diff']:+.1f} Hz; holds none/sugar/relays/rest {s}")
    print(len(html), "bytes; left out:", dropped)


if __name__ == "__main__":
    main()
