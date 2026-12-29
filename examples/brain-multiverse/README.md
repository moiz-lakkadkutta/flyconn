# Brain Multiverse

Bet how many of 12 possible brains keep a finding, then reveal them one by one. Open `index.html`; it needs no server and no network.

The wiring is measured (MaleCNS v1.0, CC BY 4.0). Whether each neuron excites or brakes is predicted. Each "brain" is one draw of every
sign from those predictions, not another fly, and "9 of 12" is not the probability that a finding is true.

Make every number again, from the repo root (needs the `sim` extra and a pulled `malecns@1.0`):

```
export FLYCONN_CACHE=$PWD/.cache/flyconn
uv run python examples/brain-multiverse/simulate.py   # 73 brains x 9 conditions; finished brains are skipped
uv run python examples/brain-multiverse/signs.py      # counts for the dots
uv run python examples/brain-multiverse/build.py      # writes index.html, prints the counts
```

## Your own cell type

```
uv run python examples/brain-multiverse/simulate.py --silence GNG232 DNge080 --out my-run
```

- `--stimulate` and `--readout` take cell types too; the defaults are LB3c + LB3d (mixed sugar + high-salt taste cells, kept for comparability) and MN9. Unknown types stop the script.
- It prints how many of 12 brains agree with the best guess, per trusted group. `--brains 13` runs only the best guess and the 12 draws with nothing trusted.
- The `relays` group is whatever you silence. The page is built for the bundled run only.
- A folder keeps one set of settings. With other settings the script stops and names what differs, so old brains are never reused by mistake.

## As a flyconn spec

`spec-brain-1.yaml` is brain 1 with GNG232 silenced: `uv run flyconn run examples/brain-multiverse/spec-brain-1.yaml --out out`. It gives the
same means as the page (14.17 and 14.33 Hz); its 95% range is slightly wider because a spec run compares trials unpaired. Change `sign_seed` for the other brains. A spec cannot express a brain in which one group is set to the best guess.

Rules and what was decided when: `docs/superpowers/specs/2026-12-23-brain-multiverse-design.md`.
Typeface: Gabarito, SIL Open Font License 1.1, embedded in the page.
