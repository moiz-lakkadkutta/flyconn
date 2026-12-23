# Brain Multiverse

Bet how many of 12 possible brains keep a finding, then reveal them one by one. Open `index.html`; it needs no server and no network.

The wiring is measured (MaleCNS v1.0, CC BY 4.0). Whether each neuron excites or brakes is predicted. Each "brain" is one draw of every
sign from those predictions, not another fly, and "9 of 12" is not the probability that a finding is true.

Make every number again, from the repo root (`simulate.py` skips brains already in `data/runs.jsonl`; move that file away for a full rerun):

```
export FLYCONN_CACHE=$PWD/.cache/flyconn
uv run python examples/brain-multiverse/simulate.py   # 73 brains x 9 conditions
uv run python examples/brain-multiverse/signs.py      # counts for the dots
uv run python examples/brain-multiverse/build.py      # writes index.html, prints the counts
```

Rules and what was decided when: `docs/superpowers/specs/2026-12-23-brain-multiverse-design.md`.
Typeface: Gabarito, SIL Open Font License 1.1, embedded in the page.
