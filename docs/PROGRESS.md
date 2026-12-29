# Progress log

Running log so a later session can resume. Newest entry first.

## 2026-12-23 — Review correctness fixes (branch fix/review-correctness, proposed 0.5.2)

- Five confirmed review findings fixed, each with tests that failed first: ignored spec keys, stale store after an interrupted pull, pooled null-connectome trials (ADR-0013), a verdict from an empty cross-reference column, silent path truncation.
- W2 rerun: no published number changes (GOLDEN_RESULTS 6l). Unit suite: 493 passed, 1 skipped (Brian2 not installed).
- Open, confirmed by the same review but not in this branch: an in-memory robust spec can resume a stale directory; `compare_type` picks the first of several matches alphabetically and is sensitive to tie rounding; constant groups give p = 0; `q_floor` is wrong in some cases; fewer than 20 random-null sets; experiment provenance lacks the git SHA; the replicate drops `side`; the sweep report always says Mann-Whitney.

## 2026-12-18 — 0.5.1: BANC metadata re-pin (branch fix/banc-meta-repin)

- Cause of heavy-validation failures since 2026-11-16 (runs 43848451451, 45166047631 and later): upstream replaced `banc_888_meta.feather` in place on 2026-11-11 (GCS generation 1794372660597213), so the pinned sha256 no longer matched.
- Raw diff, old vs new: same 188,508 rows, ids and columns; `side` filled for 14,901 neurons; one `hemilineage` relabel. Edge list unchanged since 2026-06-02.
- Store diff after `flyconn data pull banc@888 --level weights --force`: `edges.parquet` byte-identical; 13,617 neurons gain `side` (now 74,554 left / 81,304 right / 0 missing); one hemilineage relabel.
- Golden: test_banc, test_classify, test_w5_lines: 11 passed in 326 s. Classification metrics in benchmarks/classify_flywire_783.json identical to the shipped values.
- Second in-place patch of this file (first: root_890 column, 2026-08-21). Old pins are kept in the registry note. Open: if it keeps happening, consider a registry field for superseded checksums.

## 2026-10-24 — M14 scientific hardening (branch m14-hardening)

- Built (ADR-0012; plan `docs/superpowers/plans/2026-10-24-m14-scientific-hardening.md`): all on by default for robustness specs; plain experiments and sweeps unchanged.
  - paired sweep statistics (`report.statistics`);
  - activity-matched random-null pool (`random_null.pool`);
  - `uninformative` null outcome, not counted in the tier (closes the M13 owner question);
  - automatic active off-route negative control (`negative_controls`, `controls.parquet`);
  - null seeds keyed by bin;
  - store fingerprints in the plan hash;
  - LB3c+LB3d example spec `w2_robust_pathway_mn9_sugar.yaml` (mixed set; earlier called sugar-only).
- Measured (GOLDEN_RESULTS 6k):
  - **All LB3:** GNG232 -> MN9 is still the only hit, Conditional on NT signs. Its random null is now informative: 4/40 central-brain sets are at 0 (M13: 40/40), and the rest span -8.8 to +5.5 Hz. The auto control MN11D fires at 138.7 Hz and has no effect (+1.3 Hz, CI -1.3 to 3.8).
  - **LB3c+LB3d (mixed; earlier called sugar-only):** two hits, GNG232 (-20.7 Hz) and DNge080 (-14.2 Hz), both Conditional on NT signs. DNge080 was diluted in the all-LB3 screen, which also drives LB3a (water) and LB3b (sugar/low-salt). Auto control: Tr flexor MN, -0.7 Hz.
  - **Cost:** golden tests took 1,591 s / 10.3 GB (all LB3; M13: 1,088 s) and 1,175 s / 10.9 GB (LB3c+LB3d); `flyconn run` took 2,029 s / 11.2 GB and 1,300 s / 12.4 GB.
- Paired statistics did not help at 10 trials: the exact Wilcoxon p floors at 0.002, so GNG232's q rose from 0.003 to 0.016. More trials, not pairing, would tighten q.
- Sugar golden test runs in its own `robust-sugar` heavy shard (fourth job) to keep every job under 240 min. Both robustness golden tests now pull the MaleCNS NT probabilities and the FlyWire v783 replicate themselves. Without them the axes are skipped: heavy run 40178026092 skipped NT (GNG232 scored Strong instead of Conditional), and run 40282254552 skipped the replicate. Heavy run 40291949251 on the branch is green: 54 golden passed; core 2 h 57 min (the first run of the same suite took 1 h 43 min), robust-sugar 50 min.
- Open:
  - the LB3c+LB3d FlyWire replicate is not restricted to LB3c/d (`match_types` maps them to the same 131 GRNs as LB3*; select by v3.2.0 modality instead, Shiu's sugar set is mixed);
  - LC4's visual_projection|128 null bin cannot be drawn from active neurons;
  - "off-route" is only within 3 hops;
  - M12 open items unchanged.

## 2026-10-23 — heavy-validation sharded (merged fix-heavy-shards)

- `heavy.yml` now runs three parallel jobs: `core` (all golden/benchmark/brian except the
  calibration protocol tests), `calibration-shiu-inputs`, `calibration-malecns`. The single
  job had hit the 240 min limit on 2026-10-12 and 2026-10-19.
- Branch run 38533242778 (pre-M13 base): 52 golden passed, longest job 2h21m.
- First post-merge run on main (includes M13 `test_robust_screen.py` in `core`): 39947157360,
  green: core 47 passed (2h07m), calibration-shiu-inputs 5 (1h05m), calibration-malecns 1 (1h32m).
- `test_classify.py` golden tests now pull their own datasets.

## 2026-10-14 — M13 robustness-audited screens (branch m13-robust-screens)

- `robustness:` block for silencing screens, `run_robust_screen`, evidence-card report and `handoff.csv` with split-GAL4 lines (ADR-0011, tutorial `docs/tutorials/robust-screens.md`).
- Golden MaleCNS run (GOLDEN_RESULTS 6j; 15 sweeps + 120 random-null runs, 1,088 s, peak RSS 12.6 GB (2026-10-14 rerun after final-review fixes; hit numbers unchanged from the 2026-10-10 runs); numbers printed by `benchmarks/robust_screen_details.py`): the reference reproduces 6h exactly. One hit, GNG232 -> MN9 (-14.5 Hz, q 0.003), tier Conditional: holds at w_syn 0.185 / 0.192 / 0.209, at min_weight 3 and 5 and in the FlyWire replicate (-10.8 Hz, not graded), random-null p 0.024, but holds in only 5 of 8 sampled-sign variants (stimulated MN9 ranges 0.2-34.7 Hz across sign samples). No annotated Meissner 2025 line for GNG232. Selection stability 1.0 for every variant. Negative control LC4: effect 0.00 Hz, null p 0.95.
- Final-review fixes: random-null pool excludes only stimulus + primary readout (the `descending|2` bin is now drawn); degenerate null flagged on cards and `handoff.csv`; missing NT probabilities skip the NT axis as `not run` instead of crashing; NaN guards; `random_null: false` disables the null; replicate mapping errors become "not testable".
- Weak checks still open: the random null is uninformative for GNG232 (40/40 central-brain sets give exactly 0 Hz, p = 1/41), and the tier still counts it (owner decision pending); LC4 is silent under LB3 drive, so the control passes trivially.
- Not done: a stronger negative control (active but off-route); a paired test across shared Poisson inputs; null-set seeds depend on the candidate list; plan hash omits the store checksum.

## 2026-10-10 — M12 zero-shot classification (branch m12-classify)

- Built: `build_atlas` / `classify` / `flyconn classify run|bench`. Partner-type profile
  centroids with left/right yardsticks; logistic calibration from a hold-out benchmark
  (ADR-0010; spec and plan in `docs/superpowers/`).
- Measured (GOLDEN_RESULTS 6i), group top-1:
  - MaleCNS -> FlyWire 0.909 (CI 0.895-0.922);
  - BANC -> FlyWire 0.657 (0.633-0.680);
  - BANC -> MANC 0.749.
  Per-neuron top-1 is 0.813, 0.423 and 0.545. Shipped pooled group calibration: ECE 0.012,
  open-set false accept 0.052.
- Owner decision: only group calls are calibrated. Per-neuron leave-one-dataset-out ECE was
  0.235 / 0.237; group 0.084 / 0.128, which is above the 0.05 in-sample target and quoted
  in every result.
- LB3 against Shiu sugar/water sets reproduces 6g's calls. The cosines are lower because
  the atlas averages per-neuron profiles; pooling reproduces 6g to 0.002.
- Final review (fresh reviewer) fixes:
  - the CLI no longer crashes when a group has no named partners;
  - `top_k=1` keeps the true margin;
  - no-cross-reference queries and `partner_names` overrides are uncalibrated;
  - the selection's own names are masked by default;
  - out-of-fold thresholds for coverage and false accept;
  - query provenance is recorded;
  - the pooled-synapse 6g check is now a golden test.
- Second review fixes:
  - partner names take whichever cross-reference name the atlas uses (BANC -> MANC rises
    from 0.670 to 0.749 group top-1, because DN/AN partners keep their MANC names);
  - `neuron_ids` accepts arrays;
  - the git SHA is recorded only for flyconn's own checkout, with a dirty flag;
  - the CLI validates arguments early and warns about dropped group ids;
  - group agreement reports how many neurons had named partners.
- Deferred follow-ups: shared scoring helper for `classify` and `run_benchmark`;
  open-set benchmark speed (atlas copy per type); FlyWire-vs-FlyWire queries are
  uncalibrated.
- Open:
  - mode B (no labelled partners);
  - whether MaleCNS's FlyWire cross-references used connectivity (would inflate MaleCNS
    accuracy);
  - a dataset-difficulty feature to make calibration transfer;
  - kNN voting for heterogeneous types;
  - hemibrain not benchmarked.

## 2026-10-06 — M11 calibration (branch m11-calibration)

- Nightly heavy-validation failed 2026-10-05 on 2 W5 tests (openpyxl missing: workflow lacked `--extra access`); fixed here (also on branch fix-heavy-ci).
- Positive control: Shiu's literal rule (100 Hz -> 80 % of the 200 Hz readout) is unresolved on v630 itself; the 100 / 200 ratio plateaus at 0.70-0.79 above 0.25 mV. Transferring v630's onset ratio (50 / 200 Hz, 0.205 at 0.275 mV) recovers 0.273 mV (CI 0.268-0.279) on independent seeds (GOLDEN_RESULTS 6g, ADR-0009).
- MaleCNS: LB3c+LB3d are sugar-like by output-partner profile (LB3a water-like). (2026-12-29: by flywire_annotations v3.2.0 LB3c+LB3d is mixed, LB3d high-salt/heavy-metal; see the note on ADR-0009.) Onset-ratio calibration with LB3c+d: 0.188 mV (CI 0.185-0.192, support 0.99); with all LB3: ambiguous. Synapses per matched type pair are 1.47-1.67x FlyWire, predicting 0.165-0.187 mV.
- 2026-10-10 (owner approved): sensitivity run (per-neuron sugar call 0.204 mV, probabilistic signs 0.189 mV; range 0.185-0.209); MaleCNS v1.0 now defaults to 0.188 mV via `flyconn.sim.CALIBRATIONS`, labelled "CALIBRATED BY PROTOCOL, not validated". W2 / sweep / pathway golden reruns in GOLDEN_RESULTS 6h: GNG232 -> MN9 effect robust; DNge080, inhibitory relays and the top-10 GNG selection are not.
- Not done: the W2 example specs still stimulate all LB3 (sugar + water); an LB3c+d variant (mixed, see the note on ADR-0009) would match the calibration stimulus.

## 2026-10-04 — Pathway-ranked screens; v0.3.0

- `rank_by: pathway` for silencing screens (branch m10-pathway-sweep, merged). Real-data result in GOLDEN_RESULTS 6f: the six LB3 -> MN9 relay types from W1 are selected; silencing the two on excitatory routes lowers MN9 (GNG232 -11.7 Hz, DNge080 -9.2 Hz, q 0.008), the four on inhibitory routes raise it (not significant at 10 trials).
- v0.3.0 released: BANC already in 0.2.0; this adds hemibrain/MANC converters, sweeps, the 6-11x simulator speed-up and pathway-ranked screens.

## 2026-10-01 — v0.2.0 on PyPI; M9 hemibrain + MANC merged; sim speed and sweeps in progress

- v0.2.0 (BANC) published to PyPI and GitHub by the tag workflow.
- M9 (parallel agent, branch m9-hemibrain-manc, merged): hemibrain v1.2.1 and MANC v1.2.1 converters; golden `tests/golden/test_hemibrain_manc.py`. Notable: hemibrain's own left/right similarity for PFL3 is 0.31 (volume-edge truncation), so compare_type verdicts on truncated hemibrain types are unreliable; all 1,927 hemibrain Kenyon cells are predicted dopaminergic (known classifier error, Eckstein 2024).
- M9 sweeps (parallel agent, branch m9-sweep, merged): golden `tests/golden/test_w2_sweep.py` on MaleCNS (LB3* at 100 Hz, 10 most active GNG* types, 10 trials x 300 ms, 286 s): silencing GNG452 raises MN9 41.3 -> 57.5 Hz (+16.2, CI 11.5-20.7, q 0.005), GNG038 +15.5 (q 0.005), GNG019, GNG175, GNG479 smaller; all MN9 effects positive (disinhibition in the model; uncalibrated). Limits: unpaired test although seeds are shared (conservative); candidates come from select + activity ranking, not path strength.
- Simulator speed-up (parallel agent, merged): verified on merged main: gate 251 passed, Brian2 parity 2 passed, Shiu golden identical (MN9 66.5 +/- 4.1 Hz) with 30 x 1 s runs in ~20 s instead of ~57 s. Open: CUDA untested (compiled float32 may differ at rounding level there); dynamo recompile limit of 8 per process silently falls back to eager.

## 2026-09-29 — Published; M8 BANC done

- GitHub: https://github.com/moiz-lakkadkutta/flyconn (public; CI green on Linux/macOS x Python 3.11/3.12). Docs: https://moiz-lakkadkutta.github.io/flyconn/. Release v0.1.0 created with wheel and sdist attached; `release.yml` publishes to PyPI by trusted publishing. **PyPI upload pending**: the owner must register the pending publisher on pypi.org (project `flyconn`, owner `moiz-lakkadkutta`, repo `flyconn`, workflow `release.yml`, environment `pypi`), then re-run the failed `publish-pypi` job of the v0.1.0 release run.
- M8: BANC v888 converter and shared FlyWire-or-MANC partner vocabulary; golden `tests/golden/test_banc.py` (counts; W3 MaleCNS vs BANC for DNp01, PFL3, EPG). Results in GOLDEN_RESULTS 6d. Key finding: EPG's "beyond range" verdict against FlyWire drops to "within range" against BANC, so it is not a sex effect.
- Local note: `scripts/check.sh` uses `uv run`, which re-syncs the default environment and drops the `brian` group, so the Brian2 parity test is skipped locally unless run with `uv run --group brian pytest -m brian`; the heavy CI workflow runs it.

## 2026-09-27 — Final verification on main

`FLYCONN_CACHE=$PWD/.cache/flyconn uv run pytest -m "golden or brian"`: 33 passed in 11 min 28 s on the M4 Pro (MaleCNS reconverted under converter version 2 incl. tbar aggregation in 43 s; Shiu 100/200/10 Hz golden 57/56/47 s; W2 277 s; W3 3 s per type; MaleCNS calibration protocol 120 s). Unit gate: 177 passed. Peak RSS reported inside that single long pytest process reached 10.9 GB because simulations and conversions share the process; the MaleCNS conversion alone peaks at 5.7 GB.

## 2026-09-27 — M7 access done (exploratory; branch m7-access, merged)

- `flyconn data pull flylight_lines@meissner2025`: 4,433 lines; 2,667 adult lines with cell-type annotations; EM body ids parsed for 320 lines (323 non-empty cells; 3 contain non-numeric text, kept raw). `LineCatalog.lines_for_type("DNp01")` -> SS02299 (quality 1, specific), SS00727 (quality 2).
- NeuronBridge off-target candidates for SS02299 (10 of its images): 6,073 scored candidate EM bodies across datasets, cached under `$FLYCONN_CACHE/neuronbridge/`. Marked `network`; not part of CI.
- Not built: VFB and FlyBase adapters; the NeuronBridge curated Confident/Probable/Candidate matches (only behind an authenticated API as of Phase 0).
- Unit: 176 offline; golden: 34 (+1 network).

Project status after M7: all planned milestones M0–M7 delivered; see PLAN.md status table and the "What is not done" list there.

## 2026-09-27 — M6 compare done (branch m6-compare, merged)

- `match_types(malecns@1.0, flywire@783)`: 6,836 MaleCNS types mapped via the published `fafb_783_cell_type` column (comma lists split).
- `compare_type` (output partner-type profiles, min_weight 5, 500 permutations, ~3 s per type after the ~10 s matrix builds): PFL3 cross-similarity 0.929 vs within-brain L/R 0.988/0.981, statistic 0.056, p 0.002 -> "detectable but within Schlegel's between-brain range"; PAM08 0.931 / 0.986 / 0.986, statistic 0.055 -> same grade; EPG 0.795 / 1.000 / 0.969, statistic 0.189 -> "beyond the between-brain range" (largest partner shifts: Delta7 0.19 vs 0.06, EL 0.09 vs 0.17, ExR6 0.10 vs 0.17); DNp01 (n = 2 per dataset): 58 % of male output goes to VNC neurons without a FlyWire counterpart (excluded and reported), p 0.52.
- Interpretation guard: verdicts are graded against Schlegel et al. 2024's 0.045 +/- 0.096 between-female-brain effect size, and small-n and unmatched-partner caveats are attached; an EPG-sized difference may still reflect type splitting/merging between datasets rather than sex.
- Unit: 171 offline; golden: 31.

Deferred: input-direction and type-pair batch reports; BANC/hemibrain converters (registry entries exist); NBLAST/morphology-based matching (would need navis, GPL extra).

Next: M7 access (exploratory).

## 2026-09-27 — M5 experiments + report done (branch m5-experiments, merged)

- `flyconn run examples/specs/w2_malecns_lb3_silence_gng232.yaml --out DIR` runs W2 from one YAML: MaleCNS v1.0, 78 LB3 GRNs at 100 Hz, silence GNG232, readouts MN9 / descending / motor, 20 trials x 0.5 s, controls 2 rewired + 2 sign-shuffled connectomes + unstimulated baseline; 283 s on CPU float32 (7 simulated conditions). Report is self-contained HTML with model-prediction and UNCALIBRATED banners, effect table and figures, provenance, citations.
- Numbers (model predictions, uncalibrated): MN9 44.9 Hz stimulated vs 23.1 Hz with GNG232 silenced (difference −21.8 Hz, Cohen's d −3.9, q = 9e-8); descending group 3.36 → 2.65 Hz (d −1.2); motor 7.56 → 4.91 Hz (d −1.1). Degree-preserving rewiring abolishes the MN9 response (0.0 Hz). Sign shuffling drives the whole network into runaway firing (59M and 40M spikes, 96k / 68k active neurons vs 9,367) — with ~65 % excitatory neurons, shuffling signs breaks E/I balance, so this control mostly tests "are the inhibitory neurons where they are for a reason"; documented in caveats.
- Unit: 165 tests offline; golden: 26.

Deferred: multi-experiment sweeps (rates, seeds across YAML lists), FlyWire-side readouts by annotation (the Shiu store carries no cell types; use flywire@630 ids), report PDF export.

Next: M6 compare (male vs female per cell type with L/R null).

## 2026-09-27 — M4 sim done (branch m4-sim, merged)

Validation ladder (all run on this machine, M4 Pro):
- Rung 1: float64 CPU engine == Brian2 2.10.1 spike for spike on 60- and 200-neuron random nets with fixed input trains (`pytest -m brian`, 33 s).
- Rung 2: Shiu golden on FlyWire v630, 30 trials x 1 s, CPU float32: MN9 66.5 ± 4.1 Hz at 100 Hz sugar (published 65.7/67.0), 94.5 Hz at 200 Hz (93.2), 0 Hz at 10 Hz; active neurons 416/444/39 vs 404–410/455/45. ~70 s per 30-trial batch.
- Rung 3: `benchmarks/sim_throughput.json`: CPU 2.2 s per biological second at 30 batched trials (15 s single trial), MPS 2.7 s (float32 spike counts identical to CPU on the full network for 100 ms). The per-tick Python loop dominates; MPS gives no gain yet.
- MaleCNS re-calibration protocol (`calibrate_w_syn`, Shiu's 80 %-of-max rule) run with 78 LB3 GRNs -> MN9 over w_syn in {0.1, 0.2, 0.275, 0.4, 0.6} mV: readout at 100/200 Hz = 0/0.6, 31/55, 43/76, 66/103, 60/122 Hz; no grid point reaches 0.8 (best 0.4 mV at 0.63) -> **unresolved; MaleCNS simulations stay labelled uncalibrated** (`benchmarks/malecns_calibration.json`).

Design notes: event-driven delivery via CSR gather + `index_add_` (single code path for CPU/MPS/CUDA); per-trial Poisson draws precomputed from `SeedSequence(seed).spawn` so batched and single runs agree; externally driven neurons get refractory 0 as in the reference code; kicks and synaptic input are dropped during refractoriness (Brian2 `unless refractory` semantics as transcribed by the MLX port).

Known limits: spike-time recording is CPU-side per tick (slow for dense activity); no CUDA machine was available to run rung 3 on GPU; throughput could improve ~5–10x by moving the tick loop into TorchScript/compiled kernels (not done).

Next: M5 experiments + report (YAML spec -> runner with controls by default -> Parquet + HTML report; W2).

## 2026-09-26/27 — M3 uncertainty done (branch m3-uncertainty, merged)

What works (golden, real data):
- W1 stability, FlyWire (Shiu v630): 50 paths over thresholds 5/10/20 at ≥1 % per-hop fraction, mean threshold presence 0.81, sign stability 1.0 (Shiu signs are certain by construction), 0.5 s.
- W1 stability, MaleCNS (confidence-only NT model before the tbar aggregation): 74 paths, mean sign stability 0.89, threshold presence 0.77; example prints type-level paths such as LB3c → GNG232 → DNge080 → MN9 (net excitatory) and LB3c → GNG132 → GNG130 → MN9 (net inhibitory).
- W4 v630→v783 for the 24 sugar-circuit neurons: 2 ids unmatched (incl. ipsilateral MN9), 21 attribute changes (sugar GRNs gained cell type `LB3` in v783), 55 edges added / 179 removed / 3 changed, 0.8 s.
- MaleCNS `--level nt-probs` (2.65 GB tbar file, SHA-256 pinned): per-body mean probabilities for 165,665 neurons (842 fall back to the confidence model, 193 unknown); argmax of the means agrees with the release consensus label for 96.2 % of neurons. LB3→MN9 sign stability with real probabilities: mean 0.83 (vs 0.89 confidence-only), best paths 0.90–0.94.

Deferred: statistical tests around whole-pathway counts vs nulls are available via `null_distribution` but not yet wired into a report (M5).

Next: M4 sim.

## 2026-09-26 — M2 graph core done (branch m2-graph, merged)

What works:
- Signed sparse matrices with four sign policies; aggregation; reachability-pruned 1–3 hop path enumeration; native effective connectivity that matches `connectome_interpreter.compress_paths_signed` (excitatory minus inhibitory) to 1e-6 on a random graph.
- W1 single-run acceptance (golden): FlyWire (Shiu v630 export) 21 sugar GRNs → 2 MN9: 31 three-hop paths (29 net-excitatory, 2 net-inhibitory) at min_weight 5 and ≥1 % per-hop input fraction, 0.1 s. MaleCNS 78 LB3 GRNs → 2 MN9: 74 three-hop paths (44 / 30), 0.1 s. No direct or 2-hop paths survive the 1 % per-hop filter; with no fraction filter there are 10 two-hop paths in FlyWire.
- Shiu v630 converter reproduces 127,400 neurons / 14,687,178 edges / 52,793,639 synapses.

Honest discrepancies:
- JO-CE→aBN1 and JO-F→aBN1 from the repo notebook ID lists on the repo's own v630 parquet give 77 and 69 synapses, not the paper's 103 and 78. Pinned as regression values; cause UNVERIFIED (different JON list or export in the paper).
- "Sugar GRN" could not be selected by cell type: until flywire_annotations v3.2.0, v783 typed both sugar and water labellar GRNs as `LB3` (MaleCNS: `LB3a–d`). v3.2.0 gives a modality per cell (`cell_sub_class`). FlyWire W1 uses the Shiu ID list; MaleCNS W1 uses the LB3 group, documented as sugar+water.

Deferred to M3+: threshold sweeps / NT sampling around these paths (M3), type-level path aggregation (fold into W1 report in M3).

Next: M3 uncertainty (NT sampling incl. MaleCNS `--level nt-probs`, threshold sweeps, degree-preserving and sign-shuffle nulls, version diff v630↔v783, stability wrapper; W1 + W4 end-to-end).

## 2026-09-26 — M1 data layer done (branch m1-data, merged)

What works:
- `flyconn data pull malecns@1.0 --level weights` and `flywire@{630,783}`: download (resumable, SHA-256/MD5 verified), convert to harmonized Parquet, query offline via `Store` (DuckDB). Golden Tier 0 tests pass: MaleCNS 166,700 neurons, 151,856,684 raw edges, 311,833,243 PSDs, 25,582,938 neuron→neuron edges; FlyWire v783 139,255 / 2,700,513; v630 127,978 / 2,613,129.
- MaleCNS conversion: 26 s, 5.7 GB peak RSS (memory-mapped record-batch streaming; the 16 GB target holds with margin).
- Registry also lists hemibrain@1.2.1, manc@1.2.1, banc@888 and shiu@630 with pinned checksums; their converters are deferred (BANC/hemibrain/MANC to M6, Shiu to M4) and `pull` raises NotImplementedError for them.

What doesn't / deferred:
- MaleCNS NT probabilities (`--level nt-probs`, ADR-0008) not yet implemented: neurons carry consensus label + confidence only.
- FlyWire per-neuron NT probabilities are Codex `*_avg` means (6 classes); histamine/tyramine columns null.
- No MaleCNS ROI edge table (flat weights have no ROI); needs syn-partners (opt-in) or neuPrint.
- Raw files for this machine were hard-linked from `.cache/data/` into `.cache/flyconn/raw/` (set `FLYCONN_CACHE=$PWD/.cache/flyconn`).

Learned / plan changes:
- Codex `connections.csv` per-neuropil rows must be summed per pair before thresholding; the converter does this and keeps the per-neuropil table separately.
- pandas-stubs under pyright strict need `cast("pd.Series", df[col])` for column access; keep helpers for this.

Next: M2 graph (signed sparse matrices, aggregation, 1–3 hop paths, connectome_interpreter adapter).

## 2026-09-26 — Phase 0 complete; waiting for go-ahead

Deliverables (all committed on `main`):
- `docs/LANDSCAPE.md` — tools, verdicts, gaps; substrate facts (MPS sparse status, Brian2).
- `docs/DATA_SOURCES.md` — per-dataset access, files, SHA-256, schema, licence, citations; harmonized-schema alignment table.
- `docs/GOLDEN_RESULTS.md` — Tier 0 counts (re-verified in-session), Lin24 graph stats, Shiu24 LIF parameters and outputs, Schlegel24 variability, CI25 targets, known inconsistencies.
- `docs/PLAN.md` — corrections to the brief, module decisions, schema seed, memory budget, milestones M0–M7, risks, open questions.
- ADRs 0001–0008 (all "Proposed"): data layer greenfield; wrap connectome_interpreter; don't depend on cocoa; own PyTorch sim engine; keep name `flyconn`; Apache-2.0 licence (needs owner confirmation); sign policy; MaleCNS NT uncertainty.
- Raw notes in `docs/research/` (six files). Pinned downloads in `.cache/data/` (~4 GB incl. MaleCNS weights and FlyWire 630/783 Codex CSVs; gitignored).
- Repo `CLAUDE.md`.

Process notes:
- Six parallel research agents exhausted the account session limit; four were cut off. Retries reused on-disk artifacts. Rule going forward: ≤3 parallel agents, incremental output files.
- Firecrawl credits ran out early; agents fell back to curl/GitHub API/Europe PMC.
- Research venv (not part of the repo): scratchpad `research-venv` with pyarrow/pandas/duckdb/torch.

Next (after go-ahead): M0 scaffold on branch `m0-scaffold`, then M1 data. First M1 target: MaleCNS v1.0 + FlyWire v630/v783 registry entries reproducing GOLDEN_RESULTS §1.1–1.3.

## 2026-09-26 — Phase 0 started

- Repo initialised (`git init`, main branch). No product code yet, per brief.
- Dev machine: MacBook Pro, Apple M4 Pro, 48 GB RAM, Python 3.13.7, uv 0.11.7. Target remains 16 GB laptops.
