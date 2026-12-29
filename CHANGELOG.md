# Changelog

All notable changes. Format: Keep a Changelog; versions follow SemVer once 0.1.0 ships.

## [Unreleased]

### Changed
- Docs, examples and the MaleCNS calibration label no longer call LB3c + LB3d "sugar-like" or "sugar-only". By flywire_annotations v3.2.0 (Tastekin et al. 2026) the 49 cells are a **mixed** set: 23 LB3c (sugar) and 26 LB3d (high-salt/heavy-metal). Shiu et al.'s "sugar" and "water" id lists are mixed too. No number changes; the calibrated 0.188 mV stays and is now labelled as calibrated on a mixed stimulus.
- Opening a dataset that was never downloaded (`Store.open`) says so and names the `flyconn data pull` command that downloads it.

### Fixed
- A NeuronBridge cache file that was cut off (for example by an interrupted download) is fetched again instead of breaking every later call; cache files are now written next to their final name and renamed when complete.
- `flyconn run` with a missing or unusable spec file prints one line with the file name and the reason, and exits with code 1, instead of a traceback.
- `flyconn classify run` answers a wrong `--ids` or `--groups` file (with the line number for `--ids`) and an unknown or not downloaded dataset with one plain line and exit code 1, instead of a traceback. All inputs are checked before the atlas is built.
- `off_target_bodies` (`cached_off_target_count`) counts each EM body once; a body listed both with and without a neuron type was counted twice.
- An experiment spec whose `duration_ms`, `rate_hz` or `params.w_syn_mv` is infinite, not a number or out of range is refused when it is loaded, with a message that names the value.
- `flyconn classify run --groups` refuses an id written as a JSON decimal number (`7.5`, `7.0`, `1e3`) or as `true`/`false`, and names the file, the label and the value. Before, it silently used another neuron (`7.5` became 7, `true` became 1).
- `flyconn classify run` checks before the long run that the inputs fit the datasets: ids or a `--type` that the query dataset does not have, a neuron in two groups, and groups without a single reference neuron each give one plain line and exit code 1. Groups with only some unknown ids still run with the warning.

## [0.5.2] - 2026-12-23

**Behaviour change:** p-values against null connectomes are larger (ADR-0013), and specs with unknown keys no longer run.

### Fixed
- **Misspelled spec keys are refused.** `select: {celltype: MN9}` was silently read as "every neuron". Unknown keys now raise `ValueError` at every level of an experiment spec, and so does a `select` with no criterion (e.g. a blank `cell_type:`).
- **Null-connectome comparisons count connectomes, not trials** (ADR-0013). `stimulated_vs_degree_preserving_rewire` and `stimulated_vs_sign_shuffle` pooled the trials of all null connectomes, so p shrank with the trial count. p is now the rank of the real connectome among the null ones, with floor 2 / (R + 1): 0.33 at the default of 5. New columns `unit` and `p_floor` in `readouts.parquet`; these rows have their own Benjamini-Hochberg family and no Cohen's d. The report says when they cannot reach significance. Sweep and robustness tables are unchanged. No published number changes (GOLDEN_RESULTS 6l), but reports generated with 0.5.1 or earlier contain the old p-values.
- **An interrupted `pull` no longer leaves a store that counts as up to date.** `provenance.json` is removed before converting and written last, and a store built from a file whose pinned checksum has since changed is rebuilt.
- **`compare_type` no longer reports "no evidence of difference" when nothing was compared.** With no matched partner on one side (e.g. an empty cross-reference column) the verdict is "not comparable" and the statistic and p-value are NaN.
- **Path searches that stop at the limit say so.** `find_paths` warns when it reaches `max_paths` (default 1,000,000). `path_stability` records `truncated_thresholds` and takes `max_paths`. Pathway-ranked sweeps record `paths_truncated`, and their report says the ranking is incomplete.

## [0.5.1] - 2026-12-18

### Fixed
- **BANC v888 metadata re-pinned.** Upstream replaced `banc_888_meta.feather` in place on 2026-11-11, so `flyconn data pull banc@888` failed with `ChecksumMismatchError` (weekly heavy validation red since 2026-11-16). New pin: 57,550,730 bytes, sha256 `60a7c225...ad6265f`. Superseded pin (2026-08-21 version): 57,503,026 bytes, sha256 `86ccf5df...f3780098`, recorded in the registry note.
- What changed upstream: same 188,508 rows, ids and columns. `side` was filled in for 14,901 neurons and one `hemilineage` changed (`putative_primary` -> `LB7__prim`). The edge list is unchanged.
- Effect on the flyconn store: edges identical. 13,617 stored neurons that had no `side` now have one (every BANC neuron now has a side: 74,554 left, 81,304 right), plus the one hemilineage relabel. Anything selecting BANC neurons by `side` can now include neurons it skipped before. BANC golden tests (test_banc, test_classify, test_w5_lines) pass unchanged; classification metrics are identical (BANC group top-1 0.657).
- Existing caches update themselves: the next `flyconn data pull banc@888` sees the old file fail the new checksum, re-downloads it and rebuilds the store.

## [0.5.0] - 2026-10-27

Milestone M14. **Behaviour change:** robustness screens default to paired statistics, an activity-matched null and an automatic negative control (ADR-0012); their numbers are not comparable with 0.4.0.

### M14 scientific hardening
- **Behaviour change for robustness specs** (ADR-0012). Defaults change to:
  - paired statistics;
  - an activity-matched random-null pool;
  - one automatic negative control;
  - degenerate nulls scored `uninformative`;
  - null seeds keyed by bin.

  Output directories from 0.4.0 do not resume. Plain experiments and sweeps are unchanged.
- `report.statistics: paired | unpaired` (`flyconn.experiments.stats.compare_paired`): per-trial differences against the stimulated run (trial k shares Poisson seed stream k), trial-bootstrap 95 % CI, Wilcoxon signed-rank p. Valid only with a sweep; the default when a `robustness:` block is present.
- `random_null: {pool: active | all}`: sets are drawn from neurons that fire in the reference stimulated run (default) or from all neurons of the super_class (M13).
- The random-null axis scores `uninformative` when at least half its sets have effect 0. The tier counts it as neither a pass nor a fail. New `uninformative_axes` column in hits and `handoff.csv`.
- `robustness.negative_controls: N` (default 1): adds the most active groups with no neuron on a stimulus -> primary-readout path within `max_hops` at min_weight 1. Every control is reported in `controls.parquet` and the report, with `informative` = fires under the stimulus. Sweep rows gain `stimulated_rate_hz`.
- Null-set seeds use `crc32(key)`, so adding a candidate no longer reshuffles other bins. The plan hash includes the main store's fingerprint (ref, level, input checksums). The replicate variant checks its own (`store_fingerprint.txt`), so pulling the replicate later resumes. Both are recorded as `robustness.store_fingerprints`.
- Paired sweeps record `q_floor` (the smallest attainable BH q, rows x 2^(1-trials)) and warn when it reaches alpha.
- `flyconn.graph.paths.nodes_on_paths`: neurons within `max_hops` of both ends, by reachability. The off-route control uses it, so it never depends on truncated path enumeration.
- Unknown keys under `report:` and `random_null:` are refused (a typo could silently select different statistics or a different null pool).
- New example `examples/specs/w2_robust_pathway_mn9_sugar.yaml` (LB3c + LB3d only, the MaleCNS calibration stimulus). `w2_robust_pathway_mn9.yaml` gains `negative_controls: 1`. Golden results in GOLDEN_RESULTS 6k.
- Heavy validation gains a fourth job, `robust-sugar`, for the sugar-only robustness golden test. Both robustness golden tests pull MaleCNS `--level nt-probs` and the FlyWire v783 replicate themselves instead of relying on test order.

## [0.4.0] - 2026-10-23

Milestones M11-M13. **Behaviour change:** MaleCNS v1.0 simulations default to the calibrated w_syn (see M11).

### CI
- Heavy validation split into three parallel jobs (`core`, `calibration-shiu-inputs`, `calibration-malecns`); the single job had hit the 240 min limit. First run on main: 53 golden passed, longest job 2 h 07 min. Classify golden tests pull their own datasets.
- Actions moved to Node 24 releases (checkout v5, setup-uv v7, cache v5, upload-artifact v6, download-artifact v7, upload-pages-artifact v5, deploy-pages v5); Linux runners pinned to `ubuntu-24.04` so golden numbers do not move with the `ubuntu-latest` migration.

### M13 robustness-audited screens
- `robustness:` block for `silence_each` specs; `flyconn run SPEC --out DIR` then runs `run_robust_screen` (ADR-0011): a reference sweep plus one sweep per modelling variant (w_syn from the calibration range, sampled NT signs, `network.min_weight` thresholds, a cross-dataset replicate mapped with `match_types`), all silencing the reference candidates; a random-silencing null per size bin and super_class; `extra_candidates` as labelled negative controls. Variant labels holds / weakens / flips; tiers Strong / Conditional / Fragile; the replicate is reported, never graded; no correction across variants. Interrupted runs resume per variant.
- Spec additions: `params: {w_syn_mv}` and `network.sign_seed` (with `sign_policy: sampled`, which now refuses a store without NT probabilities); `run_sweep(candidates=...)` returns the natural selection for selection stability.
- Outputs: evidence-card `report.html`, `handoff.csv` (one row per hit with the best Meissner 2025 split-GAL4 line and match method, suggested test), `hits.parquet`, `null.parquet`, `selection_stability.parquet`, `provenance.json`. `flyconn.access.handoff.attach_lines` looks up lines offline; NeuronBridge counts only when cached.
- Golden run on MaleCNS (`tests/golden/test_robust_screen.py`, GOLDEN_RESULTS 6j): 1,088 s, 12.6 GB peak RSS; one hit, GNG232 -> MN9, Conditional (fails the NT-sign axis, 5/8). Tutorial `docs/tutorials/robust-screens.md`.

### M12 zero-shot classification
- `flyconn.compare.build_atlas` and `classify`: assign reference cell types to unlabelled
  neurons by partner-type profile (out + in synapse fractions in the FlyWire-or-MANC
  vocabulary), per neuron and for the selection as a group. Custom reference groups
  (neuron-id lists) are supported, e.g. FlyWire sugar vs water GRNs (ADR-0010).
- Group calls are calibrated: `type` (P >= 0.8), `ambiguous` (candidates listed) or
  `unknown`. Per-neuron calls are uncalibrated (best label and raw cosine), because
  per-neuron confidence did not transfer between datasets (leave-one-dataset-out ECE
  about 0.24).
- `flyconn classify run` and `flyconn classify bench`.
- Hold-out benchmark (`flyconn.compare.classify_bench`, GOLDEN_RESULTS 6i), 1,500 types per
  query, labels hidden as partner names:
  - group top-1 0.909 for MaleCNS -> FlyWire, 0.657 for BANC -> FlyWire, 0.749 for
    BANC -> MANC;
  - pooled group calibration ECE 0.012; leave-one-dataset-out 0.08-0.13;
  - open-set false accept 0.05 (out of fold).
  MaleCNS accuracy may be optimistic (its cross-references may partly derive from
  connectivity); BANC is the conservative number.
- Shipped calibration `flyconn/compare/calibration/classify_flywire_783.json`.
- `flyconn.provenance.run_environment` (package versions, git SHA).
- `classify` blanks the selection's own cross-reference names as partners by default
  (`mask_self`), as the benchmark does. Queries without cross-references, and
  `partner_names` overrides, are uncalibrated. Results record the query store's
  provenance.

### M11 calibration
- `select_w_syn` and a revised `calibrate_w_syn`: per-trial readouts, bootstrap CIs on the readout ratio, interpolated crossing with a bootstrap interval, status calibrated / ambiguous / unresolved (ADR-0009).
- Positive control on Shiu v630 (`tests/golden/test_shiu_calibration.py`): the onset ratio (50 / 200 Hz) recovers the published w_syn (0.273 mV, CI 0.268-0.279); the literal 80 % rule is unresolved on v630.
- MaleCNS calibration rerun on the sugar-like LB3c+LB3d GRNs: 0.188 mV (CI 0.185-0.192); sensitivity 0.185-0.209 mV (per-neuron sugar call 0.204, probabilistic signs 0.189).
- **Behaviour change:** `LIFNetwork.from_matrix` on MaleCNS v1.0 now defaults to w_syn = 0.188 mV (`flyconn.sim.CALIBRATIONS`, `default_params`) and labels runs "CALIBRATED BY PROTOCOL, not validated against data". Pass `ShiuParams()` for the previous 0.275 mV. MaleCNS simulation numbers change.
- CI: heavy workflow installs the `access` and `interpret` extras (W5 golden tests need openpyxl).

## [0.3.0] - 2026-10-04

### Pathway-ranked silencing screens
- `silence_each` sweeps accept `rank_by: pathway` with `pathway: {readout, max_hops, min_weight, min_edge_fraction}`: candidates are scored by the summed strength of connectome paths from the stimulated neurons to the readout that run through them (`path_strength`, `signed_path_strength`, `n_paths` in `variants.parquet`); `select` becomes optional. Example `examples/specs/w2_sweep_pathway_mn9.yaml`.

### M9 simulator speed-up
- Engine processes ticks in chunks of the 18-tick synaptic delay (one spike search and delivery per chunk), precomputes kicks per chunk from the unchanged RNG stream, and optionally fuses the per-tick update with `torch.compile` (`simulate(..., compile=None|True|False)`; auto above 5e8 neuron-updates; falls back to eager). Results identical to the previous engine spike for spike (new equivalence tests against the old loop; Brian2 parity and Shiu golden unchanged). Benchmark: 6-6.4x faster on CPU, 8-11x on MPS.

### M9 experiment sweeps
- `sweep:` section in experiment YAML: `silence_each` (rank candidate groups by activity in the shared stimulated run, silence the N most active one at a time) and `rate_hz` (readout vs stimulation rate). Shared conditions and controls run once; one `sweep.parquet` with effects, CIs, BH q across the whole sweep; one HTML report with ranked table and bar chart or rate curves. `flyconn run` dispatches sweeps automatically. Example `examples/specs/w2_sweep_silence_gng.yaml`.

### M9 hemibrain + MANC
- `flyconn data pull hemibrain@1.2.1` (21,739 traced neurons, 3,550,403 edges; side and hemilineage from Schlegel 2024 Supplemental file 5; transmitter file labelled UNVERIFIED provenance) and `manc@1.2.1` (23,650 neurons from the sjcabs compiled meta, 5,303,770 neuron edges; `manc_121_cell_type` set so the FlyWire-or-MANC vocabulary works). Checksums pinned; discrepancies vs neuPrint documented in GOLDEN_RESULTS and caveats.

## [0.2.0] - 2026-10-01

### M8 BANC
- `flyconn data pull banc@888 --level weights`: BANC v888 converter (meta feather + edgelist v2, both SHA-256 pinned). Neuron universe proofread or roughly proofread excluding glia, trachea and non-neurons (155,858); 156,311 autapses in the released edge list are dropped and counted; per-neuron totals from the release's `post_count`/`pre_count`; BANC's automatic hemibrain matches (`auto:` prefix) flagged in `hemibrain_121_match_auto`; MaleCNS matches kept as `malecns_09_cell_type` (they refer to v0.9).
- `compare_type(..., partner_vocabulary="fafb_or_manc")` and `partner_labels`: shared FlyWire-or-MANC partner names so MaleCNS and BANC comparisons include nerve-cord partners.

## [0.1.0] - 2026-09-29

First public release: milestones M0-M7 of docs/PLAN.md.

### M7 access (exploratory)
- Registry entry `flylight_lines@meissner2025` (eLife 13:RP98405 Figure 1-source data 1, CC BY 4.0, SHA-256 pinned) and converter to `lines.parquet` (token lists for cell types and EM body ids, raw text kept).
- `LineCatalog`: `lines_for_type` (glob, quality filter, specificity flag), `types_for_line`, `lines_for_body`, citation.
- NeuronBridge (CC BY 4.0): `aggregate_cds_matches` over the published JSON schema; `fetch_line_off_targets` (public S3, cached) returns best-scored candidate EM bodies per dataset for a line. Candidates, not expression calls.
- Golden W5: 4,433 lines / 2,667 adult with types / 320 parsed EM-id rows; DNp01 -> SS02299, SS00727; network test on SS02299.

### M6 compare
- `match_types`: cross-dataset type mapping from the published cross-reference columns (MaleCNS `fafb_783_cell_type` -> FlyWire `cell_type`, comma lists split); 6,836 MaleCNS types map to FlyWire v783.
- `type_profile`: partner-type fraction vectors per type and side; `compare_type`: male-vs-female comparison whose statistic is cross-dataset cosine dissimilarity minus within-brain left/right dissimilarity, with a permutation null (dataset labels shuffled within side), partner-level differences, unmatched-partner reporting and a graded verdict referenced to Schlegel et al. 2024's between-brain effect size.
- Golden W3 on MaleCNS v1.0 vs FlyWire v783 (PFL3, DNp01, EPG, PAM08).

### M5 experiments + report
- YAML experiment spec (`flyconn.experiments.spec`): dataset, network options, background stimulation, perturbation (silence / extra stimulation), readout groups by ids or attribute globs, trials, seed, device, controls (degree-preserving rewiring and sign shuffle, on by default), report options; spec SHA-256 in provenance.
- Runner (`run_experiment`): baseline / stimulated / perturbed conditions plus control connectomes with identical seeds; long-form `counts.parquet`, `readouts.parquet` (difference of means, bootstrap 95 % CI, Mann-Whitney p, Benjamini-Hochberg q, Cohen's d), `conditions.parquet`, `provenance.json`.
- Self-contained HTML report (`flyconn.report.html`): model-prediction and calibration banners, design, effects vs controls with figures, top neurons, provenance, citations.
- `flyconn run exp.yaml --out DIR`.
- Example spec `examples/specs/w2_malecns_lb3_silence_gng232.yaml` and golden W2 run.

### M4 sim
- `ShiuParams` (all constants from Shiu et al. 2024), `LIFNetwork.from_matrix`, batched event-driven `simulate` (CPU float64 reference; float32 CPU/MPS/CUDA), seeded per-trial Poisson drive, explicit input events, silencing, refractory rules of the reference code, spike events and rate tables, provenance labelled "model prediction".
- Validation ladder: rung 1 Brian2 spike-for-spike parity (`pytest -m brian`), rung 2 Shiu golden results (`tests/golden/test_shiu_golden.py`), rung 3 `benchmarks/bench_sim.py`.
- `calibrate_w_syn`: Shiu 80 %-of-maximum re-calibration protocol; MaleCNS run recorded as unresolved (uncalibrated).

### M3 uncertainty
- NT uncertainty models: real per-neuron probabilities where available, confidence-only model otherwise (ADR-0008); seeded sign sampling.
- MaleCNS `--level nt-probs`: streams the 2.65 GB per-presynapse file into per-body mean probabilities and joins them into `neurons` (`nt_source = malecns_v1.0_tbar_mean`).
- Null models: degree-preserving rewiring (out-degree, out-weights and in-degree preserved), sign shuffle; `null_distribution` with empirical z and two-sided p.
- `path_stability`: paths across synapse thresholds with `threshold_presence`, `modal_sign`, `sign_stability`.
- `diff_versions` (W4): neurons added/removed, attribute changes, edge changes for neurons of interest, unmatched-id caveat.
- Golden: W1 stability on FlyWire (Shiu v630) and MaleCNS; W4 v630→v783 drift for the sugar circuit; examples `examples/w1_pathways.py`, `examples/w4_version_drift.py`.

### M2 graph
- `ConnectivityMatrix` (pre-in-rows CSR) from a `Store` or frames; `SignPolicy` argmax / probabilistic / sampled / unsigned with per-transmitter overrides (ADR-0007); input-normalised weights using fragment-inclusive totals.
- `aggregate` / `aggregate_edges` by any label column; `find_paths` (1..k hops, reachability-pruned, per-hop fraction and strength filters, signs and strengths per path); native `effective_connectivity` and `effective_by_hops`.
- Optional `flyconn[interpret]` adapter to `connectome_interpreter` (pinned git SHA) with a parity test against the native implementation.
- Shiu et al. 2024 v630 model-input converter (`shiu@630`), unthresholded edges with pre-baked signs.
- W1 golden run: sugar GRN -> MN9 paths on FlyWire (Shiu export) and MaleCNS in 0.1 s each.

### M1 data
- Dataset registry (YAML, pinned URLs/sizes/SHA-256): malecns@1.0, flywire@630, flywire@783, shiu@630, hemibrain@1.2.1, manc@1.2.1, banc@888.
- Resumable, checksummed downloads (`flyconn.data.download`).
- Harmonized schema (SJCABS/BANC vocabulary) with NT, super_class and side normalisers.
- Converters: MaleCNS v1.0 (streamed 152M-edge weights, per-neuron totals incl. fragments), FlyWire Codex 630/783 (pair-aggregated edges + per-neuropil table).
- DuckDB `Store` with `neurons()`, `edges()`, `query()`, `citations()`.
- `flyconn data list|info|pull`.
- Golden Tier 0 tests reproduce the published counts (`pytest -m golden`).

### M0 scaffold
- Project skeleton: `uv`, `ruff`, `pyright` (strict), `pytest` + `hypothesis`, CI, mkdocs.
- `flyconn.testing.synthetic_connectome` deterministic fixture generator.
- `flyconn --version` CLI entry point.
