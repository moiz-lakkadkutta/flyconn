# ADR-0013: The unit of a null-connectome comparison is the connectome

Status: Accepted for the 0.5.2 proposal (2026-12-23); the owner reviews it with the release.

## Context

Every experiment simulates the stimulated condition on R degree-preserving rewired and R
sign-shuffled connectomes (default 5 each). Up to 0.5.1 `readout_stats` pooled all trials of
all null connectomes into one control group and compared it with the real connectome's trials
(Mann-Whitney). Trials on one connectome share its wiring and differ only in Poisson input, so
this is pseudoreplication: p shrinks with the number of trials even when only two null
connectomes were drawn. The question "is the real wiring unusual among rewired ones?" has R + 1
data points, not R x trials.

These rows also shared one Benjamini-Hochberg family with the trial-level rows
(perturbed vs stimulated, stimulated vs baseline), so their tiny p-values eased the correction
of the other rows.

## Decision

- Each null connectome contributes one number, its trial-mean readout rate.
- p is the two-sided rank p of the real connectome among the null ones,
  `min(1, 2 * (1 + #as extreme) / (R + 1))`. Its floor `2 / (R + 1)` is stored as `p_floor`.
- The 95 % CI resamples connectomes, then trials within them. With one null connectome it is NaN.
- `cohens_d` is NaN for these rows: one observed connectome has no spread.
- `readouts.parquet` gains `unit` (`trial` | `connectome`) and `p_floor`. For connectome rows
  `n_test` is 1 and `n_control` is R.
- Benjamini-Hochberg runs separately within each unit.
- The report says how many null connectomes there were and, when `p_floor >= alpha`, that these
  rows cannot be significant.

## Alternatives considered

- *Mixed model with connectome as a random effect.* Needs distributional assumptions that do not
  hold for silent or runaway networks, and with 2-5 connectomes estimates a variance from
  almost nothing.
- *One-sided p.* Halves the floor, but both directions are of interest (sign shuffling usually
  raises rates).
- *Raise the default to 39+ null connectomes* so that p < 0.05 is reachable. That is about 78
  extra whole-brain runs per experiment, against the laptop budget. Users who need a test can set
  `controls.degree_preserving_rewire: 39` or more.
- *Drop p for these rows.* Loses the valid test for users who do run enough nulls.

## Consequences

- **Behaviour change.** With the default 5 null connectomes the p floor is 0.33, so
  stimulated-vs-null rows are never significant. They are effect descriptions, not tests.
- The q-values of trial rows in plain experiments change slightly, because the family is smaller.
- Sweep tables (`sweep.parquet`) and robustness screens are unaffected: they never pooled null
  connectomes, and their random-null p already ranks sets.
- No published number changes; GOLDEN_RESULTS 6l has the before and after.
