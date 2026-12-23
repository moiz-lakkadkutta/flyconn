# Playtest: Drosophila lab head, laptop 1280x800, 2026-12-23

Story and all 12 versions of idea 1 played by clicking (twice), then ideas 2-5 by clicking. In the expert version, finding 1 was started
by clicking; the six findings, 24 lab checks and CSV were then driven by script through the page's own controls. No new simulations.

## Wrong numbers

None. My own code compared 1,524 on-screen values (counts, before/after, change, range, result, averages, ceiling) and 438 CSV rows with
`data/runs.jsonl`: 0 mismatches. This checks page against saved runs, not the runs themselves.

## Unsupported statements

1. **"With those signs right the mouth is quieter, so changes are harder to see"** (mouth-feeding group, expert). The saved data argue
   against this as a sufficient cause. Mean "on" signal: 24.1 Hz unchecked, 17.1 with this group fixed. But the next-to-sensors group is
   also quieter (20.8) and agrees as much or more for all six; "rest" is quietest (13.4) and agrees most or ties for five of six.
   The explanation was made after seeing the result; the spec says so, the page does not.
   Suggested: "With this group at the best guess, the average mouth signal is lower and fewer brains agree for five of six findings. We do not know why."
2. **"Best check here: ..." without a chance warning when the gain is 3 or more** (DNge080, DNge059, DNge031). It is the best of four
   checks on the same 12 brains. Paired exact sign tests: DNge080 5 to 9 (+4/-0) p = 0.125; DNge059 4 to 8 (+5/-1) p = 0.22;
   DNge031 5 to 8 (+3/-0) p = 0.25. None is distinguishable from chance, before correcting for four tries. "The lead" is also measured
   against no check, not the runner-up: for DNge059 it is 8 against 7. The cutoff of 3 is not justified anywhere.
   Suggested: always "Highest count here: ... (8 of 12, next best 7). With 12 brains this could be chance."
3. **"The mouth stays still, so this brain cannot test it"** for DNge031, whose predicted effect is a rise. A silent mouth can show a rise:
   in brain 8, DNge051 silencing gives +2.2 Hz (range 1.3 to 3.2). Suggested for rises: "The mouth is almost silent and no clear rise appears."

## Overclaims

- Newcomer: "getting those cells right makes the idea look weaker"; expert: "with those signs right". Checking means *set to the best guess*,
  which may be wrong. The definition is only in the expert small print; newcomers never see it.
  Suggested: "Surprise: if the best guess is right for those cells, the idea looks weaker."
- Newcomer, idea 5 (4 of 12): "This idea fails in most versions." It is 7 no clear effect, 1 silent, 0 opposite.
  Suggested: "Most versions show no clear effect."
- "You can check one group of cells in the lab": no lab result is used. Suggested: "Suppose a lab confirmed the best guess for one group."
- "Every uncertain cell picks a side": 193 cells stay without a sign in every brain (`signs.json`). The spec also says about 1,900 cells
  under 5% doubt change; the expert text "draws every sign" covers that, the story does not.

## Bugs (each seen twice)

1. Newcomer version 9, idea 1: text says "The mouth reaches less far", but the mouth tip sits exactly on the "before" line. 59 and 53 Hz
   are both above the 37 Hz drawing cap (mouth 56px, line at 128+56). The note "drawn longer when the computer pushes it harder" is then false.
2. Minor: a tap in the first 350 ms after load is ignored (`tapped=0` in `tap()`).
3. "Download all results" omits DNge062 and DNge051, although both were simulated and are in `runs.jsonl` (read from code and CSV).

## Disclosure

- **MN9: not disclosed.** The page says it "reads the 2 mouth motor neurons". The store lists the left as "Roughly traced" with 6,012 input
  synapses from neurons, the right as "RT Hard to trace" with 556. The signal is their plain mean, and per-neuron rates were not saved, so
  I cannot say how much the right one contributes. The mouth-feeding group is chosen from their summed inputs, so mostly from the left.
  Suggested: "The right MN9 is poorly traced (556 input synapses against 6,012), so the average mostly reflects the left cell's inputs."
- **Story brains: not cherry-picked, but not stated.** They are the best guess and the first seed (2000), with GNG232 first in the relay list.
  3 of 12 brains fail to agree for GNG232, so opening on a failure is untypical. Add: "Version 1 is simply the first one we made."
- **All 12 seeds are shown, none dropped.** Seeds 2000-2007 were already used in GOLDEN_RESULTS 6k, so two findings' results for those
  eight were known when the rule was written. The page does not say so.
- **Rule** ("agrees" = same direction, 95% range excludes zero) is stated under the table and in the spec as fixed beforehand. It ignores
  size: +1.5 Hz counts as agreeing with +14.7 Hz (DNge031, brain 3). "Mouth stays still" (<1 Hz) only relabels; it changes no agree count.
- **Post-hoc groups** are disclosed on the page. Git supports "chosen by rule before they were simulated": rule committed 12:33, results 12:45.
- **Counts as probability:** never. Both versions deny it.
- Not on the page: the transmitter odds may be poorly calibrated (it is in the spec), and w_syn 0.188 mV is calibrated by protocol, not validated.
- Lab-head view: 9 to 16 of 49 sugar sensors brake in every draw (brain 1: 14). I would expect these to be cholinergic, so many
  draws look implausible to me. This is domain judgement, not something I checked here.

## Could I repeat it on my own cell type?

No. There is no input for it, and `RELAYS`, `SUGAR` and MN9 are fixed in `simulate.py`. Editing `RELAYS` and rerunning silently does nothing
unless `runs.jsonl` is moved, because finished brains are keyed only by seed and group (README mentions moving it for a full rerun only).
The CSV has seeds but no dataset version, flyconn version, w_syn, stimulus, trial seed, rule or group members. The spec promises a flyconn spec
per brain; the page has none, nor a link to the repository its command needs.

## Checked out

Sign draws for all 12 seeds regenerated from the store and matched `signs.json`; both 20-type groups, their sizes (51, 40) and the
2,486 / 1,051 synapse counts reproduced. Left-out findings, "catch-all group always best or tied" and every other story sentence match the data.
No console errors.

## Not tested

The simulations themselves, the bootstrap ranges, phone sizes, keyboard, screen reader, idea 6 in the simple version.
