# Brain Multiverse: design (one page)

**Hook.** "Nobody knows this brain's exact signs. Here are 12 it could be."

**Why it is true.** The wiring is measured. Whether each neuron excites or brakes is predicted from
images, with a probability. Drawing every neuron's sign from those probabilities changes about
14,000 of 166,700 signs per draw (MaleCNS v1.0). Each draw is one *possible sign map*.

**What the player does**

1. Pick a finding from the best-guess brain, e.g. "switch off GNG232 and the mouth signal falls".
2. Bet: in how many of 12 possible brains does it survive?
3. Flip the brains over. Each shows its mouth signal before and after, and which signs changed.
4. Pick one group of neurons to check in the lab: sugar sensors, the 8 relay types, or everyone
   else. The same 12 brains are dealt again with that group fixed at the best guess.

**What a second go teaches.** Findings differ in how fragile they are. Checking a different group
rescues a different number of brains, so the player learns *which* unknown matters, not only that
something is unknown. No button repeats a result.

**What a professional keeps.** A survival card: the finding, survival with every sign uncertain,
survival after fixing each group, the seeds, the pass rule, and a flyconn spec that rebuilds any
of the 12 brains (`sign_policy: sampled`, `sign_seed: 2000`-`2011`).

**Model setup.** Same as `w2_robust_pathway_mn9_sugar.yaml` (GOLDEN_RESULTS 6k): 49 LB3c + LB3d
neurons at 100 Hz, w_syn 0.188 mV, 10 trials x 300 ms, seed 0, readout MN9. Sign seeds 2000-2007
are the ones 6k used, so the first eight brains must reproduce 6k's 5/8 (GNG232) and 2/8 (DNge080).

**Pass rule, fixed before simulating.** flyconn's `variant_label`: the paired difference has the
same direction as in the best-guess brain and its trial-bootstrap 95 % interval excludes 0.
A finding is offered only if it holds that way in the best-guess brain.

**What could mislead**

- Samples are possible sign maps, not flies. 5 of 12 is not "42 % of flies" or a probability that
  the finding is true.
- Every neuron is drawn on its own, so left and right twins can disagree. Real errors probably
  come per cell type. That makes this a harsh test for groups and a mild one for a single type.
- Classifier probabilities are not known to be well calibrated for every type.
- "Fixing" a group assumes the best guess for it is right. A lab check could show the opposite.
- The 8 relay types are the hand-picked ones from flyconn-play.
- Everything is a model prediction for one stimulus and one readout.

**Round two, revised (written before simulating the new groups).** In the first 49 runs, "everyone else" (about 166,600
neurons) was the best or joint-best group for every finding, and no lab can check it. It stays in the data as a ceiling but is no longer
a choice. Two groups replace it, picked by synapse counts alone: the 20 cell types that receive the most synapses from
the 49 sugar sensors, and the 20 that give the most synapses to MN9 (both without the sugar sensors, the 8 relay types and MN9).
A type may be in both. Both groups are reported whatever they show.

**Design chosen:** A + B (persona test in `2026-12-23-brain-multiverse-persona-test.md`).

**Result of the two new groups (73 brains, printed by `build.py`).** The 20 types that feed MN9 most did not help any finding and lowered
five of six. Explanation found after seeing this: in the best guess that group mostly brakes MN9 (`signs.py` prints the synapse counts), so
restoring it lowers the mean mouth signal and leaves less effect to detect. The page says so when that group is picked.

**Opening for first-time players.** Seven taps tell the story with a cartoon fly; its mouth length follows the simulated MN9 rate (capped at 37 Hz),
and the dashed line is the rate before silencing. The twist is real, not staged: it is the first sign seed (2000), where GNG232 has no
clear effect. The first round asks for a prediction before each version instead of a bet; the dot picture arrives at guess 3, bets and lab checks with idea 2. Plain words and
field words never share a screen: "I know this field" (`index.html#field`) opens the version with names, units and methods.

After three simulated readers stumbled over "guesses", newcomers read "versions of the model": each version sets every uncertain cell one way
or the other. (A few cells with less than 5 % doubt change too; the field view gives the exact rule.)

**After the first full playtest** (`examples/brain-multiverse/playtests/`; two simulated players). The plain version is now two predictions by
hand, all other versions at once, then the finding that holds least often as a deliberate contrast (disclosed on its last screen), then a
conclusion. Six findings and the group checks live in the field version only. Corrections: the explanation above ("restoring it leaves less
effect to detect") is withdrawn, since the group next to the sensors also lowers the signal while findings agree as often or more; the
drawing cap of 37 Hz is gone; the highest group count always carries a chance warning. The spec promised here exists for brains with nothing trusted
(`spec-brain-1.yaml`); brains with a trusted group cannot be written as a flyconn spec.
