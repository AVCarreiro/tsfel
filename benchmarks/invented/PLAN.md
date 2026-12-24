# Plan: let AI invent features

Written on 24 December 2026, before any candidate was scored. An AI (Claude) writes the candidate formulas. This is an
experiment. Nothing here changes the library.

**Question.** Can features that a person can explain in a sentence close the gap between TSFEL and MiniRocket? On the 112
UCR datasets it is 86.2% against 87.2%.

**Baseline.** `TSFEL raw+diff+shape`, then `DropCorrelated`, then 300 extremely randomised trees, exactly as in
`benchmarks/ucr.py`. The new set is the same pipeline with the new features added. MiniRocket keeps its ridge classifier.

**What was already seen.** All 112 UCR datasets, the UEA datasets, UCI HAR, WISDM, WISDM2, USC-HAD and DSADS were used
in this project, and the original regression versions of FloodModeling1-3 and Covid3Month too.

## Stages

1. **Invent, on 56 UCR datasets** (the development half in earlier work: `default_rng(0).permutation` of the sorted
   names, the first 56). Search runs use 3 random splits with at most 600 training and 1,000 test windows. Each formula is
   added to the baseline alone, then the best are combined by forward selection. A second generation varies and combines
   what worked. Any number of tries is allowed here, and the number of formulas tried is reported.
2. **Gate, on the other 56 UCR datasets**, used once, with the 10 full splits. A formula is removed if leaving
   it out does not lower mean accuracy. No formula is added or changed after this.
   *Clarified after the first gate results and before the final test:* six of the nine formulas could be left out one at a
   time without a loss, but they may replace each other. So they are removed one after another, least useful first, and
   each is kept if the mean accuracy falls without it.
3. **Final test, once, on untouched datasets**, after the code of the final set is pushed.

**Limits.** At most 12 formulas and 150 values per signal. Each formula needs one sentence, without
a formula in it, that says what it measures. A formula that cannot get one is rejected, whatever its accuracy.

## Final test

- 26 datasets that the "bake off redux" study (Middlehurst et al., 2024) added to the UCR archive, in equal-length form
  without missing values: its 30 minus FloodModeling1-3 and Covid3Month.
- 8 single-channel datasets of the MONSTER collection: AudioMNIST-DS, CornellWhaleChallenge, FruitFlies, InsectSound,
  LakeIce, Pedestrian, Traffic, WhaleSounds. Each is sampled to 4,000 windows (seed 0), half for training. MosquitoSound,
  TimeSen2Crop and full-rate AudioMNIST are left out for their size.
- 10 splits as in `ucr.py`. For MONSTER all ten are random. If a dataset cannot be loaded it is reported and left out.
  Until this test, only shapes, classes and missing values are looked at.

**Primary result.** New set minus baseline, mean accuracy over these datasets, two-sided Wilcoxon test. Success is a
positive mean difference with p < 0.05.

**Secondary results.** New set minus MiniRocket, with a 95% bootstrap interval: "beats" if the interval is above 0,
"closes the gap" if it includes 0 and the new set is closer than the baseline, otherwise "does not close the gap".
Several datasets are related (three Wiimote axes, three GestureMidAir, two GesturePebble, three DodgerLoop, two
Aconity printers, three Asphalt), so both comparisons are also given with one average per family.

A result of no gain is a valid result and will be reported as such.
