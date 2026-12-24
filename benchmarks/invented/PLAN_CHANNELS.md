# Plan: features for how channels move together

Written on 24 December 2026, before any feature that compares channels was computed. André approved the six ideas.

1. **Shared moves**: how often channels move the same way, move in opposite ways, or one moves while the other stands still.
2. **Passing it on**: how often a move in one channel is followed by the same move in another.
3. **Who goes first**: how far each channel runs ahead of, or behind, the others.
4. **One shared motion**: how much of all the movement follows a single common pattern.
5. **Restless together**: whether channels get busy at the same time, even if they move differently.
6. **Together, then apart**: whether the link between channels changes from the start to the end of the window.

## Development, on data already scored

The 62 multichannel datasets that this project has scored: 23 UEA, 4 activity and 35 Multiverse core datasets. At most 600 training
and 1,000 test windows, three splits or seeds. Here the settings are chosen: time scales, how pairs of channels are summarised, and whether
the values join TSFEL's table or feed a second forest whose votes are averaged with the first. An idea that does not help may be dropped.
These scores are not evidence, and will be reported as development scores.

**Limits.** At most 100 values for a signal, plus three for each channel. No other ideas than these six.

## Final test, once, after the code is pushed

- **Main set**: the Multiverse datasets outside the core whose recordings are not from a study in the core, and the three
  UEA datasets that `ucr.py` leaves out (DuckDuckGeese, PEMS-SF, FaceDetection). Datasets of more than 5 GB in total are left out
  (DREAMERA, DREAMERV, LenDB, LongIntervalTask, ShortIntervalTask and the four S2Agri ones). This leaves 23. Most are brain recordings.
- **Related set**: 32 more datasets from studies that are in the core (other exercises or labels), so not independent of development.
  KERAAL-RTK-MC and UCDHE-Rowing are left out, because the core has the same recordings.
- Sizes, split, seeds and handling of missing values as in PLAN_MULTICHANNEL.md.

**Baseline**: TSFEL with the eight invented features. **Primary result**: baseline plus the channel features, minus baseline, on the
main set, two-sided Wilcoxon test. Success is a positive mean with p < 0.05. With 23 datasets only a consistent gain can be
detected, so an unclear result does not show that there is no gain.

**Secondary**: the same on the related set and on both together, with one average per family. The same comparison against a
**plain correlation** control: the correlation between channels, with the same summaries and the same way of joining. And MiniRocket.

## Settings, chosen before the final test

Added on 24 December 2026, after development and before any score on the main or related set. The code is `channels.py` and
`channel_test.py`.

- All six ideas are kept: 56 values for a signal, plus three for each channel. Pairs are summarised by their mean, highest and lowest value.
- The values are added once to the table of TSFEL and the eight, after `DropCorrelated`, and the correlation control in the same way.
  A second forest with a vote, copies of the columns and separate values for each pair of channels were worse or no better.
- Development scores on 60 of the 62 datasets (the two slowest, MindReading and Skoda, had not finished when the setting was fixed):
  the six features gained 0.6 points and the plain correlation 0.4 points, so a large advantage over plain correlation is not expected.
