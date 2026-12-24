# Plan: do the invented features help on multichannel data?

Written on 24 December 2026, before any multichannel dataset was scored with the invented features. The eight features and
their settings are those of the first final test (commit 502bc7c). They are computed for each channel alone, 125 values per
channel, and nothing is changed or chosen here.

## Untouched data (the test that counts)

- The core datasets of the Multiverse collection, as listed in aeon 1.7 (`multiverse_core`), that are not in the UCR or UEA
  archives. Its authors chose the core, not us. This leaves 36. AppliancesEnergy_disc is left out because its regression version was used in
  this project, so 35 remain. Nothing in this project has used them. AsphaltObstaclesCoordinates and
  AsphaltRegularityCoordinates record the same roads as two single-channel datasets of the first final test, which chose nothing.
- **Split**: only the collection's own training and test set. Many of these datasets have several windows per person, and
  random splits would put one person on both sides. Five repetitions with different seeds for the classifiers.
- **Size**: at most 2,000 training and 2,000 test windows, and at most 64 channels, all drawn at random with seed 0 and
  the same for every method.
- Equal-length and no-missing-value versions are used where they exist. Other missing values are interpolated within the
  channel. A dataset with one channel, unequal lengths and no equal-length version, or a class that is only in the test
  set after sampling is handled as follows: the first two are left out, the third stays. All that is left out is reported.

**Primary result.** TSFEL + invented minus TSFEL (raw+diff+shape, `DropCorrelated`, 300 trees), mean accuracy over the
datasets, two-sided Wilcoxon test. "Holds" means a positive mean with p < 0.05. Also reported with one average per
family of related datasets (AsphaltX, BIDMC32X, BeijingPMX, BoneX, HouseholdPowerConsumptionX).

**Secondary.** Against MiniRocket on scaled windows, as in `ucr.py`, and on unscaled windows.

## Data used before in this project, but not to choose these features

The 23 UEA datasets and the four activity datasets of `ucr.py`, with its splits (ten, or five by person) and its settings. Reported apart
from the untouched data, each with the same comparison. MiniRocket's scores are the earlier ones.
