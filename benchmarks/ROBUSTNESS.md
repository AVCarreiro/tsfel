# Robustness benchmark

How much accuracy does each library lose when the test data are recorded under other conditions than the training data?

**The protocol was committed before any robustness score was computed** (commit 195d908). The results and the changes made
later are at the end.

```
pip install -e . aeon tsfresh pycatch22
python benchmarks/robustness.py           # about an hour on four cores, most of it for tsfresh
python benchmarks/robustness_report.py
```

## Data

- UCIActivity (50 Hz), USCActivity (100 Hz), WISDM and WISDM2 (20 Hz), as in `ucr.py --archive har`. 2,400 random windows
  of each, in five folds by person, so that nobody is in both the training and the test data. 600 random windows of those
  are the test windows. They are the same for every library and condition, and the model that scores a window was trained
  without its person. The subsets keep the time of tsfresh acceptable, so clean scores differ from `har_results.csv`.
- [Daily and Sports Activities](https://archive.ics.uci.edu/dataset/256) (25 Hz, 8 people, 19 activities) for sensor
  position: the same movements were recorded on the torso, both arms and both legs at once. Accelerometer and gyroscope,
  8 of the 60 windows per person and activity, four folds by person.

## Conditions

Models are always trained on clean data. Only the test windows change:

| Family | Conditions |
|-|-|
| Sampling rate | 3/4 and 1/2 of the training rate, low-pass filtered, for the same seconds. *Resampled*: brought back to the training rate, so every library sees the usual length. *Native*: given as they are. |
| Noise | white Gaussian noise with a standard deviation of 0.1 and 0.3 times that of the channel |
| Gaps | one gap in all channels of 10% and 30% of the window, at a random place, filled by linear interpolation |
| Orientation | the sensor turned by 30 and 90 degrees about a random axis that is fixed per person |
| Position | trained on one position and tested on each other one. Secondary: trained on four and tested on the fifth |

In *native*, TSFEL is told the true sampling rate (`fs`) and uses `stable_names`. tsfresh and catch22 have no such setting.
"TSFEL, rate not told" shows what knowing the rate is worth. MiniRocket needs windows of equal length, so it has no
native result, and native results stay out of the overall mean.

## Libraries and models

- TSFEL (default domains), TSFEL raw+diff+shape, tsfresh (efficient settings) and catch22 (with mean and standard
  deviation), all with 300 extremely randomised trees. TSFEL raw+diff+shape goes through `DropCorrelated` first, as recommended.
- MiniRocket with its usual ridge classifier.
- Secondary: the ridge classifier on every feature set.
- TSFEL gets the true sampling rate of each dataset, not the 100 Hz that `ucr.py` gives.
- Missing feature values are replaced by the median of the training data, for every library.

## Outcomes

- Primary: accuracy in each family (the mean over its conditions and datasets; *resampled* for the sampling rate), and
  the mean over the five families. Compared for TSFEL (default) against tsfresh, catch22 and MiniRocket.
- Also reported: the drop from clean accuracy. A library that starts lower can lose less, so both are needed.
- Intervals: 95%, from 2,000 bootstrap samples of the people in each dataset. A difference counts only if its interval
  leaves out zero.
- All conditions are reported, whoever wins.

## Results

Accuracy in %. The first four families are means over UCIActivity, USCActivity, WISDM and WISDM2, whose clean accuracy is
in the first row. Position comes from Daily and Sports Activities.

| | TSFEL | TSFEL raw+diff+shape | tsfresh | catch22 | MiniRocket |
|-|-|-|-|-|-|
| Clean | 81.3 | 82.5 | 82.2 | 79.8 | 73.9 |
| Sampling rate, resampled | 79.8 | 79.5 | 80.2 | 77.9 | 72.2 |
| Noise | 72.9 | 68.1 | 67.7 | 68.5 | 59.8 |
| Gaps | 77.4 | 78.7 | 78.4 | 74.1 | 66.9 |
| Orientation | 60.5 | 65.4 | 64.0 | 64.9 | 55.3 |
| Same position (clean) | 76.0 | 80.1 | 78.0 | 77.2 | 73.7 |
| Position | 35.0 | 38.1 | 31.9 | 36.9 | 29.9 |
| **Mean of the five families** | **65.1** | **66.0** | **64.4** | **64.4** | **56.8** |
| Drop from clean, in points | 15.2 | 16.0 | 17.0 | 14.9 | 17.0 |
| Sampling rate, native (not in the mean) | 75.5 | 79.2 | 78.8 | 70.4 | |
| Trained on the other four positions (secondary) | 60.9 | 60.8 | 57.8 | 56.9 | 41.7 |

- **Primary comparison, TSFEL's default features, mean of the five families**: level with tsfresh (+0.7 points, 95%
  interval -0.3 to 1.5) and with catch22 (+0.7, -0.4 to 1.8), and ahead of MiniRocket (+8.3, 6.4 to 10.2).
- **By family, against tsfresh**: better with noise (+5.2, 3.8 to 6.6) and position (+3.1, 2.1 to 4.1), worse with
  orientation (-3.5, -5.5 to -1.8), and level with gaps and a resampled rate.
- **TSFEL raw+diff+shape** is ahead of tsfresh and catch22 on the mean (+1.5, 0.8 to 2.3, for both). Most of its lead
  over tsfresh comes from position, which is one dataset of eight people. It is worse than the defaults with noise.
- **Telling TSFEL the sampling rate** gains 1.9 points (1.2 to 2.6) in *native*. Resampling to the training rate
  gains more: 79.8 against 75.5 for the default features.
- **With the ridge classifier** every feature set but catch22 loses far more, and TSFEL is level with catch22 and
  MiniRocket on the mean. The trees matter for these results.

The intervals are not corrected for the number of comparisons, so read those that nearly touch zero as no difference.
The changes other than position are simulated. `robustness_accuracy.csv`, `robustness_families.csv` and
`robustness_differences.csv` hold all results.

## Changes after the first scores

None in the data, conditions, models or outcomes. Two changes to the code leave the scores as they were: tsfresh remembers
the bins that it cuts repeatedly, which gives identical features, and the tables of the position test are made one at a
time, because tsfresh's ran out of memory. The report also splits the position results by how far the test position is
from the training position. That split was added after the scores were seen, and is descriptive only.
