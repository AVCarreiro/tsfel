# Robustness benchmark: protocol

How much accuracy does each library lose when the test data are recorded under other conditions than the training data?

**This protocol was committed before any robustness score was computed.** Changes made later are listed at the end.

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

## Changes after the first scores

None.
