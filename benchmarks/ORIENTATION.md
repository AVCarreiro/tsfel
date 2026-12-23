# Features that do not depend on the direction of the sensor

In the [robustness benchmark](ROBUSTNESS.md), TSFEL's default features lost most when the sensor was turned. Do extra
signals that a turn leaves unchanged fix that, and what do they cost on clean data?

**This plan was committed before any score of the new signals was computed.** The scores of the plain axes were known.

## Signals

For every triad of axes (accelerometer or gyroscope), gravity's direction is the mean acceleration of the window:

- *magnitude*: the length of the vector
- *vertical*: the part along gravity
- *horizontal*: the length of the part across gravity

## Candidates, all with TSFEL's default features and the trees

1. axes + magnitude
2. axes + all three signals
3. all three signals, without the axes

Reference: *axes, turned in training*, the usual remedy without new features. The training data get one copy of each
window, turned about a random axis by a random angle up to 90 degrees.

## Test

Data, folds, test windows, conditions and bootstrap are those of the robustness benchmark.

- **Choice**, on UCIActivity and WISDM: the candidate with the best accuracy in the orientation family, among those that
  lose at most 1 point of clean accuracy against the axes. If all lose more, the one that loses least.
- **Confirmation**, on USCActivity and WISDM2. Primary: orientation accuracy of the choice minus that of the axes.
  It counts if the 95% interval leaves out zero. Clean accuracy and the other families are reported next to it.
- **Position**: the choice against the axes on Daily and Sports Activities.
- **Same signals for the others**: tsfresh and catch22 get the chosen signals on the confirmation datasets, on clean
  and turned data. If they gain as much, the gain belongs to the signals and not to TSFEL.
- All candidates are reported on all datasets.

## Results

Mean accuracy in % with TSFEL's default features. The choice is *axes + direction-free* (all three signals): it lost 0.2
points of clean accuracy on UCIActivity and WISDM, while *direction-free* alone lost 1.6 and so was excluded.

| | axes | axes + magnitude | axes + direction-free | direction-free | axes, turned in training |
|-|-|-|-|-|-|
| UCIActivity and WISDM, clean | 89.0 | 88.6 | 88.8 | 87.4 | 89.3 |
| UCIActivity and WISDM, turned | 64.2 | 70.2 | 74.3 | 87.4 | 78.0 |
| USCActivity and WISDM2, clean | 73.7 | 74.8 | 75.8 | 69.6 | 74.4 |
| **USCActivity and WISDM2, turned** | **56.8** | 58.6 | **61.8** | 70.0 | 64.0 |
| Daily and Sports Activities, same position | 76.0 | 77.5 | 78.5 | 74.1 | |
| Daily and Sports Activities, other position | 35.0 | 37.2 | 38.3 | 39.1 | |

- **Primary: confirmed.** The choice gains 5.0 points on turned data (95% interval 3.0 to 7.0). It also gains 2.2 points
  on clean data (0.5 to 3.7) and 3.4 points at another position (3.1 to 3.8).
- **The gain is not TSFEL's.** With the same signals, tsfresh gains 5.2 points (3.3 to 7.2) and catch22 7.5 (5.9 to 9.2)
  on turned data. TSFEL stays level with tsfresh (-1.7, -4.1 to 0.8) and behind catch22 (-3.3, -6.0 to -0.9).
- **Turning the training data** gains 7.2 points (3.7 to 10.7) without new features, but loses 6.0 with noise (3.8 to 8.6).
  The choice shows no clear loss with noise there (-0.6, -1.8 to 0.6), but lost 4.0 on UCIActivity and WISDM (2.5 to 5.6).
- **Without the axes** the accuracy does not change when the sensor turns. This suits an unknown orientation: 70.0%
  against 56.8% on turned data, for 4.1 points less on clean data and 11.7 less with noise.

The intervals are not corrected for the number of comparisons, and the turns are simulated. All results are in
`orientation_results.csv`, which `orientation_report.py --output` writes. tsfresh and catch22 were run with
`orientation.py --datasets USCActivity WISDM2 --others "axes + direction-free" --results benchmarks/robustness/orientation_others`.
