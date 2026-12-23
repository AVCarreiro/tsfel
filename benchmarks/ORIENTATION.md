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
