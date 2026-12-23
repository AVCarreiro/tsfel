# Benchmark

Compares TSFEL with other feature sets on accuracy and speed:

```
pip install -e . aeon tsfresh pycatch22
python benchmarks/run.py
```

This takes a few minutes and uses four datasets that come with aeon. Name other datasets of the
[UCR/UEA archive](https://timeseriesclassification.com) to download and use them:

```
python benchmarks/run.py --datasets Coffee OSULeaf Trace --splits 30 --output results.csv
```

- **Accuracy** is the mean over random stratified splits with the original size of the training set. Every feature set
  gets the same classifier (extremely randomised trees). MiniRocket, which is not a feature set that can be explained,
  gets its usual ridge classifier, as a reference for what is possible.
- **Speed** is the best of three runs on one core, in milliseconds per window, for random walks of 100, 500 and
  2,000 samples. tsfresh runs once, because it takes much longer.
- Feature sets that are not installed are left out.

Do not draw conclusions from a few datasets. The four that come with aeon are small.

## The whole UCR archive

`ucr.py` runs the 112 univariate datasets of equal length and without missing values, and `report.py` summarises them:

```
pip install -e . aeon tsfresh pycatch22
python benchmarks/ucr.py
python benchmarks/report.py
```

It takes several hours on four cores, most of them for tsfresh. The results are saved per dataset, so an interrupted run
continues where it stopped. `--datasets` and `--sets` run a part, such as `--sets TSFEL "TSFEL raw+diff"`. To compare
with the released TSFEL, install it in another environment and give its Python as `--released-python`. The
mean accuracies of our run are in `ucr_results.csv`, which `report.py` reads by default. Give it `--results
benchmarks/results` for your own. `ucr.py --speed` only measures the speed.

- **Splits**: the archive's own split and nine random stratified ones of the same size. The accuracy of a dataset is
  the mean over the ten.
- **Classifiers**: extremely randomised trees, the same trees after `DropCorrelated`, and a ridge classifier.
- **Significance**: Wilcoxon signed-rank tests over the datasets with Holm's correction, and bootstrap intervals of the
  mean difference.
- **Tie features**: features that count exactly equal samples can tell classes apart by how the values were rounded.
  TSFEL's entropy alone separates the classes of FordA, which says nothing about the engines. The model
  "trees, no tie features" leaves them out of every feature set.

- **TSFEL raw+diff+shape**: the default features and the `shape` domain, on the signal and on its differences. The features
  and settings were chosen on 40 of the datasets and confirmed on 56 others. Report the result on those 56 (1.5 points
  above tsfresh) next to the one on all 112 (1.3 points).

## Multichannel data

```
python benchmarks/ucr.py --archive uea    # 23 multichannel datasets of the UEA archive
python benchmarks/ucr.py --archive har    # four datasets of human activities, UCI HAR among them
python benchmarks/report.py --results benchmarks/uea_results.csv
```

Give each archive its own `--results` folder. Our mean scores are in `uea_results.csv` and `har_results.csv`.

- **UEA**: the datasets of equal length for which tsfresh takes less than two hours on one core. This leaves out
  DuckDuckGeese, PEMS-SF and FaceDetection. The splits are those of the UCR archive's benchmark.
- **Human activities**: UCI HAR (called UCIActivity), WISDM, WISDM2 and USCActivity from the
  [MONSTER](https://huggingface.co/monster-monash) collection. They are split into five folds by person, so that nobody is
  in both the training and the test set. The last three are sampled down to 12,000 windows.
- `uci_har.py` compares with the 561 features that the authors of UCI HAR designed. It needs the
  [original dataset](https://archive.ics.uci.edu/dataset/240) and the features that `ucr.py --archive har --features`
  saves.

## Other conditions in the test data

`robustness.py` measures how much accuracy is lost when the test data have another sampling rate, noise, gaps, or a sensor
that is turned or worn elsewhere. The protocol and results are in [ROBUSTNESS.md](ROBUSTNESS.md).
`orientation.py` tests signals that a turned sensor leaves unchanged, see [ORIENTATION.md](ORIENTATION.md). TSFEL has them as
`representations=("raw", "direction_free")`.
