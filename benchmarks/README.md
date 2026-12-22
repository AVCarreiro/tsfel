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
