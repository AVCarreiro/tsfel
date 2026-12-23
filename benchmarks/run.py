"""Compare TSFEL with other feature sets on accuracy and speed. See README.md."""

import os

# One thread, so that the times can be compared. This must come before NumPy is imported.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import importlib.util
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tsfel

BUNDLED = ["ArrowHead", "BasicMotions", "GunPoint", "ItalyPowerDemand"]  # datasets that come with aeon


# Each function takes windows of shape (windows, channels, samples) and returns one row of features per window


def tsfel_default(X):
    return tsfel.TSFELTransformer(fs=100).fit_transform(X.transpose(0, 2, 1))


def tsfel_diff(X):
    return tsfel.TSFELTransformer(fs=100, representations=("raw", "diff")).fit_transform(X.transpose(0, 2, 1))


def tsfel_shape(X):
    domains = ["statistical", "temporal", "spectral", "shape"]
    transformer = tsfel.TSFELTransformer(domains, fs=100, representations=("raw", "diff"))
    return transformer.fit_transform(X.transpose(0, 2, 1))


def catch24(X):
    import pycatch22

    return np.array(
        [np.concatenate([pycatch22.catch22_all(x, catch24=True)["values"] for x in window]) for window in X]
    )


def tsfresh_table(X):
    from tsfresh import extract_features
    from tsfresh.feature_extraction import EfficientFCParameters

    n, n_channels, length = X.shape
    table = pd.DataFrame(X.transpose(0, 2, 1).reshape(-1, n_channels), columns=[f"c{i}" for i in range(n_channels)])
    table["id"], table["time"] = np.repeat(np.arange(n), length), np.tile(np.arange(length), n)
    return extract_features(
        table,
        column_id="id",
        column_sort="time",
        default_fc_parameters=EfficientFCParameters(),
        n_jobs=0,
        disable_progressbar=True,
    )


def tsfresh_efficient(X):
    return tsfresh_table(X).to_numpy(dtype=float)


# Name: (function, package it needs, whether to drop correlated features before the classifier)
FEATURE_SETS = {
    "TSFEL": (tsfel_default, "tsfel", False),
    "TSFEL, DropCorrelated": (tsfel_default, "tsfel", True),
    "TSFEL raw+diff": (tsfel_diff, "tsfel", False),
    "TSFEL raw+diff, DropCorrelated": (tsfel_diff, "tsfel", True),
    "TSFEL raw+diff+shape": (tsfel_shape, "tsfel", False),
    "TSFEL raw+diff+shape, DropCorrelated": (tsfel_shape, "tsfel", True),
    "catch22 + mean, std": (catch24, "pycatch22", False),
    "tsfresh efficient": (tsfresh_efficient, "tsfresh", False),
    "tsfresh efficient, DropCorrelated": (tsfresh_efficient, "tsfresh", True),
}


def minirocket_score(X, y, train, test, seed):
    from aeon.transformations.collection.convolution_based import MiniRocket

    X = (X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)
    transform = MiniRocket(random_state=seed, n_jobs=1).fit(X[train])
    model = make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10)))
    return model.fit(transform.transform(X[train]), y[train]).score(transform.transform(X[test]), y[test])


def feature_score(features, y, train, test, seed, drop_correlated):
    # A missing value means that the feature does not suit the window, and is the same for every feature set
    features = np.clip(np.nan_to_num(features, nan=0, posinf=1e12, neginf=-1e12), -1e12, 1e12)
    steps = [tsfel.DropCorrelated()] if drop_correlated else []
    model = make_pipeline(*steps, ExtraTreesClassifier(300, random_state=seed))
    return model.fit(features[train], y[train]).score(features[test], y[test])


def accuracy(datasets, sets, n_splits, n_jobs):
    """Mean accuracy of each feature set (rows) on each dataset (columns)."""
    from aeon.datasets import load_classification

    results = {}
    for dataset in datasets:
        X, y, *_ = load_classification(dataset)
        if isinstance(X, list):
            print(f"{dataset} is left out: its series have different lengths")
            continue
        n_train = max(len(load_classification(dataset, split="train")[1]), 2 * len(np.unique(y)))
        splitter = StratifiedShuffleSplit(n_splits, train_size=n_train, random_state=0)
        splits = list(enumerate(splitter.split(X, y)))
        tables = {}
        for name, (extract, _, drop) in sets.items():
            if extract not in tables:
                tables[extract] = extract(X)
            results[name, dataset] = np.mean(
                Parallel(n_jobs)(
                    delayed(feature_score)(tables[extract], y, train, test, i, drop) for i, (train, test) in splits
                )
            )
        results["MiniRocket (reference)", dataset] = np.mean(
            Parallel(n_jobs)(delayed(minirocket_score)(X, y, train, test, i) for i, (train, test) in splits)
        )
        print(f"{dataset}: done")
    table = pd.Series(results).unstack(sort=False)
    ranks = np.apply_along_axis(rankdata, 0, -table.to_numpy().round(6))
    return table.assign(mean=table.mean(axis=1), rank=ranks.mean(axis=1))


def speed(sets, lengths=(100, 500, 2000), n_windows=200):
    """Milliseconds per window of each feature set (rows) for each window length (columns)."""
    results = {}
    for name, (extract, package, drop) in sets.items():
        if drop:
            continue
        slow = package == "tsfresh"
        for length in lengths:
            n = 30 if slow else n_windows
            X = np.random.default_rng(0).standard_normal((n, 1, length)).cumsum(axis=-1)
            extract(X[:2])  # imports and compilation do not count
            times = []
            for _ in range(1 if slow else 3):
                start = time.perf_counter()
                extract(X)
                times.append(time.perf_counter() - start)
            results[name, f"{length} samples"] = 1000 * min(times) / n
    return pd.Series(results).unstack(sort=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=BUNDLED, help="names in the UCR/UEA archive")
    parser.add_argument("--splits", type=int, default=10, help="random splits per dataset")
    parser.add_argument("--jobs", type=int, default=-1, help="processes for the classifiers")
    parser.add_argument("--output", help="CSV file for the accuracy table")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")

    sets = {name: entry for name, entry in FEATURE_SETS.items() if importlib.util.find_spec(entry[1])}
    print("Milliseconds per window, one core")
    print(speed(sets).round(2).to_string(), "\n")
    table = accuracy(arguments.datasets, sets, arguments.splits, arguments.jobs)
    print("\nAccuracy")
    print(table.round(3).to_string())
    if arguments.output:
        table.to_csv(arguments.output)


if __name__ == "__main__":
    main()
