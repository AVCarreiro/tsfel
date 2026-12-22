"""Compare TSFEL with other feature sets on the UCR archive. See README.md.

Results are written per dataset, so that an interrupted run continues where it stopped.
"""

import os

# One thread per process, so that the times can be compared. This must come before NumPy is imported.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import importlib.util
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from run import catch24, tsfel_default, tsfel_diff, tsfresh_efficient
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tsfel

RELEASED = """
import sys, warnings
import numpy as np, tsfel
warnings.filterwarnings("ignore")
X, config = np.load(sys.argv[1]), tsfel.get_features_by_domain()
extract = tsfel.time_series_features_extractor
np.save(sys.argv[2], np.vstack([extract(config, x, fs=100, verbose=0, n_jobs=None).to_numpy(float) for x in X]))
"""


def catch24_diff(X):
    return np.hstack([catch24(X), catch24(np.diff(X, axis=-1))])


def tsfel_released(X, python):
    """The features of the TSFEL that another Python has installed."""
    with tempfile.TemporaryDirectory() as folder:
        source, target = f"{folder}/X.npy", f"{folder}/features.npy"
        np.save(source, X[:, 0])
        subprocess.run([python, "-c", RELEASED, source, target], check=True)
        return np.load(target)


# Name: (function, package it needs, windows per block)
FEATURE_SETS = {
    "TSFEL": (tsfel_default, "tsfel", 500),
    "TSFEL raw+diff": (tsfel_diff, "tsfel", 500),
    "catch22": (catch24, "pycatch22", 500),
    "catch22 raw+diff": (catch24_diff, "pycatch22", 500),
    "tsfresh": (tsfresh_efficient, "tsfresh", 100),
}
# Classifier on a feature set: (classifier, whether to drop correlated features first)
MODELS = {"trees": ("trees", False), "trees, DropCorrelated": ("trees", True), "ridge": ("ridge", False)}


def timed(extract, block, *arguments):
    warnings.filterwarnings("ignore")
    extract(block[:2], *arguments)  # imports and compilation do not count
    start = time.perf_counter()
    features = extract(block, *arguments)
    return features, time.perf_counter() - start


def extract_all(extract, X, size, n_jobs, *arguments):
    """The features of all windows, and the seconds that they would take on one core."""
    blocks = [X[i : i + size] for i in range(0, len(X), size)]
    results = Parallel(n_jobs)(delayed(timed)(extract, block, *arguments) for block in blocks)
    return np.vstack([features for features, _ in results]), sum(seconds for _, seconds in results)


def minirocket(X, train, test, seed):
    from aeon.transformations.collection.convolution_based import MiniRocket

    X = (X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)
    transform = MiniRocket(random_state=seed, n_jobs=1).fit(X[train])
    return transform.transform(X[train]), transform.transform(X[test])


def score(features, y, train, test, seed, model):
    warnings.filterwarnings("ignore")
    kind, drop_correlated = MODELS[model]
    # A missing value means that the feature does not suit the window, and is the same for every feature set
    features = np.clip(np.nan_to_num(features, nan=0, posinf=1e12, neginf=-1e12), -1e12, 1e12)
    steps = [tsfel.DropCorrelated()] if drop_correlated else []
    if kind == "trees":
        steps.append(ExtraTreesClassifier(300, random_state=seed))
    else:
        steps += [StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10))]
    return make_pipeline(*steps).fit(features[train], y[train]).score(features[test], y[test])


def score_minirocket(X, y, train, test, seed):
    a, b = minirocket(X, train, test, seed)
    model = make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10)))
    return model.fit(a, y[train]).score(b, y[test])


def load(dataset, folder):
    """The windows, the classes, and the size of the archive's own training set, which comes first."""
    from aeon.datasets import load_classification

    parts = [load_classification(dataset, split=split, extract_path=folder) for split in ("train", "test")]
    (X_train, y_train), (X_test, y_test) = [part[:2] for part in parts]
    return np.concatenate([X_train, X_test]).astype(float), np.concatenate([y_train, y_test]), len(y_train)


def resamples(y, n_train, n_splits):
    """The archive's own split, and then random stratified splits of the same size."""
    yield np.arange(n_train), np.arange(n_train, len(y))
    if n_splits > 1:
        n_train = max(n_train, len(np.unique(y)))
        yield from StratifiedShuffleSplit(n_splits - 1, train_size=n_train, random_state=0).split(y, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", help="names in the archive (default: the 112 of equal length)")
    parser.add_argument("--sets", nargs="+", help="feature sets to run (default: all that are installed)")
    parser.add_argument("--splits", type=int, default=10, help="splits per dataset, the archive's own included")
    parser.add_argument("--jobs", type=int, default=-1, help="processes")
    parser.add_argument("--data", help="folder with the datasets (default: download with aeon)")
    parser.add_argument("--released-python", help="a Python with the released TSFEL, to compare with it")
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")

    sets = {name: entry for name, entry in FEATURE_SETS.items() if importlib.util.find_spec(entry[1])}
    if arguments.released_python:
        sets["TSFEL released"] = (tsfel_released, "tsfel", 500)
    names = arguments.sets or [*sets, "MiniRocket"]
    if arguments.datasets:
        datasets = arguments.datasets
    else:
        from aeon.datasets.tsc_datasets import univariate_equal_length

        datasets = sorted(univariate_equal_length)

    arguments.results.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        paths = {name: arguments.results / f"{dataset}__{name.replace(' ', '_')}.csv" for name in names}
        missing = [name for name in names if not paths[name].exists()]
        if not missing:
            continue
        X, y, n_train = load(dataset, arguments.data)
        splits = list(enumerate(resamples(y, n_train, arguments.splits)))
        for name in missing:
            if name == "MiniRocket":
                seconds, n_features = np.nan, 9996
                scores = Parallel(arguments.jobs)(
                    delayed(score_minirocket)(X, y, train, test, i) for i, (train, test) in splits
                )
                rows = [("ridge", i, s) for (i, _), s in zip(splits, scores, strict=True)]
            else:
                extract, _, size = sets[name]
                extra = [arguments.released_python] if extract is tsfel_released else []
                features, seconds = extract_all(extract, X, size, arguments.jobs, *extra)
                n_features = features.shape[1]
                tasks = [(model, i, train, test) for model in MODELS for i, (train, test) in splits]
                scores = Parallel(arguments.jobs)(
                    delayed(score)(features, y, train, test, i, model) for model, i, train, test in tasks
                )
                rows = [(model, i, s) for (model, i, _, _), s in zip(tasks, scores, strict=True)]
            table = pd.DataFrame(rows, columns=["model", "split", "accuracy"])
            table = table.assign(dataset=dataset, features=name, windows=len(X), length=X.shape[-1])
            table = table.assign(n_features=n_features, ms_per_window=1000 * seconds / len(X))
            temporary = paths[name].with_suffix(".tmp")
            table.to_csv(temporary, index=False)
            temporary.replace(paths[name])
            print(f"{dataset}, {name}: {table[table.split > 0].groupby('model').accuracy.mean().round(3).to_dict()}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
