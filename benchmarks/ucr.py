"""Compare TSFEL with other feature sets on the UCR and UEA archives and on human activities. See README.md.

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
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from run import catch24, tsfel_default, tsfel_diff, tsfel_shape, tsfresh_efficient, tsfresh_table
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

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
        np.save(source, X[:, 0] if X.shape[1] == 1 else X.transpose(0, 2, 1))
        subprocess.run([python, "-c", RELEASED, source, target], check=True)
        return np.load(target)


# Name: (function, package it needs, channels of windows per block)
FEATURE_SETS = {
    "TSFEL": (tsfel_default, "tsfel", 500),
    "TSFEL raw+diff": (tsfel_diff, "tsfel", 500),
    "TSFEL raw+diff+shape": (tsfel_shape, "tsfel", 500),
    "catch22": (catch24, "pycatch22", 500),
    "catch22 raw+diff": (catch24_diff, "pycatch22", 500),
    "tsfresh": (tsfresh_efficient, "tsfresh", 100),
}
# Classifier on a feature set: (classifier, whether to drop correlated features first, whether to drop those of ties)
MODELS = {
    "trees": ("trees", False, False),
    "trees, DropCorrelated": ("trees", True, False),
    "trees, no tie features": ("trees", False, True),
    "ridge": ("ridge", False, False),
}
# Multichannel datasets of equal length for which tsfresh takes less than two hours on one core. This leaves out
# DuckDuckGeese (1,345 channels), PEMS-SF (963 channels) and FaceDetection (9,414 windows of 144 channels).
UEA = """ArticularyWordRecognition AtrialFibrillation BasicMotions Cricket ERing EigenWorms Epilepsy EthanolConcentration
FingerMovements HandMovementDirection Handwriting Heartbeat LSST Libras MotorImagery NATOPS PenDigits PhonemeSpectra
RacketSports SelfRegulationSCP1 SelfRegulationSCP2 StandWalkJump UWaveGestureLibrary""".split()
# Human activities from the MONSTER collection, which are split into five folds by person. UCIActivity is UCI HAR.
HAR = ["UCIActivity", "WISDM", "WISDM2", "USCActivity"]
HAR_WINDOWS = 12000  # larger datasets are sampled down to this size, because neighbouring windows are alike

# Features that count exactly equal samples. They can tell classes apart by how the values were rounded: the entropy of
# one class of FordA is exactly 1, because only the other class has repeated values.
TIES = ("duplicate", "reoccurring", "ratio_value_number", "value_count")


def tie_columns(name, X):
    """Positions of the features that count exactly equal samples."""
    if name == "tsfresh":
        names = [column.split("__", 1)[1] for column in tsfresh_table(X[:2]).columns]
        return [i for i, feature in enumerate(names) if any(word in feature for word in TIES)]
    if name.startswith("TSFEL"):
        representations = ("raw", "diff") if name.startswith("TSFEL raw+diff") else ("raw",)
        domains = ["statistical", "temporal", "spectral", *(["shape"] if name.endswith("shape") else [])]
        transformer = tsfel.TSFELTransformer(domains, fs=100, representations=representations).fit(
            X[:2].transpose(0, 2, 1)
        )
        return [i for i, feature in enumerate(transformer.get_feature_names_out()) if feature.endswith("_Entropy")]
    return []


def timed(extract, block, *arguments):
    warnings.filterwarnings("ignore")
    extract(block[:2, :1], *arguments)  # imports and compilation do not count
    start = time.perf_counter()
    features = extract(block, *arguments)
    return features, time.perf_counter() - start


def extract_all(extract, X, size, n_jobs, *arguments):
    """The features of all windows, and the seconds that they would take on one core."""
    size = max(1, size // X.shape[1])
    blocks = [X[i : i + size] for i in range(0, len(X), size)]
    results = Parallel(n_jobs)(delayed(timed)(extract, block, *arguments) for block in blocks)
    return np.vstack([features for features, _ in results]), sum(seconds for _, seconds in results)


def minirocket(X, train, test, seed):
    from aeon.transformations.collection.convolution_based import MiniRocket

    X = (X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)
    X = np.pad(X, ((0, 0), (0, 0), (0, max(0, 9 - X.shape[-1]))))  # the shortest series that it accepts
    transform = MiniRocket(random_state=seed, n_jobs=1).fit(X[train])
    return transform.transform(X[train]), transform.transform(X[test])


def scores(model, X, y):
    predicted = model.predict(X)
    return accuracy_score(y, predicted), f1_score(y, predicted, average="macro")


def score(features, ties, y, train, test, seed, model):
    warnings.filterwarnings("ignore")
    kind, drop_correlated, drop_ties = MODELS[model]
    if drop_ties:
        features = np.delete(features, ties, axis=1)
    # A missing value means that the feature does not suit the window, and is the same for every feature set
    features = np.clip(np.nan_to_num(features, nan=0, posinf=1e12, neginf=-1e12), -1e12, 1e12)
    steps = [tsfel.DropCorrelated()] if drop_correlated else []
    if kind == "trees":
        steps.append(ExtraTreesClassifier(300, random_state=seed))
    else:
        steps += [StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10))]
    return scores(make_pipeline(*steps).fit(features[train], y[train]), features[test], y[test])


def score_minirocket(X, y, train, test, seed):
    a, b = minirocket(X, train, test, seed)
    model = make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10)))
    return scores(model.fit(a, y[train]), b, y[test])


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


def load_activities(dataset, folder):
    """The windows, the classes, and five train and test splits. Every person is in one test set."""
    folder = Path(folder or Path.home() / ".cache" / "tsfel-benchmark") / dataset
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{dataset}_{name}" for name in ("X.npy", "y.npy", "subject_id.csv")]
    for path in paths:
        if not path.exists():
            url = f"https://huggingface.co/datasets/monster-monash/{dataset}/resolve/main/{path.name}"
            temporary = path.with_suffix(".tmp")
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(path)
    X, y, person = np.load(paths[0], mmap_mode="r"), np.load(paths[1]), np.loadtxt(paths[2], dtype=int)
    if len(y) > HAR_WINDOWS:
        chosen = np.sort(np.random.default_rng(0).choice(len(y), HAR_WINDOWS, replace=False))
        X, y, person = X[chosen], y[chosen], person[chosen]
    return np.array(X, dtype=float), y, list(GroupKFold(5).split(X, y, person))


def speed(sets, python):
    """Milliseconds per window of random walks on one core, the best of three runs."""
    results = {}
    for name, (extract, _, _) in sets.items():
        extra = [python] if extract is tsfel_released else []
        for length in (100, 500, 2000):
            X = np.random.default_rng(0).standard_normal((100, 1, length)).cumsum(axis=-1)
            seconds = min(timed(extract, X, *extra)[1] for _ in range(3))
            results[name, f"{length} samples"] = 10 * seconds
        X = np.random.default_rng(0).standard_normal((50, 9, 128)).cumsum(axis=-1)  # the size of UCI HAR's windows
        seconds = min(timed(extract, X, *extra)[1] for _ in range(3))
        results[name, "128 samples, 9 channels"] = 20 * seconds
    return pd.Series(results).unstack(sort=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", choices=["ucr", "uea", "har"], default="ucr", help="which datasets (default: ucr)")
    parser.add_argument("--datasets", nargs="+", help="names in the archive (default: all that the README describes)")
    parser.add_argument("--sets", nargs="+", help="feature sets to run (default: all that are installed)")
    parser.add_argument("--splits", type=int, default=10, help="splits per dataset, the archive's own included")
    parser.add_argument("--jobs", type=int, default=-1, help="processes")
    parser.add_argument("--data", help="folder with the datasets (default: download with aeon)")
    parser.add_argument("--speed", action="store_true", help="only measure the milliseconds per window")
    parser.add_argument("--released-python", help="a Python with the released TSFEL, to compare with it")
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--features", type=Path, help="folder to save the features in (default: do not save them)")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")

    sets = {name: entry for name, entry in FEATURE_SETS.items() if importlib.util.find_spec(entry[1])}
    if arguments.released_python:
        sets["TSFEL released"] = (tsfel_released, "tsfel", 500)
    if arguments.speed:
        print(speed(sets, arguments.released_python).round(2).to_string())
        return
    names = arguments.sets or [*sets, "MiniRocket"]
    if arguments.datasets:
        datasets = arguments.datasets
    elif arguments.archive != "ucr":
        datasets = UEA if arguments.archive == "uea" else HAR
    else:
        from aeon.datasets.tsc_datasets import univariate_equal_length

        datasets = sorted(univariate_equal_length)

    arguments.results.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        paths = {name: arguments.results / f"{dataset}__{name.replace(' ', '_')}.csv" for name in names}
        missing = [name for name in names if not paths[name].exists()]
        if not missing:
            continue
        if arguments.archive == "har":
            X, y, folds = load_activities(dataset, arguments.data)
            splits = list(enumerate(folds))
        else:
            X, y, n_train = load(dataset, arguments.data)
            splits = list(enumerate(resamples(y, n_train, arguments.splits)))
        for name in missing:
            if name == "MiniRocket":
                seconds, n_features = np.nan, 9996
                # It needs several GB for each split of the largest datasets, so those run one at a time on all cores
                n_jobs = max(1, min(effective_n_jobs(arguments.jobs), 20000 // len(X)))
                with threadpool_limits(effective_n_jobs(arguments.jobs) if n_jobs == 1 else 1):
                    results = Parallel(n_jobs)(
                        delayed(score_minirocket)(X, y, train, test, i) for i, (train, test) in splits
                    )
                rows = [("ridge", i, *s) for (i, _), s in zip(splits, results, strict=True)]
            else:
                extract, _, size = sets[name]
                extra = [arguments.released_python] if extract is tsfel_released else []
                features, seconds = extract_all(extract, X, size, arguments.jobs, *extra)
                n_features, ties = features.shape[1], tie_columns(name, X)
                if arguments.features:
                    arguments.features.mkdir(parents=True, exist_ok=True)
                    np.save(arguments.features / f"{paths[name].stem}.npy", features)
                tasks = [(model, i, train, test) for model in MODELS for i, (train, test) in splits]
                # Each split needs several copies of the features
                n_jobs = max(1, min(effective_n_jobs(arguments.jobs), int(1.2e9 // features.nbytes)))
                results = Parallel(n_jobs)(
                    delayed(score)(features, ties, y, train, test, i, model) for model, i, train, test in tasks
                )
                rows = [(model, i, *s) for (model, i, _, _), s in zip(tasks, results, strict=True)]
            table = pd.DataFrame(rows, columns=["model", "split", "accuracy", "macro_f1"])
            table = table.assign(
                dataset=dataset, features=name, windows=len(X), channels=X.shape[1], length=X.shape[-1]
            )
            table = table.assign(n_features=n_features, ms_per_window=1000 * seconds / len(X))
            temporary = paths[name].with_suffix(".tmp")
            table.to_csv(temporary, index=False)
            temporary.replace(paths[name])
            print(f"{dataset}, {name}: {table.groupby('model').accuracy.mean().round(3).to_dict()}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
