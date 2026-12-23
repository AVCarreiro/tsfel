"""Accuracy when the test data are recorded under other conditions than the training data. See ROBUSTNESS.md.

Features and predictions are saved per dataset, so that an interrupted run continues where it stopped.
"""

import ucr  # isort: skip  # sets one thread per process, before NumPy is imported

import argparse
import io
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from run import catch24, tsfresh_table
from scipy.signal import resample_poly
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tsfel

RATES = {"UCIActivity": 50, "USCActivity": 100, "WISDM": 20, "WISDM2": 20}
N_WINDOWS, N_TEST = 2400, 600
POSITIONS = ["torso", "right arm", "left arm", "right leg", "left leg"]
DSADS_URL = "https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip"
DSADS_WINDOWS = 8  # of the 60 per person and activity

FAMILIES = {
    "rate": ["rate 3/4, resampled", "rate 1/2, resampled"],
    "noise": ["noise 0.1", "noise 0.3"],
    "gaps": ["gap 10%", "gap 30%"],
    "orientation": ["turned 30", "turned 90"],
}
NATIVE = ["rate 3/4, native", "rate 1/2, native"]
CONDITIONS = ["clean", *sum(FAMILIES.values(), []), *NATIVE]
# Name: (feature set, model)
METHODS = {
    "TSFEL": ("TSFEL", "trees"),
    "TSFEL raw+diff+shape": ("TSFEL raw+diff+shape", "trees, DropCorrelated"),
    "tsfresh": ("tsfresh", "trees"),
    "catch22": ("catch22", "trees"),
    "MiniRocket": ("MiniRocket", "ridge"),
}
NOT_TOLD = "TSFEL, rate not told"
BLOCKS = {"tsfresh": 120}  # channels of windows per block


# Conditions. X has shape (windows, channels, samples)


def resample(X, up, down):
    return resample_poly(X, up, down, axis=-1, padtype="line")


def add_gap(X, share, rng):
    X, length = X.copy(), X.shape[-1]
    size, t = round(share * length), np.arange(length)
    for window in X:
        start = rng.integers(0, length - size + 1)
        kept = (t < start) | (t >= start + size)
        for channel in window:
            channel[~kept] = np.interp(t[~kept], t[kept], channel[kept])
    return X


def turn(X, degrees, person, rng):
    """Turn every triad of axes in the same way, about an axis that is fixed per person."""
    X = X.copy()
    for one in np.unique(person):
        axis = rng.standard_normal(3)
        matrix = Rotation.from_rotvec(np.radians(degrees) * axis / np.linalg.norm(axis)).as_matrix()
        rows = person == one
        n, n_channels, length = X[rows].shape
        triads = X[rows].reshape(n, n_channels // 3, 3, length)
        X[rows] = np.einsum("ij,ntjl->ntil", matrix, triads).reshape(n, n_channels, length)
    return X


def change(X, condition, scale, person):
    """The test windows under a condition, and their sampling rate relative to that of the training data."""
    rng = np.random.default_rng(CONDITIONS.index(condition))
    kind = condition.split()[0]
    if kind == "rate":
        up, down = (3, 4) if "3/4" in condition else (1, 2)
        slow = resample(X, up, down)
        return (slow, up / down) if condition in NATIVE else (resample(slow, down, up)[..., : X.shape[-1]], 1)
    if kind == "noise":
        return X + float(condition.split()[1]) * scale[:, None] * rng.standard_normal(X.shape), 1
    if kind == "gap":
        return add_gap(X, float(condition.split()[1].rstrip("%")) / 100, rng), 1
    if kind == "turned":
        return turn(X, float(condition.split()[1]), person, rng), 1
    return X, 1


# Features


class PandasWithMemory:
    """pandas for tsfresh, with a qcut that remembers its results.

    change_quantiles cuts every window four times into the same bins, which takes half of the time of tsfresh. The
    features stay exactly the same.
    """

    def __init__(self):
        self.memory = {}

    def __getattr__(self, name):
        return getattr(pd, name)

    def qcut(self, x, q, labels=None):
        if labels is not False:
            return pd.qcut(x, q, labels=labels)
        key = (x.tobytes(), x.dtype.str, tuple(q))
        if key not in self.memory:
            if len(self.memory) > 200:
                self.memory.clear()
            try:
                self.memory[key] = pd.qcut(x, q, labels=labels)
            except ValueError as error:
                self.memory[key] = error
        if isinstance(self.memory[key], ValueError):
            raise self.memory[key]
        return self.memory[key]


def tsfresh_features(X):
    from tsfresh.feature_extraction import feature_calculators

    if not isinstance(feature_calculators.pd, PandasWithMemory):
        feature_calculators.pd = PandasWithMemory()
    return tsfresh_table(X).to_numpy(dtype=float)


def tsfel_features(X, name, fs, train_fs, example):
    """Features of windows at fs, in the columns that the training data at train_fs have."""
    shape = name.endswith("shape")
    domains = ["statistical", "temporal", "spectral", *(["shape"] if shape else [])]
    representations = ("raw", "diff") if shape else ("raw",)
    transformer = tsfel.TSFELTransformer(domains, fs=train_fs, representations=representations, stable_names=True)
    transformer.fit([example.T])
    return transformer.set_params(fs=fs).transform([window.T for window in X])


def block_features(name, X, fs, train_fs, example):
    warnings.filterwarnings("ignore")
    if name.startswith("TSFEL"):
        return tsfel_features(X, name, fs, train_fs, example)
    return catch24(X) if name == "catch22" else tsfresh_features(X)


def features(path, name, X, fs, train_fs, example, parallel):
    """The features of all windows, which are saved in path."""
    if path.exists():
        return np.load(path)
    size = max(1, BLOCKS.get(name, 1200) // X.shape[1])
    blocks = [X[i : i + size] for i in range(0, len(X), size)]
    table = np.vstack(parallel(delayed(block_features)(name, block, fs, train_fs, example) for block in blocks))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, table)
    temporary.replace(path)
    return table


# Models


def predict(train, y, tests, model):
    """The classes that a model predicts for each table of features."""
    warnings.filterwarnings("ignore")
    limit = 1e12  # as in ucr.py

    def clean(table):
        return np.clip(np.where(np.isinf(table), np.sign(table) * limit, table), -limit, limit)

    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if model == "ridge":
        steps += [StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10))]
    else:
        steps += [tsfel.DropCorrelated()] if "DropCorrelated" in model else []
        steps.append(ExtraTreesClassifier(300, random_state=0))
    pipeline = make_pipeline(*steps).fit(clean(train), y)
    return [pipeline.predict(clean(test)) for test in tests]


def predict_minirocket(train, y, tests):
    from aeon.transformations.collection.convolution_based import MiniRocket

    def normal(X):
        return (X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)

    transform = MiniRocket(random_state=0, n_jobs=1).fit(normal(train))
    return predict(transform.transform(normal(train)), y, [transform.transform(normal(X)) for X in tests], "ridge")


def models_of(name):
    return ["ridge", *sorted({model for feature_set, model in METHODS.values() if feature_set == name} - {"ridge"})]


# Datasets


def sample(dataset, folder):
    """The windows, classes, people, positions of the test windows, folds, and the test windows by condition."""
    X, y, _ = ucr.load_activities(dataset, folder)
    # load_activities returns the folds, not the people, so sample the people in the same way
    folder = Path(folder or Path.home() / ".cache" / "tsfel-benchmark") / dataset
    person = np.loadtxt(folder / f"{dataset}_subject_id.csv", dtype=int)
    if len(person) > ucr.HAR_WINDOWS:
        person = person[np.sort(np.random.default_rng(0).choice(len(person), ucr.HAR_WINDOWS, replace=False))]
    rng = np.random.default_rng(1)
    chosen = np.sort(rng.choice(len(y), N_WINDOWS, replace=False))
    X, y, person = X[chosen], y[chosen], person[chosen]
    test = np.sort(rng.choice(N_WINDOWS, N_TEST, replace=False))
    scale = X.std(axis=(0, 2))
    changed = {c: change(X[test], c, scale, person[test]) for c in CONDITIONS}
    return X, y, person, test, list(GroupKFold(5).split(X, y, person)), changed


def activities(dataset, sets, arguments, parallel):
    X, y, person, test, folds, changed = sample(dataset, arguments.data)
    fs = RATES[dataset]
    for name in sets:
        path = arguments.results / f"{dataset}__{name.replace(' ', '_')}.csv"
        if path.exists():
            continue
        if name == "MiniRocket":
            conditions = [c for c in CONDITIONS if c not in NATIVE]
            train_table, tables = X, {c: changed[c][0] for c in conditions}
        else:
            saved = arguments.features / dataset / name.replace(" ", "_")
            train_table = features(saved / "train.npy", name, X, fs, fs, X[0], parallel)
            tables = {"clean": train_table[test]}
            for i, (c, (Z, rate)) in enumerate(changed.items()):
                if c != "clean":
                    tables[c] = features(saved / f"{i}.npy", name, Z, fs * rate, fs, X[0], parallel)
                if c in NATIVE and name == "TSFEL":
                    file = saved / f"{i}_not_told.npy"
                    tables[f"{c}, not told"] = features(file, name, Z, fs, fs, X[0], parallel)
        tasks = [(model, train, np.isin(test, held)) for model in models_of(name) for train, held in folds]
        if name == "MiniRocket":
            results = parallel(
                delayed(predict_minirocket)(X[train], y[train], [t[held] for t in tables.values()])
                for _, train, held in tasks
            )
        else:
            results = parallel(
                delayed(predict)(train_table[train], y[train], [t[held] for t in tables.values()], model)
                for model, train, held in tasks
            )
        rows = [
            pd.DataFrame(
                {"features": name, "model": model, "condition": c, "window": test[held], "person": person[test][held]}
                | {"true": y[test][held], "predicted": predicted}
            )
            for (model, _, held), result in zip(tasks, results, strict=True)
            for c, predicted in zip(tables, result, strict=True)
        ]
        save(pd.concat(rows), dataset, path)


def load_positions(folder):
    """Windows of shape (windows, positions, channels, samples), the activities and the people."""
    path = Path(folder or Path.home() / ".cache" / "tsfel-benchmark") / "dsads.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        urllib.request.urlretrieve(DSADS_URL, temporary)
        temporary.replace(path)
    rng, windows, y, person = np.random.default_rng(0), [], [], []
    with zipfile.ZipFile(path) as archive:
        for a in range(1, 20):
            for p in range(1, 9):
                for s in np.sort(rng.choice(np.arange(1, 61), DSADS_WINDOWS, replace=False)):
                    text = archive.read(f"data/a{a:02}/p{p}/s{s:02}.txt").decode()
                    values = np.loadtxt(io.StringIO(text), delimiter=",")  # 125 samples of 5 x 9 channels
                    windows.append(values.T.reshape(5, 9, -1)[:, :6])  # without the magnetometer
                    y.append(a)
                    person.append(p)
    return np.array(windows), np.array(y), np.array(person)


def positions(sets, arguments, parallel):
    X, y, person = load_positions(arguments.data)
    n = len(y)
    folds = list(GroupKFold(4).split(y, y, person))
    for name in sets:
        path = arguments.results / f"DSADS__{name.replace(' ', '_')}.csv"
        if path.exists():
            continue
        if name == "MiniRocket":
            tables = list(X.transpose(1, 0, 2, 3))
        else:
            saved = arguments.features / "DSADS" / name.replace(" ", "_")
            tables = [
                features(saved / f"{i}.npy", name, X[:, i], 25, 25, X[0, 0], parallel) for i in range(len(POSITIONS))
            ]
        sources = [[i] for i in range(5)] + [[j for j in range(5) if j != i] for i in range(5)]
        tasks = [(m, s, train, held) for m in models_of(name) for s in sources for train, held in folds]
        function = predict_minirocket if name == "MiniRocket" else predict

        def calls(
            name=name, tables=tables, tasks=tasks, function=function
        ):  # one at a time, because the tables take a lot of memory
            for model, source, train, held in tasks:
                targets = range(5) if len(source) == 1 else [i for i in range(5) if i not in source]
                # As many training windows from four positions as from one
                pieces = np.array_split(np.random.default_rng(0).permutation(train), len(source))
                table = np.concatenate([tables[i][piece] for i, piece in zip(source, pieces, strict=True)])
                tests, extra = [tables[i][held] for i in targets], [] if name == "MiniRocket" else [model]
                yield delayed(function)(table, y[np.concatenate(pieces)], tests, *extra)

        results = parallel(calls())
        rows = []
        for (model, source, _, held), result in zip(tasks, results, strict=True):
            targets = range(5) if len(source) == 1 else [i for i in range(5) if i not in source]
            for target, predicted in zip(targets, result, strict=True):
                origin = POSITIONS[source[0]] if len(source) == 1 else "the other four"
                rows.append(
                    pd.DataFrame(
                        {"features": name, "model": model, "condition": f"{origin} -> {POSITIONS[target]}"}
                        | {"window": np.arange(n)[held], "person": person[held]}
                        | {"true": y[held], "predicted": predicted}
                    )
                )
        save(pd.concat(rows), "DSADS", path)


def save(table, dataset, path):
    table.insert(0, "dataset", dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)
    print(f"{path.stem}: done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=[*RATES, "DSADS"])
    parser.add_argument("--sets", nargs="+", default=list(METHODS))
    parser.add_argument("--jobs", type=int, default=-1, help="processes")
    parser.add_argument("--data", help="folder with the datasets (default: a cache folder)")
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "robustness")
    parser.add_argument("--features", type=Path, default=Path.home() / ".cache" / "tsfel-benchmark" / "features")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    with Parallel(arguments.jobs, pre_dispatch="n_jobs") as parallel:
        for dataset in arguments.datasets:
            if dataset == "DSADS":
                positions(arguments.sets, arguments, parallel)
            else:
                activities(dataset, arguments.sets, arguments, parallel)


if __name__ == "__main__":
    main()
