"""Test signals that do not depend on the direction of the sensor. See ORIENTATION.md. Run robustness.py first."""

import robustness as rb  # isort: skip  # sets one thread per process, before NumPy is imported

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.transform import Rotation
from sklearn.model_selection import GroupKFold

GRAVITY = {"UCIActivity": 2}  # the triad that measures acceleration with gravity, if it is not the first
CONFIRMATION = ["USCActivity", "WISDM2"]
VARIANTS = ["axes", "axes + magnitude", "axes + direction-free", "direction-free"]
TURNED = "axes, turned in training"


def direction_free(X, gravity=0):
    """The magnitude, vertical part and horizontal length of every triad. X has shape (windows, channels, samples)."""
    n, n_channels, length = X.shape
    triads = X.reshape(n, n_channels // 3, 3, length)
    down = triads[:, gravity].mean(axis=-1)
    down = down / np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-12)
    magnitude = np.linalg.norm(triads, axis=2)
    vertical = np.einsum("ni,ntil->ntl", down, triads)
    horizontal = np.linalg.norm(triads - vertical[:, :, None] * down[:, None, :, None], axis=2)
    return np.stack([magnitude, vertical, horizontal], axis=2).reshape(n, n_channels, length)


def turn_each(X):
    """Every window turned about its own random axis, by up to 90 degrees."""
    rng = np.random.default_rng(0)
    axes = rng.standard_normal((len(X), 3))
    axes *= np.radians(rng.uniform(0, 90, (len(X), 1))) / np.linalg.norm(axes, axis=1, keepdims=True)
    triads = X.reshape(len(X), X.shape[1] // 3, 3, -1)
    return np.einsum("nij,ntjl->ntil", Rotation.from_rotvec(axes).as_matrix(), triads).reshape(X.shape)


def combine(axes, free, variant, n_channels):
    """The columns of a variant. The columns of every channel are together, in the order of the channels."""
    if variant == "axes":
        return axes
    magnitude = free.reshape(len(free), n_channels, -1)[:, ::3].reshape(len(free), -1)
    parts = {"axes + magnitude": [axes, magnitude], "axes + direction-free": [axes, free], "direction-free": [free]}
    return np.hstack(parts[variant])


def frame(name, variant, condition, window, person, true, predicted):
    return pd.DataFrame(
        {"method": f"{name}, {variant}", "condition": condition, "window": window, "person": person}
        | {"true": true, "predicted": predicted}
    )


def activities(dataset, name, variants, conditions, arguments, parallel):
    X, y, person, test, folds, changed = rb.sample(dataset, arguments.data)
    fs, gravity, n_channels = rb.RATES[dataset], GRAVITY.get(dataset, 0), X.shape[1]
    old = arguments.features / dataset / name.replace(" ", "_")
    new = arguments.features / f"{dataset}_direction_free" / name.replace(" ", "_")

    F = direction_free(X, gravity)
    train = (np.load(old / "train.npy"), rb.features(new / "train.npy", name, F, fs, fs, F[0], parallel))
    tables = {"clean": tuple(table[test] for table in train)}
    for condition in conditions:
        if condition != "clean":
            (Z, rate), i = changed[condition], rb.CONDITIONS.index(condition)
            free = rb.features(new / f"{i}.npy", name, direction_free(Z, gravity), fs * rate, fs, F[0], parallel)
            tables[condition] = (np.load(old / f"{i}.npy"), free)

    rows = []
    for variant in variants:
        turned = variant == TURNED
        columns = "axes" if turned else variant
        table = combine(*train, columns, n_channels)
        extra = rb.features(new / "turned.npy", name, turn_each(X), fs, fs, X[0], parallel) if turned else None
        tests = {c: combine(*pair, columns, n_channels) for c, pair in tables.items()}
        calls = []
        for fold, held in folds:
            held = np.isin(test, held)
            fitted = np.vstack([table[fold], extra[fold]]) if turned else table[fold]
            labels = np.tile(y[fold], 2) if turned else y[fold]
            calls.append(delayed(rb.predict)(fitted, labels, [t[held] for t in tests.values()], "trees"))
        for (_, held), result in zip(folds, parallel(calls), strict=True):
            held = np.isin(test, held)
            for condition, predicted in zip(tests, result, strict=True):
                rows.append(frame(name, variant, condition, test[held], person[test][held], y[test][held], predicted))
    return pd.concat(rows)


def positions(name, variants, arguments, parallel):
    X, y, person = rb.load_positions(arguments.data)
    old = arguments.features / "DSADS" / name.replace(" ", "_")
    new = arguments.features / "DSADS_direction_free" / name.replace(" ", "_")
    pairs = []
    for i in range(5):
        F = direction_free(X[:, i])
        # The columns are those of the first window of the first position, as in robustness.py
        example = direction_free(X[:1, 0])[0]
        pairs.append((np.load(old / f"{i}.npy"), rb.features(new / f"{i}.npy", name, F, 25, 25, example, parallel)))
    rows, folds = [], list(GroupKFold(4).split(y, y, person))
    for variant in variants:
        tables = [combine(*pair, variant, X.shape[2]) for pair in pairs]
        tasks = [(source, fold, held) for source in range(5) for fold, held in folds]
        results = parallel(
            delayed(rb.predict)(tables[source][fold], y[fold], [table[held] for table in tables], "trees")
            for source, fold, held in tasks
        )
        for (source, _, held), result in zip(tasks, results, strict=True):
            for target, predicted in enumerate(result):
                condition = f"{rb.POSITIONS[source]} -> {rb.POSITIONS[target]}"
                rows.append(frame(name, variant, condition, held, person[held], y[held], predicted))
    return pd.concat(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=[*rb.RATES, "DSADS"])
    parser.add_argument("--others", metavar="VARIANT", help="run tsfresh and catch22 with this variant instead")
    parser.add_argument("--jobs", type=int, default=-1, help="processes")
    parser.add_argument("--data", help="folder with the datasets (default: a cache folder)")
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "robustness" / "orientation")
    parser.add_argument("--features", type=Path, default=Path.home() / ".cache" / "tsfel-benchmark" / "features")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    names = ["catch22", "tsfresh"] if arguments.others else ["TSFEL"]
    with Parallel(arguments.jobs, pre_dispatch="n_jobs") as parallel:
        for dataset in arguments.datasets:
            for name in names:
                path = arguments.results / f"{dataset}__{name}.csv"
                if path.exists():
                    continue
                if dataset == "DSADS":
                    table = positions(name, VARIANTS, arguments, parallel)
                elif arguments.others:
                    conditions = ["clean", *rb.FAMILIES["orientation"]]
                    table = activities(dataset, name, ["axes", arguments.others], conditions, arguments, parallel)
                else:
                    conditions = [c for c in rb.CONDITIONS if c not in rb.NATIVE]
                    table = activities(dataset, name, [*VARIANTS, TURNED], conditions, arguments, parallel)
                rb.save(table, dataset, path)


if __name__ == "__main__":
    main()
