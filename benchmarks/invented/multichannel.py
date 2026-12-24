"""The multichannel test of PLAN_MULTICHANNEL.md.

python benchmarks/invented/multichannel.py --data FOLDER --output multichannel_accuracy.csv
python benchmarks/invented/multichannel.py --output multichannel_accuracy.csv --report
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))  # ucr.py sets one thread per process, so it comes before NumPy

from ucr import extract_all, score, score_minirocket, scores, tsfel_shape  # noqa: I001

import argparse
import json
import re
import urllib.request
import warnings

import numpy as np
import pandas as pd
from features import invented
from joblib import Parallel, delayed
from report import compare
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WINDOWS, CHANNELS, REPETITIONS, MODEL = 2000, 64, 5, "trees, DropCorrelated"
USED = {"AppliancesEnergy_disc", "UCIActivity", "USCActivity", "WISDM", "WISDM2"}  # in this project
FAMILIES = "Asphalt|BIDMC32|BeijingPM|Bone|HouseholdPowerConsumption"


def untouched():
    from aeon.datasets import tsc_datasets

    return sorted(
        set(tsc_datasets.multiverse_core) - set(tsc_datasets.univariate) - set(tsc_datasets.multivariate) - USED
    )


def download(name, folder):
    """The paths of the training and the test file, in the equal-length or no-missing-value version if there is one."""
    from aeon.datasets.tsc_datasets import tsc_zenodo

    versions = ("_eq_nmv", "_eq", "_nmv", "")
    for version in versions:
        paths = [folder / f"{name}{version}_{part}.ts" for part in ("TRAIN", "TEST")]
        if all(path.exists() for path in paths):
            return paths
    record = f"https://zenodo.org/api/records/{tsc_zenodo[name]}"
    with urllib.request.urlopen(record, timeout=60) as reply:
        files = {file["key"]: file["links"]["self"] for file in json.load(reply)["files"]}
    version = next(v for v in versions if f"{name}{v}_TRAIN.ts" in files)
    paths = []
    for part in ("TRAIN", "TEST"):
        path = folder / f"{name}{version}_{part}.ts"
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            urllib.request.urlretrieve(files[path.name], temporary)
            temporary.replace(path)
        paths.append(path)
    return paths


def data_lines(path):
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if line.strip().lower() == "@data":
                break
        yield from (line for line in file if line.strip())


def read(path):
    """A random sample of the windows of a .ts file, and their classes. The file is never in memory as a whole."""
    count = sum(1 for _ in data_lines(path))
    generator = np.random.default_rng(0)
    chosen = set(generator.choice(count, WINDOWS, replace=False).tolist() if count > WINDOWS else range(count))
    windows, classes, channels = [], [], None
    for i, line in enumerate(data_lines(path)):
        if i not in chosen:
            continue
        *row, label = line.strip().replace("?", "nan").split(":")
        if channels is None:
            channels = range(len(row))
            if len(row) > CHANNELS:
                channels = np.sort(np.random.default_rng(0).choice(len(row), CHANNELS, replace=False))
        windows.append([np.array(row[c].split(","), dtype=float) for c in channels])
        classes.append(label.strip())
    if len({len(channel) for window in windows for channel in window}) > 1:
        raise ValueError("windows of unequal length")
    return np.array(windows), np.array(classes)


def fill(X):
    """Interpolate missing values within each channel."""
    X = np.where(np.isfinite(X), X, np.nan)
    time = np.arange(X.shape[-1])
    for i, j in np.argwhere(np.isnan(X).any(axis=-1)):
        known = np.isfinite(X[i, j])
        X[i, j] = np.interp(time, time[known], X[i, j, known]) if known.any() else 0
    return X


def load(name, folder):
    (X, y), (X_test, y_test) = [read(path) for path in download(name, folder)]
    if X.shape[1] < 2 or X.shape[1:] != X_test.shape[1:]:
        raise ValueError(f"one channel, or windows of unequal shape: {X.shape[1:]} and {X_test.shape[1:]}")
    n_train, X, y = len(y), np.concatenate([X, X_test]), np.concatenate([y, y_test])
    return fill(X), y, (np.arange(n_train), np.arange(n_train, len(y)))


def all_invented(X):
    return np.hstack([values for j in range(X.shape[1]) for values in invented(X[:, j : j + 1]).values()])


def score_unscaled(X, y, train, test, seed):
    """MiniRocket on the windows as they are."""
    from aeon.transformations.collection.convolution_based import MiniRocket

    X = np.pad(X, ((0, 0), (0, 0), (0, max(0, 9 - X.shape[-1]))))
    transform = MiniRocket(random_state=seed, n_jobs=1).fit(X[train])
    model = make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10)))
    return scores(model.fit(transform.transform(X[train]), y[train]), transform.transform(X[test]), y[test])


def tables(X):
    baseline, _ = extract_all(tsfel_shape, X, 200, -1)
    extra, _ = extract_all(all_invented, X, 200, -1)
    return {"TSFEL": baseline, "TSFEL + invented": np.hstack([baseline, extra])}


def workers(features):
    """Processes that fit in memory, as each needs several copies of the features."""
    return int(max(1, min(4, 2.6e9 // features.nbytes)))


def run(name, folder):
    X, y, split = load(name, folder)
    rows = []
    for features, table in tables(X).items():
        results = Parallel(workers(table))(
            delayed(score)(table, [], y, *split, seed, MODEL) for seed in range(REPETITIONS)
        )
        rows += [(name, features, seed, *result) for seed, result in enumerate(results)]
    for features, function in (("MiniRocket", score_minirocket), ("MiniRocket, unscaled", score_unscaled)):
        results = Parallel(max(1, min(4, int(1.5e9 // X.nbytes))))(
            delayed(function)(X, y, *split, seed) for seed in range(REPETITIONS)
        )
        rows += [(name, features, seed, *result) for seed, result in enumerate(results)]
    frame = pd.DataFrame(rows, columns=["dataset", "features", "seed", "accuracy", "macro_f1"])
    return frame.assign(
        train=len(split[0]), test=len(split[1]), channels=X.shape[1], length=X.shape[2], classes=len(np.unique(y))
    )


def report(results):
    wide = results.pivot_table(index="dataset", columns="features", values="accuracy").dropna()
    family = [match[0] if (match := re.match(FAMILIES, name)) else name for name in wide.index]
    new = "TSFEL + invented"
    pairs = [(new, "TSFEL"), *[(a, b) for a in (new, "TSFEL") for b in wide if b.startswith("MiniRocket")]]
    for title, table in (("Datasets", wide), ("Families", wide.groupby(family).mean())):
        print(f"\n{title}: {len(table)}\n{table.mean().round(4).to_string()}\n")
        print(compare(table, pairs).round(4).to_string(index=False))
    print(f"\n{wide.round(3).to_string()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache" / "tsfel-benchmark")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--report", action="store_true", help="only summarise the output file")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    done = pd.read_csv(arguments.output) if arguments.output.exists() else pd.DataFrame()
    for name in [] if arguments.report else arguments.datasets or untouched():
        if len(done) and name in set(done.dataset):
            continue
        try:
            done = pd.concat([done, run(name, arguments.data)], ignore_index=True)
        except ValueError as error:  # reported and left out, as the plan says
            print(f"{name} is left out: {error}", flush=True)
            continue
        done.to_csv(arguments.output, index=False)
        print(name, "done", flush=True)
    report(done)


if __name__ == "__main__":
    main()
