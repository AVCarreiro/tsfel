"""Compare the saved features with the 561 that the authors of UCI HAR designed for it. See README.md."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from ucr import MODELS, score

FEATURE_SETS = ["TSFEL", "TSFEL raw+diff", "TSFEL raw+diff+shape", "catch22", "catch22 raw+diff", "tsfresh"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="the folder 'UCI HAR Dataset' of the original download")
    parser.add_argument("features", type=Path, help="the folder that ucr.py --archive har --features wrote")
    parser.add_argument("--output", help="CSV file for the table")
    arguments = parser.parse_args()

    def read(name):
        return np.concatenate([np.loadtxt(arguments.data / s / f"{name}_{s}.txt") for s in ("train", "test")])

    # ucr.py has the results of the other feature sets by person. UCIActivity holds the same windows in the same order
    y, person = read("y").astype(int), read("subject").astype(int)
    n_train = len(np.loadtxt(arguments.data / "train" / "y_train.txt"))
    splits = [(np.arange(n_train), np.arange(n_train, len(y))), *GroupKFold(5).split(y, y, person)]
    tables = {"Authors' features": read("X")}
    for name in FEATURE_SETS:
        tables[name] = np.load(arguments.features / f"UCIActivity__{name.replace(' ', '_')}.npy")

    models = [model for model in MODELS if model != "trees, no tie features"]
    tasks = [
        (name, model, i)
        for name in tables
        for model in models
        for i in range(len(splits) if name == "Authors' features" else 1)
    ]
    results = Parallel(2)(delayed(score)(tables[name], [], y, *splits[i], i, model) for name, model, i in tasks)
    rows = [
        (name, model, "official" if i == 0 else "by person", accuracy)
        for (name, model, i), (accuracy, _) in zip(tasks, results, strict=True)
    ]
    table = pd.DataFrame(rows, columns=["features", "model", "split", "accuracy"])
    table = table.groupby(["features", "model", "split"], sort=False).accuracy.mean().unstack(["split", "model"])
    print(table.round(4).to_string())
    if arguments.output:
        table.to_csv(arguments.output)


if __name__ == "__main__":
    main()
