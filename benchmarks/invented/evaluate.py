"""The final test of PLAN.md: the invented features on datasets that this project had never used.

python benchmarks/invented/evaluate.py --data FOLDER --output accuracy.csv
python benchmarks/invented/evaluate.py --output accuracy.csv --report
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))  # ucr.py sets one thread per process, so it comes before NumPy

from ucr import extract_all, resamples, score, score_minirocket, tsfel_shape  # noqa: I001

import argparse
import re
import urllib.request
import warnings

import numpy as np
import pandas as pd
from features import invented
from joblib import Parallel, delayed
from report import compare
from sklearn.model_selection import StratifiedShuffleSplit

REDUX = """AconityMINIPrinterLarge AconityMINIPrinterSmall AllGestureWiimoteX AllGestureWiimoteY AllGestureWiimoteZ
AsphaltObstaclesUni AsphaltPavementTypeUni AsphaltRegularityUni Colposcopy DodgerLoopDay DodgerLoopGame DodgerLoopWeekend
ElectricDeviceDetection GestureMidAirD1 GestureMidAirD2 GestureMidAirD3 GesturePebbleZ1 GesturePebbleZ2 KeplerLightCurves
MelbournePedestrian PLAID PhoneHeartbeatSound PickupGestureWiimoteZ ShakeGestureWiimoteZ SharePriceIncrease
Tools""".split()
MONSTER = (
    """AudioMNIST-DS CornellWhaleChallenge FruitFlies InsectSound LakeIce Pedestrian Traffic WhaleSounds""".split()
)
FAMILIES = "Aconity|AllGestureWiimote|Asphalt|DodgerLoop|GestureMidAir|GesturePebble"
MODEL, WINDOWS, SPLITS = "trees, DropCorrelated", 4000, 10


def load_redux(name, folder):
    """The equal-length version without missing values, and the archive's own split followed by nine random ones."""
    from aeon.datasets import load_classification

    options = {"extract_path": str(folder), "load_equal_length": True, "load_no_missing": True}
    (X, y), (X_test, y_test) = [load_classification(name, split=split, **options)[:2] for split in ("train", "test")]
    n_train, y = len(y), np.concatenate([y, y_test])
    return np.concatenate([X, X_test]).astype(float), y, list(resamples(y, n_train, SPLITS))


def load_monster(name, folder):
    """A sample of the windows, and ten random splits into halves."""
    paths = [folder / name / f"{name}_{part}.npy" for part in "Xy"]
    for path in paths:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/monster-monash/{name}/resolve/main/{path.name}"
            urllib.request.urlretrieve(url, path)
    X, y = np.load(paths[0], mmap_mode="r"), np.load(paths[1])
    chosen = np.sort(np.random.default_rng(0).choice(len(y), min(WINDOWS, len(y)), replace=False))
    classes, counts = np.unique(y[chosen], return_counts=True)
    chosen = chosen[np.isin(y[chosen], classes[counts > 1])]  # a class needs a window on both sides of a split
    X, y = np.array(X[chosen], dtype=float), y[chosen]
    return X, y, list(StratifiedShuffleSplit(SPLITS, train_size=0.5, random_state=0).split(y, y))


def all_invented(X):
    return np.hstack(list(invented(X).values()))


def run(name, folder):
    X, y, splits = (load_monster if name in MONSTER else load_redux)(name, folder)
    assert X.shape[1] == 1 and np.isfinite(X).all(), f"{name} has several channels or missing values"
    baseline, seconds = extract_all(tsfel_shape, X, 200, -1)
    extra, extra_seconds = extract_all(all_invented, X, 200, -1)
    tables = {"TSFEL": baseline, "TSFEL + invented": np.hstack([baseline, extra])}
    tasks = [(features, i) for features in tables for i in range(SPLITS)]
    scores = Parallel(-1)(delayed(score)(tables[f], [], y, *splits[i], i, MODEL) for f, i in tasks)
    scores += Parallel(2)(delayed(score_minirocket)(X, y, *split, i) for i, split in enumerate(splits))
    tasks += [("MiniRocket", i) for i in range(SPLITS)]
    rows = [(name, features, i, s[0], s[1]) for (features, i), s in zip(tasks, scores, strict=True)]
    frame = pd.DataFrame(rows, columns=["dataset", "features", "split", "accuracy", "macro_f1"])
    cost = {"TSFEL": seconds, "TSFEL + invented": seconds + extra_seconds}
    frame["ms_per_window"] = frame.features.map(cost) * 1000 / len(X)
    return frame.assign(windows=len(X), length=X.shape[-1], classes=len(np.unique(y)))


def report(results):
    wide = results.pivot_table(index="dataset", columns="features", values="accuracy")
    family = [match[0] if (match := re.match(FAMILIES, name)) else name for name in wide.index]
    pairs = [("TSFEL + invented", "TSFEL"), ("TSFEL + invented", "MiniRocket"), ("TSFEL", "MiniRocket")]
    for title, table in (("Datasets", wide), ("Families", wide.groupby(family).mean())):
        print(f"\n{title}: {len(table)}\n{table.mean().round(4).to_string()}\n")
        print(compare(table, pairs).round(4).to_string(index=False))
    print(f"\n{wide.round(3).to_string()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache" / "tsfel-benchmark")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=REDUX + MONSTER)
    parser.add_argument("--report", action="store_true", help="only summarise the output file")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    done = pd.read_csv(arguments.output) if arguments.output.exists() else pd.DataFrame()
    for name in [] if arguments.report else arguments.datasets:
        if len(done) and name in set(done.dataset):
            continue
        try:
            done = pd.concat([done, run(name, arguments.data)], ignore_index=True)
        except Exception as error:  # reported and left out, as the plan says
            print(f"{name} is left out: {error!r}", flush=True)
            continue
        done.to_csv(arguments.output, index=False)
        print(name, "done", flush=True)
    report(done)


if __name__ == "__main__":
    main()
