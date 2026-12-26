"""Compare the invented move_pairs with the feature of hctsa that is closest to it. See HCTSA_PLAN.md.

pip install pyhctsa==2.0.0
python benchmarks/invented/hctsa_moves.py --output benchmarks/invented/hctsa_accuracy.csv [--report]
"""

from evaluate import FAMILIES, MODEL, MONSTER, REDUX, SPLITS, load_monster, load_redux  # noqa: I001 (sets threads)

import argparse
import re
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from features import gaps, invented, move_pairs, standardise
from joblib import Parallel, delayed
from report import compare
from ucr import extract_all, score, tsfel_shape

PAIRS = ["".join(pair) for pair in product("abc", repeat=2)]


def hctsa_pairs(X, lags):
    """The shares of the nine pairs of changes, by hctsa's own code, at each lag."""
    from pyhctsa.operations.symbolic import motif_three

    rows = []
    for z in standardise(X[:, 0]):
        words = [motif_three(z, "diffquant", lag) for lag in lags]
        rows.append([w[pair] if isinstance(w, dict) else np.nan for w in words for pair in PAIRS])
    return np.nan_to_num(np.array(rows, dtype=float))


def new_features(X):
    """All columns that are added to TSFEL: move pairs, hctsa at the same gaps, hctsa as shipped, the other seven."""
    eight = invented(X)
    others = [values for name, values in eight.items() if name != "move_pairs"]
    same = hctsa_pairs(X, [int(gap) for gap in gaps(X.shape[-1], 4, 6)])
    return np.hstack([move_pairs(standardise(X[:, 0])), same, hctsa_pairs(X, [1, "ac1e"]), *others])


def run(name, folder, check):
    X, y, splits = (load_monster if name in MONSTER else load_redux)(name, folder)
    base, _ = extract_all(tsfel_shape, X, 200, -1)
    new, _ = extract_all(new_features, X, 200, -1)
    moves, same, shipped, others = np.split(new, [36, 72, 90], axis=1)
    sets = {
        "move pairs": [moves],
        "hctsa, same gaps": [same],
        "hctsa, as shipped": [shipped],
        "eight, hctsa swapped in": [same, others],
    }
    if check:  # reproduce the published scores: the invented features in their original order
        sets = {"TSFEL": [], "TSFEL + invented": [moves, others]}
    tables = {key: np.hstack([base, *parts]) for key, parts in sets.items()}
    tasks = [(key, i) for key in tables for i in range(SPLITS)]
    scores = Parallel(-1)(delayed(score)(tables[key], [], y, *splits[i], i, MODEL) for key, i in tasks)
    rows = [(name, key, i, *s) for (key, i), s in zip(tasks, scores, strict=True)]
    return pd.DataFrame(rows, columns=["dataset", "features", "split", "accuracy", "macro_f1"])


def report(results):
    published = pd.read_csv(Path(__file__).parent / "final_accuracy.csv")
    published = published[published.features != "MiniRocket"]
    wide = pd.concat([results, published]).pivot_table(index="dataset", columns="features", values="accuracy").dropna()
    family = [match[0] if (match := re.match(FAMILIES, name)) else name for name in wide.index]
    pairs = [
        ("move pairs", "hctsa, same gaps"),
        ("move pairs", "hctsa, as shipped"),
        ("move pairs", "TSFEL"),
        ("hctsa, same gaps", "TSFEL"),
        ("hctsa, as shipped", "TSFEL"),
        ("TSFEL + invented", "eight, hctsa swapped in"),
        ("eight, hctsa swapped in", "TSFEL"),
        ("TSFEL + invented", "move pairs"),
    ]
    for title, table in (("Datasets", wide), ("Families", wide.groupby(family).mean())):
        print(f"\n{title}: {len(table)}\n{table.mean().round(4).to_string()}\n")
        print(compare(table, pairs).round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache" / "tsfel-benchmark")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=REDUX + MONSTER)
    parser.add_argument("--check", action="store_true", help="only reproduce the published scores of these datasets")
    parser.add_argument("--report", action="store_true", help="only summarise the output file")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    done = pd.read_csv(arguments.output) if arguments.output.exists() else pd.DataFrame()
    for name in [] if arguments.report else arguments.datasets:
        if len(done) and name in set(done.dataset):
            continue
        done = pd.concat([done, run(name, arguments.data, arguments.check)], ignore_index=True)
        done.to_csv(arguments.output, index=False)
        print(name, "done", flush=True)
    if not arguments.check:
        report(done)


if __name__ == "__main__":
    main()
