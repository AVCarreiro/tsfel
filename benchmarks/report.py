"""Summarise the results of ucr.py: mean accuracy, ranks, wins and significance. See README.md."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def read(path):
    """The results in the folder that ucr.py writes, or in the file that --output of this script writes."""
    if path.is_file():
        return pd.read_csv(path)
    return pd.concat([pd.read_csv(path) for path in sorted(path.glob("*__*.csv"))], ignore_index=True)


def accuracy_table(results, model, reference=True):
    """Mean accuracy over the splits of each dataset (rows) for each feature set (columns)."""
    chosen = results[(results.model == model) & (results.features != "MiniRocket")]
    if reference:
        chosen = pd.concat([chosen, results[results.features == "MiniRocket"]])
    table = chosen.pivot_table(index="dataset", columns="features", values="accuracy")
    return table.dropna()  # only datasets that every feature set has finished


def summary(table):
    ranks = pd.DataFrame(rankdata(-table.round(6), axis=1), index=table.index, columns=table.columns)
    return pd.DataFrame({"mean": table.mean(), "median": table.median(), "rank": ranks.mean()}).sort_values("rank")


def compare(table, pairs):
    """Paired comparison over the datasets, with Holm's correction for the number of pairs."""
    rows, generator = [], np.random.default_rng(0)
    for a, b in pairs:
        difference = (table[a] - table[b]).round(6).to_numpy()
        means = generator.choice(difference, (10000, len(difference))).mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        p = wilcoxon(difference).pvalue if difference.any() else 1.0
        wins, losses = (difference > 0).sum(), (difference < 0).sum()
        rows.append((a, b, difference.mean(), low, high, wins, len(difference) - wins - losses, losses, p))
    columns = ["a", "b", "a - b", "low", "high", "wins", "ties", "losses", "p"]
    frame = pd.DataFrame(rows, columns=columns)
    order = frame.p.argsort().to_numpy()
    holm = np.maximum.accumulate(frame.p.to_numpy()[order] * np.arange(len(frame), 0, -1))
    frame.loc[order, "p (Holm)"] = np.minimum(holm, 1)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "ucr_results.csv")
    parser.add_argument("--output", help="CSV file for the mean accuracy per dataset, feature set and model")
    arguments = parser.parse_args()
    results = read(arguments.results)
    if arguments.output:
        keys = ["dataset", "features", "model", "windows", "channels", "length", "n_features", "ms_per_window"]
        keys, scores = [key for key in keys if key in results], [s for s in ("accuracy", "macro_f1") if s in results]
        means = results.groupby(keys, dropna=False)[scores].mean().reset_index()
        means.round({"accuracy": 6, "macro_f1": 6, "ms_per_window": 4}).to_csv(arguments.output, index=False)
    pairs = [
        ("TSFEL raw+diff", "TSFEL"),
        ("TSFEL", "tsfresh"),
        ("TSFEL raw+diff", "tsfresh"),
        ("TSFEL raw+diff+shape", "TSFEL raw+diff"),
        ("TSFEL raw+diff+shape", "tsfresh"),
        ("TSFEL", "catch22"),
        ("TSFEL raw+diff", "catch22 raw+diff"),
        ("catch22 raw+diff", "catch22"),
        ("TSFEL", "TSFEL released"),
    ]
    for model in results.model.unique():
        table = accuracy_table(results, model)
        present = [pair for pair in pairs if set(pair) <= set(table.columns)]
        print(f"\n{model}, {len(table)} datasets\n{summary(table).round(4).to_string()}\n")
        print(compare(table, present).round(4).to_string(index=False))

    print("\nBest of each: TSFEL after DropCorrelated against tsfresh with all features")
    dropped, plain = accuracy_table(results, "trees, DropCorrelated"), accuracy_table(results, "trees")
    ours = [name for name in ("TSFEL raw+diff", "TSFEL raw+diff+shape") if name in dropped]
    best = dropped[ours].assign(tsfresh=plain["tsfresh"])
    print(compare(best, [(name, "tsfresh") for name in ours]).round(4).to_string(index=False))

    cost = results.drop_duplicates(["dataset", "features"])
    cost = cost[cost.dataset.isin(accuracy_table(results, "trees").index)]
    hours = (cost.ms_per_window * cost.windows).groupby(cost.features).sum() / 3.6e6
    rows = {"features": cost.groupby("features").n_features.median(), "hours on one core": hours}
    print(f"\nExtraction\n{pd.DataFrame(rows).drop('MiniRocket', errors='ignore').round(3).to_string()}")


if __name__ == "__main__":
    main()
