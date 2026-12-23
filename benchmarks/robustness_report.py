"""Summarise the predictions of robustness.py. See ROBUSTNESS.md."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from robustness import CONDITIONS, FAMILIES, METHODS, NATIVE, NOT_TOLD, POSITIONS, RATES

N_BOOTSTRAP = 2000


def read(folder):
    """One row per prediction. The method is the feature set, followed by the model if it is not the primary one."""
    table = pd.concat([pd.read_csv(path) for path in sorted(folder.glob("*__*.csv"))], ignore_index=True)
    primary = table.features.map({name: model for name, (_, model) in METHODS.items()})
    table["method"] = table.features.where(table.model == primary, table.features + ", " + table.model)
    not_told = table.condition.str.endswith(", not told")
    table.loc[not_told, "method"] = table.method[not_told].str.replace("TSFEL", NOT_TOLD, n=1)
    table["condition"] = table.condition.str.removesuffix(", not told")
    table["correct"] = (table.true == table.predicted).astype(float)
    return table


def replicates(table):
    """Accuracy by dataset, condition and method (rows): the estimate, and then one column per bootstrap sample."""
    parts = []
    for dataset, rows in table.groupby("dataset"):
        people = np.sort(rows.person.unique())
        drawn = np.random.default_rng(0).multinomial(
            len(people), np.full(len(people), 1 / len(people)), size=N_BOOTSTRAP
        )
        weights = np.vstack([np.ones(len(people)), drawn])  # the first is the data as they are
        keys = ["condition", "method", "person"]
        cells = rows.groupby(keys).correct.agg(["sum", "count"]).unstack("person", fill_value=0)
        correct, count = (cells[name].reindex(columns=people).to_numpy(float) for name in ("sum", "count"))
        frame = pd.DataFrame(correct @ weights.T / (count @ weights.T), index=cells.index)
        parts.append(pd.concat({dataset: frame}, names=["dataset"]))
    return pd.concat(parts)


def position_family(cells):
    """Mean accuracy on the position of the training data, on each other one, and on one after training on four."""
    cells = cells.xs("DSADS")
    pairs = {"clean": [], "position": [], "position, trained on four": []}
    for condition in cells.index.unique("condition"):
        source, target = condition.split(" -> ")
        kind = "clean" if source == target else "position" if source in POSITIONS else "position, trained on four"
        pairs[kind].append(condition)
    return {
        kind: cells[cells.index.get_level_values("condition").isin(names)].groupby("method").mean()
        for kind, names in pairs.items()
    }


def families(cells):
    """Accuracy by family and method (rows), with one column per bootstrap sample."""
    four = cells[cells.index.get_level_values("dataset").isin(list(RATES))]
    by_condition = four.groupby(["condition", "method"]).mean()

    def mean(names):
        return by_condition[by_condition.index.get_level_values("condition").isin(names)].groupby("method").mean()

    table = {"clean": mean(["clean"])} | {name: mean(names) for name, names in FAMILIES.items()}
    table["rate, native"] = mean(NATIVE)
    positions = position_family(cells)
    table["position, clean"] = positions.pop("clean")
    table |= positions
    table["mean of five"] = sum(table[name] for name in [*FAMILIES, "position"]) / 5
    clean = (4 * table["clean"] + table["position, clean"]) / 5
    table["drop from clean"] = clean - table["mean of five"]
    return pd.concat({name: frame.dropna() for name, frame in table.items()}, names=["family"])


def by_distance(cells):
    """Accuracy on DSADS by how far the test position is from the position of the training data."""

    def distance(condition):
        source, target = condition.split(" -> ")
        if source == target:
            return "same position"
        if source not in POSITIONS:
            return "trained on the other four"
        same_limb = "torso" not in (source, target) and source.split()[1] == target.split()[1]
        return "same limb, other side" if same_limb else "other body part"

    table = cells.xs("DSADS")[0].unstack("method")
    return table.groupby(table.index.map(distance)).mean()


def interval(samples):
    low, high = np.percentile(samples.iloc[1:], [2.5, 97.5])
    return samples.iloc[0], low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "robustness")
    parser.add_argument("--output", type=Path, help="folder for the tables as CSV files")
    arguments = parser.parse_args()
    cells = replicates(read(arguments.results))
    summary = families(cells)

    order = list(summary.index.unique("family"))
    print("Accuracy (%)\n", (100 * summary[0]).unstack("family")[order].round(1).to_string(), "\n")
    rows = []
    methods = set(summary.index.unique("method"))
    pairs = [("TSFEL", b) for b in ("tsfresh", "catch22", "MiniRocket", "TSFEL raw+diff+shape", NOT_TOLD)]
    pairs += [("TSFEL raw+diff+shape", b) for b in ("tsfresh", "catch22", "MiniRocket")]
    pairs += [(f"{a}, ridge", b) for a in ("TSFEL",) for b in ("tsfresh, ridge", "catch22, ridge", "MiniRocket")]
    for a, b in pairs:
        for family in order:
            if {a, b} <= methods and (family, a) in summary.index and (family, b) in summary.index:
                rows.append((a, b, family, *interval(summary.loc[(family, a)] - summary.loc[(family, b)])))
    difference = pd.DataFrame(rows, columns=["a", "b", "family", "a - b", "low", "high"])
    difference["clear"] = (difference.low > 0) | (difference.high < 0)
    values = ["a - b", "low", "high"]
    print(difference.assign(**(100 * difference[values]).round(1)).to_string(index=False), "\n")

    by_condition = cells[0].unstack("method")
    main_methods = [name for name in [*METHODS, NOT_TOLD] if name in by_condition]
    four = by_condition.drop("DSADS", errors="ignore")
    means = four.groupby("condition").mean().reindex(CONDITIONS)
    print((100 * means[main_methods]).round(1).to_string(), "\n")
    print((100 * four[main_methods]).round(1).to_string(), "\n")
    if "DSADS" in by_condition.index.unique("dataset"):
        print((100 * by_distance(cells)[[name for name in main_methods if name != NOT_TOLD]]).round(1).to_string())
    if arguments.output:
        arguments.output.mkdir(parents=True, exist_ok=True)
        accuracy = cells[0].rename("accuracy").reset_index()
        accuracy.round(6).to_csv(arguments.output / "robustness_accuracy.csv", index=False)
        difference.round(6).to_csv(arguments.output / "robustness_differences.csv", index=False)
        table = summary.apply(interval, axis=1, result_type="expand").set_axis(["accuracy", "low", "high"], axis=1)
        table.round(6).to_csv(arguments.output / "robustness_families.csv")


if __name__ == "__main__":
    main()
