"""Summarise the predictions of orientation.py. See ORIENTATION.md."""

import argparse
from pathlib import Path

import pandas as pd
from orientation import CONFIRMATION, TURNED, VARIANTS
from robustness import FAMILIES, RATES
from robustness_report import interval, replicates

CHOICE = "axes + direction-free"


def mean(cells, datasets, conditions):
    """Accuracy by method, with one column per bootstrap sample."""
    chosen = cells[cells.index.get_level_values("dataset").isin(datasets)]
    chosen = chosen[chosen.index.get_level_values("condition").isin(conditions)]
    return chosen.groupby(["dataset", "method"]).mean().groupby("method").mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "robustness")
    parser.add_argument("--output", type=Path, help="CSV file for the table")
    arguments = parser.parse_args()
    paths = sorted(arguments.results.glob("orientation*/*__*.csv"))
    table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    table["correct"] = (table.true == table.predicted).astype(float)
    cells = replicates(table)

    families = {"clean": ["clean"]} | FAMILIES
    choice = [name for name in RATES if name not in CONFIRMATION]
    frames = {}
    for label, datasets in (("choice", choice), ("confirmation", CONFIRMATION)):
        for family, conditions in families.items():
            frames[label, family] = mean(cells, datasets, conditions)
    if "DSADS" in cells.index.unique("dataset"):
        pairs = cells.loc["DSADS"].index.unique("condition")
        same = [pair for pair in pairs if len(set(pair.split(" -> "))) == 1]
        frames["DSADS", "same position"] = mean(cells, ["DSADS"], same)
        frames["DSADS", "position"] = mean(cells, ["DSADS"], [pair for pair in pairs if pair not in same])

    rows = []
    for (label, family), frame in frames.items():
        for method in frame.index:
            library, variant = method.split(", ", 1)
            gain = (frame.loc[method] - frame.loc[f"{library}, axes"]) if variant != "axes" else None
            estimate = interval(gain) if gain is not None else (None, None, None)
            rows.append((label, family, library, variant, frame.loc[method, 0], *estimate))
        own = f"TSFEL, {CHOICE}"
        for other in (f"TSFEL, {TURNED}", f"tsfresh, {CHOICE}", f"catch22, {CHOICE}"):
            if other in frame.index:
                rows.append((label, family, own, f"minus {other}", None, *interval(frame.loc[own] - frame.loc[other])))
    columns = ["datasets", "family", "library", "variant", "accuracy", "gain", "low", "high"]
    summary = pd.DataFrame(rows, columns=columns)
    scores = ["accuracy", "gain", "low", "high"]
    print(summary.assign(**(100 * summary[scores].astype(float)).round(1)).to_string(index=False))
    print("\n", cells[0].drop("DSADS", errors="ignore").mul(100).round(1).unstack("condition").to_string())
    assert set(VARIANTS) <= set(summary.variant)
    if arguments.output:
        summary.round(6).to_csv(arguments.output, index=False)


if __name__ == "__main__":
    main()
