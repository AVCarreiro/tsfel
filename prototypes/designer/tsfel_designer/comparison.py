"""Compare models with and without the new features, on people that no step has seen."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Report:
    """The result of ``FeatureDesigner.compare``.

    Attributes
    ----------
    scores : pd.Series
        The score of each set of features.
    differences : pd.DataFrame
        The differences between sets, with 95% intervals.
    verdict : str
        What the result means for using the new features.
    groups : int
        The number of people, or of windows if there are no groups.
    """

    scores: pd.Series
    differences: pd.DataFrame
    verdict: str
    groups: int

    def __str__(self):
        return (
            f"Test on {self.groups} people or groups\n\n{self.scores.round(3).to_string()}\n\n"
            f"{self.differences.round(3).to_string()}\n\n{self.verdict}"
        )


def compare(predictions, y, groups, metric, by_class, draws=1000):
    """Scores, and differences with intervals from drawing the groups again.

    ``by_class`` draws within each class, which needs groups with one class each.
    """
    strata = y if by_class else np.zeros(len(y))
    members = [[np.flatnonzero(groups == g) for g in np.unique(groups[strata == s])] for s in np.unique(strata)]
    rng = np.random.default_rng(0)
    rows = []
    for draw in range(draws + 1):
        chosen = np.arange(len(y))
        if draw:
            chosen = np.concatenate(
                [people[k] for people in members for k in rng.integers(0, len(people), len(people))]
            )
            if by_class is None and len(np.unique(y[chosen])) < len(np.unique(y)):
                continue  # a class is missing, so the metric has no value
        rows.append({name: metric(y[chosen], prediction[chosen]) for name, prediction in predictions.items()})
    table = pd.DataFrame(rows)
    names = list(predictions)
    pairs = [("final", names[0])] + [("final", name) for name in names[1:] if name != "final"]
    differences = {}
    for a, b in pairs:
        gap = table[a] - table[b]
        low, high = np.percentile(gap[1:], [2.5, 97.5])
        differences[f"{a} - {b}"] = {"difference": gap[0], "low": low, "high": high}
    differences = pd.DataFrame(differences).T
    first = differences.iloc[0]
    if first.low > 0:
        verdict = "Use the new features. They improve the result on people that were held back."
    elif first.high < 0:
        verdict = f"Keep {names[0]} alone. The new features make the result worse."
    else:
        verdict = (
            f"Keep {names[0]} alone for now. The test cannot tell whether the new features help. The interval of the difference goes from "
            f"{first.low:+.3f} to {first.high:+.3f}."
        )
    return Report(table.iloc[0], differences, verdict, sum(len(people) for people in members))
