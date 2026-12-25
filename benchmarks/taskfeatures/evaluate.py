"""Score the features of PLAN.md and PLAN_FEEDBACK.md.

python benchmarks/taskfeatures/evaluate.py cv --data FOLDER [--tasks ...] [--sets ...]   # on the training people only
python benchmarks/taskfeatures/evaluate.py test --data FOLDER --output predictions.csv   # the final test, once
python benchmarks/taskfeatures/evaluate.py report --output predictions.csv
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "invented")]

from ucr import catch24, tsfel_shape  # noqa: I001  # sets one thread per process, so it comes before NumPy

import argparse
import importlib
import warnings

import numpy as np
import pandas as pd
from features import invented
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tsfel

TASKS = ["rhythm", "heart", "murmur", "parkinson", "voice", "gait", "dementia", "sleep"]
NEW_TASKS = "age birth brugada balance retina survival tremor gesture pulse stress".split()  # of PLAN_FEEDBACK.md
OF_WINDOWS = {"sleep", "gesture", "pulse", "stress"}  # each window has its own class, in the others each person has one
SEEDS, DRAWS = 5, 5
DRAWN = [f"drawn {i}" for i in range(DRAWS)]


def load(folder, task, part):
    with np.load(folder / f"{task}_{part}.npz") as file:
        return file["X"].astype(float), file["y"], file["person"], int(file["fs"])


def module(task, name):
    return importlib.import_module(f"{name}_new" if task in NEW_TASKS else name)


def written(X, task, fs, name):
    function = module(task, name).FEATURES[task]
    return np.array([[v for channel in window for v in function(channel, fs).values()] for window in X])


def candidates(X, folder):
    """Every unused candidate of ../invented: (windows, channels, values), and the candidate of each value."""
    sys.path.insert(0, str(folder))
    everything = importlib.import_module("cand3").everything
    used = set(pd.read_csv(HERE.parent / "invented" / "candidates.csv").dropna(subset="selected_as").name)
    found = everything(X.reshape(-1, X.shape[-1]))
    found = {name: values for name, values in found.items() if name not in used}
    names = np.repeat(list(found), [values.shape[1] for values in found.values()])
    return np.hstack(list(found.values())).reshape(*X.shape[:2], -1), names


def blocks(function, X, size, *arguments):
    size = max(1, size // X.shape[1])

    def one(block):
        warnings.filterwarnings("ignore")
        return function(block, *arguments)

    return Parallel(4)(delayed(one)(X[i : i + size]) for i in range(0, len(X), size))


def table(folder, task, part, name, search):
    """The features of one set, computed once and kept in the data folder."""
    X, _, _, fs = load(folder, task, part)
    if name.startswith("drawn"):
        path = folder / f"{task}_{part}_candidates.npz"
        if not path.exists():
            found = blocks(candidates, X, 40, search)
            np.savez(path, values=np.concatenate([values for values, _ in found]), names=found[0][1])
        with np.load(path) as file:
            values, names = file["values"], file["names"]
        order = np.random.default_rng([int(name.split()[1]), TASKS.index(task)]).permutation(np.unique(names))
        chosen = np.concatenate([np.flatnonzero(names == candidate) for candidate in order])[:24]
        return values[:, :, chosen].reshape(len(values), -1)
    if name in ("once", "feedback"):  # not kept, because the code changes during development
        return np.vstack(blocks(written, X, 100, task, fs, name))
    path = folder / f"{task}_{part}_{name}.npy"
    if not path.exists():
        function = {
            "tsfel": tsfel_shape,
            "eight": lambda X: np.hstack([v for j in range(X.shape[1]) for v in invented(X[:, j : j + 1]).values()]),
            "generic": catch24,
        }[name]
        np.save(path, np.vstack(blocks(function, X, 100)))
    return np.load(path)


def features(folder, task, part, name, search=None):
    parts = [table(folder, task, part, base, search) for base in ("tsfel", "eight")]
    if name != "baseline":
        parts.append(table(folder, task, part, name, search))
    return np.clip(np.nan_to_num(np.hstack(parts), nan=0, posinf=1e12, neginf=-1e12), -1e12, 1e12)


def forest(train, y, test, keep=0):
    """Predictions averaged over the seeds, and how much the forest uses each of the last `keep` columns."""
    drop = tsfel.DropCorrelated().fit(train)
    support = drop.get_support()
    train, test = train[:, support], test[:, support]
    models = [ExtraTreesClassifier(300, random_state=seed, n_jobs=4).fit(train, y) for seed in range(SEEDS)]
    use = np.zeros(len(support))
    use[support] = np.mean([model.feature_importances_ for model in models], axis=0)
    return np.mean([model.predict_proba(test) for model in models], axis=0), use[len(use) - keep :]


def minirocket(train, y, test, classes):
    from aeon.transformations.collection.convolution_based import MiniRocket

    scale = lambda X: (X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)  # noqa: E731
    train, test = scale(train), scale(test)
    total = 0
    for seed in range(SEEDS):
        transform = MiniRocket(random_state=seed, n_jobs=1).fit(train)
        model = make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10))).fit(
            transform.transform(train), y
        )
        values = model.decision_function(transform.transform(test))
        total = total + (np.stack([-values, values], axis=1) if values.ndim == 1 else values)
    return total / SEEDS


def by_person(task, values, y, person):
    """One prediction for each person, unless each window has its own class."""
    if task in OF_WINDOWS:
        return values, y, person
    people, first, group = np.unique(person, return_index=True, return_inverse=True)
    totals = np.zeros((len(people), values.shape[1]))
    np.add.at(totals, group, values)
    return totals / np.bincount(group)[:, None], y[first], people


def auroc(y, values, classes):
    return 100 * np.mean([roc_auc_score(y == c, values[:, i]) for i, c in enumerate(classes)])


def cross_validate(folder, task, name, search=None):
    _, y, person, _ = load(folder, task, "train")
    X, classes = features(folder, task, "train", name, search), np.unique(y)
    keep = X.shape[1] - features(folder, task, "train", "baseline").shape[1]
    values, use = np.zeros((len(y), len(classes))), 0
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, person):
        values[b], fold_use = forest(X[a], y[a], X[b], keep)
        use = use + fold_use / 5
    values, y, _ = by_person(task, values, y, person)
    return auroc(y, values, classes), confusion_matrix(y, classes[values.argmax(axis=1)]), classes, use * X.shape[1]


def final(folder, search, output, tasks):
    done = pd.read_csv(output) if output.exists() else pd.DataFrame(columns=["task", "features"])
    for task in tasks:
        (X, y, _, _), (X_test, y_test, person, _) = load(folder, task, "train"), load(folder, task, "test")
        classes = np.unique(y)
        for name in ["baseline", "generic", "once", "feedback", *([] if task in NEW_TASKS else DRAWN), "MiniRocket"]:
            if ((done.task == task) & (done.features == name)).any():
                continue
            if name == "MiniRocket":
                values = minirocket(X, y, X_test, classes)
            else:
                values, _ = forest(
                    features(folder, task, "train", name, search), y, features(folder, task, "test", name, search)
                )
            values, truth, people = by_person(task, values, y_test, person)
            rows = pd.DataFrame(values.round(5), columns=[f"p{i}" for i in range(len(classes))])
            rows = rows.assign(task=task, features=name, person=people, truth=np.searchsorted(classes, truth))
            done = pd.concat([done, rows], ignore_index=True)
            done.to_csv(output, index=False)
            print(task, name, flush=True)


def draws(data, number=2000):
    """AUROC of each feature set on each task, first on the test people and then on people drawn again."""
    results = {}
    for task, rows in data.groupby("task"):
        sets = dict(list(rows.groupby("features")))
        first = next(iter(sets.values()))
        truth, person = first.truth.to_numpy(int), first.person.astype(str).to_numpy()
        classes = np.unique(truth)
        # People are drawn within their class, so that small tasks keep all classes
        strata = np.zeros(len(truth)) if task in OF_WINDOWS else truth
        groups = [[np.flatnonzero(person == p) for p in np.unique(person[strata == s])] for s in np.unique(strata)]
        values = {name: part[[f"p{c}" for c in classes]].to_numpy() for name, part in sets.items()}
        rng = np.random.default_rng(0)
        for i in range(number + 1):
            chosen = np.arange(len(truth))
            if i:
                chosen = np.concatenate([group[k] for group in groups for k in rng.integers(0, len(group), len(group))])
            for name, v in values.items():
                results[task, name, i] = auroc(truth[chosen], v[chosen], classes)
    frame = pd.Series(results).unstack(1)
    if DRAWN[0] not in frame:
        return frame
    frame["drawn"] = frame[DRAWN].mean(axis=1)
    return frame.drop(columns=DRAWN)


def interval(gap):
    """The mean difference over the tasks, with its 95% interval."""
    low, high = np.percentile(gap.iloc[1:].mean(axis=1), [2.5, 97.5])
    return f"{gap.iloc[0].mean():+.2f} ({low:+.2f} to {high:+.2f})"


def report(output, passed=None):
    """`passed` names the tasks where feedback was more than 1 point better in cross-validation."""
    data = pd.read_csv(output)
    parts = Parallel(4)(delayed(draws)(data[data.task == task]) for task in data.task.unique())
    scores = pd.concat(parts)
    observed = scores.xs(0, level=1)
    observed = observed.reindex([task for task in TASKS + NEW_TASKS if task in observed.index])
    print(observed.round(1).to_string(), "\n", observed.mean().round(2).to_string())
    pairs = [
        ("once", "generic"),
        ("feedback", "once"),
        ("generic", "baseline"),
        ("once", "baseline"),
        ("feedback", "baseline"),
    ]
    pairs += [("feedback", "generic"), ("once", "drawn"), ("once", "MiniRocket")]
    for a, b in pairs:
        if a not in scores or b not in scores or scores[[a, b]].isna().any(axis=None):
            continue
        gap = (scores[a] - scores[b]).unstack(0)
        print(f"\n{a} - {b}: {interval(gap)}")
        for task in observed.index:
            print(f"    {task:10} {interval(gap[[task]])}")
    gap = (scores["feedback"] - scores["once"]).unstack(0)
    best = gap.iloc[0].idxmax()
    print(f"\nfeedback - once without {best}: {interval(gap.drop(columns=best))}")
    if passed is not None:
        # Elsewhere the choice is the version written once, so the difference is 0
        print(f"choice - once, with feedback for {passed}: {interval(gap * gap.columns.isin(passed))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["cv", "test", "report"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--search", type=Path, help="folder with the code of the candidates of ../invented")
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--sets", nargs="+", default=["baseline", "generic", "once"])
    parser.add_argument("--passed", nargs="*", help="tasks where feedback was more than 1 point better in cv")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    if arguments.mode == "test":
        final(arguments.data, arguments.search, arguments.output, arguments.tasks)
    if arguments.mode != "cv":
        return report(arguments.output, arguments.passed)
    for task in arguments.tasks:
        for name in arguments.sets:
            score, confusion, classes, use = cross_validate(arguments.data, task, name, arguments.search)
            print(f"\n{task} {name}: {score:.2f}\n{pd.DataFrame(confusion, classes, classes).to_string()}")
            if name in ("once", "feedback"):
                X, _, _, fs = load(arguments.data, task, "train")
                names = list(module(task, name).FEATURES[task](X[0, 0], fs))
                use = pd.DataFrame(use.reshape(-1, len(names)).T, names).assign(mean=lambda t: t.mean(axis=1))
                print(use.round(1).sort_values("mean", ascending=False).to_string())
            sys.stdout.flush()


if __name__ == "__main__":
    main()
