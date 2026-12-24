"""The final test of PLAN_CHANNELS.md: features that compare channels, added to TSFEL with the eight invented features.

python benchmarks/invented/channel_test.py --data FOLDER --output channel_accuracy.csv
python benchmarks/invented/channel_test.py --output channel_accuracy.csv --report
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))  # ucr.py sets one thread per process, so it comes before NumPy

from ucr import extract_all, score_minirocket, scores, tsfel_shape  # noqa: I001

import argparse
import re
import warnings

import numpy as np
import pandas as pd
from channels import channel_features, plain_correlation
from joblib import Parallel, delayed
from multichannel import REPETITIONS, USED, all_invented, load, score_unscaled, workers
from report import compare
from sklearn.ensemble import ExtraTreesClassifier

import tsfel

LARGE = """DREAMERA DREAMERV LenDB LongIntervalTask ShortIntervalTask S2Agri-17 S2Agri-34 S2Agri-10pc-17
S2Agri-10pc-34""".split()
SAME_RECORDINGS = ["KERAAL-RTK-MC", "UCDHE-Rowing"]
STUDIES = "Asphalt|BIDMC32|IRDS|KERAAL|KIMORE|KINECAL|UCDHE|UIPRMD"  # those that are also in the core
FAMILIES = f"{STUDIES}|News"
SPEECH = {"InnerSpeech": "Speech", "PronouncedSpeech": "Speech", "VisualSpeech": "Speech"}
FISTS = dict.fromkeys(["FeetHands", "ImaginedFeetHands", "OpenCloseFist", "ImaginedOpenCloseFist"], "Motor")
BASELINE, NEW, CONTROL = "TSFEL + eight", "TSFEL + eight + channels", "TSFEL + eight + correlation"
ROCKET = "MiniRocket"


def datasets():
    """The main set and the related set."""
    from aeon.datasets import tsc_datasets as lists

    known = {*lists.univariate, *lists.multivariate, *lists.multiverse_core, *USED, *LARGE, *SAME_RECORDINGS}
    names = sorted(set(lists.multiverse2026) - known)
    related = [name for name in names if re.match(STUDIES, name)]
    return [name for name in names if name not in related] + ["DuckDuckGeese", "FaceDetection", "PEMS-SF"], related


def clean(features):
    return np.clip(np.nan_to_num(features, nan=0, posinf=1e12, neginf=-1e12), -1e12, 1e12).astype(np.float32)


def score(table, y, train, test, seed):
    warnings.filterwarnings("ignore")
    model = ExtraTreesClassifier(300, random_state=seed).fit(table[train], y[train])
    return scores(model, table[test], y[test])


def six(X):
    return np.hstack(list(channel_features(X).values()))


def between_channels(function, X):
    """As extract_all, which cannot be used here because it first tries the function on a single channel."""
    size = max(1, 1600 // X.shape[1])
    return clean(np.vstack(Parallel(-1)(delayed(function)(X[i : i + size]) for i in range(0, len(X), size))))


def run(X, y, split):
    """The accuracies of the baseline, of the six features and of the control."""
    train, test = split
    table = clean(np.hstack([extract_all(function, X, 200, -1)[0] for function in (tsfel_shape, all_invented)]))
    table = table[:, tsfel.DropCorrelated().fit(table[train]).get_support()]
    rows = []
    for features, function in ((BASELINE, None), (NEW, six), (CONTROL, plain_correlation)):
        joined = np.hstack([table, between_channels(function, X)]) if function else table
        results = Parallel(workers(joined))(delayed(score)(joined, y, train, test, i) for i in range(REPETITIONS))
        rows += [(features, i, *result) for i, result in enumerate(results)]
    frame = pd.DataFrame(rows, columns=["features", "seed", "accuracy", "macro_f1"])
    return frame.assign(train=len(train), test=len(test), channels=X.shape[1], length=X.shape[2])


def run_minirocket(X, y, split):
    rows = []
    for features, function in ((ROCKET, score_minirocket), (f"{ROCKET}, unscaled", score_unscaled)):
        results = Parallel(max(1, min(4, int(1.5e9 // X.nbytes))))(
            delayed(function)(X, y, *split, seed) for seed in range(REPETITIONS)
        )
        rows += [(features, seed, *result) for seed, result in enumerate(results)]
    frame = pd.DataFrame(rows, columns=["features", "seed", "accuracy", "macro_f1"])
    return frame.assign(train=len(split[0]), test=len(split[1]), channels=X.shape[1], length=X.shape[2])


def report(results):
    main_set, related = datasets()
    wide = results.pivot_table(index="dataset", columns="features", values="accuracy")
    pairs = [(NEW, BASELINE), (CONTROL, BASELINE), (NEW, CONTROL), (NEW, ROCKET), (NEW, f"{ROCKET}, unscaled")]
    names = {**SPEECH, **FISTS}
    family = {n: names.get(n) or (m[0] if (m := re.match(FAMILIES, n)) else n) for n in wide.index}
    parts = {"Main set": wide[wide.index.isin(main_set)], "Related set": wide[wide.index.isin(related)], "Both": wide}
    parts |= {f"{title}, families": table.groupby(family).mean() for title, table in list(parts.items())}
    for title, table in parts.items():
        print(f"\n{title}: {len(table)}\n{table.mean().round(4).to_string()}\n")
        present = [pair for pair in pairs if set(pair) <= set(table) and table[list(pair)].notna().all(axis=None)]
        print(compare(table, present).round(4).to_string(index=False))
    print(f"\n{wide.round(3).to_string()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache" / "tsfel-benchmark")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--minirocket", action="store_true", help="add MiniRocket to the output file")
    parser.add_argument("--report", action="store_true", help="only summarise the output file")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    done = pd.read_csv(arguments.output) if arguments.output.exists() else pd.DataFrame()
    function, marker = (run_minirocket, ROCKET) if arguments.minirocket else (run, NEW)
    for name in [] if arguments.report else arguments.datasets or sum(datasets(), []):
        if len(done) and ((done.dataset == name) & (done.features == marker)).any():
            continue
        try:
            data = load(name, arguments.data)
        except ValueError as error:  # reported and left out, as the plan says
            print(f"{name} is left out: {error}", flush=True)
            continue
        done = pd.concat([done, function(*data).assign(dataset=name)], ignore_index=True)
        done.to_csv(arguments.output, index=False)
        print(name, "done", flush=True)
    report(done)


if __name__ == "__main__":
    main()
