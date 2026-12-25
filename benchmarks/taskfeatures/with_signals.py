"""Run the test of PLAN_SIGNALS.md.

python with_signals.py fit --data FOLDER --work FOLDER [--full]      # FeatureDesigner.fit for each task, waits for the answers of the writers
python with_signals.py test --data FOLDER --work FOLDER --output predictions.csv     # the final test, once
python with_signals.py report --output predictions.csv --earlier predictions_second_try.csv.gz

`fit` writes each call to the model as NUMBER.md with its pictures to the folder "desk" next to the work folder, and waits for NUMBER_answer.md.
The code goes to the folder with_signals/. After an interruption, answers that exist are used again.
"""

import evaluate  # noqa: I001  # sets one thread per process, so it comes before NumPy

import argparse
import base64
import json
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from second_try import ABOUT, TASKS, rows
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from tsfel_designer import FeatureDesigner
from tsfel_designer.sandbox import DockerSandbox

import tsfel

HERE = Path(__file__).resolve().parent
CODE = HERE / "with_signals"
COMPUTING = threading.Lock()  # one task computes at a time, while the others wait for their writers


class Writer:
    """A model for the designer. It puts the conversation on a desk, and waits until someone has written the answer."""

    def __init__(self, task, work):
        self.task, self.work, self.desk, self.calls = task, work, work.parent / "desk", 0

    def __call__(self, messages):
        self.calls += 1
        number = 1000 * self.calls + int(np.random.default_rng(self.calls).permutation(1000)[TASKS.index(self.task)])
        answer = self.desk / f"{number}_answer.md"
        if not (self.desk / f"{number}.md").exists():
            text, pictures = [], 0
            for message in messages:
                parts = message["content"]
                parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts
                title = {"system": "Instructions", "user": "Request", "assistant": "Your earlier answer"}[
                    message["role"]
                ]
                text.append(f"# {title}")
                for part in parts:
                    if part["type"] == "text":
                        text.append(part["text"])
                    else:
                        pictures += 1
                        path = self.desk / f"{number}_{pictures}.png"
                        path.write_bytes(base64.b64decode(part["image_url"]["url"].split(",")[1]))
                        text.append(f"[Picture: {path}]")
            (self.desk / f"{number}.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
            with open(self.work / "calls.jsonl", "a", encoding="utf-8") as file:
                file.write(json.dumps([number, self.task, self.calls]) + "\n")
        print("WAITING", number, flush=True)
        COMPUTING.release()
        try:
            while not answer.exists():
                time.sleep(1)
            time.sleep(1)  # until the whole answer is there
        finally:
            COMPUTING.acquire()
        return answer.read_text(encoding="utf-8")


def fit(folder, work, task, full):
    """One run of the designer, as a user would do it."""
    X, y, person, fs = evaluate.load(folder, task, "train")
    small = {} if full else {"baseline": "statistical", "estimator": forest(), "sandbox": DockerSandbox(n_jobs=4)}
    designer = FeatureDesigner(ABOUT[task], share="signals", fs=fs, model=Writer(task, work), **small)
    problem = None
    with COMPUTING:
        try:
            designer.fit(X.transpose(0, 2, 1), y, groups=person)
        except Exception:  # an early end is a result of this test
            problem = traceback.format_exc()
        rounds = [[entry.names, entry.score, entry.seconds] for entry in getattr(designer, "history_", [])]
        CODE.mkdir(exist_ok=True)
        if rounds:
            (CODE / f"{task}.py").write_text(designer.feature_set_.code, encoding="utf-8")
        result = {"task": task, "calls": designer.model.calls, "rounds": rounds, "problem": problem}
        result["baseline"] = getattr(designer, "baseline_score_", None)
        (work / f"{task}.json").write_text(json.dumps(result, indent=1))
    print("DONE", task, len(rounds), "rounds,", designer.model.calls, "calls", problem or "", flush=True)


def forest():
    trees = ExtraTreesClassifier(50, random_state=0, n_jobs=4)
    return make_pipeline(SimpleImputer(keep_empty_features=True), tsfel.DropCorrelated(), trees)


def final(folder, work, output, tasks):
    done = pd.read_csv(output, dtype={"person": str}) if output.exists() else pd.DataFrame(columns=["task"])
    for task in tasks:
        if (done.task == task).any():
            continue
        code = tsfel.FeatureSet((CODE / f"{task}.py").read_text(encoding="utf-8"))
        tables = []
        for part in ("train", "test"):
            path = work / f"{task}_{part}.pkl"
            if not path.exists():
                X, _, _, fs = evaluate.load(folder, task, part)
                DockerSandbox(n_jobs=4, timeout=1500).extract(code, X.transpose(0, 2, 1), fs)[0].to_pickle(path)
            tables.append(rows(folder, task, part, pd.read_pickle(path)))
        y = evaluate.load(folder, task, "train")[1]
        _, y_test, person, _ = evaluate.load(folder, task, "test")
        classes = np.unique(y)
        values, _ = evaluate.forest(tables[0], y, tables[1])
        values, truth, people = evaluate.by_person(task, values, y_test, person)
        found = pd.DataFrame(values.round(5), columns=[f"p{i}" for i in range(len(classes))])
        found = found.assign(task=task, features="signals", person=people, truth=np.searchsorted(classes, truth))
        done = pd.concat([done, found], ignore_index=True)
        done.to_csv(output, index=False)
        print(task, flush=True)


def report(output, earlier):
    data = pd.concat([pd.read_csv(path, dtype={"person": str}) for path in (output, earlier)], ignore_index=True)
    data = data[data.task.isin(pd.read_csv(output).task.unique())]
    scores = pd.concat(Parallel(4)(delayed(evaluate.draws)(data[data.task == task]) for task in data.task.unique()))
    observed = scores.xs(0, level=1)[["baseline", "again", "scores", "signals"]].reindex(TASKS).dropna()
    print(observed.round(1).to_string(), "\n", observed.mean().round(2).to_string())
    for a, b in (("signals", "again"), ("signals", "scores"), ("signals", "baseline")):
        gap = (scores[a] - scores[b]).unstack(0)
        single = gap.iloc[0].to_numpy()
        means = np.random.default_rng(0).choice(single, (10000, len(single))).mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        print(f"\n{a} - {b}: {evaluate.interval(gap)}, drawing tasks: ({low:+.2f} to {high:+.2f})")
        for task in observed.index:
            print(f"    {task:10} {evaluate.interval(gap[[task]])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["fit", "test", "report"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--full", action="store_true", help="the default baseline and forest of the designer")
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    arguments = parser.parse_args()
    if arguments.mode == "fit":
        arguments.work.mkdir(parents=True, exist_ok=True)
        (arguments.work.parent / "desk").mkdir(exist_ok=True)
        threads = [
            threading.Thread(target=fit, args=(arguments.data, arguments.work, task, arguments.full))
            for task in arguments.tasks
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    elif arguments.mode == "test":
        final(arguments.data, arguments.work, arguments.output, arguments.tasks)
    else:
        report(arguments.output, arguments.earlier)


if __name__ == "__main__":
    main()
