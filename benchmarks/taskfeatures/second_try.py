"""Run the test of PLAN_SECOND_TRY.md.

python second_try.py prompts --data FOLDER --work FOLDER --stage 1   # writes one text file for each writer
python second_try.py check --data FOLDER --work FOLDER --stage 1     # runs the answers on the training people, and writes repairs
python second_try.py test --data FOLDER --output predictions.csv     # the final test, once
python second_try.py report --output predictions.csv

Stages 2 and 3 have two versions, "scores" and "again". The accepted code is kept in the folder second_try/.
"""

import evaluate  # noqa: I001  # sets one thread per process, so it comes before NumPy

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from tsfel_designer.check import problems
from tsfel_designer.designer import _definitions, _parses, merge
from tsfel_designer.prompt import RULES, Task, read_code
from tsfel_designer.sandbox import CodeError, DockerSandbox

import tsfel

HERE = Path(__file__).resolve().parent
CODE = HERE / "second_try"
DESK = "desk"  # the folder with the texts for the writers, apart from everything that tells which version they are
TASKS = evaluate.TASKS + evaluate.NEW_TASKS
VERSIONS = ("scores", "again")
EEG = "Resting EEG in microvolts."
ABOUT = {
    "rhythm": Task("Tell four heart rhythms apart", "ecg", ["lead II", "lead V1"], {
        "sinus": "normal sinus rhythm", "tachycardia": "sinus tachycardia", "fibrillation": "atrial fibrillation", "flutter": "atrial flutter"}, "In mV."),
    "heart": Task("Tell groups of heart disease apart from a resting ECG", "ecg", ["I", "II", "V2", "V5"], {
        "NORM": "normal", "MI": "myocardial infarction", "STTC": "ST or T wave change", "CD": "conduction disturbance", "HYP": "hypertrophy"}, "In mV."),
    "murmur": Task("Find out whether a child has a heart murmur", "generic", ["heart sound"], {
        "Present": "a murmur was heard", "Absent": "no murmur"}, "Heart sounds from a digital stethoscope, with noise from the room, breathing and crying."),
    "parkinson": Task("Tell people with Parkinson's disease from people with other movement disorders and healthy people", "motion",
        ["left wrist acceleration", "left wrist rotation", "right wrist acceleration", "right wrist rotation"],
        {"other": "another movement disorder, such as essential tremor"},
        "Smartwatches on both wrists during short exercises, such as resting or stretching the arms. Each channel is the size of the three axes."),
    "voice": Task("Find out whether a person has a voice disorder", "generic", ["voice"], None, "Microphone recording of a held vowel."),
    "gait": Task("Tell people with Parkinson's disease from healthy people while they walk", "generic", ["left foot", "right foot"], None,
        "The total force under each foot in newtons, from sensors in the shoes, during level walking."),
    "dementia": Task("Tell Alzheimer's disease, frontotemporal dementia and healthy older people apart", "eeg", ["Fz", "T3", "T4", "Pz", "O1", "O2"],
        None, EEG + " Eyes closed."),
    "sleep": Task("Find the sleep stage of a window", "eeg", ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"], None, "In microvolts, recorded at home at night."),
    "age": Task("Find the age group of a healthy person", "generic", ["ECG", "blood pressure wave"], None,
        "Rest in a lying position. The blood pressure is measured continuously at the finger."),
    "birth": Task("Find births after which the blood of the umbilical cord is acidic", "generic", ["fetal heart rate", "contractions"],
        {"low": "pH of 7.15 or lower", "normal": "pH above 7.15"},
        "Monitoring in the hours before birth. The heart rate is in beats per minute, with gaps filled by straight lines. Contractions have no unit."),
    "brugada": Task("Tell people with Brugada syndrome from people without it", "ecg", ["V1", "V2", "V3"], None, "Resting ECG in mV."),
    "balance": Task("Tell people of 60 years or older from younger adults while they stand still", "generic", ["sway in x", "sway in y"], None,
        "The centre of pressure on a force plate in cm. Eyes open or closed, on firm ground or foam."),
    "retina": Task("Tell people with any eye disease from people with healthy eyes", "generic", ["right eye", "left eye"], None,
        "Pattern electroretinogram in microvolts. The window starts at the stimulus and has one averaged answer."),
    "survival": Task("Find people with heart failure who later died from their heart", "ecg", ["X", "Y", "Z"], None,
        "Three orthogonal leads at rest, high resolution, in units of the recorder."),
    "tremor": Task("Tell people with Parkinson's disease from healthy people of the same age", "eeg", ["Fz", "Cz", "C3", "C4", "O1", "O2"], None, EEG),
    "gesture": Task("Tell six gestures of the hand and wrist apart", "emg", ["forearm 1", "forearm 2", "forearm 3", "forearm 4"], None,
        "Four electrodes around the forearm. The gesture is held during the window."),
    "pulse": Task("Find out whether a pulse wave is good enough to measure the heart rate", "ppg", ["pulse wave"], None,
        "Recorded with the camera of a phone on the finger or ear, partly during movement."),
    "stress": Task("Tell mental stress, steady cycling and cycling sprints apart", "generic",
        ["size of acceleration", "pulse wave", "skin conductance", "skin temperature"], {"stress": "stress test at a desk"},
        "A wristband. Slow signals were brought to the sampling frequency of 32 Hz by straight lines."),
}  # fmt: skip
AGAIN = """This is the code of your earlier rounds:

```python
{code}```

Take a critical second look at it. No results are available.

Write 8 more features that add what is missing. Think about which ideas are likely to work and could be refined, what could still tell the classes apart,
and which ideas are weak. Your earlier helpers and constants still exist, so use them without defining them again."""
SCORES = """This is the code of your earlier rounds:

```python
{code}```

Score in cross-validation (area under the ROC curve, 50 is chance, higher is better):
{scores}

Predicted classes (columns) for each true class (rows):
{confusion}

How much the model uses your features, where 1 is the average of all features, those of TSFEL included:
{use}

Write 8 more features that add what is missing. Build on what is used, look for what tells the confused classes apart, and leave out ideas that did not help.
Your earlier helpers and constants still exist, so use them without defining them again."""


def accepted(task, version, stage):
    """The code of all rounds up to a stage, or None if a round is not there yet."""
    path = CODE / f"{task}_{'first' if stage == 1 else f'{version}_{stage}'}.py"
    return path.read_text(encoding="utf-8") if path.exists() else None


def table(folder, work, task, version, stage, part):
    """The values of the code of a stage, for every window."""
    code = accepted(task, version, stage)
    path = work / f"{task}_{'first' if stage == 1 else version}_{stage}_{part}.pkl"
    if not path.exists():
        X, _, _, fs = evaluate.load(folder, task, part)
        values, _ = DockerSandbox(n_jobs=4, timeout=1500).extract(tsfel.FeatureSet(code), X.transpose(0, 2, 1), fs)
        values.to_pickle(path)
    return pd.read_pickle(path)


def rows(folder, task, part, extra=None):
    X = evaluate.features(folder, task, part, "baseline")
    return X if extra is None else np.hstack([X, np.clip(extra.to_numpy(), -1e12, 1e12)])


def cross_validate(folder, task, extra=None):
    """Score, confusion matrix and use of each column, as in evaluate.cross_validate."""
    _, y, person, _ = evaluate.load(folder, task, "train")
    X, classes = rows(folder, task, "train", extra), np.unique(y)
    keep = 0 if extra is None else extra.shape[1]
    values, use = np.zeros((len(y), len(classes))), 0
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, person):
        values[b], fold = evaluate.forest(X[a], y[a], X[b], keep)
        use = use + fold / 5
    values, y, _ = evaluate.by_person(task, values, y, person)
    confusion = pd.DataFrame(confusion_matrix(y, classes[values.argmax(axis=1)]), classes, classes)
    return evaluate.auroc(y, values, classes), confusion, use * X.shape[1]


def scored(folder, work, task, stage):
    """The results that the version with scores sees before a stage. Kept, because they take time."""
    path = work / f"{task}_results_{stage}.json"
    if path.exists():
        return json.loads(path.read_text())
    if stage == 1:
        score, confusion, _ = cross_validate(folder, task)
        result = {"score": score}
    else:
        values = table(folder, work, task, "scores", stage - 1, "train")
        score, confusion, use = cross_validate(folder, task, values)
        names = [name.removeprefix("0_") for name in values.columns if name.startswith("0_")]
        use = pd.Series(use.reshape(-1, len(names)).mean(axis=0), names).sort_values(ascending=False)
        result = {"score": score, "confusion": confusion.to_string(), "use": use.round(1).to_dict()}
    path.write_text(json.dumps(result))
    return result


def prompt(folder, work, task, version, stage):
    X, y, _, fs = evaluate.load(folder, task, "train")
    about = ABOUT[task]
    text = [RULES.format(function=f"round_{stage}", number=8), about.hints]
    text.append(about.text(X.transpose(0, 2, 1), y, fs, about.channels, True))
    if stage > 1:
        code = accepted(task, version, stage - 1)
        if version == "again":
            text.append(AGAIN.format(code=code))
        else:
            earlier = [scored(folder, work, task, s) for s in range(1, stage + 1)]
            lines = [f"- TSFEL alone: {earlier[0]['score']:.1f}"]
            lines += [f"- with round {s}: {r['score']:.1f}" for s, r in enumerate(earlier[1:], 1)]
            use = "\n".join(f"- {name}: {value:.1f}" for name, value in earlier[-1]["use"].items())
            text.append(SCORES.format(code=code, scores="\n".join(lines), confusion=earlier[-1]["confusion"], use=use))
    return "\n\n".join(text) + "\n"


def jobs(stage):
    return [(task, version) for task in TASKS for version in (VERSIONS if stage > 1 else ("first",))]


def write_prompts(folder, work, stage, tasks):
    """One file for each writer, with a random number as its name, and a list that only this script reads."""
    keys = work / "keys.json"
    (work.parent / DESK).mkdir(exist_ok=True)
    known = json.loads(keys.read_text()) if keys.exists() else {}
    rng = np.random.default_rng([stage, 7])
    for (task, version), number in zip(
        jobs(stage), rng.permutation(900)[: len(jobs(stage))] + 100 + 1000 * stage, strict=True
    ):
        if task in tasks and str(number) not in known:
            (work.parent / DESK / f"{number}.md").write_text(
                prompt(folder, work, task, version, stage), encoding="utf-8"
            )
            known[str(number)] = [task, version, stage]
            keys.write_text(json.dumps(known))
    print(sorted(number for number, (_, _, s) in known.items() if s == stage))


def verify(folder, work, task, version, stage, answer):
    """Accept the code, or raise a CodeError that says what is wrong. The same checks as in the designer."""
    new = read_code(answer)
    old = accepted(task, version, stage - 1) if stage > 1 else ""
    function = f"round_{stage}"
    found = problems(merge(old, new) if old else new) if _parses(new) else problems(new)
    if found:
        raise CodeError("\n".join(found[:10]))
    defined = _definitions(new)
    if function not in defined:
        raise CodeError(f"There is no function called {function}.")
    extra = [name for name in defined if name != function and not name.startswith("_")]
    if extra or set(defined) & set(_definitions(old)):
        raise CodeError(f"Helpers and constants need names that start with an underscore and are new: {defined}.")
    code = merge(old, new)
    X, _, _, fs = evaluate.load(folder, task, "train")
    trial = np.unique(np.linspace(0, len(X) - 1, 60).astype(int))
    values, seconds = DockerSandbox(n_jobs=4, timeout=200).extract(
        tsfel.FeatureSet(code), X[trial].transpose(0, 2, 1), fs
    )
    names = [name.removeprefix("0_") for name in values.columns if name.startswith("0_")]
    if len(names) > 8 * stage or any(not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name) for name in names):
        raise CodeError(
            f"At most 8 new features, with short names in lower_case. Together there are now {len(names)}: {names}."
        )
    bad = values.columns[~np.isfinite(values).all()]
    if len(bad):
        raise CodeError(f"{list(bad)} are missing or infinite in some windows. Always return a finite number.")
    same = [name for name in names if (values[[c for c in values if c.split("_", 1)[1] == name]].nunique() <= 1).all()]
    if same:
        raise CodeError(f"{same} have the same value in every window that was tried.")
    return code, seconds


def check(folder, work, stage):
    CODE.mkdir(exist_ok=True)
    keys = json.loads((work / "keys.json").read_text())
    for number, (task, version, s) in keys.items():
        if s != stage or accepted(task, version, stage) is not None:
            continue
        repairs = len(list((work.parent / DESK).glob(f"{number}_failed_*.md")))
        answer = work.parent / DESK / f"{number}_answer.md"
        if not answer.exists():
            print(number, "has no answer")
            continue
        path = CODE / f"{task}_{'first' if stage == 1 else f'{version}_{stage}'}.py"
        try:
            code, seconds = verify(folder, work, task, version, stage, answer.read_text(encoding="utf-8"))
            path.write_text(code, encoding="utf-8")
            print(number, f"accepted, {1000 * seconds:.0f} ms for each window", flush=True)
        except CodeError as error:
            text = answer.read_text(encoding="utf-8")
            answer.rename(work.parent / DESK / f"{number}_failed_{repairs + 1}.md")
            if repairs == 3:
                path.write_text(accepted(task, version, stage - 1) or "", encoding="utf-8")
                print(number, "failed for good")
                continue
            original = (
                (work.parent / DESK / f"{number}.md")
                .read_text(encoding="utf-8")
                .split("\n\n# Your answer did not work")[0]
            )
            repair = f"\n\n# Your answer did not work\n\nThis was your answer:\n\n{text}\n\nThe code did not work. Send all of it again, corrected.\n\n{error}\n"
            (work.parent / DESK / f"{number}.md").write_text(original + repair, encoding="utf-8")
            print(number, "needs a repair:", str(error)[:200], flush=True)


def final(folder, work, output, tasks):
    done = pd.read_csv(output, dtype={"person": str}) if output.exists() else pd.DataFrame(columns=["task", "features"])
    for task in tasks:
        y = evaluate.load(folder, task, "train")[1]
        _, y_test, person, _ = evaluate.load(folder, task, "test")
        classes = np.unique(y)
        for name in ("baseline", "first", *VERSIONS):
            if ((done.task == task) & (done.features == name)).any():
                continue
            stage = 1 if name == "first" else 3
            extra = [
                None if name == "baseline" else table(folder, work, task, name, stage, part)
                for part in ("train", "test")
            ]
            values, _ = evaluate.forest(rows(folder, task, "train", extra[0]), y, rows(folder, task, "test", extra[1]))
            values, truth, people = evaluate.by_person(task, values, y_test, person)
            found = pd.DataFrame(values.round(5), columns=[f"p{i}" for i in range(len(classes))])
            found = found.assign(task=task, features=name, person=people, truth=np.searchsorted(classes, truth))
            done = pd.concat([done, found], ignore_index=True)
            done.to_csv(output, index=False)
            print(task, name, flush=True)


def report(output):
    data = pd.read_csv(output, dtype={"person": str})
    scores = pd.concat(Parallel(4)(delayed(evaluate.draws)(data[data.task == task]) for task in data.task.unique()))
    observed = scores.xs(0, level=1)[["baseline", "first", "again", "scores"]].reindex(TASKS).dropna()
    print(observed.round(1).to_string(), "\n", observed.mean().round(2).to_string())
    for a, b in (
        ("scores", "again"),
        ("scores", "first"),
        ("again", "first"),
        ("again", "baseline"),
        ("scores", "baseline"),
    ):
        gap = (scores[a] - scores[b]).unstack(0)
        print(f"\n{a} - {b}: {evaluate.interval(gap)}")
        for task in observed.index:
            print(f"    {task:10} {evaluate.interval(gap[[task]])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["results", "prompts", "check", "test", "report"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--stage", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    arguments = parser.parse_args()
    if arguments.mode == "results":  # what the version with scores will see, computed before its prompts
        for task in arguments.tasks:
            print(task, scored(arguments.data, arguments.work, task, arguments.stage)["score"], flush=True)
    elif arguments.mode == "prompts":
        write_prompts(arguments.data, arguments.work, arguments.stage, arguments.tasks)
    elif arguments.mode == "check":
        check(arguments.data, arguments.work, arguments.stage)
    elif arguments.mode == "test":
        final(arguments.data, arguments.work, arguments.output, arguments.tasks)
    else:
        report(arguments.output)


if __name__ == "__main__":
    main()
