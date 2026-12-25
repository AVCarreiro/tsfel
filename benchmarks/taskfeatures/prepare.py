"""Download the eight datasets of PLAN.md, cut them into windows and set the test people aside.

python benchmarks/taskfeatures/prepare.py --data FOLDER [TASK ...]

Writes FOLDER/TASK_train.npz and FOLDER/TASK_test.npz with X (windows, channels, samples), y, person and fs.
"""

import argparse
import io
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat, wavfile
from scipy.signal import resample_poly

PHYSIONET = "https://physionet-open.s3.amazonaws.com/"
OPENNEURO = "https://s3.amazonaws.com/openneuro.org/"


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.parse.quote(url, safe=":/?=&"), timeout=120) as reply:
                return reply.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def text(url):
    return get(url).decode("utf-8", "replace")


def each(function, items, workers=32):
    """The results of the function, without those that are None."""
    with ThreadPoolExecutor(workers) as pool:
        return [result for result in pool.map(function, items) if result is not None]


def spread(count, number):
    """Positions of at most `number` items, evenly spread over `count`."""
    return np.unique(np.linspace(0, count - 1, min(count, number)).round().astype(int))


def windows(signal, length, number):
    """At most `number` windows, evenly spread over a (channels, samples) signal."""
    cut = [signal[:, i : i + length] for i in range(0, signal.shape[1] - length + 1, length)]
    return [cut[i] for i in spread(len(cut), number)] if cut else []


def sample_classes(table, column, number):
    """At most `number` random rows of each class."""
    return pd.concat([rows.sample(min(len(rows), number), random_state=0) for _, rows in table.groupby(column)])


def rhythm():
    base = PHYSIONET + "ecg-arrhythmia/1.0.0/"
    codes = {"426783006": "sinus", "427084000": "tachycardia", "164889003": "fibrillation", "164890007": "flutter"}
    folders = text(base + "RECORDS").split()
    names = [
        f + name
        for f, t in zip(folders, each(lambda f: text(base + f + "RECORDS"), folders), strict=True)
        for name in t.split()
    ]
    names = np.random.default_rng(0).permutation(names)[:16000]  # enough for 700 people of each class

    def label(name):
        try:
            found = codes.keys() & set(re.search(r"#Dx: *(.*)", text(base + name + ".hea"))[1].strip().split(","))
        except OSError:
            return None
        return (name, codes[found.pop()]) if len(found) == 1 else None

    chosen = sample_classes(pd.DataFrame(each(label, names, 64), columns=["name", "y"]), "y", 700)

    def read(row):
        try:
            signal = loadmat(io.BytesIO(get(base + row.name_ + ".mat")))["val"][[1, 6]].astype(float) / 1000
        except (OSError, ValueError):
            return None
        return (resample_poly(signal, 1, 2, axis=1), row.y, row.name_) if signal.shape[1] == 5000 else None

    return each(read, chosen.rename(columns={"name": "name_"}).itertuples()), 250


def heart():
    base = PHYSIONET + "ptb-xl/1.0.3/"
    statements = pd.read_csv(io.StringIO(text(base + "scp_statements.csv")), index_col=0)
    superclass = statements.diagnostic_class.dropna().to_dict()
    table = pd.read_csv(io.StringIO(text(base + "ptbxl_database.csv")))
    found = table.scp_codes.map(
        lambda codes: {superclass[c] for c in re.findall(r"'(\w+/?\w*)':", codes) if c in superclass}
    )
    table = table[found.map(len) == 1].assign(y=found.map(lambda classes: min(classes, default="")))
    table = table.sample(frac=1, random_state=0).drop_duplicates("patient_id")

    def read(row):
        raw = np.frombuffer(get(base + row.filename_lr + ".dat"), "<i2").reshape(-1, 12).T
        return raw[[0, 1, 7, 10]] / 1000, row.y, row.patient_id

    return each(read, sample_classes(table, "y", 600).itertuples()), 100


def murmur():
    base = PHYSIONET + "circor-heart-sound/1.0.3/"
    table = pd.read_csv(io.StringIO(text(base + "training_data.csv")))
    names = text(base + "RECORDS").split()

    def read(row):
        found = []
        for name in names:
            if Path(name).name.split("_")[0] == str(row._1):
                fs, sound = wavfile.read(io.BytesIO(get(f"{base}{name}.wav")))
                found += windows(resample_poly(sound[None] / 32768, 1000, fs, axis=1), 3000, 3)
        return [(found[i], row.Murmur, row._1) for i in spread(len(found), 5)]

    return sum(each(read, table[table.Murmur != "Unknown"].itertuples()), []), 1000


def parkinson():
    base = PHYSIONET + "parkinsons-disease-smartwatch/1.0.0/"
    files = re.findall(r"movement/timeseries/(\d+)_(\w+)_LeftWrist\.txt", text(base + "SHA256SUMS.txt"))
    conditions = dict(
        each(
            lambda p: (p, re.search(r'"condition": "([^"]*)"', text(f"{base}patients/patient_{p}.json"))[1]),
            sorted({p for p, _ in files}),
        )
    )

    def read(item):
        person, exercise = item
        sizes = []
        for side in ("Left", "Right"):
            raw = np.loadtxt(
                io.StringIO(text(f"{base}movement/timeseries/{person}_{exercise}_{side}Wrist.txt")), delimiter=","
            )
            sizes += [np.linalg.norm(raw[:, 1:4], axis=1), np.linalg.norm(raw[:, 4:7], axis=1)]
        signal = np.stack([size[-950:] for size in sizes])  # the first half second has the start signal
        y = {"Healthy": "healthy", "Parkinson's": "parkinson"}.get(conditions[person], "other")
        return (signal, y, person) if signal.shape[1] == 950 else None

    return each(read, files), 100


def voice():
    base = PHYSIONET + "voiced/1.0.0/"

    def read(name):
        sound = np.array(text(f"{base}{name}.txt").split(), float)[None]
        diagnosis = re.search(r"Diagnosis:\s*(\w+)", text(f"{base}{name}-info.txt"))[1]
        return [(w, "healthy" if diagnosis.lower() == "healthy" else "disorder", name) for w in windows(sound, 4000, 8)]

    return sum(each(read, text(base + "RECORDS").split()), []), 8000


def gait():
    base = PHYSIONET + "gaitpdb/1.0.0/"
    names = sorted(set(re.findall(r"\b(\w{2}(?:Co|Pt)\d+_\d+)\.txt", text(base + "SHA256SUMS.txt"))))

    def read(name):
        if name.endswith("_10"):  # walking while counting backwards
            return None
        raw = np.loadtxt(io.StringIO(text(f"{base}{name}.txt")))
        y = "control" if "Co" in name else "parkinson"
        return [(w, y, name.split("_")[0]) for w in windows(raw[1000:-500, [17, 18]].T, 1000, 12)]

    recordings = {}
    for found in each(read, names):
        for window in found:
            recordings.setdefault(window[2], []).append(window)
    return [found[i] for found in recordings.values() for i in spread(len(found), 12)], 100


def dementia():
    import tempfile

    import mne

    base = OPENNEURO + "ds004504/"
    table = pd.read_csv(io.StringIO(text(base + "participants.tsv")), sep="\t")
    names = {"A": "alzheimer", "F": "frontotemporal", "C": "control"}

    def read(row):
        with tempfile.NamedTemporaryFile(suffix=".set") as file:
            file.write(get(f"{base}derivatives/{row.participant_id}/eeg/{row.participant_id}_task-eyesclosed_eeg.set"))
            file.flush()
            raw = mne.io.read_raw_eeglab(file.name, preload=True, verbose="error")
        signal = raw.get_data(["Fz", "T3", "T4", "Pz", "O1", "O2"]) * 1e6
        signal = resample_poly(signal, 1, 4, axis=1)
        return [(w, names[row.Group], row.participant_id) for w in windows(signal, 1250, 15)]

    return sum(each(read, table.itertuples(), 6), []), 125


def sleep():
    import tempfile

    import pyedflib

    base = PHYSIONET + "sleep-edfx/1.0.0/"
    names = re.findall(r"sleep-cassette/(SC4\w+)-(PSG|Hypnogram)\.edf", text(base + "SHA256SUMS.txt"))
    nights = pd.DataFrame(names, columns=["name", "kind"]).assign(
        night=lambda t: t.name.str[:6], person=lambda t: t.name.str[3:5]
    )
    nights = (
        nights.pivot(index=["person", "night"], columns="kind", values="name")
        .dropna()
        .reset_index()
        .drop_duplicates("person")
    )
    stages = {"W": "wake", "1": "N1", "2": "N2", "3": "N3", "4": "N3", "R": "REM"}

    def read(row):
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("PSG", "Hypnogram"):
                Path(folder, kind).write_bytes(get(f"{base}sleep-cassette/{getattr(row, kind)}-{kind}.edf"))
            with pyedflib.EdfReader(f"{folder}/Hypnogram") as file:
                starts, lengths, labels = file.readAnnotations()
            with pyedflib.EdfReader(f"{folder}/PSG") as file:
                signal = np.stack([file.readSignal(channel) for channel in range(3)])
        epochs = [
            (int(start) + 30 * k, stages[label[-1]])
            for start, length, label in zip(starts, lengths, labels, strict=True)
            if label.startswith("Sleep stage") and label[-1] in stages
            for k in range(int(length) // 30)
        ]
        asleep = [start for start, stage in epochs if stage != "wake"]
        epochs = [
            e
            for e in epochs
            if min(asleep) - 1800 <= e[0] <= max(asleep) + 1800 and (e[0] + 30) * 100 <= signal.shape[1]
        ]
        table = pd.DataFrame(epochs, columns=["start", "y"])
        table = table.groupby("y", group_keys=False)[["start", "y"]].apply(lambda t: t.iloc[spread(len(t), 8)])
        return [
            (signal[:, s * 100 : (s + 30) * 100].astype(np.float32), y, row.person)
            for s, y in table.itertuples(index=False)
        ]

    return sum(each(read, nights.itertuples(), 6), []), 100


TASKS = {f.__name__: f for f in (rhythm, heart, murmur, parkinson, voice, gait, dementia, sleep)}


def split_people(y, person):
    """Half of the people of each class, or of everyone if a person has several classes."""
    people = pd.DataFrame({"y": y, "person": person}).groupby("person").y.agg(["first", "nunique"])
    classes = people["first"] if (people["nunique"] == 1).all() else pd.Series("all", people.index)
    rng = np.random.default_rng(0)
    test = [p for _, group in classes.groupby(classes) for p in rng.permutation(group.index)[: len(group) // 2]]
    return np.isin(person, test)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("tasks", nargs="*")
    arguments = parser.parse_args()
    arguments.data.mkdir(parents=True, exist_ok=True)
    for task in arguments.tasks or TASKS:
        found, fs = TASKS[task]()
        found.sort(key=lambda window: str(window[2]))  # a stable order, whatever order the downloads finished in
        X, y, person = (
            np.stack([w[0] for w in found]).astype(np.float32),
            np.array([w[1] for w in found]),
            np.array([str(w[2]) for w in found]),
        )
        usable = np.isfinite(X).all(axis=(1, 2)) & (np.ptp(X, axis=-1) > 0).all(axis=1)
        X, y, person = X[usable], y[usable], person[usable]
        test = split_people(y, person)
        for part, rows in (("train", ~test), ("test", test)):
            np.savez(arguments.data / f"{task}_{part}.npz", X=X[rows], y=y[rows], person=person[rows], fs=fs)
        counts = (
            pd.DataFrame({"y": y, "person": person})
            .groupby("y")
            .agg(windows=("y", "size"), people=("person", "nunique"))
        )
        print(f"{task}: {X.shape}, {len(set(person))} people, {(~usable).sum()} unusable windows\n{counts}", flush=True)


if __name__ == "__main__":
    main()
