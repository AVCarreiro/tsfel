"""Prepare the ten datasets of PLAN_FEEDBACK.md in the same form as prepare.py.

python benchmarks/taskfeatures/prepare_feedback.py --data FOLDER [TASK ...]
"""

import io
import re
import urllib.request

import numpy as np
import pandas as pd
import prepare
from prepare import OPENNEURO, PHYSIONET, each, get, sample_classes, text, windows
from scipy.signal import resample_poly


def part(url, start, length):
    """Some bytes of a file."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(request, timeout=120) as reply:
        return reply.read()


def fill(signal, missing):
    """Straight lines over the missing samples of one channel."""
    time = np.arange(len(signal))
    return np.interp(time, time[~missing], signal[~missing]) if (~missing).any() else np.zeros(len(signal))


def header(url):
    """Sampling frequency, length, and gain and offset of each channel of a WFDB record."""
    lines = [line for line in text(url).splitlines() if line and not line.startswith("#")]
    first = lines[0].split()
    scales = [re.match(r"([-\d.e+]+)(?:\((-?\d+)\))?", line.split()[2]) for line in lines[1 : 1 + int(first[1])]]
    return float(first[2]), int(first[3]), np.array([[float(m[1]), float(m[2] or 0)] for m in scales])


def age():
    base = PHYSIONET + "autonomic-aging-cardiovascular/1.0.0/"
    table = pd.read_csv(io.StringIO(text(base + "subject-info.csv")), dtype={"ID": str}).dropna(subset="Age_group")
    table["y"] = pd.cut(
        table.Age_group.astype(int), [0, 3, 7, 15], labels=["under 30", "30 to 49", "50 and over"]
    ).astype(str)

    def read(row):
        try:
            fs, length, scales = header(f"{base}{row.ID}.hea")
            channels = len(scales)
            found = []
            for minute in (1, 3, 5, 7):
                start = int(minute * 60 * fs)
                if start + 40 * fs <= length:
                    raw = part(f"{base}{row.ID}.dat", start * channels * 2, int(40 * fs) * channels * 2)
                    signal = np.frombuffer(raw, "<i2").reshape(-1, channels).T[[0, channels - 1]]
                    signal = (signal - scales[[0, channels - 1], 1:]) / scales[[0, channels - 1], :1]
                    found.append((resample_poly(signal, 1, int(fs // 100), axis=1).astype(np.float32), row.y, row.ID))
            return found
        except (OSError, ValueError):
            return None

    return sum(each(read, sample_classes(table, "y", 250).itertuples()), []), 100


def birth():
    base = PHYSIONET + "ctu-uhb-ctgdb/1.0.0/"

    def read(name):
        ph = float(re.search(r"#pH\s+(\S+)", text(f"{base}{name}.hea"))[1])
        raw = np.frombuffer(get(f"{base}{name}.dat"), "<i2").reshape(-1, 2).T / 100
        found = []
        for end in range(raw.shape[1], 4799, -4800):
            window = raw[:, end - 4800 : end]
            missing = (window[0] < 50) | (window[0] > 220)
            if len(found) < 3 and missing.mean() < 0.5:
                signal = np.stack([fill(window[0], missing), window[1]])
                found.append((signal.astype(np.float32), "low" if ph <= 7.15 else "normal", name))
        return found

    return sum(each(read, text(base + "RECORDS").split()), []), 4


def brugada():
    base = PHYSIONET + "brugada-huca/1.0.0/"
    table = pd.read_csv(io.StringIO(text(base + "metadata.csv")))

    def read(row):
        raw = np.frombuffer(get(f"{base}files/{row.patient_id}/{row.patient_id}.dat"), "<i2").reshape(-1, 12).T
        return (
            (raw[6:9, :1200] / 1000, "brugada" if row.brugada else "none", row.patient_id)
            if raw.shape[1] >= 1200
            else None
        )

    return each(read, table[table.brugada != 2].itertuples()), 100


def balance():
    base = PHYSIONET + "hbedb/1.0.0/"
    table = pd.read_csv(io.StringIO(text(base + "BDSinfo.txt")), sep="\t")

    def read(row):
        _, _, scales = header(f"{base}{row.Trial}.hea")
        raw = np.frombuffer(get(f"{base}{row.Trial}.dat"), "<i4").reshape(-1, 8).T[6:]
        signal = (raw - scales[6:, 1:]) / scales[6:, :1]
        return resample_poly(signal, 1, 2, axis=1)[:, 750:2250], "older" if row.Age >= 60 else "younger", row.Subject

    return each(read, table.itertuples()), 50


def retina():
    base = PHYSIONET + "perg-ioba-dataset/1.0.0/csv/"
    table = pd.read_csv(io.StringIO(text(base + "participants_info.csv")), dtype=str)
    person = {name: name for name in table.id_record}  # several visits of one person carry each other's numbers

    def root(name):
        while person[name] != name:
            name = person[name]
        return name

    for row in table.itertuples():
        for other in re.findall(r"\d{4}", str(row.rep_record)):
            if other in person:
                person[root(other)] = root(row.id_record)
    normal = (
        table.assign(person=table.id_record.map(root)).groupby("person").diagnosis1.agg(lambda d: (d == "Normal").all())
    )

    def read(name):
        raw = pd.read_csv(io.StringIO(text(f"{base}{name}.csv")))
        found = []
        for number in (1, 2):
            if f"RE_{number}" in raw and f"LE_{number}" in raw:
                signal = raw[[f"RE_{number}", f"LE_{number}"]].to_numpy(float).T[:, :255]
                if signal.shape[1] == 255 and np.isfinite(signal).all():
                    found.append((signal, "normal" if normal[root(name)] else "diagnosis", root(name)))
        return found

    return sum(each(read, table.id_record), []), 1700


def survival():
    base = PHYSIONET + "music-sudden-cardiac-death/1.0.0/"
    raw = get(base + "subject-info.csv").decode("latin-1")
    table = pd.read_csv(io.StringIO(raw), sep=";", dtype=str)
    table = table.rename(columns={"Patient ID": "person", "Cause of death": "cause", "Exit of the study": "exit"})
    table = table[(table.cause.isin(["3", "6", "7"])) | ((table.cause == "0") & table.exit.isna())]

    def read(row):
        url = f"{base}High-resolution_ECG/{row.person}_H"
        try:
            fs, length, scales = header(url + ".hea")
            found = []
            for minute in (1, 4, 7):
                start = int(minute * 60 * fs)
                if start + 10 * fs <= length:
                    raw = np.frombuffer(part(url + ".dat", start * 6, int(10 * fs) * 6), "<i2").reshape(-1, 3).T
                    signal = resample_poly(raw / scales[:, :1], 1, int(fs // 200), axis=1)
                    found.append((signal.astype(np.float32), "survived" if row.cause == "0" else "died", row.person))
            return found
        except (OSError, ValueError):
            return None

    return sum(each(read, table.itertuples()), []), 200


def tremor():
    import tempfile
    from pathlib import Path

    import mne

    base = OPENNEURO + "ds004584/"
    table = pd.read_csv(io.StringIO(text(base + "participants.tsv")), sep="\t")

    def read(row):
        name = f"{row.participant_id}_task-Rest_eeg"
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("set", "fdt"):
                try:
                    Path(folder, f"{name}.{kind}").write_bytes(get(f"{base}{row.participant_id}/eeg/{name}.{kind}"))
                except OSError:
                    return None
            raw = mne.io.read_raw_eeglab(f"{folder}/{name}.set", preload=True, verbose="error")
        if not {"Fz", "Cz", "C3", "C4", "O1", "O2"} <= set(raw.ch_names):
            return None
        signal = raw.get_data(["Fz", "Cz", "C3", "C4", "O1", "O2"]) * 1e6
        signal = resample_poly(signal, 1, int(raw.info["sfreq"] // 125), axis=1).astype(np.float32)
        return [
            (w.copy(), "parkinson" if row.GROUP == "PD" else "control", row.participant_id)
            for w in windows(signal, 1250, 12)
        ]

    return sum(each(read, table.itertuples(), 6), []), 125


def gesture():
    base = PHYSIONET + "grabmyo/1.0.0/Session1/"
    names = {1: "side pinch", 4: "thumb to index", 11: "wrist up", 12: "wrist down", 15: "hand open", 16: "hand close"}

    def read(item):
        person, movement, trial = item
        url = f"{base}session1_participant{person}/session1_participant{person}_gesture{movement}_trial{trial}"
        try:
            fs, _, scales = header(url + ".hea")
            raw = np.frombuffer(get(url + ".dat"), "<i2").reshape(-1, len(scales)).T[[0, 4, 8, 12]]  # F1, F5, F9, F13
        except (OSError, ValueError):
            return None
        signal = raw[:, int(1.5 * fs) : int(3.5 * fs)] / scales[[0, 4, 8, 12], :1]
        return resample_poly(signal, 1, 2, axis=1), names[movement], person

    return each(read, [(p, m, t) for p in range(1, 44) for m in names for t in range(1, 6)]), 1024


def pulse():
    base = PHYSIONET + "butppg/2.0.0/"
    table = pd.read_csv(io.StringIO(get(base + "quality-hr-ann.csv").decode("utf-8-sig")), dtype={"ID": str})
    table = sample_classes(table, "Quality", 1500)

    def read(row):
        # In most recordings, each of the 300 samples is stored as a channel of its own. The others have three colours.
        try:
            _, _, scales = header(f"{base}{row.ID}/{row.ID}_PPG.hea")
            raw = np.frombuffer(get(f"{base}{row.ID}/{row.ID}_PPG.dat"), "<i2")
        except (OSError, ValueError):
            return None
        if len(scales) < 300:
            raw, scales = raw.reshape(-1, len(scales))[:, 0], scales[:1]
        signal = (raw[:300] - scales[:300, 1]) / scales[:300, 0]
        return (signal[None], "usable" if row.Quality else "not usable", row.ID[:3]) if len(signal) == 300 else None

    return each(read, table.itertuples()), 30


def stress():
    base = PHYSIONET + "wearable-device-dataset/1.0.1/Wearable_Dataset/"
    files = re.findall(
        r"Wearable_Dataset/(\w+)/(\w+)/BVP\.csv", text(PHYSIONET + "wearable-device-dataset/1.0.1/SHA256SUMS.txt")
    )
    names = {"STRESS": "stress", "AEROBIC": "cycling", "ANAEROBIC": "sprints"}

    def read(item):
        session, person = item
        signals = []
        for kind in ("ACC", "BVP", "EDA", "TEMP"):
            lines = text(f"{base}{session}/{person}/{kind}.csv").split()
            lines = [line for line in lines if not re.search(r"\d{4}-\d\d-\d\d|\d\d:\d\d", line)]
            values = np.array([line.split(",") for line in lines], float)
            fs, values = values[0, 0], np.linalg.norm(values[1:], axis=1) if kind == "ACC" else values[1:, 0]
            signals.append(np.interp(np.arange(0, len(values) / fs, 1 / 32), np.arange(len(values)) / fs, values))
        length = min(len(signal) for signal in signals)
        signal = np.stack([signal[:length] for signal in signals]).astype(np.float32)
        return [(w.copy(), names[session], person.split("_")[0]) for w in windows(signal, 1920, 12)]

    return sum(each(read, files), []), 32


prepare.TASKS = {
    f.__name__: f for f in (age, birth, brugada, balance, retina, survival, tremor, gesture, pulse, stress)
}

if __name__ == "__main__":
    prepare.main()
