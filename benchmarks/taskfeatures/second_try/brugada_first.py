import numpy as np
from scipy import signal as sps


def _clean(x):
    x = np.asarray(x, dtype=float).ravel()
    good = np.isfinite(x)
    if x.size == 0 or not good.any():
        return np.zeros(max(x.size, 1))
    if not good.all():
        idx = np.arange(x.size)
        x = np.interp(idx, idx[good], x[good])
    return x - np.median(x)


def _find_beats(x, fs):
    # QRS complexes are found by slope energy, so polarity does not matter
    high = min(25.0, 0.45 * fs)
    sos = sps.butter(2, [5.0, high], btype="bandpass", fs=fs, output="sos")
    band = sps.sosfiltfilt(sos, x)
    width = max(3, int(round(0.09 * fs)))
    energy = np.convolve(np.gradient(band) ** 2, np.ones(width) / width, mode="same")
    step = max(1, int(round(2.0 * fs)))
    tops = [np.max(energy[i:i + step]) for i in range(0, energy.size, step)]
    level = float(np.median(tops))
    if level <= 1e-14:
        return band, np.array([], dtype=int)
    peaks, _ = sps.find_peaks(energy, height=0.25 * level,
                              distance=max(1, int(round(0.35 * fs))))
    return band, peaks


def _median_beat(x, fs):
    # Returns the median beat and the index of its QRS centre, or None
    band, peaks = _find_beats(x, fs)
    pre = int(round(0.36 * fs))
    post = int(round(0.60 * fs))
    shift = max(1, int(round(0.05 * fs)))
    half = max(2, int(round(0.08 * fs)))
    peaks = peaks[(peaks >= pre + shift) & (peaks + post + shift < x.size)]
    if peaks.size == 0:
        return None
    for _ in range(2):
        template = np.median([band[p - half:p + half + 1] for p in peaks], axis=0)
        moved = []
        for p in peaks:
            scores = [np.dot(template, band[p + s - half:p + s + half + 1])
                      for s in range(-shift, shift + 1)]
            q = p + int(np.argmax(scores)) - shift
            if q >= pre + shift and q + post + shift < x.size:
                moved.append(q)
        if not moved:
            break
        peaks = np.array(moved, dtype=int)
    a = max(1, int(round(0.12 * fs)))
    b = max(0, int(round(0.05 * fs)))
    beats = []
    for p in peaks:
        beat = x[p - pre:p + post + 1]
        beats.append(beat - np.median(beat[pre - a:pre - b + 1]))
    return np.median(beats, axis=0), pre


def _qrs_onset(beat, centre, fs):
    slope = np.abs(np.gradient(beat))
    lo = max(0, centre - int(round(0.09 * fs)))
    hi = min(beat.size, centre + int(round(0.09 * fs)) + 1)
    limit = 0.15 * np.max(slope[lo:hi])
    above = np.flatnonzero(slope[lo:centre + 1] > limit)
    return lo + int(above[0]) if above.size else lo


def _part(t, beat, start, stop):
    # Beat resampled every 5 ms between two times counted from QRS onset
    grid = np.arange(start, stop + 0.0025, 0.005)
    return grid, np.interp(grid, t, beat)


def _p_to_qrs(t, beat):
    # Time from the P wave peak to QRS onset, after removing a straight line
    grid, y = _part(t, beat, -0.25, -0.03)
    line = np.linspace(np.mean(y[:3]), np.mean(y[-3:]), y.size)
    k = int(np.argmax(np.abs(y - line)))
    return float(-1000.0 * grid[k])


def _safe(v, limit):
    v = float(v)
    return float(np.clip(v, -limit, limit)) if np.isfinite(v) else 0.0


def round_1(signal, fs):
    fs = float(fs)
    x = _clean(signal)
    late_mv = fall = bulge = twave = hump = depth = late_part = p_time = 0.0

    found = None
    if x.size >= int(2 * fs) and np.ptp(x) > 1e-6:
        found = _median_beat(x, fs)

    if found is not None:
        beat, centre = found
        onset = _qrs_onset(beat, centre, fs)
        t = (np.arange(beat.size) - onset) / fs
        beat = beat - np.mean(_part(t, beat, -0.03, -0.01)[1])

        qrs = _part(t, beat, 0.0, 0.12)[1]
        size = float(np.ptp(qrs))
        if size > 1e-6:
            late = _part(t, beat, 0.08, 0.14)[1]
            late_mv = float(np.max(late))

            j_level = np.mean(_part(t, beat, 0.09, 0.12)[1])
            st_level = np.mean(_part(t, beat, 0.17, 0.20)[1])
            fall = (j_level - st_level) / size

            left = np.mean(_part(t, beat, 0.09, 0.11)[1])
            middle = np.mean(_part(t, beat, 0.15, 0.17)[1])
            right = np.mean(_part(t, beat, 0.21, 0.23)[1])
            bulge = (middle - 0.5 * (left + right)) / size

            t_seg = _part(t, beat, 0.22, 0.45)[1]
            twave = t_seg[int(np.argmax(np.abs(t_seg)))] / size

            grid, y = _part(t, beat, 0.0, 0.24)
            zone = np.flatnonzero((grid >= 0.0599) & (grid <= 0.1401))
            k = int(zone[np.argmax(y[zone])])
            rise = y[k] - np.min(y[:k + 1])
            drop = y[k] - np.min(y[k:min(y.size, k + 17)])
            hump = min(rise, drop) / size

            depth = -np.min(qrs) / size

            early_path = np.sum(np.abs(np.diff(_part(t, beat, 0.0, 0.08)[1])))
            late_path = np.sum(np.abs(np.diff(_part(t, beat, 0.08, 0.15)[1])))
            late_part = late_path / (early_path + late_path + 1e-9)

            p_time = _p_to_qrs(t, beat)

    return {
        "late_peak_mv": _safe(late_mv, 5.0),  # Highest level in mV 80 to 140 ms after QRS onset, which is raised by the high J point take-off of Brugada syndrome.
        "st_fall_rel": _safe(fall, 5.0),  # Drop from the J point to the ST segment 80 ms later relative to QRS size, which is positive in a coved Brugada pattern and usually negative in a normal rising ST segment.
        "st_bulge_rel": _safe(bulge, 5.0),  # Height of the middle ST segment above a straight line between its ends relative to QRS size, which separates a domed ST segment from a hollow or saddleback one.
        "t_signed_rel": _safe(twave, 10.0),  # Largest T wave deflection with its sign relative to QRS size, because a coved Brugada pattern ends in a negative T wave in the right chest leads.
        "late_hump_rel": _safe(hump, 5.0),  # Size of a separate late positive hump that both rises and falls again relative to QRS size, which captures the r prime wave of Brugada syndrome.
        "s_depth_rel": _safe(depth, 5.0),  # Share of the QRS size that lies below the level before the QRS, which shrinks when a late positive wave replaces the normal deep S wave in V1 to V3.
        "late_qrs_activity": _safe(late_part, 1.0),  # Share of the waveform movement that comes 80 to 150 ms after QRS onset, which grows with the delayed right ventricular conduction seen in Brugada syndrome.
        "p_to_qrs_ms": _safe(p_time, 400.0),  # Time in ms from the P wave peak to QRS onset, which can be longer because the sodium channel defect in Brugada syndrome slows conduction.
    }
