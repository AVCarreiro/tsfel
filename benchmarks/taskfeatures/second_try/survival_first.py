import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _fin(value, default, low, high):
    value = float(value)
    if not np.isfinite(value):
        return float(default)
    return float(min(max(value, low), high))


def _find_beats(x, fs):
    # Envelope of the band-passed slope: high in the QRS, low in P and T.
    sos = sps.butter(2, [8.0, 30.0], btype="bandpass", fs=fs, output="sos")
    slope = np.gradient(sps.sosfiltfilt(sos, x))
    env = ndimage.uniform_filter1d(slope ** 2, max(3, int(0.12 * fs)))
    env = np.sqrt(np.maximum(env, 0.0))
    block = max(1, int(2.0 * fs))
    tops = [np.max(env[i:i + block]) for i in range(0, len(env), block)
            if len(env[i:i + block]) >= block // 2]
    level = float(np.median(tops)) if tops else 0.0
    if level <= 0:
        return np.array([], dtype=int)
    peaks, _ = sps.find_peaks(env, height=0.4 * level,
                              distance=max(1, int(0.3 * fs)))
    return peaks


def _cut(y, centers, pre, post):
    idx = np.asarray(centers, dtype=int)[:, None] + np.arange(-pre, post)[None, :]
    return y[idx]


def _unit_rows(a):
    a = a - np.mean(a, axis=-1, keepdims=True)
    norm = np.sqrt(np.sum(a ** 2, axis=-1, keepdims=True))
    return a / np.maximum(norm, 1e-12)


def _align(y, beats, fs):
    # Shift each beat to match the median QRS; return times and similarity.
    half = int(0.1 * fs)
    reach = max(2, int(0.05 * fs))
    margin = half + reach + 1
    beats = beats[(beats >= margin) & (beats < len(y) - margin)]
    if len(beats) < 3:
        return beats, beats.astype(float), np.ones(len(beats))
    shifts = np.arange(-reach, reach + 1)
    centers = beats.copy()
    corr = None
    for _ in range(2):
        template = _unit_rows(np.median(_cut(y, centers, half, half), axis=0))
        corr = np.array([_unit_rows(_cut(y, beats + s, half, half)) @ template
                         for s in shifts])
        centers = beats + shifts[np.argmax(corr, axis=0)]
    best = np.argmax(corr, axis=0)
    times = centers.astype(float)
    for k, b in enumerate(best):
        if 0 < b < len(shifts) - 1:
            left, mid, right = corr[b - 1, k], corr[b, k], corr[b + 1, k]
            curve = left - 2 * mid + right
            if curve < -1e-12:
                times[k] += np.clip(0.5 * (left - right) / curve, -0.5, 0.5)
    return centers, times, np.max(corr, axis=0)


def _qrs_limits(beat, center, fs):
    # Walk outwards from the steepest point until the slope stays low.
    slope = ndimage.uniform_filter1d(np.abs(np.gradient(beat)),
                                     max(3, int(0.015 * fs)))
    a = max(0, center - int(0.1 * fs))
    b = min(len(beat), center + int(0.1 * fs) + 1)
    top = a + int(np.argmax(slope[a:b]))
    active = slope > 0.12 * slope[top]
    quiet = max(2, int(0.02 * fs))
    first = max(0, center - int(0.14 * fs))
    last = min(len(beat) - 1, center + int(0.16 * fs))
    on = top
    gap = 0
    for i in range(top, first - 1, -1):
        if active[i]:
            on = i
            gap = 0
        else:
            gap += 1
            if gap >= quiet:
                break
    off = top
    gap = 0
    for i in range(top, last + 1):
        if active[i]:
            off = i
            gap = 0
        else:
            gap += 1
            if gap >= quiet:
                break
    return on, off


def _rhythm(times, similar, fs):
    rr = np.diff(times) / fs
    rr = rr[rr > 0]
    if len(rr) < 2:
        return 0.85, 0.02, 0.0
    mid = float(np.median(rr))
    normal = np.abs(rr - mid) <= 0.15 * mid
    diffs = np.diff(rr)
    keep = normal[1:] & normal[:-1]
    if np.sum(keep) >= 3:
        diffs = diffs[keep]
    variation = np.sqrt(np.mean(diffs ** 2)) / max(mid, 1e-6)
    odd = similar < 0.8
    if len(rr) == len(times) - 1:
        odd = odd.copy()
        odd[1:] |= rr < 0.85 * mid
    return mid, variation, float(np.mean(odd))


def _shape(y, centers, similar, rr, fs):
    out = {"width": 100.0, "path": 2.5, "t": 0.0, "qtc": 420.0, "p": 0.0}
    pre, post = int(0.32 * fs), int(0.6 * fs)
    ok = (centers >= pre) & (centers + post <= len(y))
    good = ok & (similar >= 0.8)
    if np.sum(good) < 3:
        good = ok
    if np.sum(good) < 2:
        return out
    cut = _cut(y, centers[good], pre, post)
    base = np.median(cut[:, pre - int(0.12 * fs):pre - int(0.06 * fs)],
                     axis=1, keepdims=True)
    beat = np.median(cut - base, axis=0)
    on, off = _qrs_limits(beat, pre, fs)
    if off - on < 3:
        return out
    beat = beat - np.median(beat[max(0, on - int(0.025 * fs)):on + 1])
    qrs = beat[on:off + 1]
    size = float(np.ptp(qrs))
    if size <= 1e-12:
        return out
    out["width"] = 1000.0 * (off - on) / fs
    out["path"] = float(np.sum(np.abs(np.diff(qrs)))) / size

    # P wave: height above the straight line joining the ends of its window.
    p0 = max(0, on - int(0.2 * fs))
    p1 = on - int(0.02 * fs)
    if p1 - p0 >= int(0.08 * fs):
        part = ndimage.uniform_filter1d(beat[p0:p1], max(3, int(0.02 * fs)))
        line = np.linspace(part[0], part[-1], len(part))
        out["p"] = float(np.max(np.abs(part - line))) / size

    # T wave: largest deflection from the zero level after the ST segment.
    t0 = off + int(0.06 * fs)
    t1 = min(len(beat), pre + int(min(0.6, max(0.34, 0.72 * rr)) * fs))
    if t1 - t0 < int(0.08 * fs):
        return out
    smooth = ndimage.gaussian_filter1d(beat, 0.012 * fs)
    seg = smooth[t0:t1]
    # Remove the straight line first so that an ST shift is not taken as T.
    bump = seg - np.linspace(seg[0], seg[-1], len(seg))
    peak = t0 + int(np.argmax(np.abs(bump)))
    sign = 1.0 if bump[peak - t0] >= 0 else -1.0
    main = 1.0 if qrs[int(np.argmax(np.abs(qrs)))] >= 0 else -1.0
    out["t"] = main * float(smooth[peak]) / size

    # T end: tangent at the steepest return, crossed with the level after T.
    stop = min(t1, peak + int(0.16 * fs))
    if stop - peak >= 4:
        fall = -sign * np.gradient(smooth)[peak:stop]
        k = int(np.argmax(fall))
        steep = float(fall[k])
        end = float(peak + k)
        if steep > 1e-12:
            rest = float(smooth[t1 - 1])
            extra = sign * (smooth[peak + k] - rest) / steep
            end += min(max(extra, 0.0), 0.1 * fs)
        qt = 1000.0 * (end - on) / fs
        out["qtc"] = qt + 154.0 * (1.0 - rr)
    return out


def round_1(signal, fs):
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    rr, variation, odd = 0.85, 0.02, 0.0
    shape = {"width": 100.0, "path": 2.5, "t": 0.0, "qtc": 420.0, "p": 0.0}
    spread = float(np.std(x)) if len(x) else 0.0
    if len(x) >= int(2 * fs) and spread > 1e-12:
        x = (x - np.median(x)) / spread
        beats = _find_beats(x, fs)
        if len(beats) >= 3:
            sos = sps.butter(2, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
            y = sps.sosfiltfilt(sos, x)
            centers, times, similar = _align(y, beats, fs)
            if len(centers) >= 3:
                rr, variation, odd = _rhythm(times, similar, fs)
                shape = _shape(y, centers, similar, rr, fs)
    rr = _fin(rr, 0.85, 0.2, 3.0)
    return {
        "heart_rate": 60.0 / rr,  # Median heart rate in beats per minute; a fast resting rate shows the stress drive of a failing heart and predicts cardiac death.
        "normal_rr_variation": _fin(variation, 0.02, 0.0, 1.0),  # Typical change between neighbouring normal RR intervals divided by the median RR; very low values show lost vagal control, which raises the risk.
        "odd_beat_fraction": _fin(odd, 0.0, 0.0, 1.0),  # Share of beats that come early or have an unusual QRS shape; frequent ectopic beats point to an unstable ventricle and a risk of fatal arrhythmia.
        "qrs_width_ms": _fin(shape["width"], 100.0, 0.0, 400.0),  # Duration of the median QRS in milliseconds; a wide QRS means slow or blocked conduction in a damaged ventricle and a worse outcome.
        "qrs_path_ratio": _fin(shape["path"], 2.5, 0.0, 20.0),  # Total up and down travel inside the QRS divided by its height; notches from scar tissue make the path longer than in a smooth QRS.
        "t_to_qrs_signed": _fin(shape["t"], 0.0, -3.0, 3.0),  # T wave height relative to the QRS height, negative when T opposes the main QRS deflection; flat or opposed T waves show abnormal repolarisation.
        "qt_corrected_ms": _fin(shape["qtc"], 420.0, 150.0, 750.0),  # Time from QRS start to T end in milliseconds, corrected for heart rate; slow repolarisation favours dangerous ventricular arrhythmias.
        "p_to_qrs_height": _fin(shape["p"], 0.0, 0.0, 3.0),  # P wave height in the median beat relative to the QRS height; it is near zero in atrial fibrillation and larger with a strained atrium or a low QRS voltage.
    }
