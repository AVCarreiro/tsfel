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


def _detail_defaults():
    return {"pr": 120.0, "p_same": 0.5, "net": 0.0, "peak": 45.0,
            "tail": 0.4, "st": 0.0, "tpte": 80.0, "t_var": 0.02}


def _remove_lines(rows):
    # Subtract the straight line that joins the ends of every row.
    ramp = np.linspace(0.0, 1.0, rows.shape[1])[None, :]
    return rows - rows[:, :1] * (1.0 - ramp) - rows[:, -1:] * ramp


def _p_details(cut, beat, on, fs, out):
    p0 = max(0, on - int(0.24 * fs))
    p1 = on - int(0.02 * fs)
    if p1 - p0 < max(5, int(0.08 * fs)):
        return
    width = max(3, int(0.025 * fs))
    part = ndimage.uniform_filter1d(beat[p0:p1], width)
    bump = _remove_lines(part[None, :])[0]
    top = p0 + int(np.argmax(np.abs(bump)))
    out["pr"] = 1000.0 * (on - top) / fs

    # Mean correlation over all pairs of single beats, without self-pairs.
    rows = ndimage.uniform_filter1d(cut[:, p0:p1], width, axis=1)
    unit = _unit_rows(_remove_lines(rows))
    n = len(unit)
    total = float(np.sum(np.sum(unit, axis=0) ** 2))
    own = float(np.sum(unit ** 2))
    out["p_same"] = (total - own) / (n * (n - 1))


def _t_details(cut, beat, on, off, size, rr, pre, fs, out):
    t0 = off + int(0.06 * fs)
    t1 = min(len(beat), pre + int(min(0.6, max(0.34, 0.72 * rr)) * fs))
    if t1 - t0 < max(5, int(0.08 * fs)):
        return

    # T peak and T end, the end by the tangent at the steepest return.
    smooth = ndimage.gaussian_filter1d(beat, 0.012 * fs)
    bump = _remove_lines(smooth[None, t0:t1])[0]
    k = int(np.argmax(np.abs(bump)))
    peak = t0 + k
    sign = 1.0 if bump[k] >= 0 else -1.0
    stop = min(t1, peak + int(0.16 * fs))
    if stop - peak >= 4:
        fall = -sign * np.gradient(smooth)[peak:stop]
        j = int(np.argmax(fall))
        steep = float(fall[j])
        if steep > 1e-9 * size:
            extra = sign * float(smooth[peak + j] - smooth[t1 - 1]) / steep
            extra = min(max(extra, 0.0), 0.1 * fs)
            out["tpte"] = 1000.0 * (j + extra) / fs

    # Change of the T wave between beats, after scaling each beat by its QRS.
    ref = beat[on:off + 1]
    power = float(np.sum(ref ** 2))
    if power <= 1e-12:
        return
    gain = np.clip(cut[:, on:off + 1] @ ref / power, 0.5, 2.0)
    rows = ndimage.uniform_filter1d(cut[:, t0:t1] / gain[:, None],
                                    max(3, int(0.03 * fs)), axis=1)
    rows = _remove_lines(rows)
    rest = rows - np.median(rows, axis=0)
    each = np.sqrt(np.mean(rest ** 2, axis=1))
    out["t_var"] = float(np.median(each)) / size


def _beat_details(x, y, centers, similar, rr, fs):
    out = _detail_defaults()
    pre, post = int(0.36 * fs), int(0.6 * fs)
    ok = (centers >= pre) & (centers + post <= len(y))
    good = ok & (similar >= 0.8)
    if np.sum(good) < 3:
        good = ok
    if np.sum(good) < 2:
        return out
    used = centers[good]
    cut = _cut(y, used, pre, post)
    cut = cut - np.median(cut[:, pre - int(0.12 * fs):pre - int(0.06 * fs)],
                          axis=1, keepdims=True)
    beat = np.median(cut, axis=0)
    on, off = _qrs_limits(beat, pre, fs)
    if off - on < 3:
        return out

    # The level just before the QRS is the zero of all beats.
    a = max(0, on - int(0.025 * fs))
    cut = cut - np.median(cut[:, a:on + 1], axis=1, keepdims=True)
    beat = beat - np.median(beat[a:on + 1])
    qrs = beat[on:off + 1]
    size = float(np.ptp(qrs))
    if size <= 1e-9:
        return out

    # Direction and timing of the QRS.
    up = max(float(np.max(qrs)), 0.0)
    down = max(-float(np.min(qrs)), 0.0)
    out["net"] = (up - down) / max(up + down, 1e-12)
    top = int(np.argmax(np.abs(qrs)))
    out["peak"] = 1000.0 * top / fs
    main = 1.0 if qrs[top] >= 0 else -1.0

    # ST level around 60 ms after the end of the QRS.
    s0 = off + int(0.05 * fs)
    s1 = min(len(beat), off + int(0.07 * fs) + 1)
    if s1 > s0:
        out["st"] = main * float(np.mean(beat[s0:s1])) / size

    # Fast content at the end of the QRS, from the aligned median beat.
    if fs >= 120:
        sos = sps.butter(2, [40.0, min(90.0, 0.45 * fs)], btype="bandpass",
                         fs=fs, output="sos")
        fast = np.median(_cut(sps.sosfiltfilt(sos, x), used, pre, post), axis=0)
        whole = float(np.sqrt(np.mean(fast[on:off + 1] ** 2)))
        t0 = max(on, off - int(0.03 * fs))
        t1 = min(len(fast), off + int(0.01 * fs) + 1)
        if whole > 1e-9:
            out["tail"] = float(np.sqrt(np.mean(fast[t0:t1] ** 2))) / whole

    _p_details(cut, beat, on, fs, out)
    _t_details(cut, beat, on, off, size, rr, pre, fs, out)
    return out


def round_2(signal, fs):
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    d = _detail_defaults()
    spread = float(np.std(x)) if len(x) else 0.0
    if len(x) >= int(2 * fs) and spread > 1e-12:
        x = (x - np.median(x)) / spread
        beats = _find_beats(x, fs)
        if len(beats) >= 3:
            sos = sps.butter(2, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
            y = sps.sosfiltfilt(sos, x)
            centers, times, similar = _align(y, beats, fs)
            if len(centers) >= 3:
                rr = _fin(_rhythm(times, similar, fs)[0], 0.85, 0.2, 3.0)
                d = _beat_details(x, y, centers, similar, rr, fs)
    return {
        "p_peak_to_qrs_ms": _fin(d["pr"], 120.0, 0.0, 300.0),  # Time from the P wave peak to the QRS start in milliseconds; a long delay shows slow conduction from atria to ventricles, which is common in advanced heart failure.
        "p_wave_repeatability": _fin(d["p_same"], 0.5, -1.0, 1.0),  # Mean correlation between the P wave windows of single beats; it is near one in sinus rhythm and near zero in atrial fibrillation, which worsens the outlook.
        "qrs_net_direction": _fin(d["net"], 0.0, -1.0, 1.0),  # Balance of the upward and downward QRS peaks from minus one to one; lost or reversed forces in a lead point to an old infarct, a bundle branch block or a shifted axis.
        "qrs_time_to_peak_ms": _fin(d["peak"], 45.0, 0.0, 300.0),  # Time from the QRS start to its largest deflection in milliseconds; a late peak shows that activation reaches the wall slowly in a dilated or blocked ventricle.
        "qrs_late_fast_ratio": _fin(d["tail"], 0.4, 0.0, 5.0),  # Strength above 40 Hz in the last part of the QRS relative to the whole QRS; late fast activity comes from slow conduction in scar that can start fatal arrhythmias.
        "st_level_signed": _fin(d["st"], 0.0, -2.0, 2.0),  # ST level 60 ms after the QRS relative to the QRS height, negative when it opposes the main QRS deflection; such a shift shows strain, ischaemia or a conduction block.
        "t_peak_to_end_ms": _fin(d["tpte"], 80.0, 0.0, 300.0),  # Time from the T wave peak to its end in milliseconds; a long value means that the ventricle recovers unevenly, which favours fatal arrhythmias.
        "t_beat_to_beat_change": _fin(d["t_var"], 0.02, 0.0, 2.0),  # Typical difference of single T waves from the median T wave relative to the QRS height; unstable repolarisation is a known warning sign of sudden cardiac death.
    }


def _force_defaults():
    return {"turns": 2.0, "first": 0.0, "last": 0.0, "steep": 0.05,
            "breath": 0.05, "p_width": 60.0, "p_net": 0.0, "t_area": 0.0}


def _count_turns(wave, step):
    # Count changes of direction, ignoring movements smaller than step.
    turns = 0
    direction = 0
    low = high = float(wave[0])
    for v in wave[1:]:
        v = float(v)
        if direction == 0:
            low = min(low, v)
            high = max(high, v)
            if v - low >= step:
                direction = 1
                high = v
            elif high - v >= step:
                direction = -1
                low = v
        elif direction == 1:
            if v > high:
                high = v
            elif high - v >= step:
                turns += 1
                direction = -1
                low = v
        else:
            if v < low:
                low = v
            elif v - low >= step:
                turns += 1
                direction = 1
                high = v
    return turns


def _p_form(beat, on, fs, out):
    p0 = max(0, on - int(0.24 * fs))
    p1 = on - int(0.02 * fs)
    if p1 - p0 < max(5, int(0.08 * fs)):
        return
    part = ndimage.uniform_filter1d(beat[p0:p1], max(3, int(0.025 * fs)))
    bump = _remove_lines(part[None, :])[0]
    area = float(np.sum(np.abs(bump)))
    if area <= 1e-9:
        return
    out["p_net"] = float(np.sum(bump)) / area
    top = int(np.argmax(np.abs(bump)))
    side = bump if bump[top] >= 0 else -bump
    level = 0.3 * float(side[top])
    a = b = top
    while a > 0 and side[a - 1] > level:
        a -= 1
    while b < len(side) - 1 and side[b + 1] > level:
        b += 1
    out["p_width"] = 1000.0 * (b - a + 1) / fs


def _forces(y, centers, similar, rr, fs):
    out = _force_defaults()
    pre, post = int(0.36 * fs), int(0.6 * fs)
    ok = (centers >= pre) & (centers + post <= len(y))
    good = ok & (similar >= 0.8)
    if np.sum(good) < 3:
        good = ok
    if np.sum(good) < 2:
        return out
    cut = _cut(y, centers[good], pre, post)
    cut = cut - np.median(cut[:, pre - int(0.12 * fs):pre - int(0.06 * fs)],
                          axis=1, keepdims=True)
    beat = np.median(cut, axis=0)
    on, off = _qrs_limits(beat, pre, fs)
    if off - on < 3:
        return out
    beat = beat - np.median(beat[max(0, on - int(0.025 * fs)):on + 1])
    qrs = beat[on:off + 1]
    size = float(np.ptp(qrs))
    if size <= 1e-9:
        return out

    # Notches, early and late forces, and speed of the QRS.
    out["turns"] = _count_turns(qrs, 0.04 * size)
    n = min(len(qrs), max(2, int(0.03 * fs)))
    out["first"] = float(np.mean(qrs[:n])) / size
    out["last"] = float(np.mean(qrs[-n:])) / size
    out["steep"] = float(np.max(np.abs(np.gradient(qrs)))) * fs / (1000.0 * size)

    # Spread of the QRS height over the single beats.
    heights = np.ptp(cut[:, on:off + 1], axis=1)
    middle = float(np.median(heights))
    if middle > 1e-9:
        q1, q3 = np.percentile(heights, [25, 75])
        out["breath"] = float(q3 - q1) / middle

    _p_form(beat, on, fs, out)

    # Area of the T wave above the line that joins the ends of its window.
    t0 = off + int(0.06 * fs)
    t1 = min(len(beat), pre + int(min(0.6, max(0.34, 0.72 * rr)) * fs))
    area = float(np.sum(np.abs(qrs)))
    if t1 - t0 >= max(5, int(0.08 * fs)) and area > 1e-9:
        smooth = ndimage.gaussian_filter1d(beat, 0.012 * fs)
        bump = _remove_lines(smooth[None, t0:t1])[0]
        out["t_area"] = float(np.sum(bump)) / area
    return out


def round_3(signal, fs):
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    d = _force_defaults()
    spread = float(np.std(x)) if len(x) else 0.0
    if len(x) >= int(2 * fs) and spread > 1e-12:
        x = (x - np.median(x)) / spread
        beats = _find_beats(x, fs)
        if len(beats) >= 3:
            sos = sps.butter(2, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
            y = sps.sosfiltfilt(sos, x)
            centers, times, similar = _align(y, beats, fs)
            if len(centers) >= 3:
                rr = _fin(_rhythm(times, similar, fs)[0], 0.85, 0.2, 3.0)
                d = _forces(y, centers, similar, rr, fs)
    return {
        "qrs_turn_count": _fin(d["turns"], 2.0, 0.0, 30.0),  # Number of direction changes inside the median QRS that exceed 4 percent of its height; extra notches show that the impulse has to travel around scar.
        "qrs_first_30ms_level": _fin(d["first"], 0.0, -1.0, 1.0),  # Signed mean of the first 30 ms of the QRS relative to its height; abnormal early forces in a lead point to an old infarct or a left bundle branch block.
        "qrs_last_30ms_level": _fin(d["last"], 0.0, -1.0, 1.0),  # Signed mean of the last 30 ms of the QRS relative to its height; strong late forces show which region of the ventricle is activated too late.
        "qrs_steepness_per_ms": _fin(d["steep"], 0.05, 0.0, 1.0),  # Steepest change of the median QRS per millisecond as a share of its height; a slow slope means slow spread through diseased muscle, whatever the voltage.
        "qrs_height_spread": _fin(d["breath"], 0.05, 0.0, 3.0),  # Middle spread of the QRS height over the normal beats divided by its median; laboured breathing and unstable beats in severe heart failure make it larger.
        "p_wave_width_ms": _fin(d["p_width"], 60.0, 0.0, 300.0),  # Width of the main P wave at 30 percent of its height in milliseconds; a wide P wave shows a stretched atrium caused by high filling pressure.
        "p_net_direction": _fin(d["p_net"], 0.0, -1.0, 1.0),  # Balance of the upward and downward P wave areas from minus one to one; a two-sided or reversed P wave in a lead is a sign of left atrial overload.
        "t_to_qrs_area": _fin(d["t_area"], 0.0, -5.0, 5.0),  # Signed T wave area divided by the absolute QRS area, in the fixed direction of the lead; an abnormal direction or size shows disturbed recovery, which predicts cardiac death.
    }
