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


def _defaults_2():
    return {"height": 0.0, "initial": 0.0, "st": 0.0, "tpe": 90.0,
            "late": -1.0, "scatter": 0.1, "repeat": 0.0, "pr": 110.0}


def _repeatability(rows):
    # Mean correlation between all pairs of rows, without a double loop.
    n = len(rows)
    if n < 3 or rows.shape[1] < 4:
        return 0.0
    unit = _unit_rows(rows)
    total = float(np.sum(np.sum(unit, axis=0) ** 2))
    own = float(np.sum(unit ** 2))
    return (total - own) / (n * (n - 1))


def _remove_lines(rows):
    # Subtract from each row the straight line that joins its two ends.
    ramp = np.linspace(0.0, 1.0, rows.shape[1])[None, :]
    return rows - rows[:, :1] * (1.0 - ramp) - rows[:, -1:] * ramp


def _late_activity(x, centers, on, off, pre, post, fs):
    # Fast activity around the QRS end, compared with the whole QRS.
    sos = sps.butter(2, 0.2 * fs, btype="highpass", fs=fs, output="sos")
    fast = np.median(_cut(sps.sosfiltfilt(sos, x), centers, pre, post), axis=0)
    power = fast ** 2
    whole = float(np.mean(power[on:off + 1]))
    a = max(on, off - int(0.01 * fs))
    b = min(len(power), off + int(0.03 * fs) + 1)
    c = min(len(power) - 1, off + int(0.08 * fs))
    d = min(len(power), c + int(0.10 * fs))
    if whole <= 1e-14 or b <= a or d <= c:
        return -1.0
    late = float(np.mean(power[a:b])) - float(np.mean(power[c:d]))
    return 0.5 * np.log10(max(late / whole, 1e-4))


def _details(x, y, centers, similar, rr, fs):
    out = _defaults_2()
    pre, post = int(0.32 * fs), int(0.6 * fs)
    ok = (centers >= pre) & (centers + post <= len(y))
    good = ok & (similar >= 0.8)
    if np.sum(good) < 3:
        good = ok
    if np.sum(good) < 2:
        return out
    centers = np.unique(centers[good])
    if len(centers) < 2:
        return out

    # QRS limits from the filtered median beat.
    first = np.median(_cut(y, centers, pre, post), axis=0)
    on, off = _qrs_limits(first, pre, fs)
    if off - on < 3:
        return out

    # Baseline through the PR levels; this keeps the ST level undistorted.
    sos = sps.butter(2, 0.2 * fs, btype="lowpass", fs=fs, output="sos")
    low = sps.sosfiltfilt(sos, x)
    zero = max(2, int(0.02 * fs))
    spots = centers - pre + on
    spots = np.maximum(spots, zero)
    levels = np.median(_cut(low, spots, zero, 1), axis=1)
    z = low - np.interp(np.arange(len(low)), spots, levels)
    cut = _cut(z, centers, pre, post)
    beat = np.median(cut, axis=0)
    qrs = beat[on:off + 1]
    size = float(np.ptp(qrs))
    if size <= 1e-9:
        return out
    out["height"] = size

    area = float(np.sum(np.abs(qrs)))
    start = qrs[:max(3, int(0.04 * fs))]
    out["initial"] = float(np.sum(start)) / max(area, 1e-12)

    main = 1.0 if qrs[int(np.argmax(np.abs(qrs)))] >= 0 else -1.0
    s0 = off + int(0.05 * fs)
    s1 = min(len(beat), off + int(0.07 * fs) + 1)
    if s1 > s0:
        out["st"] = main * float(np.mean(beat[s0:s1])) / size

    out["late"] = _late_activity(x, centers, on, off, pre, post, fs)

    soft = ndimage.gaussian_filter1d(cut, 0.012 * fs, axis=1)
    smooth = np.median(soft, axis=0)

    # P wave: is it the same before every beat, and when does it come?
    p1 = on - int(0.02 * fs)
    p0 = max(0, on - int(min(0.22, max(0.14, 0.30 * rr)) * fs))
    if p1 - p0 >= int(0.08 * fs):
        out["repeat"] = _repeatability(_remove_lines(soft[:, p0:p1]))
    p0 = max(0, on - int(min(0.28, max(0.14, 0.34 * rr)) * fs))
    if p1 - p0 >= int(0.08 * fs):
        part = _remove_lines(smooth[None, p0:p1])[0]
        top = p0 + int(np.argmax(np.abs(part)))
        out["pr"] = 1000.0 * (on - top) / fs

    # T wave: same search window as in the first round.
    t0 = off + int(0.06 * fs)
    t1 = min(len(beat), pre + int(min(0.6, max(0.34, 0.72 * rr)) * fs))
    if t1 - t0 < int(0.08 * fs):
        return out
    bump = _remove_lines(smooth[None, t0:t1])[0]
    k = int(np.argmax(np.abs(bump)))
    sign = 1.0 if bump[k] >= 0 else -1.0
    peak = t0 + k
    stop = min(t1, peak + int(0.16 * fs))
    if stop - peak >= 4:
        fall = -sign * np.gradient(smooth)[peak:stop]
        j = int(np.argmax(fall))
        steep = float(fall[j])
        if steep > 1e-12:
            rest = float(smooth[t1 - 1])
            extra = sign * (float(smooth[peak + j]) - rest) / steep
            extra = min(max(extra, 0.0), 0.1 * fs)
            out["tpe"] = 1000.0 * (j + extra) / fs

    # Beat to beat change of ST-T that is not a mere change of gain.
    rows = _remove_lines(soft[:, t0:t1])
    middle = np.median(rows, axis=0)
    energy = float(np.sum(middle ** 2))
    if len(rows) >= 3 and energy > 1e-14:
        gain = np.clip(rows @ middle / energy, 0.5, 1.5)
        rest = rows - gain[:, None] * middle[None, :]
        errors = np.sqrt(np.mean(rest ** 2, axis=1))
        out["scatter"] = float(np.median(errors)) / np.sqrt(energy / len(middle))
    return out


def round_2(signal, fs):
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    d = _defaults_2()
    height = 0.0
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
                d = _details(x, y, centers, similar, rr, fs)
                if d["height"] > 0:
                    height = np.log10(max(d["height"] * spread, 1e-6))
    return {
        "qrs_height_log": _fin(height, 0.0, -6.0, 9.0),  # Logarithm of the median QRS height in recorder units, which the first round lost by scaling; low voltage suggests scar or fluid and high voltage an enlarged ventricle.
        "initial_qrs_direction": _fin(d["initial"], 0.0, -1.0, 1.0),  # Signed area of the first 40 ms of the QRS as a share of the whole QRS area; an old infarction or bundle branch block changes the direction in which activation starts.
        "st_level_vs_qrs": _fin(d["st"], 0.0, -2.0, 2.0),  # Level 60 ms after the QRS end relative to the PR level and the QRS height, negative when it opposes the main QRS deflection; such a shift shows strain, ischaemia or conduction disease.
        "t_peak_to_end_ms": _fin(d["tpe"], 90.0, 0.0, 300.0),  # Time from the T peak to the T end in milliseconds; a long time means uneven recovery across the ventricle, which favours fatal arrhythmias.
        "late_qrs_fast_activity": _fin(d["late"], -1.0, -2.0, 1.0),  # Logarithm of the fast activity around the QRS end relative to that in the whole QRS, after noise removal; late fast activity comes from slow conduction in scar tissue.
        "st_t_beat_scatter": _fin(d["scatter"], 0.1, 0.0, 5.0),  # Typical change of the ST-T shape from beat to beat relative to the size of the T wave; unstable repolarisation, including alternans, raises the risk of sudden death.
        "p_wave_repeatability": _fin(d["repeat"], 0.0, -1.0, 1.0),  # Mean correlation between the single beats in the P wave window; it is near one with steady P waves and near zero in atrial fibrillation, which goes with a worse outcome.
        "p_peak_to_qrs_ms": _fin(d["pr"], 110.0, 0.0, 300.0),  # Time from the P peak to the QRS start in milliseconds; a long time shows slow conduction from atria to ventricles, a sign of advanced heart disease.
    }


# Second look at the earlier rounds:
# - The normal RR variation leaves out large changes, so atrial fibrillation and
#   ectopic rhythm are partly hidden; a version with all beats is added.
# - The odd beat fraction is coarse with about 12 beats; the worst beat is added.
# - Only the start of the QRS had a direction; its end and peak time were missing.
# - T height and QRS height ignore areas; the QRS-T balance uses the whole beat.
# - T shape, timing of T from beat to beat and the late P wave were not measured.


def _defaults_3():
    return {"end": 0.0, "peak": 40.0, "balance": 0.5, "sym": 0.2,
            "plate": 0.0, "jitter": 8.0}


def _t_jitter(soft, peak, offsets, fs):
    # Spread of the T wave time from beat to beat, relative to the QRS time.
    reach = max(2, int(0.04 * fs))
    a = max(reach, peak - int(0.06 * fs))
    b = min(soft.shape[1] - reach, peak + int(0.14 * fs))
    if len(soft) < 4 or b - a < int(0.1 * fs):
        return 8.0
    template = _unit_rows(np.median(soft[:, a:b], axis=0))
    shifts = np.arange(-reach, reach + 1)
    corr = np.array([_unit_rows(soft[:, a + s:b + s]) @ template for s in shifts])
    best = np.argmax(corr, axis=0)
    beats = np.arange(len(soft))
    inner = np.clip(best, 1, len(shifts) - 2)
    left, mid, right = corr[inner - 1, beats], corr[inner, beats], corr[inner + 1, beats]
    curve = left - 2.0 * mid + right
    safe = np.where(curve < -1e-9, curve, -1.0)
    part = np.clip(0.5 * (left - right) / safe, -0.5, 0.5)
    part = np.where((curve < -1e-9) & (best == inner), part, 0.0)
    keep = np.max(corr, axis=0) > 0.7
    if np.sum(keep) < 4:
        return 8.0
    when = (shifts[best] + part - offsets)[keep]
    return 1482.6 * float(np.median(np.abs(when - np.median(when)))) / fs


def _late_p(smooth, on, rr, fs):
    # Signed area of the second half of the P wave as a share of its whole area.
    p1 = on - int(0.02 * fs)
    p0 = max(0, on - int(min(0.26, max(0.14, 0.32 * rr)) * fs))
    if p1 - p0 < int(0.08 * fs):
        return 0.0
    part = _remove_lines(smooth[None, p0:p1])[0]
    size = np.abs(part)
    top = float(np.max(size))
    if top <= 1e-9:
        return 0.0
    high = np.flatnonzero(size > 0.25 * top)
    wave = part[high[0]:high[-1] + 1]
    return float(np.sum(wave[len(wave) // 2:])) / max(float(np.sum(np.abs(wave))), 1e-12)


def _more_details(x, y, centers, times, similar, rr, fs):
    out = _defaults_3()
    pre, post = int(0.32 * fs), int(0.6 * fs)
    ok = (centers >= pre) & (centers + post <= len(y))
    good = ok & (similar >= 0.8)
    if np.sum(good) < 3:
        good = ok
    if np.sum(good) < 2:
        return out
    offsets = times[good] - centers[good]
    centers = centers[good]
    on, off = _qrs_limits(np.median(_cut(y, centers, pre, post), axis=0), pre, fs)
    if off - on < 3:
        return out

    # Baseline through the PR levels, as in the second round.
    sos = sps.butter(2, 0.2 * fs, btype="lowpass", fs=fs, output="sos")
    low = sps.sosfiltfilt(sos, x)
    zero = max(2, int(0.02 * fs))
    spots = np.maximum(centers - pre + on, zero)
    levels = np.median(_cut(low, spots, zero, 1), axis=1)
    z = low - np.interp(np.arange(len(low)), spots, levels)
    cut = _cut(z, centers, pre, post)
    beat = np.median(cut, axis=0)
    qrs = beat[on:off + 1]
    if float(np.ptp(qrs)) <= 1e-9:
        return out

    # QRS: direction of its end and time of its peak.
    area = max(float(np.sum(np.abs(qrs))), 1e-12)
    out["end"] = float(np.sum(qrs[-max(3, int(0.04 * fs)):])) / area
    out["peak"] = 1000.0 * int(np.argmax(np.abs(qrs))) / fs

    soft = ndimage.gaussian_filter1d(cut, 0.012 * fs, axis=1)
    smooth = np.median(soft, axis=0)
    out["plate"] = _late_p(smooth, on, rr, fs)

    # Whole beat and T wave.
    t0 = off + int(0.06 * fs)
    t1 = min(len(beat), pre + int(min(0.6, max(0.34, 0.72 * rr)) * fs))
    if t1 - t0 < int(0.08 * fs):
        return out
    whole = beat[on:t1]
    out["balance"] = abs(float(np.sum(whole))) / max(float(np.sum(np.abs(whole))), 1e-12)
    bump = _remove_lines(smooth[None, t0:t1])[0]
    k = int(np.argmax(np.abs(bump)))
    sign = 1.0 if bump[k] >= 0 else -1.0
    peak = t0 + k
    slope = sign * np.gradient(smooth)
    reach = int(0.16 * fs)
    rise = max(float(np.max(slope[max(t0, peak - reach):peak + 1])), 0.0)
    fall = max(float(np.max(-slope[peak:min(t1, peak + reach)])), 0.0)
    if rise + fall > 1e-9:
        out["sym"] = (fall - rise) / (fall + rise)
    out["jitter"] = _t_jitter(soft, peak, offsets, fs)
    return out


def round_3(signal, fs):
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    d = _defaults_3()
    irregular, worst = 0.02, 0.95
    spread = float(np.std(x)) if len(x) else 0.0
    if len(x) >= int(2 * fs) and spread > 1e-12:
        x = (x - np.median(x)) / spread
        beats = _find_beats(x, fs)
        if len(beats) >= 3:
            sos = sps.butter(2, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
            y = sps.sosfiltfilt(sos, x)
            centers, times, similar = _align(y, beats, fs)
            if len(centers) >= 3:
                worst = float(np.min(similar))
                gaps = np.diff(times) / fs
                gaps = gaps[gaps > 0]
                if len(gaps) >= 2:
                    middle = max(float(np.median(gaps)), 1e-6)
                    irregular = float(np.mean(np.abs(np.diff(gaps)))) / middle
                rr = _fin(_rhythm(times, similar, fs)[0], 0.85, 0.2, 3.0)
                d = _more_details(x, y, centers, times, similar, rr, fs)
    return {
        "rr_change_all_beats": _fin(irregular, 0.02, 0.0, 2.0),  # Mean change between neighbouring RR intervals, with no beat left out, divided by the median RR; it is high in atrial fibrillation and with ectopic beats and pauses, which go with a worse outcome.
        "least_similar_beat": _fin(worst, 0.95, -1.0, 1.0),  # Correlation of the most unusual QRS with the median QRS; even one ventricular ectopic beat in 10 seconds makes it low and hints at an unstable ventricle.
        "late_qrs_direction": _fin(d["end"], 0.0, -1.0, 1.0),  # Signed area of the last 40 ms of the QRS as a share of the whole QRS area; it shows which region is activated last, which changes with bundle branch block and scar.
        "qrs_peak_time_ms": _fin(d["peak"], 40.0, 0.0, 300.0),  # Time from the QRS start to its largest deflection in milliseconds; a late peak shows slow activation of an enlarged or blocked left ventricle.
        "qrs_t_area_balance": _fin(d["balance"], 0.5, 0.0, 1.0),  # Net area from QRS start to T end divided by the total absolute area, independent of electrode polarity; it is low when T opposes the QRS, a sign of abnormal recovery that predicts cardiac death.
        "t_wave_asymmetry": _fin(d["sym"], 0.2, -1.0, 1.0),  # Difference between the steepest fall and the steepest rise of the T wave divided by their sum; a healthy T falls faster than it rises, and a symmetric T suggests disturbed repolarisation.
        "t_timing_jitter_ms": _fin(d["jitter"], 8.0, 0.0, 60.0),  # Typical beat to beat shift of the T wave relative to the QRS in milliseconds; unstable QT timing is a known marker of sudden death in heart failure.
        "late_p_direction": _fin(d["plate"], 0.0, -1.0, 1.0),  # Signed area of the second half of the P wave as a share of the whole P area; a strong opposite late part shows a left atrium enlarged by high filling pressure.
    }
