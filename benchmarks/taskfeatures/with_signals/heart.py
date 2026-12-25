import math
import numpy as np
from scipy import signal as sps
from scipy import interpolate, ndimage


def _find_beats(x, fs):
    """Sample indices of the main QRS deflection, all with the same polarity."""
    nyq = fs / 2.0
    sos = sps.butter(2, [5.0 / nyq, min(25.0, 0.8 * nyq) / nyq], btype="band", output="sos")
    band = sps.sosfiltfilt(sos, x)
    energy = np.gradient(band) ** 2
    energy = np.sqrt(ndimage.uniform_filter1d(energy, max(3, int(round(0.10 * fs)))))
    step = max(1, int(round(1.5 * fs)))
    tops = [float(np.max(energy[i:i + step])) for i in range(0, len(x) - step + 1, step)]
    level = float(np.median(tops)) if tops else 0.0
    if level < 1e-7:
        return np.array([], dtype=int)
    peaks, _ = sps.find_peaks(energy, height=0.4 * level, distance=max(1, int(round(0.30 * fs))))
    half = max(1, int(round(0.08 * fs)))
    ups, downs, up_heights, down_heights = [], [], [], []
    for p in peaks:
        a, b = max(0, p - half), min(len(x), p + half + 1)
        part = band[a:b]
        ups.append(a + int(np.argmax(part)))
        downs.append(a + int(np.argmin(part)))
        up_heights.append(float(np.max(part)))
        down_heights.append(float(-np.min(part)))
    if not ups:
        return np.array([], dtype=int)
    chosen = ups if np.median(up_heights) >= np.median(down_heights) else downs
    return np.unique(np.array(chosen, dtype=int))


def _median_beat(x, fs, beats):
    """Median beat on a 2 ms grid from -0.35 s to 0.55 s, or None."""
    before, after = int(round(0.35 * fs)), int(round(0.55 * fs))
    a, b = int(round(0.12 * fs)), int(round(0.05 * fs))
    rows = []
    for p in beats:
        if p - before < 0 or p + after >= len(x):
            continue
        base = float(np.median(x[p - a:p - b + 1]))
        rows.append(x[p - before:p + after + 1] - base)
    if not rows:
        return None, None
    beat = np.median(np.array(rows), axis=0)
    t = np.arange(-before, after + 1) / fs
    grid = np.arange(t[0], t[-1], 0.002)
    return grid, interpolate.CubicSpline(t, beat)(grid)


def _qrs_limits(t, y):
    """Walk outwards from the steepest point until the slope stays small for 20 ms."""
    slope = ndimage.uniform_filter1d(np.abs(np.gradient(y)), 5)
    core = np.where((t >= -0.08) & (t <= 0.08))[0]
    top = core[int(np.argmax(slope[core]))]
    limit = 0.12 * slope[top]
    low = int(np.searchsorted(t, -0.13))
    high = min(len(t) - 1, int(np.searchsorted(t, 0.17)))
    quiet = 10
    start = top
    while start > low and np.max(slope[max(0, start - quiet):start + 1]) > limit:
        start -= 1
    end = top
    while end < high and np.max(slope[end:end + quiet + 1]) > limit:
        end += 1
    return start, end


def round_1(signal, fs):
    out = {
        "qrs_width_ms": 0.0,
        "r_height_mv": 0.0,
        "s_depth_mv": 0.0,
        "q_depth_ratio": 0.0,
        "qrs_end_ratio": 0.0,
        "st_level_mv": 0.0,
        "t_to_qrs_ratio": 0.0,
        "p_to_qrs_ms": 0.0,
    }
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or np.ptp(x) < 1e-6:
        return out
    beats = _find_beats(x, fs)
    if len(beats) == 0:
        return out
    t, y = _median_beat(x, fs, beats)
    if t is None or np.ptp(y) < 1e-6:
        return out
    rr = float(np.median(np.diff(beats))) / fs if len(beats) > 1 else 0.8
    rr = min(max(rr, 0.3), 2.0)

    start, end = _qrs_limits(t, y)
    if end - start < 5:
        return out
    y = y - float(np.median(y[max(0, start - 10):start + 1]))
    qrs = y[start:end + 1]
    size = max(float(np.ptp(qrs)), 0.05)
    r_pos = int(np.argmax(qrs))
    r = max(float(qrs[r_pos]), 0.0)
    if r < 0.08 * size:
        # No real R wave: the whole complex is one negative QS wave.
        q = max(float(-np.min(qrs)), 0.0)
        s = q
    else:
        q = max(float(-np.min(qrs[:r_pos + 1])), 0.0)
        s = max(float(-np.min(qrs[r_pos:])), 0.0)

    tail = y[max(start, end - 20):end + 1]
    t_end = float(t[end])
    st = y[(t >= t_end + 0.04) & (t <= t_end + 0.08)]
    t_stop = max(t_end + 0.16, min(0.50, 0.65 * rr))
    t_wave = y[(t >= t_end + 0.09) & (t <= t_stop)]
    t_height = 0.0
    if len(t_wave) > 0:
        t_wave = ndimage.uniform_filter1d(t_wave, 11)
        t_height = float(t_wave[int(np.argmax(np.abs(t_wave)))])

    p_distance = 0.0
    p_idx = np.where((t >= -min(0.33, 0.45 * rr)) & (t <= t[start] - 0.03))[0]
    if len(p_idx) >= 20:
        p_part = ndimage.uniform_filter1d(y[p_idx], 9)
        line = np.linspace(float(np.mean(p_part[:5])), float(np.mean(p_part[-5:])), len(p_part))
        bump = np.abs(p_part - line)
        k = int(np.argmax(bump))
        if bump[k] > max(0.02, 0.015 * size):
            p_distance = float(t[start] - t[p_idx[k]]) * 1000.0

    out = {
        "qrs_width_ms": float(t[end] - t[start]) * 1000.0,  # Time from start to end of the QRS in the median beat, which is long when conduction in the ventricles is disturbed.
        "r_height_mv": r,  # Height of the R wave above the level before the QRS, which is large in V5 and I in hypertrophy and small over an infarct.
        "s_depth_mv": s,  # Depth of the S wave (or of the whole QS wave) below the level before the QRS, which is large in V2 in hypertrophy and in left bundle branch block.
        "q_depth_ratio": q / size,  # Depth of the first negative wave before the R wave as a share of the QRS size, which is large for the Q and QS waves of an old infarct.
        "qrs_end_ratio": float(np.mean(tail)) / size,  # Signed mean level of the last 40 ms of the QRS relative to its size, which shows the late R wave in V2 and late S wave in I and V5 of right bundle branch block.
        "st_level_mv": float(np.mean(st)) if len(st) > 0 else 0.0,  # Level 40 to 80 ms after the QRS end against the level before the QRS, which is raised in acute infarction and lowered in ischaemia or strain.
        "t_to_qrs_ratio": t_height / size,  # Signed T wave height relative to the QRS size, which is low or negative in ST and T wave changes and in strain.
        "p_to_qrs_ms": p_distance,  # Time from the P wave peak to the QRS start, or 0 without a visible P wave, which is long in slow atrioventricular conduction.
    }
    for name in out:
        value = float(out[name])
        out[name] = value if math.isfinite(value) else 0.0
    return out


def round_2(signal, fs):
    out = {
        "net_qrs_ratio": 0.0,
        "early_qrs_ratio": 0.0,
        "qrs_area_width_ms": 0.0,
        "st_slope_mv": 0.0,
        "t_lowest_mv": 0.0,
        "t_peak_time_ms": 0.0,
        "p_height_mv": 0.0,
        "rr_irregularity": 0.0,
    }
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or np.ptp(x) < 1e-6:
        return out
    beats = _find_beats(x, fs)
    if len(beats) == 0:
        return out

    rr = 0.8
    irregularity = 0.0
    if len(beats) > 1:
        gaps = np.diff(beats) / fs
        rr = float(np.median(gaps))
        if len(gaps) > 2:
            irregularity = float(np.mean(np.abs(np.diff(gaps)))) / max(rr, 0.2)
    rr = min(max(rr, 0.3), 2.0)
    out["rr_irregularity"] = irregularity

    t, y = _median_beat(x, fs, beats)
    if t is None or np.ptp(y) < 1e-6:
        return out
    start, end = _qrs_limits(t, y)
    if end - start < 5:
        return out
    y = y - float(np.median(y[max(0, start - 10):start + 1]))
    qrs = y[start:end + 1]
    size = max(float(np.ptp(qrs)), 0.05)
    area = float(np.sum(np.abs(qrs)))
    net = float(np.sum(qrs)) / max(area, 1e-6)
    early = float(np.mean(qrs[:21])) / size

    t_start, t_end = float(t[start]), float(t[end])
    st_first = y[(t >= t_end + 0.02) & (t <= t_end + 0.04)]
    st_last = y[(t >= t_end + 0.10) & (t <= t_end + 0.12)]
    st_slope = 0.0
    if len(st_first) > 0 and len(st_last) > 0:
        st_slope = float(np.mean(st_last) - np.mean(st_first))

    t_lowest, t_time = 0.0, 0.0
    t_stop = max(t_end + 0.16, min(0.50, 0.65 * rr))
    t_idx = np.where((t >= t_end + 0.09) & (t <= t_stop))[0]
    if len(t_idx) > 0:
        t_wave = ndimage.uniform_filter1d(y[t_idx], 11)
        t_lowest = float(np.min(t_wave))
        k = int(np.argmax(np.abs(t_wave)))
        t_time = float(t[t_idx[k]] - t_start) * 1000.0 / math.sqrt(rr)

    p_height = 0.0
    p_idx = np.where((t >= -min(0.33, 0.45 * rr)) & (t <= t_start - 0.03))[0]
    if len(p_idx) >= 20:
        p_part = ndimage.uniform_filter1d(y[p_idx], 9)
        line = np.linspace(float(np.mean(p_part[:5])), float(np.mean(p_part[-5:])), len(p_part))
        bump = p_part - line
        p_height = float(bump[int(np.argmax(np.abs(bump)))])

    out = {
        "net_qrs_ratio": net,  # Signed QRS area divided by the total QRS area, which shows the heart axis in I and II and so helps to find fascicular blocks, hypertrophy and reversed electrodes.
        "early_qrs_ratio": early,  # Mean level of the first 40 ms of the QRS relative to its size, which is negative or small when an infarct removes the early forces.
        "qrs_area_width_ms": area * 2.0 / size,  # Total QRS area divided by its peak-to-peak size, a width that depends less on the exact limits and is large in bundle branch block.
        "st_slope_mv": st_slope,  # Rise from 30 ms to 110 ms after the QRS end, which is normally upward and becomes flat or downward in ischaemia and strain.
        "t_lowest_mv": t_lowest,  # Lowest level in the T wave region against the level before the QRS, which is negative for inverted and also for biphasic T waves.
        "t_peak_time_ms": t_time,  # Time from the QRS start to the T wave peak corrected for heart rate, which changes when repolarisation is delayed or the T wave is abnormal.
        "p_height_mv": p_height,  # Signed height of the P wave above a line through its surroundings, which is near zero in atrial fibrillation and changed when the atria are enlarged.
        "rr_irregularity": irregularity,  # Mean change between neighbouring beat intervals relative to the median interval, which is large in atrial fibrillation and with early beats.
    }
    for name in out:
        value = float(out[name])
        out[name] = value if math.isfinite(value) else 0.0
    return out


def _p_repeatability(x, fs, beats, first, last):
    """Mean correlation between beats of the part from first to last seconds around the QRS."""
    a, b = int(round(first * fs)), int(round(last * fs))
    if b - a < 6:
        return 0.0
    smooth = ndimage.uniform_filter1d(x, max(1, int(round(0.03 * fs))))
    ramp = np.linspace(-1.0, 1.0, b - a + 1)
    ramp_power = float(np.sum(ramp ** 2))
    rows = []
    for p in beats:
        if p + a < 0 or p + b >= len(x):
            continue
        part = smooth[p + a:p + b + 1]
        part = part - float(np.mean(part))
        part = part - ramp * float(np.sum(part * ramp)) / ramp_power
        norm = math.sqrt(float(np.sum(part ** 2)))
        rows.append(part / norm if norm > 1e-6 else np.zeros(len(part)))
    n = len(rows)
    if n < 3:
        return 0.0
    rows = np.array(rows)
    total = float(np.sum(np.sum(rows, axis=0) ** 2)) - float(np.sum(rows ** 2))
    return total / (n * (n - 1))


def round_3(signal, fs):
    out = {
        "q_width_ms": 0.0,
        "r_peak_time_ms": 0.0,
        "late_r_ratio": 0.0,
        "qrs_path_ratio": 0.0,
        "st_bow_ratio": 0.0,
        "st_t_concordance": 0.0,
        "p_repeatability": 0.0,
        "heart_rate_bpm": 0.0,
    }
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or np.ptp(x) < 1e-6:
        return out
    beats = _find_beats(x, fs)
    if len(beats) == 0:
        return out

    rr = 0.8
    heart_rate = 0.0
    if len(beats) > 1:
        rr = min(max(float(np.median(np.diff(beats))) / fs, 0.3), 2.0)
        heart_rate = 60.0 / rr
    out["heart_rate_bpm"] = heart_rate

    t, y = _median_beat(x, fs, beats)
    if t is None or np.ptp(y) < 1e-6:
        return out
    start, end = _qrs_limits(t, y)
    if end - start < 5:
        return out
    y = y - float(np.median(y[max(0, start - 10):start + 1]))
    qrs = y[start:end + 1]
    size = max(float(np.ptp(qrs)), 0.05)
    t_start, t_end = float(t[start]), float(t[end])
    step_ms = float(t[1] - t[0]) * 1000.0

    r_pos = int(np.argmax(qrs))
    low_pos = int(np.argmin(qrs))
    if float(qrs[r_pos]) < 0.08 * size:
        # No real R wave: the whole complex is one negative QS wave.
        before_r = qrs
        peak_pos = low_pos
    else:
        before_r = qrs[:r_pos + 1]
        peak_pos = r_pos
    q_width = float(np.sum(before_r < -0.05 * size)) * step_ms

    # A second R wave counts only when an R wave came before the lowest point.
    late_r = 0.0
    if low_pos > 0 and float(np.max(qrs[:low_pos])) > 0.05 * size:
        late_r = max(float(np.max(qrs[low_pos:])) - max(float(qrs[-1]), 0.0), 0.0) / size

    path = float(np.sum(np.abs(np.diff(qrs)))) / size
    net = float(np.sum(qrs)) / max(float(np.sum(np.abs(qrs))), 1e-6)

    st_bow = 0.0
    st = y[(t >= t_end + 0.02) & (t <= t_end + 0.16)]
    if len(st) >= 20:
        chord = np.linspace(float(np.mean(st[:5])), float(np.mean(st[-5:])), len(st))
        st_bow = float(np.mean(st - chord)) / size

    concordance = 0.0
    t_stop = max(t_end + 0.16, min(0.50, 0.65 * rr))
    st_t = y[(t >= t_end + 0.04) & (t <= t_stop)]
    if len(st_t) > 0:
        concordance = net * float(np.mean(st_t)) / size

    p_repeat = _p_repeatability(x, fs, beats, -min(0.33, 0.45 * rr), t_start - 0.03)

    out = {
        "q_width_ms": q_width,  # Time that the QRS stays below the level before it until the R peak, which is long for the wide Q and QS waves of an infarct.
        "r_peak_time_ms": float(peak_pos) * step_ms,  # Time from the QRS start to the R peak, or to the lowest point of a QS wave, which is long in V5 in left bundle branch block and hypertrophy.
        "late_r_ratio": late_r,  # Height of a second R wave after the lowest point of the QRS relative to the QRS size, which is large in V2 in right bundle branch block.
        "qrs_path_ratio": path,  # Total up and down movement within the QRS divided by its size, which grows with notches and extra waves from disturbed conduction or scars.
        "st_bow_ratio": st_bow,  # Mean height of the ST segment above a straight line between its ends relative to the QRS size, which is positive for the domed ST segment of an infarct and negative for the normal hollow one.
        "st_t_concordance": concordance,  # Mean ST-T level relative to the QRS size times the net QRS direction, which is negative when ST-T points against the QRS as in strain and bundle branch block.
        "p_repeatability": p_repeat,  # Mean correlation between beats of the part before the QRS, which is high when a P wave comes before every beat and low in atrial fibrillation.
        "heart_rate_bpm": heart_rate,  # Heart rate from the median beat interval, which is often raised in acute illness and also changes the ST segment and T wave.
    }
    for name in out:
        value = float(out[name])
        out[name] = value if math.isfinite(value) else 0.0
    return out
