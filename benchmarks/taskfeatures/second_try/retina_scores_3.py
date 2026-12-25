import numpy as np
from scipy import signal as sps


def _finite(v, default=0.0):
    v = float(v)
    return v if np.isfinite(v) else float(default)


def _prepare(x, fs):
    x = np.nan_to_num(np.asarray(x, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size < 32:
        x = np.pad(x, (0, 32 - x.size))
    # the retina has not answered yet in the first 10 ms, so this is the zero level
    n0 = max(3, int(round(0.010 * fs)))
    x = x - np.median(x[:n0])
    cut = min(60.0 / (fs / 2.0), 0.9)
    b, a = sps.butter(2, cut)
    smooth = sps.filtfilt(b, a, x, padlen=min(30, x.size - 1))
    return x, smooth


def _bounds(t0, t1, fs, n):
    lo = int(np.clip(round(t0 * fs), 0, n - 2))
    hi = int(np.clip(round(t1 * fs), lo + 2, n))
    return lo, hi


def _peak_index(y, lo, hi):
    # prefer the most prominent true peak, otherwise take the largest value
    peaks, props = sps.find_peaks(y, prominence=1e-9)
    if peaks.size:
        ok = (peaks >= lo) & (peaks < hi)
        if np.any(ok):
            return int(peaks[ok][np.argmax(props["prominences"][ok])])
    return lo + int(np.argmax(y[lo:hi]))


def _waves(y, fs):
    n = y.size
    lo, hi = _bounds(0.035, 0.075, fs, n)
    i50 = _peak_index(y, lo, hi)
    t50 = i50 / fs
    lo, hi = _bounds(0.012, t50, fs, n)
    i35 = lo + int(np.argmin(y[lo:hi]))
    lo, hi = _bounds(t50 + 0.020, 0.140, fs, n)
    i95 = lo + int(np.argmin(y[lo:hi]))
    return i35, i50, i95


def _half_width(y, i35, i50, i95):
    level = 0.5 * (y[i35] + y[i50])
    left = i50
    while left > i35 and y[left] > level:
        left -= 1
    right = i50
    while right < i95 and y[right] > level:
        right += 1
    return right - left


def _template_match(y, fs):
    t = np.arange(y.size) / fs * 1000.0
    ref = (-0.3 * np.exp(-0.5 * ((t - 27.0) / 5.0) ** 2)
           + 1.0 * np.exp(-0.5 * ((t - 50.0) / 8.0) ** 2)
           - 1.2 * np.exp(-0.5 * ((t - 95.0) / 18.0) ** 2))
    ref = ref - np.mean(ref)
    z = y - np.mean(y)
    den = np.sqrt(np.sum(ref ** 2) * np.sum(z ** 2))
    return float(np.sum(ref * z) / den) if den > 1e-9 else 0.0


def round_1(signal, fs):
    fs = float(fs)
    x, y = _prepare(signal, fs)
    i35, i50, i95 = _waves(y, fs)

    p50_amp = max(float(y[i50] - y[i35]), 0.0)
    n95_amp = max(float(y[i50] - y[i95]), 0.0)
    total = p50_amp + n95_amp
    n95_share = n95_amp / total if total > 1e-9 else 0.5

    # skip the filter edges when measuring what the smooth answer leaves behind
    edge = max(1, int(round(0.005 * fs)))
    rest = (x - y)[edge:-edge] if x.size > 4 * edge else x - y
    noise = float(np.sqrt(np.mean(rest ** 2)))
    noise_ratio = noise / (noise + total) if noise + total > 1e-9 else 0.0

    return {
        "p50_amplitude": _finite(p50_amp),  # Height in microvolts from the N35 trough to the P50 peak, which falls when the macula or its photoreceptors are damaged.
        "n95_amplitude": _finite(n95_amp),  # Drop in microvolts from the P50 peak to the N95 trough, which shrinks when retinal ganglion cells or the optic nerve are diseased.
        "n95_share": _finite(n95_share, 0.5),  # Part of the two wave heights that belongs to N95, which separates ganglion cell loss from macular loss without depending on the overall scale.
        "p50_latency_ms": _finite(1000.0 * i50 / fs),  # Time from the stimulus to the P50 peak, which is often delayed or shifted in a diseased retina.
        "n95_latency_ms": _finite(1000.0 * i95 / fs),  # Time from the stimulus to the N95 trough, which moves away from about 95 ms when the late ganglion cell answer is abnormal or missing.
        "p50_half_width_ms": _finite(1000.0 * _half_width(y, i35, i50, i95) / fs),  # Width of the P50 wave at half its height, which changes when the answer is spread out or its late part is lost.
        "healthy_shape_match": _finite(_template_match(y, fs)),  # Correlation with a typical healthy N35, P50 and N95 pattern at fixed times, which falls when waves are missing, distorted or late.
        "residual_noise_ratio": _finite(noise_ratio),  # Fast activity left after smoothing compared with the wave heights, which rises when a weak diseased answer is close to the noise.
    }


def _shifted_match(y, fs):
    # slide a healthy N35, P50, N95 pattern in time and keep the best positive fit
    t = np.arange(y.size) / fs * 1000.0
    z = y - np.mean(y)
    zz = float(np.sum(z ** 2))
    best_r, best_size = 0.0, 0.0
    if zz < 1e-12:
        return best_r, best_size
    for lag in np.arange(-8.0, 15.0, 1.0):
        s = t - lag
        ref = (-0.3 * np.exp(-0.5 * ((s - 27.0) / 5.0) ** 2)
               + 1.0 * np.exp(-0.5 * ((s - 50.0) / 8.0) ** 2)
               - 1.2 * np.exp(-0.5 * ((s - 95.0) / 18.0) ** 2))
        ref = ref - np.mean(ref)
        rr = float(np.sum(ref ** 2))
        if rr < 1e-9:
            continue
        cross = float(np.sum(ref * z))
        r = cross / np.sqrt(rr * zz)
        if r > best_r:
            best_r, best_size = r, cross / rr
    return best_r, best_size


def _trough_width(y, i50, i95):
    # number of samples around the N95 trough that stay below half of the P50 to N95 drop
    level = 0.5 * (y[i50] + y[i95])
    if y[i50] - y[i95] < 1e-9:
        return 0
    left = i95
    while left > i50 and y[left] < level:
        left -= 1
    right = i95
    while right < y.size - 1 and y[right] < level:
        right += 1
    return right - left


def _extra_path(y, i50, i95):
    # share of the up and down movement that a single clean fall and recovery does not need
    part = y[i50:]
    if part.size < 3:
        return 0.0
    path = float(np.sum(np.abs(np.diff(part))))
    needed = abs(float(y[i50] - y[i95])) + abs(float(y[-1] - y[i95]))
    if path < 1e-9:
        return 0.0
    return float(np.clip(1.0 - needed / path, 0.0, 1.0))


def round_2(signal, fs):
    fs = float(fs)
    x, y = _prepare(signal, fs)
    n = y.size
    i35, i50, i95 = _waves(y, fs)

    match, size = _shifted_match(y, fs)

    drop = max(float(y[i50] - y[i95]), 0.0)
    rise = max(float(y[i50] - y[i35]), 0.0)

    # steepest part of the fall from P50 to N95, in microvolts per millisecond
    fall = y[i50:max(i95, i50 + 1) + 1]
    slope = max(float(np.max(-np.diff(fall))), 0.0) * fs / 1000.0 if fall.size > 1 else 0.0

    # the start of the window is the zero level after _prepare
    below = float(np.clip(-y[i95] / drop, -1.0, 2.0)) if drop > 1e-9 else 0.0
    n35_depth = float(np.clip(-y[i35] / rise, -1.0, 2.0)) if rise > 1e-9 else 0.0

    # the last 6 ms show how far the answer has come back from the N95 trough
    tail = max(2, int(round(0.006 * fs)))
    end_level = float(np.mean(y[n - tail:]))
    recovery = float(np.clip((end_level - y[i95]) / drop, -1.0, 2.0)) if drop > 1e-9 else 0.0

    return {
        "aligned_answer_size": _finite(size),  # Size in microvolts of the healthy N35, P50 and N95 pattern found in the window after allowing a time shift, which falls in disease and is steadier than single peak heights when there is noise.
        "aligned_shape_match": _finite(match),  # Best correlation with the healthy pattern after allowing a time shift, which separates an answer that is truly distorted from one that is only early or late.
        "steepest_n95_fall": _finite(slope),  # Fastest drop in microvolts per millisecond between P50 and N95, which becomes slower when the ganglion cells answer weakly or not all together.
        "n95_below_start_share": _finite(below),  # Part of the P50 to N95 drop that lies below the level at the start, which shrinks when the true negative ganglion cell wave is lost and only the end of P50 remains.
        "n35_depth_share": _finite(n35_depth),  # Part of the N35 to P50 rise that lies below the level at the start, which shows whether the first negative wave is present in its normal proportion.
        "end_recovery_share": _finite(recovery),  # Part of the P50 to N95 drop that is regained at the end of the window, which changes when N95 is shallow, late or replaced by a slow drift.
        "n95_half_width_ms": _finite(1000.0 * _trough_width(y, i50, i95) / fs),  # Time the answer stays in the lower half of the N95 trough, which is long for a healthy broad wave and short for a chance dip in a weak answer.
        "late_extra_movement": _finite(_extra_path(y, i50, i95)),  # Share of the movement after P50 that is not needed for one clean fall and recovery, which rises when a diseased answer has extra bumps instead of one clear N95.
    }


def _mean_between(y, t0, t1, fs):
    lo, hi = _bounds(t0, t1, fs, y.size)
    return float(np.mean(y[lo:hi]))


def _best_stretch(y, fs):
    # stretch the healthy pattern in time from the stimulus on and keep the scale that fits best
    t = np.arange(y.size) / fs * 1000.0
    z = y - np.mean(y)
    zz = float(np.sum(z ** 2))
    if zz < 1e-12:
        return 1.0
    best_r, best_scale = 0.0, 1.0
    for scale in np.arange(0.80, 1.36, 0.025):
        s = t / scale
        ref = (-0.3 * np.exp(-0.5 * ((s - 27.0) / 5.0) ** 2)
               + 1.0 * np.exp(-0.5 * ((s - 50.0) / 8.0) ** 2)
               - 1.2 * np.exp(-0.5 * ((s - 95.0) / 18.0) ** 2))
        ref = ref - np.mean(ref)
        rr = float(np.sum(ref ** 2))
        if rr < 1e-9:
            continue
        r = float(np.sum(ref * z)) / np.sqrt(rr * zz)
        if r > best_r:
            best_r, best_scale = r, float(scale)
    return best_scale


def _rival_bump(y, i50, drop, fs):
    # prominence of the largest bump other than P50, compared with the P50 to N95 drop
    if drop < 1e-9:
        return 0.0
    peaks, props = sps.find_peaks(y, prominence=1e-9)
    if peaks.size == 0:
        return 0.0
    away = np.abs(peaks - i50) > 0.008 * fs
    if not np.any(away):
        return 0.0
    return float(np.clip(np.max(props["prominences"][away]) / drop, 0.0, 2.0))


def _trough_centre_ms(y, i50, i95, fs):
    # centre of mass in time of the part that lies in the lower half of the N95 trough
    drop = float(y[i50] - y[i95])
    if drop < 1e-9:
        return 1000.0 * i95 / fs
    level = 0.5 * (y[i50] + y[i95])
    depth = np.maximum(level - y[i50:], 0.0)
    total = float(np.sum(depth))
    if total < 1e-12:
        return 1000.0 * i95 / fs
    return 1000.0 * float(np.sum(depth * np.arange(i50, y.size))) / total / fs


def _half_fall_index(y, i50, i95):
    # first sample after P50 where half of the drop to N95 is done
    level = 0.5 * (y[i50] + y[i95])
    k = i50
    while k < i95 and y[k] > level:
        k += 1
    return k


def round_3(signal, fs):
    fs = float(fs)
    x, y = _prepare(signal, fs)
    i35, i50, i95 = _waves(y, fs)
    drop = max(float(y[i50] - y[i95]), 0.0)

    # fixed times need no peak search, so a chance peak cannot inflate them
    fixed_drop = _mean_between(x, 0.044, 0.058, fs) - _mean_between(x, 0.080, 0.110, fs)

    rise_part = y[i35:i50 + 1]
    rise_slope = max(float(np.max(np.diff(rise_part))), 0.0) * fs / 1000.0 if rise_part.size > 1 else 0.0

    # areas are measured from the level at the start of the window
    lo, _ = _bounds(0.030, 0.150, fs, y.size)
    late = y[lo:]
    up = float(np.sum(np.maximum(late, 0.0)))
    down = float(np.sum(np.maximum(-late, 0.0)))
    negative_share = down / (up + down) if up + down > 1e-9 else 0.5

    rise_time = max(i50 - i35, 0)
    fall_time = max(_half_fall_index(y, i50, i95) - i50, 0)
    both = rise_time + fall_time
    fall_share = fall_time / both if both > 0 else 0.5

    # nothing from the retina is expected before about 18 ms
    lo, hi = _bounds(0.002, 0.018, fs, y.size)
    early = float(np.std(x[lo:hi]))
    early_ratio = early / (early + drop) if early + drop > 1e-9 else 0.0

    return {
        "fixed_time_drop": _finite(fixed_drop),  # Mean level in microvolts at 44 to 58 ms minus the mean at 80 to 110 ms, which falls when P50 or N95 is weak or late and is not inflated by picking chance peaks.
        "steepest_p50_rise": _finite(rise_slope),  # Fastest climb in microvolts per millisecond between N35 and P50, which becomes slower when the macula answers weakly or not all together.
        "negative_area_share": _finite(negative_share, 0.5),  # Part of the area after 30 ms that lies below the starting level, which shrinks when the broad ganglion cell wave is lost while P50 is kept.
        "best_time_stretch": _finite(_best_stretch(y, fs), 1.0),  # Time scale at which the healthy pattern fits best, which is above one when the whole answer of a diseased retina is slowed.
        "rival_bump_ratio": _finite(_rival_bump(y, i50, drop, fs)),  # Largest bump other than P50 compared with the P50 to N95 drop, which rises when a diseased answer has no single dominant wave.
        "n95_centre_ms": _finite(_trough_centre_ms(y, i50, i95, fs)),  # Centre in time of the lower half of the late trough, which shows a shifted or lopsided N95 more steadily than its single lowest sample.
        "p50_fall_time_share": _finite(fall_share, 0.5),  # Time from P50 to half of the fall as a part of that time plus the N35 to P50 rise time, which changes when disease alters one side of the P50 wave more than the other.
        "early_unrest_ratio": _finite(early_ratio),  # Movement before the retina can answer compared with the P50 to N95 drop, which is high when the answer is too weak to stand out from the background.
    }
