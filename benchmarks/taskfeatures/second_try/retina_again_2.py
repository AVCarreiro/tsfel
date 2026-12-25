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


def _ratio(a, b, default=0.0):
    return float(a) / float(b) if abs(b) > 1e-6 else float(default)


def _window_mean(y, t0, t1, fs):
    lo, hi = _bounds(t0, t1, fs, y.size)
    return float(np.mean(y[lo:hi]))


def _steepest_rise_ms(slope, i35, i50, fs):
    part = slope[i35:i50 + 1]
    if part.size == 0 or np.max(part) <= 1e-9:
        return 1000.0 * 0.5 * (i35 + i50) / fs
    return 1000.0 * (i35 + int(np.argmax(part))) / fs


def _aligned_match(y, fs):
    # best correlation with the healthy shape when it may move and stretch in time
    t = np.arange(y.size) / fs * 1000.0
    keep = t >= 10.0
    if np.count_nonzero(keep) < 16:
        return 0.0
    t = t[keep]
    z = y[keep] - np.mean(y[keep])
    size = np.sqrt(np.sum(z ** 2))
    if size < 1e-6:
        return 0.0
    shifts, stretches = np.meshgrid(np.arange(-12.0, 15.1, 1.5), np.array([0.85, 1.0, 1.15]))
    u = 50.0 + (t[None, :] - 50.0 - shifts.reshape(-1, 1)) / stretches.reshape(-1, 1)
    ref = (-0.3 * np.exp(-0.5 * ((u - 27.0) / 5.0) ** 2)
           + 1.0 * np.exp(-0.5 * ((u - 50.0) / 8.0) ** 2)
           - 1.2 * np.exp(-0.5 * ((u - 95.0) / 18.0) ** 2))
    ref = ref - np.mean(ref, axis=1, keepdims=True)
    norm = np.sqrt(np.sum(ref ** 2, axis=1))
    return float(np.max(ref @ z / np.maximum(norm * size, 1e-12)))


def round_2(signal, fs):
    fs = float(fs)
    x, y = _prepare(signal, fs)
    i35, i50, i95 = _waves(y, fs)
    slope = np.gradient(y) * fs / 1000.0  # microvolts per ms

    p50_amp = max(float(y[i50] - y[i35]), 0.0)
    n95_amp = max(float(y[i50] - y[i95]), 0.0)

    # mean levels in fixed windows do not depend on finding a single peak
    level_p50 = _window_mean(x, 0.044, 0.058, fs)
    level_n95 = _window_mean(x, 0.085, 0.110, fs)
    robust_amp = np.log1p(max(level_p50 - level_n95, 0.0))

    # heights on both sides of the level before the answer
    above = max(float(y[i50]), 0.0)
    below = max(-float(y[i95]), 0.0)
    below_share = _ratio(below, above + below, 0.5)

    n35_depth = max(-float(y[i35]), 0.0)
    n35_share = _ratio(n35_depth, n35_depth + above, 0.0)

    fall = slope[i50:i95 + 1]
    steepest_fall = max(float(-np.min(fall)), 0.0) if fall.size else 0.0
    fall_rate = np.clip(_ratio(steepest_fall, n95_amp, 0.0), 0.0, 1.0)

    end_level = _window_mean(y, 0.141, 0.148, fs)
    recovery = np.clip(_ratio(end_level - y[i95], n95_amp, 0.0), -1.0, 2.0)

    path = float(np.sum(np.abs(np.diff(y[i35:]))))
    direct = p50_amp + n95_amp + abs(float(y[-1] - y[i95]))
    extra_path = np.clip(_ratio(path, direct, 1.0) - 1.0, 0.0, 5.0)

    return {
        "log_window_amplitude": _finite(robust_amp),  # Log of the drop between the mean level around 50 ms and the mean level around 95 ms, which falls in retinal disease and is steadier than single peak values in noise.
        "n95_below_baseline_share": _finite(below_share, 0.5),  # Part of the swing around the level before the answer that lies below it at N95, which falls when ganglion cells are lost but P50 is kept.
        "n35_share": _finite(n35_share),  # Depth of the N35 trough compared with the P50 height above the starting level, which changes when disease alters the first part of the answer.
        "steepest_rise_ms": _finite(_steepest_rise_ms(slope, i35, i50, fs)),  # Time of the fastest rise towards P50, which shows a delayed answer more reliably than the time of a flat or double peak.
        "relative_fall_rate": _finite(fall_rate),  # Fastest fall after P50 divided by the whole drop to N95, which is lower when a diseased answer fades slowly instead of turning sharply.
        "n95_recovery": _finite(recovery),  # Part of the P50 to N95 drop that is regained by the end of the window, which shows whether N95 is a real wave that returns or only a slow drift.
        "aligned_shape_match": _finite(_aligned_match(y, fs)),  # Best correlation with a healthy answer that may shift and stretch in time, which falls for truly distorted waves but not for a simple delay.
        "extra_bump_ratio": _finite(extra_path),  # Extra up and down movement of the smooth answer beyond the plain N35, P50 and N95 path, which rises when a weak diseased answer is broken up by other bumps.
    }
