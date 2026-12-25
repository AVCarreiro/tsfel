import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _find_beats(x, fs):
    # QRS centres from the energy of the band-passed slope, for either polarity
    high = min(35.0, 0.45 * fs)
    sos = sps.butter(2, [8.0, high], btype="bandpass", fs=fs, output="sos")
    band = sps.sosfiltfilt(sos, x)
    energy = np.gradient(band) ** 2
    energy = ndimage.uniform_filter1d(energy, max(3, int(round(0.08 * fs))))
    step = max(1, int(round(1.5 * fs)))
    tops = [np.max(energy[i:i + step]) for i in range(0, max(1, len(x) - step // 2), step)]
    level = float(np.median(tops))
    if not np.isfinite(level) or level < 1e-14:
        return np.array([], dtype=int)
    peaks, _ = sps.find_peaks(energy, height=0.25 * level, distance=max(1, int(round(0.35 * fs))))
    return peaks


def _median_beat(x, peaks, fs):
    pre, post = int(round(0.40 * fs)), int(round(0.60 * fs))
    slack = max(1, int(round(0.04 * fs)))
    half = int(round(0.10 * fs))
    good = [p for p in peaks if p - pre - slack >= 0 and p + post + slack < len(x)]
    if len(good) < 2:
        return None, pre

    def cut(p):
        b = x[p - pre:p + post]
        return b - np.median(b[pre - int(round(0.14 * fs)):pre - int(round(0.07 * fs))])

    template = np.median([cut(p) for p in good], axis=0)
    core = np.gradient(template)[pre - half:pre + half]
    slope = np.gradient(x)
    beats = []
    for p in good:
        scores = [np.dot(core, slope[p + s - half:p + s + half]) for s in range(-slack, slack + 1)]
        beats.append(cut(p + int(np.argmax(scores)) - slack))
    return np.median(beats, axis=0), pre


def round_1(signal, fs):
    names = ["takeoff_mv", "takeoff_rel", "drop_80ms_mv", "st_convexity_mv",
             "t_signed_mv", "qrs_width_ms", "s_to_takeoff_ms", "pr_ms"]
    out = {name: 0.0 for name in names}
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or np.ptp(x) < 1e-6:
        return out
    peaks = _find_beats(x, fs)
    if len(peaks) < 2:
        return out
    beat, c = _median_beat(x, peaks, fs)
    if beat is None:
        return out
    n = len(beat)
    rr = float(np.median(np.diff(peaks)))

    def k(sec):
        return int(round(sec * fs))

    # QRS limits: where the slope is a clear part of the steepest slope
    slope = np.abs(np.diff(beat))
    lo, hi = c - k(0.10), c + k(0.13)
    part = slope[lo:hi]
    top = float(np.max(part))
    if top < 1e-9:
        return out
    steep = np.flatnonzero(part > 0.15 * top)
    on = lo + int(steep[0])
    off = lo + int(steep[-1]) + 1

    # zero level: the short flat part just before the QRS
    beat = beat - np.median(beat[max(0, on - k(0.04)):max(1, on)])

    # S wave, then the highest point soon after it (J point, r' or coved peak)
    end_qrs = c + k(0.08)
    s = on + int(np.argmin(beat[on:end_qrs + 1]))
    size = float(np.ptp(beat[on:end_qrs + 1]))
    a, b = s + k(0.02), min(n - 1, s + k(0.14))
    j = a + int(np.argmax(beat[a:b + 1]))
    takeoff = float(beat[j])
    later = float(beat[min(n - 1, j + k(0.08))])

    # ST shape: mean level against a straight line between its two ends
    st = beat[min(n - 3, s + k(0.06)):min(n, s + k(0.26) + 1)]
    convexity = float(np.mean(st - np.linspace(st[0], st[-1], len(st))))

    # T wave: largest departure from zero, kept before the next P wave
    t1 = min(n - 3, s + k(0.20))
    t2 = int(min(n, max(t1 + 3, c + min(k(0.50), 0.65 * rr))))
    t_part = beat[t1:t2]
    t_wave = float(t_part[int(np.argmax(np.abs(t_part)))])

    # P wave: largest departure from a line across the part before the QRS
    p1, p2 = max(0, on - k(0.26)), max(4, on - k(0.05))
    p_part = ndimage.uniform_filter1d(beat, 3)[p1:p2]
    p_dev = np.abs(p_part - np.linspace(p_part[0], p_part[-1], len(p_part)))
    p_peak = p1 + int(np.argmax(p_dev))

    out["takeoff_mv"] = takeoff
    # Height of the highest point within 140 ms after the S wave above the level before the QRS; Brugada has a high J point in V1 and V2.
    out["takeoff_rel"] = takeoff / max(size, 0.05)
    # The same take-off height as a share of the QRS size, so that people with small and large QRS complexes can be compared.
    out["drop_80ms_mv"] = takeoff - later
    # Fall of the signal in the 80 ms after the take-off peak; a coved Brugada ST segment falls steadily while a normal one is flat or rises to the T wave.
    out["st_convexity_mv"] = convexity
    # Mean height of the ST segment above a straight line between its ends; positive means coved and negative means saddle-shaped or a normal rise to T.
    out["t_signed_mv"] = t_wave
    # Height of the T wave with its sign; the type 1 Brugada pattern ends in an inverted T wave in the right leads.
    out["qrs_width_ms"] = 1000.0 * (off - on) / fs
    # Duration of the steep part of the beat; Brugada often has slow conduction and a late r' that make the QRS wider.
    out["s_to_takeoff_ms"] = 1000.0 * (j - s) / fs
    # Time from the S wave to the take-off peak; it separates an early sharp r' from a late rounded peak or a slow rise to the T wave.
    out["pr_ms"] = 1000.0 * (on - p_peak) / fs
    # Time from the P wave peak to the QRS start; the sodium channel fault in Brugada often makes this conduction time longer.

    return {name: (float(v) if np.isfinite(v) else 0.0) for name, v in out.items()}


def _landmarks_2(beat, c, fs):
    # QRS start by walking back from the steepest point, then the zero level, S wave and take-off peak
    n = len(beat)
    slope = np.abs(np.diff(beat))
    lo, hi = max(0, c - int(round(0.08 * fs))), min(n - 1, c + int(round(0.08 * fs)))
    if hi - lo < 3:
        return None
    m = lo + int(np.argmax(slope[lo:hi]))
    top = float(slope[m])
    if top < 1e-9:
        return None
    quiet = max(2, int(round(0.03 * fs)))
    on = m
    i = m - 1
    while i >= max(0, m - int(round(0.12 * fs))) and on - i <= quiet:
        if slope[i] > 0.12 * top:
            on = i
        i -= 1
    zero = float(np.median(beat[max(0, on - int(round(0.04 * fs))):max(1, on + 1)]))
    beat = beat - zero
    end = min(n - 1, c + int(round(0.08 * fs)))
    if end <= on:
        return None
    s = on + int(np.argmin(beat[on:end + 1]))
    size = float(np.ptp(beat[on:end + 1]))
    a = min(n - 2, s + max(1, int(round(0.02 * fs))))
    b = min(n - 1, s + int(round(0.14 * fs)))
    j = a + int(np.argmax(beat[a:b + 1]))
    return beat, on, s, j, max(size, 0.05)


def round_2(signal, fs):
    names = ["corrado_index", "rprime_half_fall_ms", "t_min_rel", "t_max_rel",
             "st_mid_to_takeoff", "late_st_curve_rel", "terminal_slope_share", "first_r_share"]
    out = {name: 0.0 for name in names}
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or np.ptp(x) < 1e-6:
        return out
    peaks = _find_beats(x, fs)
    if len(peaks) < 2:
        return out
    beat, c = _median_beat(x, peaks, fs)
    if beat is None:
        return out
    marks = _landmarks_2(beat, c, fs)
    if marks is None:
        return out
    beat, on, s, j, size = marks
    n = len(beat)
    rr = float(np.median(np.diff(peaks)))
    smooth = ndimage.uniform_filter1d(beat, 3)

    def k(sec):
        return int(round(sec * fs))

    def at(i):
        return float(smooth[int(min(n - 1, max(0, i)))])

    takeoff = float(beat[j])
    later = at(j + k(0.08))

    # Time until the r' has lost half of its height above the zero level
    limit = min(n - 1, j + k(0.30))
    half_fall = 0.0
    if takeoff > 0.02:
        below = np.flatnonzero(beat[j:limit + 1] < 0.5 * takeoff)
        half_fall = float(below[0]) if len(below) else float(limit - j)

    # Lowest and highest point of the T wave part, kept before the next P wave
    t1 = min(n - 3, s + k(0.20))
    t2 = int(min(n, max(t1 + 3, c + min(k(0.50), 0.65 * rr))))
    t_part = smooth[t1:t2]

    # ST level 100 to 180 ms after the S wave
    m1 = min(n - 2, s + k(0.10))
    m2 = min(n, max(m1 + 1, s + k(0.18) + 1))
    st_mid = float(np.mean(beat[m1:m2]))

    # Bend of the ST segment that starts after the r' peak
    bend = at(j + k(0.10)) - 0.5 * (at(j + k(0.04)) + at(j + k(0.16)))

    # Movement after the S wave upstroke against the movement of the whole QRS and early ST segment
    move = np.abs(np.diff(beat))
    q1 = min(n - 2, s + k(0.05))
    q2 = min(n - 1, max(q1 + 1, s + k(0.14)))
    total = float(np.sum(move[on:q2]))
    late = float(np.sum(move[q1:q2]))

    r_first = max(0.0, float(np.max(beat[on:s + 1])))

    out["corrado_index"] = (takeoff - later) / (abs(takeoff) + abs(later) + 0.05)
    # Fall from the take-off peak to the point 80 ms later as a share of both heights; it is the known Corrado sign, positive in coved Brugada and negative when the ST segment rises to the T wave.
    out["rprime_half_fall_ms"] = 1000.0 * half_fall / fs
    # Time the take-off peak needs to lose half of its height; a harmless r' is a narrow spike while a Brugada r' falls slowly.
    out["t_min_rel"] = float(np.min(t_part)) / size
    # Lowest point of the T wave part as a share of the QRS size; a clearly negative value shows the inverted T wave of type 1 even when the ST segment is high.
    out["t_max_rel"] = float(np.max(t_part)) / size
    # Highest point of the T wave part as a share of the QRS size; a normal upright T wave in V2 and V3 speaks against a coved pattern.
    out["st_mid_to_takeoff"] = float(np.clip(st_mid / max(abs(takeoff), 0.05), -3.0, 3.0))
    # ST level 100 to 180 ms after the S wave compared with the take-off height; it separates a sloping coved segment from a flat or rising one.
    out["late_st_curve_rel"] = bend / size
    # Bend of the ST segment after the r' peak as a share of the QRS size; positive means a dome as in the coved type and negative means a saddle or a sharp r' that levels off.
    out["terminal_slope_share"] = late / max(total, 1e-6)
    # Share of the movement that happens 50 to 140 ms after the S wave; slow late activation of the right ventricle in Brugada makes it larger.
    out["first_r_share"] = r_first / size
    # Height of the first r wave as a share of the QRS size; it shows the lead position and the QRS type, which helps to judge the other values.

    return {name: (float(v) if np.isfinite(v) else 0.0) for name, v in out.items()}


def _upstroke_end_3(beat, s, fs):
    # steepest rise after the S wave, and the point where that rise has flattened out
    n = len(beat)
    d = np.diff(beat)
    stop = min(n - 1, s + max(3, int(round(0.10 * fs))))
    if stop - s < 2:
        return None
    u = s + int(np.argmax(d[s:stop]))
    rise = float(d[u])
    if rise < 1e-9:
        return None
    e = u + 1
    last = min(n - 2, s + int(round(0.16 * fs)))
    while e < last and d[e] > 0.2 * rise:
        e += 1
    return e, rise


def _half_width_3(beat, on, s, fs):
    # width of the S wave at half of its depth in ms, with interpolation between samples
    depth = float(beat[s])
    if depth > -0.03:
        return 0.0
    level = 0.5 * depth
    n = len(beat)
    left = s
    while left > max(0, on - 1) and beat[left] < level:
        left -= 1
    right = s
    last = min(n - 1, s + int(round(0.16 * fs)))
    while right < last and beat[right] < level:
        right += 1
    a, b = float(left), float(right)
    if left < s and beat[left] >= level:
        gap = float(beat[left] - beat[left + 1])
        if gap > 1e-9:
            a = left + float(beat[left] - level) / gap
    if right > s and beat[right] >= level:
        gap = float(beat[right] - beat[right - 1])
        if gap > 1e-9:
            b = right - float(beat[right] - level) / gap
    return 1000.0 * (b - a) / fs


def round_3(signal, fs):
    names = ["s_half_width_ms", "s_upstroke_speed", "qrs_on_to_upstroke_end_ms", "fall_to_rise_ratio",
             "st_early_minus_late", "stt_peak_delay_ms", "stt_trend_corr", "st_level_beat_spread"]
    out = {name: 0.0 for name in names}
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or np.ptp(x) < 1e-6:
        return out
    peaks = _find_beats(x, fs)
    if len(peaks) < 2:
        return out
    beat, c = _median_beat(x, peaks, fs)
    if beat is None:
        return out
    marks = _landmarks_2(beat, c, fs)
    if marks is None:
        return out
    beat, on, s, _, size = marks
    found = _upstroke_end_3(beat, s, fs)
    if found is None:
        return out
    e, rise = found
    n = len(beat)
    rr = float(np.median(np.diff(peaks)))
    smooth = ndimage.uniform_filter1d(beat, 3)

    def k(sec):
        return int(round(sec * fs))

    def mean_level(i, j):
        i = int(min(n - 1, max(0, i)))
        j = int(min(n, max(i + 1, j)))
        return float(np.mean(beat[i:j]))

    # Fall in the 60 ms after the upstroke end against the height of the upstroke
    height = float(beat[e] - beat[s])
    fall = float(beat[e]) - mean_level(e + k(0.05), e + k(0.07) + 1)

    # Early ST level and the level where a normal T wave rises
    early = mean_level(e, e + k(0.06) + 1)
    late = mean_level(e + k(0.14), e + k(0.24) + 1)

    # The whole ST-T part, stopped before the next P wave
    stop = int(min(n, max(e + 5, c + min(k(0.45), 0.65 * rr))))
    stt = smooth[min(e, n - 5):stop]
    delay = float(np.argmax(stt))

    # Trend of the ST-T part in the first 240 ms
    part = smooth[min(e, n - 5):min(n, e + k(0.24) + 1)]
    ramp = np.arange(len(part), dtype=float)
    ramp = ramp - np.mean(ramp)
    centred = part - np.mean(part)
    norm = float(np.sqrt(np.sum(ramp ** 2) * np.sum(centred ** 2)))
    trend = float(np.sum(ramp * centred)) / norm if norm > 1e-9 else 0.0

    # Early ST level of every single beat above its own level before the QRS
    levels = []
    for p in peaks:
        z1, z2 = p - k(0.14), p - k(0.07)
        q1 = p + (e - c)
        q2 = q1 + k(0.06) + 1
        if z1 >= 0 and q1 >= 0 and q2 <= len(x) and z2 > z1:
            levels.append(float(np.median(x[q1:q2]) - np.median(x[z1:z2])))
    spread = 0.0
    if len(levels) >= 3:
        levels = np.array(levels)
        spread = float(np.median(np.abs(levels - np.median(levels)))) / size

    out["s_half_width_ms"] = _half_width_3(beat, on, s, fs)
    # Width of the S wave at half of its depth; slow conduction in Brugada makes the S wave in V1 to V3 wider than the narrow normal one.
    out["s_upstroke_speed"] = rise * fs / size
    # Steepest rise after the S wave in QRS sizes per second; a delayed right ventricle in Brugada makes this upstroke slower.
    out["qrs_on_to_upstroke_end_ms"] = 1000.0 * (e - on) / fs
    # Time from the QRS start to the point where the upstroke after the S wave flattens; it measures the QRS length without mistaking a rising ST segment for a late r'.
    out["fall_to_rise_ratio"] = float(np.clip(fall / max(height, 0.05), -3.0, 3.0))
    # Fall in the 60 ms after the upstroke end as a share of the upstroke height; it is positive for a falling Brugada ST segment and near zero or negative for a plateau or a rise to the T wave.
    out["st_early_minus_late"] = (early - late) / size
    # Early ST level minus the level about 140 to 240 ms after the upstroke end, as a share of the QRS size; a coved segment is high early and a normal T wave is high late.
    out["stt_peak_delay_ms"] = 1000.0 * delay / fs
    # Time from the upstroke end to the highest point of the ST-T part; it is short when the ST segment falls from its take-off and long when a normal T wave is the highest point.
    out["stt_trend_corr"] = trend
    # Correlation of the first 240 ms of the ST-T part with a rising line; it is near -1 for a steady Brugada fall and near +1 for a normal rise, whatever the size of the signal.
    out["st_level_beat_spread"] = spread
    # Typical change of the early ST level between beats as a share of the QRS size; the Brugada pattern can vary from beat to beat, and a large value also warns that the other shape values are noisy.

    return {name: (float(v) if np.isfinite(v) else 0.0) for name, v in out.items()}
