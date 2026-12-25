import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _finite(v):
    v = float(v)
    return v if np.isfinite(v) else 0.0


def _detect_beats(x, fs):
    n = len(x)
    if n < int(4 * fs) or np.ptp(x) < 1e-12:
        return None
    # remove slow baseline only for detection
    w = max(3, int(1.2 * fs))
    y = x - ndimage.uniform_filter1d(x, w, mode="nearest")
    skip = int(fs) if n > 6 * fs else 0  # ignore start-up artefact
    y[:skip] = np.median(y[skip:])
    med = np.median(y)
    hi = np.percentile(y, 99.5) - med
    lo = med - np.percentile(y, 0.5)
    sign = 1.0
    if lo > 1.3 * hi:  # inverted ECG lead
        sign = -1.0
        y = -y
    spread = np.percentile(y, 99) - np.percentile(y, 1)
    if not np.isfinite(spread) or spread <= 1e-12:
        return None
    peaks, _ = sps.find_peaks(y, distance=max(1, int(0.33 * fs)), prominence=0.3 * spread)
    if len(peaks) < 4:
        return None
    hts = y[peaks]
    peaks = peaks[hts >= 0.5 * np.median(hts)]
    if len(peaks) < 4:
        return None
    return peaks, sign


def round_1(signal, fs):
    out = {
        "beat_interval_s": 0.0,  # Median time between beats in seconds, because resting heart rate changes with age.
        "interval_rmssd_rel": 0.0,  # Beat-to-beat interval jitter relative to the mean interval, because vagal heart rate variability falls with age.
        "interval_range_rel": 0.0,  # Spread of long versus short intervals relative to the mean, because breathing-linked sinus arrhythmia is strong in the young.
        "beat_amp_cv": 0.0,  # Robust relative variation of beat amplitude, because breathing modulation of R height and pulse pressure changes as tissues stiffen.
        "peak_half_width_frac": 0.0,  # Main-peak width at half height as a share of the cycle, because stiffer arteries widen the systolic peak in older people.
        "rise_time_frac": 0.0,  # Foot-to-peak time as a share of the cycle, because earlier reflected waves in older people delay the systolic peak.
        "second_wave_ratio": 0.0,  # Height of the largest bump after the main peak relative to the main peak, because the dicrotic wave and relative T wave shrink with age.
        "cycle_fill_fraction": 0.0,  # Mean level of the averaged beat relative to its range, because a pulse that stays high in late systole is typical of older people.
    }
    x = np.nan_to_num(np.asarray(signal, dtype=float))
    fs = float(fs) if fs and fs > 0 else 100.0
    det = _detect_beats(x, fs)
    if det is None:
        return out
    peaks, sign = det
    xs = sign * x
    n = len(xs)

    # --- beat-to-beat intervals ---
    rr = np.diff(peaks) / fs
    ok = (rr > 0.3) & (rr < 2.0)
    if ok.sum() < 3:
        return out
    ibi = np.median(rr[ok])
    ok &= (rr > 0.6 * ibi) & (rr < 1.5 * ibi)
    good = rr[ok]
    if len(good) < 3 or ibi <= 0:
        return out
    pair_ok = ok[1:] & ok[:-1]
    d = np.diff(rr)[pair_ok]
    rmssd = np.sqrt(np.mean(d ** 2)) if len(d) > 0 else 0.0

    # --- beat segments and template ---
    pre = int(0.25 * fs)
    post = int(0.6 * fs)
    segs, amps = [], []
    for p in peaks:
        if p - pre >= 0 and p + post < n:
            s = xs[p - pre:p + post]
            segs.append(s - np.median(s))
            amps.append(xs[p] - np.min(xs[p - pre:p + 1]))
    if len(segs) < 3:
        return out
    amps = np.asarray(amps)
    t = np.median(np.vstack(segs), axis=0)
    L = len(t)
    base = np.min(t[:pre + 1])
    amp = t[pre] - base
    tr = np.max(t) - np.min(t)

    out["beat_interval_s"] = _finite(ibi)
    out["interval_rmssd_rel"] = _finite(rmssd / ibi)
    out["interval_range_rel"] = _finite((np.percentile(good, 90) - np.percentile(good, 10)) / ibi)
    ma = np.median(amps)
    out["beat_amp_cv"] = _finite(np.median(np.abs(amps - ma)) / ma) if ma > 1e-12 else 0.0

    if amp <= 1e-12 or tr <= 1e-12:
        return out

    half = base + 0.5 * amp
    l = pre
    while l > 0 and t[l - 1] > half:
        l -= 1
    r = pre
    while r < L - 1 and t[r + 1] > half:
        r += 1
    out["peak_half_width_frac"] = _finite(((r - l + 1) / fs) / ibi)

    foot = int(np.argmin(t[:pre + 1]))
    out["rise_time_frac"] = _finite(((pre - foot) / fs) / ibi)

    a = min(L - 1, r + int(0.05 * fs))
    b = min(L, pre + int(0.55 * fs))
    sw = 0.0
    if b - a > 3:
        _, pr = sps.find_peaks(t[a:b], prominence=0)
        if len(pr.get("prominences", [])) > 0:
            sw = np.max(pr["prominences"]) / amp
    out["second_wave_ratio"] = _finite(sw)

    c0 = max(0, pre - int(0.1 * fs))
    c1 = min(L, pre + int(0.5 * fs))
    out["cycle_fill_fraction"] = _finite(np.mean((t[c0:c1] - np.min(t)) / tr))
    return out


def _steep_beats(x, fs):
    # refined beats: keep only steep rises (drops tall T waves and dicrotic waves),
    # and time each beat at its upstroke, because a flat pressure plateau has no stable maximum
    det = _detect_beats(x, fs)
    if det is None:
        return None
    peaks, sign = det
    xs = sign * x
    dx = np.gradient(xs)
    n = len(xs)
    back = max(2, int(0.3 * fs))
    half = max(2, int(0.06 * fs))
    lag = max(2, int(0.04 * fs))
    ups = []
    for p in peaks:
        a = max(0, p - back)
        u = a + int(np.argmax(dx[a:p + 1]))
        if u - half - lag >= 0 and u + half + lag + 1 <= n:
            ups.append(u)
    ups = np.unique(np.asarray(ups, dtype=int))
    if len(ups) < 4:
        return None
    steep = dx[ups]
    ups = ups[steep >= 0.45 * np.percentile(steep, 75)]
    if len(ups) < 4:
        return None
    # sub-sample timing: match the slope of each beat with the usual slope
    ref = np.median(np.vstack([dx[u - half:u + half + 1] for u in ups]), axis=0)
    times = []
    for u in ups:
        c = np.correlate(dx[u - half - lag:u + half + lag + 1], ref, mode="valid")
        k = int(np.argmax(c))
        shift = float(k - lag)
        if 0 < k < len(c) - 1:
            den = c[k - 1] - 2 * c[k] + c[k + 1]
            if den < -1e-15:
                shift += float(np.clip(0.5 * (c[k - 1] - c[k + 1]) / den, -0.5, 0.5))
        times.append(u + shift)
    return np.asarray(times), xs


def round_2(signal, fs):
    out = {
        "interval_swing_log": 0.0,  # Log of the usual longest-minus-shortest interval within six beats in ms, because breathing-linked heart rate swings shrink steadily with age.
        "interval_fast_share": 0.0,  # Beat-to-beat interval changes compared with the overall interval variance, because fast vagal variation is lost earlier than slow variation with age.
        "crest_width_s": 0.0,  # Time in seconds that the usual beat stays above 75 percent of its early height, because reflected waves broaden the pressure crest in older people.
        "late_early_level": 0.0,  # Level 0.2 to 0.28 s after the upstroke relative to the early peak, because late systolic pressure rises and the relative T wave falls with age.
        "systole_mark_delay_s": 0.0,  # Time from upstroke to the pressure notch or to the T wave peak, because ejection and repolarisation times change with age.
        "second_wave_height": 0.0,  # Height of the dicrotic wave above a straight run-off line, or of the T wave above baseline, relative to the beat, because both flatten with age.
        "late_cycle_drop": 0.0,  # Fall from the middle to the late part of the cycle relative to beat height, because stiff arteries store less blood and change the diastolic run-off.
        "beat_height_log": 0.0,  # Log of the usual beat height without start-up artefacts, because pulse pressure tends to grow and ECG voltage tends to fall with age.
    }
    x = np.nan_to_num(np.asarray(signal, dtype=float))
    fs = float(fs) if fs and fs > 0 else 100.0
    found = _steep_beats(x, fs)
    if found is None:
        return out
    times, xs = found
    n = len(xs)

    # --- intervals with sub-sample timing ---
    rr = np.diff(times) / fs
    plausible = (rr > 0.3) & (rr < 2.2)
    if plausible.sum() < 3:
        return out
    ibi = float(np.median(rr[plausible]))
    ok = plausible & (rr > 0.65 * ibi) & (rr < 1.45 * ibi)
    swings = [np.ptp(rr[i:i + 6]) for i in range(len(rr) - 5) if ok[i:i + 6].all()]
    if len(swings) == 0 and ok.sum() >= 3:
        swings = [np.ptp(rr[ok])]
    if len(swings) > 0:
        out["interval_swing_log"] = _finite(np.log10(1.0 + 1000.0 * np.median(swings)))
    d = np.diff(rr)[ok[1:] & ok[:-1]]
    if len(d) >= 3:
        var = np.var(rr[ok])
        if var > 1e-10:
            out["interval_fast_share"] = _finite(np.mean(d ** 2) / (2.0 * var))

    # --- usual beat, aligned at the upstroke ---
    pre = max(3, int(0.15 * fs))
    post = int(max(0.45, 0.8 * ibi) * fs)
    segs = []
    for c in np.round(times).astype(int):
        if c - pre >= 0 and c + post < n:
            s = xs[c - pre:c + post + 1]
            segs.append(s - np.median(s))
    if len(segs) < 3:
        return out
    t = np.median(np.vstack(segs), axis=0)
    t = t - np.median(t[:max(1, pre - int(0.05 * fs))])  # level just before the beat
    w = t[pre:]
    L = len(w)

    height = float(np.max(w[:max(2, int(0.15 * fs) + 1)]))
    if height <= 1e-9:
        return out
    w = w / height
    out["beat_height_log"] = _finite(np.log10(height))

    # width of the crest, from the first crossing to the first lasting fall
    above = w >= 0.75
    first = int(np.argmax(above))
    last = first
    while last < L - 1 and above[last + 1]:
        last += 1
    crest = (last - first + 1) / fs
    out["crest_width_s"] = _finite(crest)

    a, b = int(0.20 * fs), int(0.28 * fs) + 1
    out["late_early_level"] = _finite(np.mean(w[a:b]))

    # --- second wave: T wave for a narrow main peak, dicrotic wave for a broad one ---
    smooth = ndimage.gaussian_filter1d(w, max(0.5, 0.015 * fs), mode="nearest")
    if crest < 0.06:
        a = int(0.14 * fs)
        b = min(L, int(min(0.5, 0.65 * ibi) * fs) + 1)
        if b - a > 3:
            k = a + int(np.argmax(smooth[a:b]))
            out["systole_mark_delay_s"] = _finite(k / fs)
            out["second_wave_height"] = _finite(smooth[k])
    else:
        curve = np.gradient(np.gradient(smooth))
        a = int(0.18 * fs)
        b = min(L - 3, int(min(0.5, 0.6 * ibi) * fs) + 1)
        if b - a > 3:
            k = a + int(np.argmax(curve[a:b]))  # notch: the sharpest upward bend after the crest
            line = np.linspace(smooth[k], smooth[-1], L - k)
            out["systole_mark_delay_s"] = _finite(k / fs)
            out["second_wave_height"] = _finite(np.max(smooth[k:] - line))

    # --- run-off in the second half of the cycle ---
    r = max(1, int(0.03 * fs))
    m = min(L - 1, int(0.5 * ibi * fs))
    mid = np.mean(w[max(0, m - r):m + r + 1])
    end = np.mean(w[max(0, L - 2 * r - 1):])
    out["late_cycle_drop"] = _finite(mid - end)
    return out


def _band_swing_ms(t_beat, rr, lo, hi):
    # size in ms of the interval oscillation between lo and hi Hz
    rate = 4.0
    span = t_beat[-1] - t_beat[0]
    m = int(span * rate)
    if m < 40:
        return 0.0
    grid = t_beat[0] + np.arange(m) / rate
    z = sps.detrend(np.interp(grid, t_beat, rr))
    win = np.hanning(m)
    p = np.abs(np.fft.rfft(z * win)) ** 2
    f = np.fft.rfftfreq(m, 1.0 / rate)
    band = (f >= lo) & (f < hi)
    var = 2.0 * np.sum(p[band]) / (m * np.sum(win ** 2))
    return 1000.0 * float(np.sqrt(max(var, 0.0)))


def _half_max_width(g, i):
    # width in samples of the bump of g around index i at half its height, with interpolated edges
    h = 0.5 * g[i]
    a = i
    while a > 0 and g[a] > h:
        a -= 1
    b = i
    while b < len(g) - 1 and g[b] > h:
        b += 1
    left, right = float(a), float(b)
    if g[a] <= h and g[a + 1] - g[a] > 1e-15:
        left += (h - g[a]) / (g[a + 1] - g[a])
    if g[b] <= h and g[b - 1] - g[b] > 1e-15:
        right -= (h - g[b]) / (g[b - 1] - g[b])
    return max(right - left, 0.0)


def round_3(signal, fs):
    out = {
        "breath_swing_log": 0.0,  # Log size in ms of the interval oscillation at 0.15 to 0.4 Hz, because breathing-linked vagal control of the heart fades steadily with age.
        "slow_swing_log": 0.0,  # Log size in ms of the interval oscillation at 0.04 to 0.15 Hz, because the slower pressure reflex rhythm also weakens with age but at another pace.
        "front_width_s": 0.0,  # Width in seconds of the slope pulse of the beat upstroke, because stiff arteries and slower conduction change how fast the front rises.
        "pre_wave_or_pulse_share": 0.0,  # P wave height relative to the QRS, or pulse height relative to the diastolic pressure, because the atria and the arteries both remodel with age.
        "pre_delay_or_half_fall_s": 0.0,  # Time from the P wave to the QRS, or time until the pulse has fallen to half, because conduction slows and late systolic pressure lasts longer with age.
        "dip_level": 0.0,  # Lowest level just after the QRS, or level of the dicrotic notch, relative to beat height, because the heart axis turns and wave reflection changes with age.
        "bend_or_t_symmetry": 0.0,  # Shoulder bend relative to foot bend of the pulse, or rise share of the T wave slopes, because both are known shape markers of vascular and cardiac ageing.
        "foot_swing_rel": 0.0,  # Beat-to-beat swing of the level before each beat relative to beat height, because slow pressure waves and breathing effects differ with age.
    }
    x = np.nan_to_num(np.asarray(signal, dtype=float))
    fs = float(fs) if fs and fs > 0 else 100.0
    found = _steep_beats(x, fs)
    if found is None:
        return out
    times, xs = found
    n = len(xs)

    # --- interval oscillations in two bands ---
    rr = np.diff(times) / fs
    plausible = (rr > 0.3) & (rr < 2.2)
    if plausible.sum() < 3:
        return out
    ibi = float(np.median(rr[plausible]))
    ok = plausible & (rr > 0.65 * ibi) & (rr < 1.45 * ibi)
    if ok.sum() >= 8:
        t_beat = times[1:][ok] / fs
        good = rr[ok]
        out["breath_swing_log"] = _finite(np.log10(1.0 + _band_swing_ms(t_beat, good, 0.15, 0.40)))
        out["slow_swing_log"] = _finite(np.log10(1.0 + _band_swing_ms(t_beat, good, 0.04, 0.15)))

    # --- usual beat with sub-sample alignment; index pre is the upstroke ---
    pre = max(8, int(0.28 * fs))
    post = max(12, int(max(0.55, 0.7 * ibi) * fs))
    use = times[(times - pre >= 0) & (times + post <= n - 1)]
    if len(use) < 3:
        return out
    offsets = np.arange(-pre, post + 1)
    segs = np.interp(use[:, None] + offsets[None, :], np.arange(n), xs)
    levels = np.median(segs, axis=1)
    t = np.median(segs - levels[:, None], axis=0)
    usual_level = float(np.median(levels))
    L = len(t)

    def at(sec):
        return int(np.clip(pre + round(sec * fs), 0, L - 1))

    # level just before the beat: the P-Q segment of an ECG, close to the foot of a pressure pulse
    a, b = at(-0.08), at(-0.045) + 1
    base = float(np.median(t[a:b]))
    top = at(0.0) + int(np.argmax(t[at(0.0):at(0.20) + 1]))
    height = float(t[top] - base)
    if height <= 1e-9:
        return out
    w = (t - base) / height

    feet = np.median(segs[:, a:b], axis=1)
    if len(feet) >= 5:
        feet = sps.detrend(feet)
        spread = 0.5 * (np.percentile(feet, 84) - np.percentile(feet, 16))
        out["foot_swing_rel"] = _finite(min(spread / height, 20.0))

    # --- sharpness of the front ---
    slope = np.gradient(w)
    lo, hi = at(-0.05), at(0.05) + 1
    i0 = lo + int(np.argmax(slope[lo:hi]))
    if slope[i0] > 1e-9:
        out["front_width_s"] = _finite(_half_max_width(slope, i0) / fs)

    smooth = ndimage.gaussian_filter1d(w, max(0.5, 0.015 * fs), mode="nearest")
    g = np.gradient(smooth)
    below = np.flatnonzero(w[top:] < 0.5)
    fall = top + int(below[0]) if len(below) > 0 else L - 1

    if (fall - pre) / fs < 0.12:
        # --- narrow main peak: ECG ---
        a, b = at(-0.26), at(-0.06) + 1
        if b - a > 4:
            hump = smooth[a:b] - np.linspace(smooth[a], smooth[b - 1], b - a)
            k = int(np.argmax(hump))
            out["pre_wave_or_pulse_share"] = _finite(hump[k])
            out["pre_delay_or_half_fall_s"] = _finite((pre - a - k) / fs)
        out["dip_level"] = _finite(np.min(w[top:at(0.11) + 1])) if at(0.11) >= top else 0.0
        a, b = at(0.16), at(min(0.48, 0.6 * ibi)) + 1
        if b - a > 4:
            k = a + int(np.argmax(np.abs(smooth[a:b])))
            s = 1.0 if smooth[k] >= 0 else -1.0
            r = max(3, int(0.13 * fs))
            rise = max(0.0, float(np.max(s * g[max(at(0.12), k - r):k + 1])))
            drop = max(0.0, float(np.max(-s * g[k:min(L, k + r + 1)])))
            if rise + drop > 1e-9:
                out["bend_or_t_symmetry"] = _finite(rise / (rise + drop))
    else:
        # --- broad main peak: pressure pulse ---
        diastolic = usual_level + base
        if diastolic > 0.1 * height:
            out["pre_wave_or_pulse_share"] = _finite(height / diastolic)
        out["pre_delay_or_half_fall_s"] = _finite((fall - pre) / fs)
        curve = np.gradient(g)
        a, b = at(0.18), min(L - 3, at(min(0.5, 0.6 * ibi)) + 1)
        if b - a > 3:
            k = a + int(np.argmax(curve[a:b]))  # notch: the sharpest upward bend after the crest
            out["dip_level"] = _finite(smooth[k])
        foot_bend = float(np.max(curve[at(-0.15):at(0.02) + 1]))
        shoulder_bend = float(-np.min(curve[at(0.0):at(0.15) + 1]))
        if foot_bend > 1e-9:
            out["bend_or_t_symmetry"] = _finite(np.clip(shoulder_bend / foot_bend, -10.0, 10.0))
    return out
