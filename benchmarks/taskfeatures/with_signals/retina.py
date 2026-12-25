import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks


def _segment(t, start_ms, stop_ms):
    # Indices of the samples between two times, never empty.
    idx = np.where((t >= start_ms) & (t <= stop_ms))[0]
    if idx.size == 0:
        idx = np.array([len(t) - 1])
    return idx


def _ratio(a, b):
    # Division that returns 0 when the denominator is practically zero.
    return float(a / b) if abs(b) > 1e-6 else 0.0


def _template(t):
    # Textbook PERG shape: small N35 trough, P50 peak, broad N95 trough.
    n35 = -0.35 * np.exp(-0.5 * ((t - 28.0) / 6.0) ** 2)
    p50 = 1.0 * np.exp(-0.5 * ((t - 54.0) / 9.0) ** 2)
    n95 = -0.8 * np.exp(-0.5 * ((t - 98.0) / 16.0) ** 2)
    return n35 + p50 + n95


def _detrend(y, t):
    # Remove the straight line that fits the window best.
    x = t - np.mean(t)
    power = float(np.sum(x ** 2))
    slope = float(np.sum(x * y)) / power if power > 0 else 0.0
    return y - np.mean(y) - slope * x


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if x.size < 8:
        x = np.concatenate([x, np.zeros(8 - x.size)])
    fs = float(fs) if fs and fs > 0 else 1700.0
    t = np.arange(x.size) * 1000.0 / fs  # milliseconds after the stimulus

    # Smoothing over about 2.5 ms keeps P50 and N95 and removes the fast ripple.
    smooth = ndimage.gaussian_filter1d(x, max(0.0025 * fs, 0.5), mode="nearest")
    ripple = x - smooth
    ripple_rms = float(np.sqrt(np.mean(ripple ** 2)))
    flat = _detrend(smooth, t)

    # P50 is searched on the detrended curve so that drift does not move it to an edge.
    p_idx = _segment(t, 40.0, 75.0)
    p = int(p_idx[np.argmax(flat[p_idx])])
    a_idx = _segment(t, 18.0, max(t[p] - 8.0, 20.0))
    a = int(a_idx[np.argmin(flat[a_idx])])
    n_idx = _segment(t, t[p] + 15.0, 135.0)
    n = int(n_idx[np.argmin(flat[n_idx])])

    p50_amp = float(smooth[p] - smooth[a])
    n95_amp = float(smooth[p] - smooth[n])

    # Height of P50 above the straight line that joins its two troughs.
    if n > a:
        weight = (t[p] - t[a]) / (t[n] - t[a])
        base = (1.0 - weight) * smooth[a] + weight * smooth[n]
    else:
        base = smooth[a]
    p50_height = float(smooth[p] - base)

    # Similarity between the detrended answer and the detrended textbook shape.
    shape = _detrend(_template(t), t)
    norm = float(np.sqrt(np.sum(flat ** 2) * np.sum(shape ** 2)))
    match = _ratio(float(np.sum(flat * shape)), norm)

    # Net change from the first 10 ms to the last 15 ms, relative to the smooth range.
    start = float(np.mean(smooth[_segment(t, 0.0, 10.0)]))
    end = float(np.mean(smooth[_segment(t, t[-1] - 15.0, t[-1])]))
    span = float(np.max(smooth) - np.min(smooth))

    features = {
        "p50_amplitude": p50_amp,  # Rise in microvolts from the N35 trough to the P50 peak, which falls when the macula or the photoreceptors are ill.
        "n95_amplitude": n95_amp,  # Fall in microvolts from the P50 peak to the N95 trough, which shrinks when the retinal ganglion cells or the optic nerve are damaged.
        "n95_share": _ratio(n95_amp, abs(n95_amp) + abs(p50_amp)),  # Part of the total P50 and N95 deflection that belongs to N95, which separates ganglion cell disease from macular disease without depending on scale.
        "p50_latency_ms": float(t[p]),  # Time in milliseconds from the stimulus to the P50 peak, which is near 50 to 60 ms in healthy eyes and shifts or scatters in ill eyes.
        "perg_shape_match": match,  # Correlation of the drift-free answer with a textbook N35-P50-N95 shape, which is high in healthy eyes and low when the answer is lost or distorted.
        "p50_height_to_ripple": float(np.log1p(max(p50_height, 0.0) / (ripple_rms + 0.05))),  # Logarithm of the P50 height above the line between its troughs relative to the fast ripple, which tells whether a real answer stands out of the noise.
        "ripple_to_range": _ratio(ripple_rms, span),  # Size of the fast ripple relative to the range of the smooth curve, which grows when the answer is weak or fixation is poor, as in many patients.
        "net_drift_share": _ratio(end - start, span),  # Change from the start to the end of the window relative to the smooth range, which is negative with a lasting N95 and positive when the late negativity is missing.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}


def _sliding_fit(flat, t):
    # Best delay in ms and size in microvolts of the textbook shape, with any straight drift ignored.
    best_match, best_shift, best_size = -2.0, 0.0, 0.0
    power = float(np.sum(flat ** 2))
    if power < 1e-9:
        return 0.0, 0.0
    for shift in np.arange(-12.0, 21.0, 1.0):
        shape = _detrend(_template(t - shift), t)
        shape_power = float(np.sum(shape ** 2))
        product = float(np.sum(flat * shape))
        match = _ratio(product, float(np.sqrt(power * shape_power)))
        if match > best_match:
            best_match = match
            best_shift = float(shift)
            best_size = _ratio(product, shape_power)
    return best_shift, best_size


def _share(a, b):
    # Signed part of a in the total size of a and b, always between -1 and 1.
    return _ratio(a, abs(a) + abs(b))


def _width_ms(bump, p, a, n, fs):
    # Time around sample p, between a and n, during which the bump stays above half its height.
    if bump[p] <= 1e-6:
        return 0.0
    half = 0.5 * bump[p]
    left = p
    while left > a and bump[left - 1] >= half:
        left -= 1
    right = p
    while right < n and bump[right + 1] >= half:
        right += 1
    return float((right - left + 1) * 1000.0 / fs)


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if x.size < 8:
        x = np.concatenate([x, np.zeros(8 - x.size)])
    fs = float(fs) if fs and fs > 0 else 1700.0
    t = np.arange(x.size) * 1000.0 / fs  # milliseconds after the stimulus

    smooth = ndimage.gaussian_filter1d(x, max(0.0025 * fs, 0.5), mode="nearest")
    flat = _detrend(smooth, t)

    # The whole shape is placed first, then the waves are searched near their expected places.
    shift, size = _sliding_fit(flat, t)
    centre = 54.0 + shift
    p_idx = _segment(t, centre - 10.0, centre + 10.0)
    p = int(p_idx[np.argmax(flat[p_idx])])
    a_idx = _segment(t, max(t[p] - 35.0, 8.0), max(t[p] - 10.0, 10.0))
    a = int(a_idx[np.argmin(flat[a_idx])])
    n_idx = _segment(t, t[p] + 20.0, min(t[p] + 65.0, 145.0))
    n = int(n_idx[np.argmin(flat[n_idx])])

    # P50 above the straight line through its two troughs.
    if a < p < n:
        line = smooth[a] + (smooth[n] - smooth[a]) * (t - t[a]) / (t[n] - t[a])
        bump = smooth - line
        width = _width_ms(bump, p, a, n, fs)
        height = max(float(bump[p]), 0.0)
    else:
        width = 0.0
        height = 0.0

    rise = float(smooth[p] - smooth[a])
    fall = float(smooth[p] - smooth[n])
    before = float(np.mean(smooth[_segment(t, 0.0, 15.0)]))
    end = float(np.mean(smooth[_segment(t, t[-1] - 8.0, t[-1])]))

    # Oscillations with periods near 8 to 15 ms, after P50 and away from the window edge.
    lightly = ndimage.gaussian_filter1d(_detrend(x, t), max(0.0012 * fs, 0.5), mode="nearest")
    heavily = ndimage.gaussian_filter1d(_detrend(x, t), max(0.005 * fs, 0.5), mode="nearest")
    late = _segment(t, 80.0, t[-1] - 6.0)
    wiggle = float(np.sqrt(np.mean((lightly - heavily)[late] ** 2)))

    # Strongest other peak, at least 15 ms away from P50.
    peaks, info = find_peaks(flat, prominence=1e-6)
    far = np.abs(t[peaks] - t[p]) > 15.0
    rival = float(np.max(info["prominences"][far])) if np.any(far) else 0.0

    features = {
        "fitted_perg_size": size,  # Size in microvolts of the textbook shape at its best delay, which uses the whole window and so shows a weakened answer more reliably than single peaks.
        "fitted_perg_delay_ms": shift,  # Delay in milliseconds of the best placed textbook shape, which grows when disease slows the retinal answer and scatters when there is no answer.
        "p50_half_width_ms": width,  # Time in milliseconds that P50 stays above half its height, which is long for a smeared answer and very short when the peak is only a ripple.
        "p50_to_n95_ms": float(t[n] - t[p]),  # Time in milliseconds from the P50 peak to the N95 trough, which is steady in healthy eyes and shifts when the ganglion cell wave is distorted.
        "n35_depth_share": _share(before - float(smooth[a]), rise),  # Depth of the N35 trough below the first 15 ms relative to the P50 rise, which tells a real early trough from a curve that only climbs.
        "n95_recovery_share": _share(end - float(smooth[n]), fall),  # Return from the N95 trough to the end of the window relative to the fall from P50, which describes whether the late negativity ends, lasts or is missing.
        "late_wiggle_to_answer": float(np.log1p(wiggle / (max(size, 0.0) + 0.1))),  # Logarithm of the 8 to 15 ms oscillations after P50 relative to the fitted answer, which is high in eyes with a weak answer or restless recording.
        "rival_peak_share": _share(rival, height),  # Strongest other peak relative to P50, which is low when P50 dominates as in healthy eyes and high when the answer is lost among other waves.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}


def _wave_fit(x, t):
    # Separate sizes of N35, P50 and N95 plus a straight drift, at the common delay that leaves the least over.
    line = (t - np.mean(t)) / max(float(np.ptp(t)), 1e-6)
    best_power, best_coef, best_shift, best_rest = np.inf, np.zeros(5), 0.0, x - np.mean(x)
    for shift in np.arange(-12.0, 21.0, 2.0):
        s = t - shift
        design = np.column_stack([
            np.ones(t.size),
            line,
            -np.exp(-0.5 * ((s - 28.0) / 6.0) ** 2),
            np.exp(-0.5 * ((s - 54.0) / 9.0) ** 2),
            -np.exp(-0.5 * ((s - 98.0) / 16.0) ** 2),
        ])
        coef = np.linalg.lstsq(design, x, rcond=None)[0]
        rest = x - design @ coef
        power = float(np.sum(rest ** 2))
        # A negative P50 is not an answer, so such a delay is not accepted.
        if coef[3] > 0 and power < best_power:
            best_power, best_coef, best_shift, best_rest = power, coef, float(shift), rest
    return best_coef, best_shift, best_rest


def _steady_sine(rest, t):
    # Largest amplitude of one sine between 45 and 120 Hz that runs through the whole window.
    best = 0.0
    for freq in np.arange(45.0, 121.0, 5.0):
        angle = 2.0 * np.pi * freq * t / 1000.0
        c = 2.0 * float(np.mean(rest * np.cos(angle)))
        s = 2.0 * float(np.mean(rest * np.sin(angle)))
        best = max(best, float(np.hypot(c, s)))
    return best


def _zone(y, t, start_ms, stop_ms):
    # Average level between two times.
    return float(np.mean(y[_segment(t, start_ms, stop_ms)]))


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if x.size < 8:
        x = np.concatenate([x, np.zeros(8 - x.size)])
    fs = float(fs) if fs and fs > 0 else 1700.0
    t = np.arange(x.size) * 1000.0 / fs  # milliseconds after the stimulus
    smooth = ndimage.gaussian_filter1d(x, max(0.0025 * fs, 0.5), mode="nearest")

    # Separate waves, and what they do not explain.
    coef, shift, rest = _wave_fit(x, t)
    p50_size = max(float(coef[3]), 0.0)
    n95_size = float(coef[4])
    total_rms = float(np.sqrt(np.mean(_detrend(x, t) ** 2)))
    rest_rms = float(np.sqrt(np.mean(rest ** 2)))
    sine = _steady_sine(rest, t)

    # Averages of fixed zones, which do not pick peaks and so are not inflated by noise.
    top = _zone(smooth, t, 44.0, 60.0)
    trough = _zone(smooth, t, 22.0, 34.0)
    shoulder = _zone(smooth, t, 74.0, 86.0)
    low = _zone(smooth, t, 85.0, 110.0)

    # The fall from P50 to the lowest point after it.
    p_idx = _segment(t, 44.0 + shift, 64.0 + shift)
    p = int(p_idx[np.argmax(smooth[p_idx])])
    n_idx = _segment(t, t[p] + 20.0, t[p] + 60.0)
    n = int(n_idx[np.argmin(smooth[n_idx])])
    fall = float(smooth[p] - smooth[n])
    if n > p and fall > 1e-6:
        part = smooth[p:n + 1]
        clean = _ratio(fall, float(np.sum(np.abs(np.diff(part)))))
        below = np.where(part <= smooth[p] - 0.5 * fall)[0]
        half_time = float(t[p + int(below[0])]) if below.size else float(t[n])
    else:
        clean = 0.0
        half_time = float(t[n])

    # Movement before the retina can answer, against movement during the answer.
    early = float(np.ptp(smooth[_segment(t, 2.0, 22.0)]))
    answer = float(np.ptp(smooth[_segment(t, 25.0, 110.0)]))

    features = {
        "fitted_n95_share": _share(n95_size, p50_size),  # Size of N95 relative to P50 when each wave is fitted separately with drift removed, which falls when ganglion cells are ill but the macula still works.
        "unexplained_share": _ratio(rest_rms, total_rms),  # Part of the drift-free curve that three normal waves cannot explain, which is low in healthy eyes and high when the answer is lost or distorted.
        "steady_oscillation_to_p50": float(np.log1p(sine / (p50_size + 0.2))),  # Logarithm of the strongest steady 45 to 120 Hz oscillation relative to the fitted P50, which is high when a weak answer is buried under regular interference or muscle activity.
        "zone_step_down": top - low,  # Mean level in microvolts at 44 to 60 ms minus that at 85 to 110 ms, which shows the healthy step from P50 to N95 and is near zero or negative when it is lost.
        "zone_p50_bump": top - 0.5 * (trough + shoulder),  # Mean level in microvolts around P50 above the mean of the zones before and after it, which is clearly positive only when a real P50 exists and ignores straight drift.
        "fall_cleanness": clean,  # Net fall from P50 to N95 divided by the whole path travelled, which is near one for a clean healthy fall and lower when other waves interrupt it.
        "half_fall_time_ms": half_time,  # Time in milliseconds after the stimulus when half of the fall from P50 to N95 is done, which is steadier than a flat peak and is later when the answer is slow.
        "early_unrest_share": _ratio(early, early + answer),  # Range of the first 22 ms relative to that range plus the range during the answer, which is low in healthy eyes because the retina answers later and high when noise dominates.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}
