import numpy as np
from scipy import ndimage


def _close_and_clean(mask, min_gap, min_on):
    # Fill very short gaps in contact, then delete very short contacts.
    mask = mask.copy()
    for value, min_len in ((False, min_gap), (True, min_on)):
        edges = np.flatnonzero(np.diff(mask.astype(int)) != 0) + 1
        bounds = np.concatenate(([0], edges, [mask.size]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            inside = a > 0 and b < mask.size
            if inside and mask[a] == value and (b - a) < min_len:
                mask[a:b] = not value
    return mask


def _crossing(x, i, thr):
    # Sub-sample time at which x crosses thr between samples i - 1 and i.
    d = x[i] - x[i - 1]
    if abs(d) < 1e-12:
        return float(i)
    return float(i - 1 + np.clip((thr - x[i - 1]) / d, 0.0, 1.0))


def _find_stances(x, fs):
    # Complete foot contacts as (start, end) in fractional samples.
    lo, hi = np.percentile(x, [5, 95])
    if hi - lo < 1e-6 * (1.0 + abs(hi)):
        return [], lo
    thr = lo + 0.1 * (hi - lo)
    mask = _close_and_clean(x > thr, int(0.08 * fs), int(0.25 * fs))
    d = np.diff(mask.astype(int))
    ons = np.flatnonzero(d == 1) + 1
    offs = np.flatnonzero(d == -1) + 1
    stances = []
    for on in ons:
        later = offs[offs > on]
        if later.size:
            stances.append((_crossing(x, on, thr),
                            _crossing(x, later[0], thr)))
    return stances, lo


def _spread(values, default):
    # Coefficient of variation after dropping gross outliers such as turns.
    v = np.asarray(values, dtype=float)
    if v.size < 3:
        return default
    med = np.median(v)
    if med <= 1e-9:
        return default
    v = v[np.abs(v - med) <= 0.35 * med]
    if v.size < 3:
        return default
    return float(np.std(v, ddof=1) / med)


def _median(values, default):
    return float(np.median(values)) if len(values) else default


def _finite(value, default):
    value = float(value)
    return value if np.isfinite(value) else default


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    stances, base = [], 0.0
    if x.size >= int(fs):
        x = ndimage.uniform_filter1d(x, size=3, mode='nearest')
        stances, base = _find_stances(x, fs)

    # Timing of each stride, from one foot contact to the next.
    strides, swings, swing_parts = [], [], []
    for (on, off), (next_on, _) in zip(stances[:-1], stances[1:]):
        stride = (next_on - on) / fs
        swing = (next_on - off) / fs
        if 0.6 <= stride <= 2.5 and swing > 0:
            strides.append(stride)
            swings.append(swing)
            swing_parts.append(swing / stride)

    # Shape of each stance on a common 0-100 % time axis, free of body weight.
    n = 101
    phase = np.linspace(0.0, 1.0, n)
    samples = np.arange(x.size)
    shapes, rises, falls, valleys, ratios = [], [], [], [], []
    for on, off in stances:
        if (off - on) / fs > 2.0:
            continue
        p = np.interp(on + phase * (off - on), samples, x) - base
        level = np.mean(p)
        if level <= 1e-9:
            continue
        p = p / level
        shapes.append(p)
        i1 = 10 + int(np.argmax(p[10:46]))
        i2 = 55 + int(np.argmax(p[55:93]))
        peak1, peak2 = p[i1], p[i2]
        if peak1 <= 1e-6 or peak2 <= 1e-6:
            continue
        rises.append(phase[int(np.argmax(p >= 0.8 * peak1))])
        last = int(np.flatnonzero(p >= 0.8 * peak2)[-1])
        falls.append(1.0 - phase[last])
        valleys.append(np.min(p[i1:i2 + 1]) / (0.5 * (peak1 + peak2)))
        ratios.append(np.clip(peak2 / peak1, 0.0, 5.0))

    shape_var = 0.08
    if len(shapes) >= 3:
        s = np.array(shapes)
        dev = s - np.median(s, axis=0)
        shape_var = float(np.median(np.sqrt(np.mean(dev ** 2, axis=1))))

    features = {
        'swing_fraction': _finite(_median(swing_parts, 0.35), 0.35),
        # Usual share of the stride with the foot in the air, which tends to be smaller in Parkinson's because of short, cautious, shuffling steps.
        'stride_time_cv': _finite(_spread(strides, 0.03), 0.03),
        # Relative variation of stride duration, which tends to rise in Parkinson's because the automatic walking rhythm is impaired.
        'swing_time_cv': _finite(_spread(swings, 0.05), 0.05),
        # Relative variation of swing duration, which reflects unsteady balance control and tends to be larger in Parkinson's.
        'loading_time_fraction': _finite(_median(rises, 0.15), 0.15),
        # Share of stance needed to reach 80 % of the first force peak, which changes when a brisk heel strike becomes a flat or soft landing.
        'unloading_time_fraction': _finite(_median(falls, 0.15), 0.15),
        # Share of stance used to drop from 80 % of the second force peak to toe-off, which changes when the push-off is weak and slow.
        'midstance_valley_ratio': _finite(_median(valleys, 0.8), 0.8),
        # Lowest force between the two stance peaks relative to those peaks, which gets closer to one when slow parkinsonian gait flattens the normal M shape.
        'pushoff_to_heel_peak_ratio': _finite(_median(ratios, 1.0), 1.0),
        # Late-stance force peak divided by the early-stance peak, which compares push-off with weight acceptance and should shift when propulsion is reduced.
        'stance_shape_variability': _finite(shape_var, 0.08),
        # Typical deviation of each weight-normalised stance curve from the person's own median curve, which grows when steps are loaded inconsistently.
    }
    return features


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    stances, base = [], 0.0
    if x.size >= int(fs):
        x = ndimage.uniform_filter1d(x, size=3, mode='nearest')
        stances, base = _find_stances(x, fs)

    n = 101
    phase = np.linspace(0.0, 1.0, n)
    samples = np.arange(x.size)
    slope = np.gradient(x) * fs if x.size >= 2 else np.zeros(x.size)

    # Measures of each single stance.
    levels, peaks, load_rates, rate_ratios, centroids, wobbles = [], [], [], [], [], []
    middle = slice(20, 81)
    t_mid = np.linspace(-1.0, 1.0, 61)
    for on, off in stances:
        if (off - on) / fs > 2.0:
            continue
        p = np.interp(on + phase * (off - on), samples, x) - base
        level = float(np.mean(p))
        if level <= 1e-9:
            continue
        levels.append(level)
        peaks.append(float(np.max(p)))
        p = p / level
        centroids.append(float(np.sum(p * phase) / np.sum(p)))

        # Steepest rise after contact and steepest fall before toe-off.
        d = np.interp(on + phase * (off - on), samples, slope) / level
        up = float(np.max(d[:36]))
        down = float(-np.min(d[65:]))
        if up > 1e-6:
            load_rates.append(up)
            rate_ratios.append(float(np.clip(down / up, 0.0, 10.0)))

        # What a smooth M-shaped curve cannot explain in mid-stance.
        mid = p[middle]
        fit = np.polyval(np.polyfit(t_mid, mid, 4), t_mid)
        wobbles.append(float(np.sqrt(np.mean((mid - fit) ** 2))))

    usual_level = _median(levels, 0.0)

    # Measures of each swing and stride; rejected strides stay as NaN gaps.
    strides, swings, residuals = [], [], []
    for (on, off), (next_on, _) in zip(stances[:-1], stances[1:]):
        stride = (next_on - on) / fs
        swing = (next_on - off) / fs
        if not (0.6 <= stride <= 2.5 and swing > 0):
            strides.append(np.nan)
            continue
        strides.append(stride)
        swings.append(swing)
        a = int(round(off + 0.25 * (next_on - off)))
        b = int(round(off + 0.75 * (next_on - off)))
        if b > a and usual_level > 1e-9:
            residuals.append(float(np.mean(x[a:b]) - base) / usual_level)

    # Change between neighbouring strides, which ignores slow drifts of pace.
    jitter = 0.02
    strides = np.array(strides, dtype=float)
    good = strides[np.isfinite(strides)]
    if good.size >= 3:
        change = np.abs(np.diff(strides))
        change = change[np.isfinite(change)]
        if change.size >= 2:
            jitter = float(np.median(change) / np.median(good))

    features = {
        'swing_duration': _finite(_median(swings, 0.38), 0.38),
        # Usual time in seconds that the foot is in the air, which tends to be shorter in Parkinson's because steps are short and shuffling.
        'stride_to_stride_change': _finite(jitter, 0.02),
        # Usual relative change in duration between neighbouring strides, which isolates an impaired walking rhythm from slow changes of pace.
        'loading_rate': _finite(_median(load_rates, 12.0), 12.0),
        # Steepest force rise after foot contact in units of the mean stance force per second, which should drop when a brisk heel strike becomes a cautious flat landing.
        'unloading_to_loading_rate': _finite(_median(rate_ratios, 1.0), 1.0),
        # Steepest force drop before toe-off divided by the steepest rise after contact, which compares push-off with landing within the same foot and shifts when propulsion is weak.
        'stance_load_centroid': _finite(_median(centroids, 0.5), 0.5),
        # Average moment of loading as a share of stance, which shows robustly and without peak picking whether weight is carried early or late in the step.
        'midstance_force_wobble': _finite(_median(wobbles, 0.02), 0.02),
        # Size of the small force ripples around a smooth mid-stance curve, which may grow with tremor, unsteady balance or hesitant weight transfer.
        'swing_residual_force': _finite(_median(residuals, 0.0), 0.0),
        # Mean force in the middle of swing relative to the usual stance force, which rises when the foot is dragged or barely cleared as in shuffling gait.
        'peak_force_cv': _finite(_spread(peaks, 0.04), 0.04),
        # Relative variation of the highest force from step to step, which adds irregular loading strength to the timing variability and tends to grow with unstable gait.
    }
    return features


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    stances, base = [], 0.0
    if x.size >= int(fs):
        x = ndimage.uniform_filter1d(x, size=3, mode='nearest')
        stances, base = _find_stances(x, fs)

    # Timing and mean load of each stride; rejected swings stay as NaN gaps.
    strides, swings, stride_loads = [], [], []
    for (on, off), (next_on, _) in zip(stances[:-1], stances[1:]):
        stride = (next_on - on) / fs
        swing = (next_on - off) / fs
        if not (0.6 <= stride <= 2.5 and swing > 0):
            swings.append(np.nan)
            continue
        strides.append(stride)
        swings.append(swing)
        a, b = int(round(on)), int(round(next_on))
        stride_loads.append(float(np.mean(x[a:b]) - base))

    # Over a stride both feet together carry body weight on average, so one
    # foot carries about half of it. This gives a weight without a scale.
    body_weight = 2.0 * _median(stride_loads, 0.0)

    # Duration and shape of each stance.
    n = 101
    phase = np.linspace(0.0, 1.0, n)
    samples = np.arange(x.size)
    durations, shapes = [], []
    heel_peaks, push_peaks, spacings, rise_fullness = [], [], [], []
    for on, off in stances:
        duration = (off - on) / fs
        if duration > 2.0:
            continue
        p = np.interp(on + phase * (off - on), samples, x) - base
        level = float(np.mean(p))
        if level <= 1e-9:
            continue
        durations.append(duration)
        shapes.append(p / level)
        i1 = 10 + int(np.argmax(p[10:46]))
        i2 = 55 + int(np.argmax(p[55:93]))
        if p[i1] <= 1e-9 or p[i2] <= 1e-9:
            continue
        spacings.append(phase[i2] - phase[i1])
        rise_fullness.append(np.clip(np.mean(p[:i1 + 1]) / p[i1], 0.0, 2.0))
        if body_weight > 1e-9:
            heel_peaks.append(np.clip(p[i1] / body_weight, 0.0, 5.0))
            push_peaks.append(np.clip(p[i2] / body_weight, 0.0, 5.0))

    # Change between neighbouring swings, relative to the usual swing.
    swing_change = 0.04
    swings = np.array(swings, dtype=float)
    good = swings[np.isfinite(swings)]
    if good.size >= 3:
        change = np.abs(np.diff(swings))
        change = change[np.isfinite(change)]
        if change.size >= 2:
            swing_change = float(np.median(change) / max(np.median(good), 1e-6))

    # The most unusual stride, which the trimmed variations leave out.
    worst = 0.05
    if len(strides) >= 3:
        s = np.array(strides)
        med = float(np.median(s))
        worst = float(np.clip(np.max(np.abs(s - med)) / med, 0.0, 1.0))

    # Step-to-step variation while landing compared with while pushing off.
    variability_ratio = 1.0
    if len(shapes) >= 3:
        s = np.array(shapes)
        dev = np.abs(s - np.median(s, axis=0))
        landing = float(np.mean(np.median(dev[:, 3:31], axis=0)))
        pushing = float(np.mean(np.median(dev[:, 70:98], axis=0)))
        if landing + pushing > 1e-9:
            variability_ratio = float(
                np.clip((landing + 1e-3) / (pushing + 1e-3), 0.0, 10.0))

    features = {
        'heel_peak_body_weight': _finite(_median(heel_peaks, 1.1), 1.1),
        # Early-stance force peak in units of the body weight estimated from the stride impulse, which should fall towards one when slow, cautious walking brakes the body less.
        'pushoff_peak_body_weight': _finite(_median(push_peaks, 1.1), 1.1),
        # Late-stance force peak in units of estimated body weight, which measures propulsion on its own and should be lower with the weak push-off of Parkinson's.
        'force_peak_spacing': _finite(_median(spacings, 0.5), 0.5),
        # Share of stance between the two force peaks, which shifts when long double support or a flat foot landing changes the roll from heel to toe.
        'loading_rise_fullness': _finite(_median(rise_fullness, 0.55), 0.55),
        # Mean force up to the first peak divided by that peak, which describes the shape of the rise apart from its duration and separates an abrupt heel strike from a gradual landing.
        'stance_time_cv': _finite(_spread(durations, 0.03), 0.03),
        # Relative variation of foot contact duration, which completes the stride and swing variations and tends to rise when gait timing is less automatic.
        'swing_to_swing_change': _finite(swing_change, 0.04),
        # Usual relative change in duration between neighbouring swings, which refines the promising swing variability by ignoring slow changes of pace.
        'worst_stride_deviation': _finite(worst, 0.05),
        # Largest departure of any stride duration from the person's usual stride, which keeps the rare hesitations that the outlier-free variations remove.
        'landing_to_pushoff_variability': _finite(variability_ratio, 1.0),
        # Step-to-step variation of the force curve in early stance divided by that in late stance, which shows whether inconsistency comes from foot placement or from propulsion.
    }
    return features
