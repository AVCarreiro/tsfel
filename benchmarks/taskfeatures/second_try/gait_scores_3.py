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


def _stance_details(x, raw, on, off, base, fs):
    # Loading and unloading measures of one stance, free of body weight.
    phase = np.linspace(0.0, 1.0, 101)
    samples = np.arange(x.size)
    p = np.interp(on + phase * (off - on), samples, x) - base
    level = float(np.mean(p))
    if level <= 1e-9:
        return None
    p = p / level

    # Steepest rise and fall in real time, in mean stance forces per second.
    a = max(int(np.floor(on)) - 2, 0)
    b = min(int(np.ceil(off)) + 3, raw.size)
    slope = np.gradient(raw[a:b]) * fs / level
    third = max(slope.size // 3, 1)
    load_rate = float(np.max(slope[:third]))
    unload_rate = float(-np.min(slope[-third:]))

    # Force peaks of early and late stance.
    i1 = 10 + int(np.argmax(p[10:46]))
    i2 = 55 + int(np.argmax(p[55:93]))

    # Ripple left after removing the smooth M shape of the middle of stance.
    t = np.linspace(-1.0, 1.0, 71)
    middle = p[15:86]
    smooth = np.polyval(np.polyfit(t, middle, 4), t)
    ripple = float(np.sqrt(np.mean((middle - smooth) ** 2)))

    return (load_rate, unload_rate, (off - on) / fs,
            float(np.mean(p[:13])), phase[i1], phase[i2], ripple, level)


def round_2(signal, fs):
    raw = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                        nan=0.0, posinf=0.0, neginf=0.0)
    stances, base, x = [], 0.0, raw
    if raw.size >= int(fs):
        x = ndimage.uniform_filter1d(raw, size=3, mode='nearest')
        stances, base = _find_stances(x, fs)

    rows = []
    for on, off in stances:
        if not 0.25 <= (off - on) / fs <= 2.0:
            continue
        details = _stance_details(x, raw, on, off, base, fs)
        if details is not None:
            rows.append(details)
    columns = list(zip(*rows)) if rows else [[] for _ in range(8)]
    level = _median(columns[7], 0.0)

    # Force that remains in the middle of each swing, above the window minimum.
    residuals = []
    if level > 1e-9:
        floor = float(np.min(x))
        for (_, off), (next_on, _) in zip(stances[:-1], stances[1:]):
            swing = next_on - off
            if not 0.1 * fs <= swing <= 1.2 * fs:
                continue
            a = int(np.ceil(off + 0.2 * swing))
            b = int(np.floor(next_on - 0.2 * swing)) + 1
            if b > a:
                residuals.append((float(np.mean(x[a:b])) - floor) / level)

    features = {
        'peak_loading_rate': _finite(_median(columns[0], 12.0), 12.0),
        # Steepest force rise after foot contact in mean stance forces per second, which should be lower when a brisk heel strike becomes a cautious flat landing in Parkinson's.
        'peak_unloading_rate': _finite(_median(columns[1], 12.0), 12.0),
        # Steepest force drop before toe-off in mean stance forces per second, which should be lower when the push-off is slow and weak.
        'stance_duration_s': _finite(_median(columns[2], 0.7), 0.7),
        # Usual time in seconds that the foot stays on the ground, which separates slow, long-supported gait from quick steps that have the same swing share.
        'early_stance_load': _finite(_median(columns[3], 0.6), 0.6),
        # Mean force in the first 12 % of stance relative to the whole stance, which shows how readily weight is accepted on the new leg.
        'first_peak_time': _finite(_median(columns[4], 0.25), 0.25),
        # Share of stance at which the early force peak occurs, which moves when weight is transferred hesitantly from the other foot.
        'second_peak_time': _finite(_median(columns[5], 0.77), 0.77),
        # Share of stance at which the late force peak occurs, which moves when the heel rises late or the push-off is reduced.
        'midstance_ripple': _finite(_median(columns[6], 0.02), 0.02),
        # Size of the small force fluctuations around the smooth M shape of stance, which may grow with tremor or unsteady weight bearing.
        'swing_residual_force': _finite(_median(residuals, 0.01), 0.01),
        # Force left under the foot in mid-swing relative to stance force, which should rise when the foot shuffles or scuffs instead of clearing the ground.
    }
    return features


def _stance_balance(x, on, off, base, fs):
    # Timing and shape measures of one stance, free of body weight.
    phase = np.linspace(0.0, 1.0, 101)
    p = np.interp(on + phase * (off - on), np.arange(x.size), x) - base
    level = float(np.mean(p))
    if level <= 1e-9:
        return None
    p = p / level
    duration = (off - on) / fs

    # Force peaks of early and late stance, and the valley between them.
    i1 = 10 + int(np.argmax(p[10:46]))
    i2 = 55 + int(np.argmax(p[55:93]))
    if p[i1] <= 1e-6 or p[i2] <= 1e-6:
        return None
    iv = i1 + int(np.argmin(p[i1:i2 + 1]))

    # Centre of the force along stance.
    positive = np.maximum(p, 0.0)
    centroid = float(np.sum(phase * positive) / max(np.sum(positive), 1e-9))

    # Time to load compared with time to unload.
    i_rise = max(int(np.argmax(p >= 0.8 * p[i1])), 1)
    i_fall = int(np.flatnonzero(p >= 0.8 * p[i2])[-1])
    n_fall = max(100 - i_fall, 1)
    balance = float(np.log(i_rise / n_fall))

    # Steepest part of the loading compared with its average slope.
    mean_step = (p[i_rise] - p[0]) / i_rise
    if mean_step > 1e-6:
        burst = float(np.max(np.diff(p[:i_rise + 1])) / mean_step)
    else:
        burst = 1.0
    burst = float(np.clip(burst, 0.0, 20.0))

    # Share of stance spent close to the highest force.
    plateau = float(np.mean(p >= 0.8 * max(p[i1], p[i2])))

    # Steepest force drop from the first peak to the valley, in real time.
    drop = 0.0
    if iv > i1:
        smooth = ndimage.uniform_filter1d(p, size=5, mode='nearest')
        step = np.min(np.diff(smooth[i1:iv + 1]))
        drop = max(-float(step), 0.0) * 100.0 / duration

    valley_position = (iv - i1) / float(i2 - i1)
    return (centroid, balance, burst, plateau, drop, valley_position, level)


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    stances, base = [], 0.0
    if x.size >= int(fs):
        x = ndimage.uniform_filter1d(x, size=3, mode='nearest')
        stances, base = _find_stances(x, fs)

    rows = []
    for on, off in stances:
        if not 0.25 <= (off - on) / fs <= 2.0:
            continue
        details = _stance_balance(x, on, off, base, fs)
        if details is not None:
            rows.append(details)
    columns = list(zip(*rows)) if rows else [[] for _ in range(7)]
    level = _median(columns[6], 0.0)

    # Swing time in seconds, and the share of each stride with light contact.
    swings, light = [], []
    for (on, off), (next_on, _) in zip(stances[:-1], stances[1:]):
        stride = (next_on - on) / fs
        swing = (next_on - off) / fs
        if not (0.6 <= stride <= 2.5 and 0.1 <= swing <= 1.2):
            continue
        swings.append(swing)
        if level > 1e-9:
            part = (x[int(np.ceil(on)):int(np.ceil(next_on))] - base) / level
            if part.size:
                light.append(float(np.mean((part > 0.03) & (part < 0.3))))

    features = {
        'swing_duration_s': _finite(_median(swings, 0.38), 0.38),
        # Usual time in seconds that the foot is in the air, which should be shorter in Parkinson's because steps are short and time on one leg is avoided.
        'stance_force_centroid': _finite(_median(columns[0], 0.5), 0.5),
        # Point of stance around which the force is balanced, which moves when weight is accepted late or push-off fades early.
        'load_unload_time_balance': _finite(_median(columns[1], 0.0), 0.0),
        # Logarithm of loading time over unloading time within the same stance, which shows whether landing or push-off is the slowed part regardless of walking speed.
        'loading_burst_ratio': _finite(_median(columns[2], 2.0), 2.0),
        # Steepest part of the force rise divided by its average slope, which separates a sharp heel strike from an even, flat-footed landing.
        'high_force_plateau_share': _finite(_median(columns[3], 0.5), 0.5),
        # Share of stance with force above 80 % of its peak, which grows when the two peaks merge into one flat plateau in cautious parkinsonian gait.
        'midstance_unloading_rate': _finite(_median(columns[4], 2.0), 2.0),
        # Steepest force drop after the first peak in mean stance forces per second, which should be lower when the body does not vault briskly over the leg.
        'valley_position': _finite(_median(columns[5], 0.5), 0.5),
        # Place of the lowest midstance force between the two peaks, which shifts when the roll-over from heel to forefoot is delayed or hurried.
        'light_contact_share': _finite(_median(light, 0.08), 0.08),
        # Share of the stride with only light force under the foot, which should rise when the foot is dragged on or off the ground instead of placed and lifted cleanly.
    }
    return features
