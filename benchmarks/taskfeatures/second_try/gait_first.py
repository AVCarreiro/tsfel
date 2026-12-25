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
