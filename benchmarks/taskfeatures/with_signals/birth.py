import numpy as np
from scipy import ndimage
from scipy import signal as sps


def _runs(mask):
    # Start and end (exclusive) of each stretch of True.
    m = np.concatenate(([0], np.asarray(mask).astype(int), [0]))
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _block_mean(x, k):
    n = len(x) // k
    return x[:n * k].reshape(n, k).mean(axis=1)


def _baseline(x):
    # Slow baseline of a 1 Hz trace, with dips and rises replaced before each new estimate.
    slow = _block_mean(x, 4)
    size = max(3, min(len(slow), 150))
    base = ndimage.percentile_filter(slow, 55, size=size, mode="nearest")
    for _ in range(2):
        clean = np.where(np.abs(slow - base) > 12.0, base, slow)
        base = ndimage.median_filter(clean, size=size, mode="nearest")
    base = ndimage.uniform_filter1d(base.astype(float), max(1, size // 5), mode="nearest")
    centers = np.arange(len(slow)) * 4 + 1.5
    return np.interp(np.arange(len(x)), centers, base)


def _episodes(dev):
    # Stretches at least 15 s long that leave the baseline by 5 and reach at least 15 units.
    return [(a, b) for a, b in _runs(dev > 5.0)
            if b - a >= 15 and np.max(dev[a:b]) >= 15.0]


def _straight(x, fs):
    # Marks stretches of at least 8 s that are perfectly straight, so filled gaps or a dead sensor.
    out = np.zeros(len(x), dtype=bool)
    for a, b in _runs(np.abs(np.diff(x, 2)) < 1e-3):
        if b - a >= 8 * fs:
            out[a:b + 2] = True
    return out


def _calm_variability(x, straight, dip, fs):
    # Usual detrended 5-95 % range of 30 s pieces, without gaps and dips when possible.
    k = int(30 * fs)
    n = len(x) // k
    if n < 1:
        return 0.0
    pieces = sps.detrend(x[:n * k].reshape(n, k), axis=1)
    spread = np.percentile(pieces, 95, axis=1) - np.percentile(pieces, 5, axis=1)
    no_gap = straight[:n * k].reshape(n, k).mean(axis=1) < 0.2
    no_dip = dip[:n * k].reshape(n, k).mean(axis=1) < 0.1
    for keep in (no_gap & no_dip, no_gap):
        if np.sum(keep) >= 3:
            return float(np.median(spread[keep]))
    return float(np.median(spread))


def _hump_rate(x):
    # Number of broad waves per 10 minutes in a 1 Hz trace.
    s = ndimage.gaussian_filter1d(x, 10.0, mode="nearest")
    span = np.percentile(s, 95) - np.percentile(s, 5)
    if span < 1.0:
        return 0.0
    peaks, _ = sps.find_peaks(s, prominence=0.25 * span, distance=45)
    return 600.0 * len(peaks) / len(s)


def round_1(signal, fs):
    names = ["dip_burden", "late_dip_burden", "recovery_time", "rise_fraction",
             "calm_variability", "baseline_shift", "longest_rest", "hump_rate"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    step = max(1, int(round(fs)))
    if len(x) < 60 * step:
        return {name: 0.0 for name in names}

    sec = ndimage.uniform_filter1d(_block_mean(x, step), 5, mode="nearest")
    n = len(sec)
    base = _baseline(sec)
    dev = sec - base

    dips = _episodes(-dev)
    rises = _episodes(dev)
    in_dip = np.zeros(n, dtype=bool)
    recovery = []
    for a, b in dips:
        in_dip[a:b] = True
        recovery.append(b - (a + int(np.argmin(dev[a:b]))))
    depth = np.where(in_dip, np.maximum(-dev, 0.0), 0.0)
    third = n // 3

    rest = [b - a for a, b in _runs(~in_dip)]
    dip_raw = np.repeat(in_dip, step)
    if len(dip_raw) < len(x):
        dip_raw = np.concatenate((dip_raw, np.zeros(len(x) - len(dip_raw), dtype=bool)))

    out = {
        "dip_burden": np.mean(depth),
        # Average depth below the baseline spent in decelerations, which grows with the total oxygen shortage of the fetus.
        "late_dip_burden": np.mean(depth[-third:]) - np.mean(depth[:third]),
        # Deceleration burden of the last third minus the first third, because worsening decelerations point to developing acidosis.
        "recovery_time": np.median(recovery) if recovery else 0.0,
        # Usual seconds from the lowest point of a deceleration back to the baseline, because a slow recovery suggests a fetus with little reserve.
        "rise_fraction": sum(b - a for a, b in rises) / n,
        # Share of time in accelerations, which are a sign of a healthy fetus and tend to vanish with acidosis.
        "calm_variability": _calm_variability(x, _straight(x, step), dip_raw, step),
        # Usual range within 30 s pieces outside decelerations and filled gaps, because reduced baseline variability suggests a depressed nervous system.
        "baseline_shift": np.median(base[-third:]) - np.median(base[:third]),
        # Change of the baseline from the first to the last third, because a climbing or collapsing baseline is a reaction to lasting oxygen shortage.
        "longest_rest": max(rest) / n if rest else 0.0,
        # Longest stretch without a deceleration as a share of the window, because the fetus needs undisturbed time to clear acid.
        "hump_rate": _hump_rate(sec),
        # Broad waves per 10 minutes, which on the contraction channel counts contractions that may come too often for recovery.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _gap_seconds(x, step, n):
    # Marks the seconds of a 1 Hz trace that are mostly a filled gap or a dead sensor.
    share = _block_mean(_straight(x, step).astype(float), step)
    return share[:n] > 0.5


def _real_dips(dev, gap):
    # Dips below the baseline that are mostly measured and not drawn by gap filling.
    return [(a, b) for a, b in _episodes(-dev) if np.mean(gap[a:b]) < 0.4]


def _drop_capacity(sec, gap, width=5):
    # Mean size of the falls between neighbouring 5 s averages, without gaps and sensor jumps.
    if len(sec) < 4 * width:
        return 0.0
    total = np.concatenate(([0.0], np.cumsum(sec)))
    means = (total[width:] - total[:-width]) / width
    change = means[width:] - means[:-width]
    count = np.concatenate(([0], np.cumsum(gap.astype(int))))
    clean = (count[2 * width:] - count[:-2 * width]) == 0
    falls = -change[clean & (change < 0) & (change > -25.0)]
    return float(np.mean(falls)) / 2.0 if len(falls) >= 10 else 0.0


def _piece_spread(x, step, seconds=10):
    # Standard deviation of each short piece after removing its straight trend.
    k = seconds * step
    n = len(x) // k
    return np.std(sps.detrend(x[:n * k].reshape(n, k), axis=1), axis=1)


def _log_ratio(a, b):
    # Log ratio of two usual spreads, or 0 (no difference) when either has too few pieces.
    if len(a) < 3 or len(b) < 3:
        return 0.0
    return float(np.log((np.median(a) + 0.2) / (np.median(b) + 0.2)))


def _rebound(sec, usable, a, b):
    # Level shortly after a dip minus the level shortly before it, or None without enough data.
    before = slice(max(0, a - 45), max(0, a - 3))
    after = slice(min(len(sec), b + 3), min(len(sec), b + 45))
    left = sec[before][usable[before]]
    right = sec[after][usable[after]]
    if len(left) < 10 or len(right) < 10:
        return None
    return float(np.median(right) - np.median(left))


def _hump_cover(sec):
    # Share of the window covered by broad waves, each measured at half of its height.
    s = ndimage.gaussian_filter1d(sec, 10.0, mode="nearest")
    span = np.percentile(s, 95) - np.percentile(s, 5)
    if span < 1.0:
        return 0.0
    peaks, _ = sps.find_peaks(s, prominence=0.25 * span, distance=45)
    if len(peaks) == 0:
        return 0.0
    _, _, left, right = sps.peak_widths(s, peaks, rel_height=0.5)
    covered = np.zeros(len(s), dtype=bool)
    for lo, hi in zip(left, right):
        covered[int(lo):int(np.ceil(hi)) + 1] = True
    return float(np.mean(covered))


def round_2(signal, fs):
    names = ["clean_dip_area", "fall_time", "dip_variability_ratio", "variability_trend",
             "rebound_level", "drop_capacity", "gap_share", "hump_cover"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    step = max(1, int(round(fs)))
    if len(x) < 60 * step:
        return {name: 0.0 for name in names}

    sec = ndimage.uniform_filter1d(_block_mean(x, step), 5, mode="nearest")
    n = len(sec)
    gap = _gap_seconds(x, step, n)
    dev = sec - _baseline(sec)
    dips = _real_dips(dev, gap)

    in_dip = np.zeros(n, dtype=bool)
    for a, b in _episodes(-dev):
        in_dip[a:b] = True
    real_dip = np.zeros(n, dtype=bool)
    fall = []
    for a, b in dips:
        real_dip[a:b] = True
        fall.append(int(np.argmin(dev[a:b])))
    usable = ~gap & ~in_dip

    area = float(np.sum(np.maximum(-dev, 0.0)[real_dip & ~gap]))
    minutes = max(float(np.sum(~gap)) / 60.0, 3.0)

    spread = _piece_spread(x, step)
    m = min(len(spread), n // 10)
    spread = spread[:m]
    piece_gap = _block_mean(gap.astype(float), 10)[:m]
    piece_dip = _block_mean(real_dip.astype(float), 10)[:m]
    piece_use = _block_mean(usable.astype(float), 10)[:m]
    inside = (piece_dip > 0.7) & (piece_gap < 0.2)
    calm = piece_use > 0.8
    late = np.arange(m) >= m // 2

    rebounds = [_rebound(sec, usable, a, b) for a, b in dips]
    rebounds = [r for r in rebounds if r is not None]

    out = {
        "clean_dip_area": np.log1p(area / minutes),
        # Log of the deceleration area per measured minute without filled gaps, because the total load of decelerations drives the loss of oxygen.
        "fall_time": np.median(fall) if fall else 0.0,
        # Usual seconds from the start of a deceleration to its lowest point, because gradual late decelerations are more worrying than abrupt cord compressions.
        "dip_variability_ratio": _log_ratio(spread[inside], spread[calm]),
        # Log ratio of the fast variability inside decelerations to that outside them, because smooth decelerations suggest a fetus that no longer compensates.
        "variability_trend": _log_ratio(spread[calm & late], spread[calm & ~late]),
        # Log ratio of the calm variability in the second half to the first half, because variability that fades or surges before birth can mark growing oxygen shortage.
        "rebound_level": np.median(rebounds) if rebounds else 0.0,
        # Usual level just after a deceleration minus the level just before it, because overshoot or incomplete recovery points to exhausted reserves.
        "drop_capacity": _drop_capacity(sec, gap),
        # Half the mean fall between neighbouring 5 s averages, similar to the deceleration capacity of the heart that reflects its nervous control and changes with acidosis.
        "gap_share": np.mean(gap),
        # Share of the window that is a filled gap or a dead sensor, because signal loss is common late in labour and tells how far the other features can be trusted.
        "hump_cover": _hump_cover(sec),
        # Share of time covered by broad waves at half height, which on the contraction channel shows how little rest the fetus gets between contractions.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _upper_level(sec, use):
    # Rolling 75th percentile over 10 minutes of the measured seconds, as a baseline that wide dips do not pull down.
    pos = np.flatnonzero(use)
    blocks = _block_mean(sec[pos], 4)
    centers = _block_mean(pos.astype(float), 4)
    size = max(3, min(len(blocks), 150))
    level = ndimage.percentile_filter(blocks, 75, size=size, mode="reflect")
    level = ndimage.uniform_filter1d(level.astype(float), max(1, size // 5), mode="nearest")
    return np.interp(np.arange(len(sec)), centers, level)


def _worst_stretch(depth, use, width=300):
    # Highest mean depth of the measured seconds in any stretch of the given length.
    width = min(width, len(depth))
    load = np.concatenate(([0.0], np.cumsum(depth * use)))
    count = np.concatenate(([0.0], np.cumsum(use.astype(float))))
    load = load[width:] - load[:-width]
    count = count[width:] - count[:-width]
    return float(np.max(load / np.maximum(count, width / 3.0)))


def _low_variability_share(raw, depth, use, limit=6.0):
    # Share of one-minute pieces outside dips and gaps whose detrended range stays below the limit.
    n = len(raw) // 60
    pieces = sps.detrend(raw[:n * 60].reshape(n, 60), axis=1)
    spread = np.percentile(pieces, 95, axis=1) - np.percentile(pieces, 5, axis=1)
    measured = _block_mean(use.astype(float), 60)[:n] > 0.8
    calm = _block_mean((depth > 15.0).astype(float), 60)[:n] < 0.2
    keep = measured & calm
    if np.sum(keep) < 3:
        return 0.0
    return float(np.mean(spread[keep] < limit))


def _scale_slope(raw, use):
    # Slope of the log size of the changes against the log of the time step, from 1 to 16 s.
    lags = [1, 2, 4, 8, 16]
    sizes = []
    for lag in lags:
        both = use[lag:] & use[:-lag]
        change = np.abs(raw[lag:] - raw[:-lag])[both]
        if len(change) < 30:
            return 0.0
        sizes.append(np.mean(np.minimum(change, 25.0)) + 0.05)
    return float(np.polyfit(np.log2(lags), np.log2(sizes), 1)[0])


def _fall_rise_balance(sec, use, lag=8):
    # Log ratio of the strong falls to the strong rises over a few seconds.
    both = use[lag:] & use[:-lag]
    change = (sec[lag:] - sec[:-lag])[both]
    if len(change) < 60:
        return 0.0
    fall = max(0.0, -float(np.percentile(change, 5)))
    rise = max(0.0, float(np.percentile(change, 95)))
    return float(np.log((fall + 0.5) / (rise + 0.5)))


def _wave_rest(sec):
    # Usual seconds between the end of one broad wave and the start of the next, both at half height.
    s = ndimage.gaussian_filter1d(sec, 10.0, mode="nearest")
    span = np.percentile(s, 95) - np.percentile(s, 5)
    if span < 1.0:
        return float(len(s))
    peaks, _ = sps.find_peaks(s, prominence=0.25 * span, distance=45)
    if len(peaks) < 2:
        return float(len(s))
    _, _, left, right = sps.peak_widths(s, peaks, rel_height=0.5)
    return float(np.median(np.maximum(left[1:] - right[:-1], 0.0)))


def round_3(signal, fs):
    names = ["late_baseline", "deep_dip_share", "worst_five_minutes", "long_dip_share",
             "low_variability_share", "scale_slope", "fall_rise_balance", "wave_rest"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    step = max(1, int(round(fs)))
    if len(x) < 60 * step:
        return {name: 0.0 for name in names}

    raw = _block_mean(x, step)
    n = len(raw)
    sec = ndimage.uniform_filter1d(raw, 5, mode="nearest")
    use = ~_gap_seconds(x, step, n)
    if np.sum(use) < 60:
        use = np.ones(n, dtype=bool)
    measured = float(np.sum(use))

    level = _upper_level(sec, use)
    depth = np.maximum(level - sec, 0.0)

    late = use & (np.arange(n) >= n // 2)
    if np.sum(late) < 30:
        late = use

    deep = use & (depth > 0.25 * np.abs(level)) & (depth > 10.0)
    long_time = 0.0
    for a, b in _runs(depth > 15.0):
        if b - a >= 60 and np.mean(use[a:b]) > 0.6:
            long_time += float(np.sum(use[a:b]))

    out = {
        "late_baseline": np.median(level[late]),
        # Baseline of the second half taken from the upper level between decelerations, because a fast resting heart rate is a typical answer to lasting oxygen shortage.
        "deep_dip_share": np.sum(deep) / measured,
        # Share of measured time spent more than a quarter below the baseline, because very deep decelerations cut the blood flow of the fetus the most.
        "worst_five_minutes": np.log1p(_worst_stretch(depth, use)),
        # Log of the mean depth below the baseline in the worst five minutes, because one severe period can cause acidosis even when the rest looks fine.
        "long_dip_share": long_time / measured,
        # Share of measured time inside decelerations of at least one minute, because prolonged decelerations leave more acid behind than short ones.
        "low_variability_share": _low_variability_share(raw, depth, use),
        # Share of calm minutes with a range below 6 beats per minute, because long periods of low variability suggest a depressed nervous system.
        "scale_slope": _scale_slope(raw, use),
        # How fast the changes grow with the time step from 1 to 16 s, because a smoother trace with a higher slope has been linked to acidosis.
        "fall_rise_balance": _fall_rise_balance(sec, use),
        # Log ratio of the strongest usual falls to the strongest usual rises, because sudden drops with sluggish recoveries differ from a healthy trace with quick rises.
        "wave_rest": _wave_rest(sec),
        # Usual seconds between the end of one broad wave and the start of the next, which on the contraction channel is the time the fetus has to recover its oxygen.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
