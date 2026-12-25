import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks


def _runs(mask):
    padded = np.concatenate(([0], np.asarray(mask, dtype=int), [0]))
    edges = np.diff(padded)
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def _clean(signal):
    x = np.asarray(signal, dtype=float).ravel()
    ok = np.isfinite(x)
    if x.size == 0 or not ok.any():
        return np.zeros(max(x.size, 1))
    if not ok.all():
        pos = np.arange(x.size)
        x = np.interp(pos, pos[ok], x[ok])
    return x


def _measured(x, fs):
    # Filled gaps are long, perfectly straight lines: zero second difference.
    good = np.ones(x.size, dtype=bool)
    if x.size < 3:
        return good
    straight = np.abs(np.diff(x, 2)) < 1e-4
    for a, b in zip(*_runs(straight)):
        if b - a >= 5 * fs:
            good[a:b + 2] = False
    return good


def _blocks(x, size):
    size = max(int(size), 1)
    n = x.size // size
    if n < 1:
        return np.array([float(np.mean(x))])
    return x[:n * size].reshape(n, size).mean(axis=1)


def _baseline(x):
    # x has one value per second; the slow level is estimated on 4 s means.
    coarse = _blocks(x, 4)
    width = max(3, min(151, coarse.size))
    base = ndimage.percentile_filter(coarse, 60, size=width, mode="nearest")
    for _ in range(2):
        clipped = np.clip(coarse, base - 10.0, base + 10.0)
        base = ndimage.percentile_filter(clipped, 50, size=width, mode="nearest")
    base = ndimage.uniform_filter1d(base, 15, mode="nearest")
    centres = np.arange(coarse.size) * 4 + 1.5
    return np.interp(np.arange(x.size), centres, base)


def _events(dev, good):
    # Excursions below -5 lasting 15 s or more and reaching -15.
    found = []
    for a, b in zip(*_runs(dev < -5.0)):
        if b - a >= 15 and dev[a:b].min() <= -15.0 and good[a:b].mean() >= 0.5:
            found.append((a, b))
    return found


def _burden(depth, good):
    n = int(good.sum())
    return float(depth[good].sum() / n) if n > 0 else 0.0


def _recovery_share(dev, events):
    shares = []
    for a, b in events:
        if a == 0 or b == dev.size:
            continue
        nadir = a + int(np.argmin(dev[a:b]))
        shares.append((b - nadir) / float(b - a))
    return float(np.median(shares)) if shares else 0.5


def _minute_range(x, calm):
    spans = []
    for a in range(0, x.size, 60):
        part = x[a:a + 60][calm[a:a + 60]]
        if part.size >= 30:
            low, high = np.percentile(part, [5, 95])
            spans.append(high - low)
    return float(np.median(spans)) if spans else 0.0


def _short_steps(x, calm):
    means = _blocks(x, 4)
    usable = _blocks(calm.astype(float), 4) > 0.99
    if means.size < 2:
        return 0.0
    both = usable[1:] & usable[:-1]
    steps = np.abs(np.diff(means))[both]
    return float(np.mean(steps)) if steps.size else 0.0


def _fall_capacity(x, good, half=5):
    if x.size < 2 * half + 1:
        return 0.0
    total = np.concatenate(([0.0], np.cumsum(x)))
    means = (total[half:] - total[:-half]) / half
    change = means[half:] - means[:-half]
    count = np.concatenate(([0], np.cumsum(good.astype(int))))
    full = (count[2 * half:] - count[:-2 * half]) == 2 * half
    falls = -change[full & (change < 0)]
    return float(np.mean(falls)) if falls.size else 0.0


def _accel_share(dev, good):
    n = int(good.sum())
    if n == 0:
        return 0.0
    inside = np.zeros(dev.size, dtype=bool)
    for a, b in zip(*_runs(dev > 5.0)):
        if b - a >= 15 and dev[a:b].max() >= 15.0:
            inside[a:b] = True
    return float((inside & good).sum() / n)


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else 0.0


def round_1(signal, fs):
    raw = _clean(signal)
    rate = max(int(round(fs)), 1)
    x = _blocks(raw, rate)
    good = _blocks(_measured(raw, rate).astype(float), rate) > 0.5
    if good.sum() < 120:
        good = np.ones(x.size, dtype=bool)

    base = _baseline(x)
    dev = ndimage.uniform_filter1d(x, 5, mode="nearest") - base
    events = _events(dev, good)
    dip = np.zeros(x.size, dtype=bool)
    for a, b in events:
        dip[a:b] = True
    depth = np.where(dip, np.maximum(-dev, 0.0), 0.0)

    calm = good & ~ndimage.binary_dilation(dip, iterations=5)
    if calm.sum() < 60:
        calm = good

    mid = x.size // 2
    early = _burden(depth[:mid], good[:mid])
    late = _burden(depth[mid:], good[mid:])

    return {
        "dip_burden": _finite(_burden(depth, good)),  # Average depth below the baseline spent in decelerations, which should be larger when repeated loss of oxygen drives the blood acidic.
        "dip_burden_shift": _finite((late - early) / (late + early + 1.0)),  # Whether decelerations grow from the first to the second half, which should mark a baby whose condition is getting worse.
        "dip_recovery_share": _finite(_recovery_share(dev, events)),  # Usual share of a deceleration spent climbing back from its lowest point, because slow recovery suggests that the baby copes poorly.
        "calm_minute_range": _finite(_minute_range(x, calm)),  # Usual heart rate range within one minute outside decelerations, because low variability there suggests a depressed nervous system.
        "calm_short_steps": _finite(_short_steps(x, calm)),  # Average change between neighbouring 4 second means outside decelerations and filled gaps, because loss of this fine variability is linked to acidosis.
        "calm_baseline": _finite(np.median(base[calm])),  # Baseline level outside decelerations, because a raised or very low baseline can be a response to lack of oxygen.
        "fall_capacity": _finite(_fall_capacity(x, good)),  # Average drop between neighbouring 5 second means whenever the rate is falling, because strong falls reflect reflex slowing under stress.
        "accel_share": _finite(_accel_share(dev, good)),  # Share of time spent in accelerations of at least 15 beats and 15 seconds, because accelerations are a sign of a healthy baby.
    }


def _late_drop(x, base, good, tail=300):
    # The moving baseline follows a long bradycardia down, so compare with the earlier level.
    if x.size < 2 * tail:
        return 0.0
    part, ok = x[-tail:], good[-tail:]
    if ok.sum() >= 60:
        part = part[ok]
    return float(np.median(base[:-tail]) - np.mean(part))


def _worst_area(depth, events):
    areas = [float(depth[a:b].sum()) / 60.0 for a, b in events]
    return float(np.log1p(max(areas))) if areas else 0.0


def _fall_rise_balance(x, good):
    fall = _fall_capacity(x, good)
    rise = _fall_capacity(-x, good)
    return (fall - rise) / (fall + rise + 1e-3)


def _dip_roughness(x, dip, calm, good):
    # Second differences ignore the steady slopes of a deceleration.
    if x.size < 3:
        return 0.0
    rough = np.abs(np.diff(x, 2))
    ok = good[:-2] & good[1:-1] & good[2:]
    inside = rough[ok & dip[1:-1]]
    outside = rough[ok & calm[1:-1]]
    if inside.size < 15 or outside.size < 15:
        return 0.0
    return float(np.log((inside.mean() + 0.05) / (outside.mean() + 0.05)))


def _longest_rest(dev):
    starts, ends = _runs(dev > -5.0)
    return float((ends - starts).max() / dev.size) if starts.size else 0.0


def _slow_fast(x, calm):
    fine = ndimage.uniform_filter1d(x, 5, mode="nearest")
    trend = ndimage.uniform_filter1d(x, 31, mode="nearest")
    slow = np.median(np.abs(fine - trend)[calm])
    fast = np.median(np.abs(x - fine)[calm])
    return float(np.log((slow + 0.05) / (fast + 0.05)))


def _bumps(x):
    # Rounded upward waves above a slowly moving floor: contractions in the pressure channel.
    smooth = ndimage.uniform_filter1d(x, 21, mode="nearest")
    floor = ndimage.minimum_filter1d(smooth, 301, mode="nearest")
    floor = ndimage.uniform_filter1d(floor, 301, mode="nearest")
    height = smooth - floor
    scale = float(np.percentile(height, 95))
    if scale < 1e-3:
        return 0.0, 0.0
    peaks, _ = find_peaks(height, height=0.4 * scale, prominence=0.35 * scale, distance=45)
    rate = peaks.size * 600.0 / x.size
    share = float(np.mean(height > 0.5 * scale))
    return rate, share


def round_2(signal, fs):
    raw = _clean(signal)
    rate = max(int(round(fs)), 1)
    x = _blocks(raw, rate)
    good = _blocks(_measured(raw, rate).astype(float), rate) > 0.5
    if good.sum() < 120:
        good = np.ones(x.size, dtype=bool)

    base = _baseline(x)
    dev = ndimage.uniform_filter1d(x, 5, mode="nearest") - base
    events = _events(dev, good)
    dip = np.zeros(x.size, dtype=bool)
    for a, b in events:
        dip[a:b] = True
    depth = np.where(dip, np.maximum(-dev, 0.0), 0.0)

    calm = good & ~ndimage.binary_dilation(dip, iterations=5)
    if calm.sum() < 60:
        calm = good

    bump_rate, bump_share = _bumps(x)

    return {
        "late_level_drop": _finite(_late_drop(x, base, good)),  # How far the average of the last five minutes lies below the earlier baseline, because a lasting fall close to birth can turn the blood acidic quickly and a moving baseline hides it.
        "worst_dip_area": _finite(_worst_area(depth, events)),  # Depth times duration of the largest single deceleration on a log scale, because one long deep event can do harm that an average over the window dilutes.
        "fall_rise_balance": _finite(_fall_rise_balance(x, good)),  # Whether falls are steeper than rises relative to their total, because abrupt drops with sluggish recovery suggest stress regardless of the overall variability.
        "dip_roughness_ratio": _finite(_dip_roughness(x, dip, calm, good)),  # Fine beat-level roughness inside decelerations compared with the calm parts of the same baby, because losing variability during decelerations suggests failing nervous control.
        "longest_rest_share": _finite(_longest_rest(dev)),  # Longest unbroken stretch without a drop below the baseline as a share of the window, because a baby needs time between decelerations to restore its oxygen.
        "calm_slow_fast_ratio": _finite(_slow_fast(x, calm)),  # Size of swings lasting about 5 to 30 seconds compared with faster changes outside decelerations, because oxygen lack shifts the balance of nervous control between these speeds.
        "bump_rate": _finite(bump_rate),  # Number of clear upward waves per ten minutes, which counts contractions in the pressure channel, because too frequent contractions limit the oxygen supply.
        "bump_time_share": _finite(bump_share),  # Share of time spent above half of the usual wave height, which shows in the pressure channel how little the womb relaxes between contractions.
    }


def _oxygen_debt(x, base, memory=600.0):
    # The reference never sinks below the usual baseline, so a long bradycardia still counts.
    reference = np.maximum(base, np.median(base))
    smooth = ndimage.uniform_filter1d(x, 5, mode="nearest")
    drop = reference - smooth
    drop = np.where(drop > 10.0, drop, 0.0)
    age = np.arange(x.size)[::-1]
    weight = np.exp(-age / memory)
    return float(np.sum(drop * weight) / np.sum(weight))


def _low_share(x, good, limit=100.0):
    n = int(good.sum())
    return float(((x < limit) & good).sum() / n) if n > 0 else 0.0


def _dip_width(events):
    widths = [float(b - a) for a, b in events]
    return float(np.median(widths)) if widths else 0.0


def _after_dip(dev, good, events):
    # Level from 5 to 35 s after each deceleration, relative to the baseline.
    levels = []
    for _, b in events:
        part = dev[b + 5:b + 35]
        ok = good[b + 5:b + 35]
        if part.size >= 15 and ok.sum() >= 15:
            levels.append(float(np.mean(part[ok])))
    return float(np.median(levels)) if levels else 0.0


def _range_track(x, calm):
    # Heart rate range of every minute with enough calm samples, and the minute's start.
    starts, spans = [], []
    for a in range(0, x.size, 60):
        part = x[a:a + 60][calm[a:a + 60]]
        if part.size >= 30:
            low, high = np.percentile(part, [5, 95])
            starts.append(a)
            spans.append(high - low)
    return np.array(starts, dtype=float), np.array(spans, dtype=float)


def _flattest(spans, width=4):
    if spans.size == 0:
        return 0.0
    if spans.size < width:
        return float(np.mean(spans))
    means = np.convolve(spans, np.ones(width) / width, mode="valid")
    return float(np.min(means))


def _range_change(starts, spans, size):
    if spans.size < 4:
        return 0.0
    first = spans[starts < size / 2.0]
    last = spans[starts >= size * 2.0 / 3.0]
    if first.size < 2 or last.size < 2:
        return 0.0
    return float(np.log((np.median(last) + 1.0) / (np.median(first) + 1.0)))


def _wave_spacing(x):
    # Same waves as in _bumps, but the time between them in minutes.
    longest = x.size / 60.0
    smooth = ndimage.uniform_filter1d(x, 21, mode="nearest")
    floor = ndimage.minimum_filter1d(smooth, 301, mode="nearest")
    floor = ndimage.uniform_filter1d(floor, 301, mode="nearest")
    height = smooth - floor
    scale = float(np.percentile(height, 95))
    if scale < 1e-3:
        return longest
    peaks, _ = find_peaks(height, height=0.4 * scale, prominence=0.35 * scale, distance=45)
    if peaks.size < 2:
        return longest
    return float(np.percentile(np.diff(peaks), 25)) / 60.0


def round_3(signal, fs):
    raw = _clean(signal)
    rate = max(int(round(fs)), 1)
    x = _blocks(raw, rate)
    good = _blocks(_measured(raw, rate).astype(float), rate) > 0.5
    gap_share = 1.0 - float(np.mean(good))
    if good.sum() < 120:
        good = np.ones(x.size, dtype=bool)

    base = _baseline(x)
    dev = ndimage.uniform_filter1d(x, 5, mode="nearest") - base
    events = _events(dev, good)
    dip = np.zeros(x.size, dtype=bool)
    for a, b in events:
        dip[a:b] = True

    calm = good & ~ndimage.binary_dilation(dip, iterations=5)
    if calm.sum() < 60:
        calm = good

    starts, spans = _range_track(x, calm)

    return {
        "oxygen_debt_end": _finite(_oxygen_debt(x, base)),  # Average depth of drops below the usual baseline with recent minutes weighted more, because acid builds up during drops and is partly cleared in the time that follows.
        "low_rate_share": _finite(_low_share(x, good)),  # Share of measured time with a heart rate below 100 beats per minute, because a truly slow heart delivers too little oxygen whatever the baseline was.
        "dip_width": _finite(_dip_width(events)),  # Usual length of a deceleration in seconds, because long decelerations starve the baby of oxygen more than short ones of the same depth.
        "after_dip_level": _finite(_after_dip(dev, good, events)),  # Heart rate relative to the baseline shortly after a deceleration, because an overshoot or an incomplete return suggests that the baby is struggling to compensate.
        "flattest_minutes_range": _finite(_flattest(spans)),  # Lowest average one-minute range over about four neighbouring calm minutes, because a flat stretch suggests a depressed nervous system even when typical variability looks normal.
        "calm_range_change": _finite(_range_change(starts, spans, x.size)),  # Log ratio of the calm one-minute range in the last third to that in the first half, because variability that fades or surges in the same baby suggests a worsening condition.
        "gap_share": _finite(gap_share),  # Share of the window filled by straight lines, because signal loss is common during deep decelerations and pushing and can hide the worst events.
        "short_wave_spacing": _finite(_wave_spacing(x)),  # Lower quartile of the minutes between upward waves, which in the contraction channel shows how tightly contractions cluster and how little time the baby has to recover.
    }
