import numpy as np
from scipy import ndimage
from scipy import signal as sps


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


def _variability_shift(x, calm):
    mid = x.size // 2
    early = _minute_range(x[:mid], calm[:mid])
    late = _minute_range(x[mid:], calm[mid:])
    if early <= 1e-6 or late <= 1e-6:
        return 0.0
    return (late - early) / (late + early)


def _baseline_shift(base):
    quarter = max(base.size // 4, 1)
    return float(np.median(base[-quarter:]) - np.median(base[:quarter]))


def _longest_rest(dip):
    starts, ends = _runs(~dip)
    return float(np.max(ends - starts) / dip.size) if starts.size else 0.0


def _dip_roughness(x, dip, calm, good):
    # Second differences ignore the steady slope of a deceleration.
    if x.size < 3:
        return 0.0
    rough = np.zeros(x.size)
    rough[1:-1] = np.abs(np.diff(x, 2))
    solid = ndimage.binary_erosion(good, iterations=1)
    inside = rough[solid & dip]
    outside = rough[solid & calm & ~dip]
    if inside.size < 15 or outside.size < 30:
        return 0.0
    return float(np.log((inside.mean() + 0.1) / (outside.mean() + 0.1)))


def _level_after_dips(dev, events, dip, good):
    levels = []
    for _, b in events:
        part = slice(b + 5, b + 45)
        usable = good[part] & ~dip[part]
        if usable.sum() >= 15:
            levels.append(float(np.median(dev[part][usable])))
    return float(np.median(levels)) if levels else 0.0


def _bumps(x):
    # Contraction-like waves, sized relative to the window's own range.
    step = 4
    coarse = _blocks(x, step)
    if coarse.size < 30:
        return 0.0, 0.0
    smooth = ndimage.gaussian_filter1d(coarse, 2.5, mode="nearest")
    floor = ndimage.percentile_filter(smooth, 10, size=75, mode="nearest")
    wave = smooth - ndimage.uniform_filter1d(floor, 25, mode="nearest")
    low, high = np.percentile(wave, [5, 95])
    if high - low < 1e-6:
        return 0.0, 0.0
    peaks, _ = sps.find_peaks(wave, prominence=0.3 * (high - low), distance=15)
    if peaks.size == 0:
        return 0.0, 0.0
    widths = sps.peak_widths(wave, peaks, rel_height=0.5)[0] * step
    rate = peaks.size * 600.0 / (coarse.size * step)
    return float(rate), float(np.median(widths))


def round_2(signal, fs):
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

    bump_rate, bump_width = _bumps(x)

    return {
        "gap_share": _finite(gap_share),  # Share of the window that is a filled gap or a dead sensor, because signal loss is common in late, difficult labour and also tells the model how far to trust the other numbers.
        "calm_range_shift": _finite(_variability_shift(x, calm)),  # Relative change of the usual one minute range outside decelerations from the first to the second half, because variability that fades compared with the baby's own start suggests developing acidosis.
        "baseline_shift": _finite(_baseline_shift(base)),  # Baseline level in the last quarter minus that in the first quarter, because a rising or collapsing baseline can show that the baby is using up its reserves.
        "longest_rest": _finite(_longest_rest(dip)),  # Longest stretch without a deceleration as a share of the window, because a baby needs undisturbed time to restore its oxygen between contractions.
        "dip_roughness": _finite(_dip_roughness(x, dip, calm, good)),  # Log ratio of the fast beat rate fluctuation inside decelerations to that outside them, because smooth decelerations without variability are more worrying than lively ones.
        "level_after_dips": _finite(_level_after_dips(dev, events, dip, good)),  # Usual level relative to the baseline just after a deceleration, because an overshoot or an incomplete return suggests a stressed baby.
        "bump_rate": _finite(bump_rate),  # Number of clear slow waves per 10 minutes, which in the contraction channel counts contractions, because very frequent ones leave little time for oxygen supply.
        "bump_width": _finite(bump_width),  # Usual duration in seconds of these waves at half height, because long contractions interrupt the blood flow to the placenta for longer.
    }


def _end_drop(x, good, level, seconds=300):
    part = x[-seconds:]
    usable = good[-seconds:]
    if usable.sum() >= 60:
        part = part[usable]
    return float(level - np.mean(part))


def _worst_stretch(x, good, level, seconds=180):
    # Lowest mean over any 3 minutes with at least half of it measured.
    if x.size < seconds:
        return 0.0
    total = np.concatenate(([0.0], np.cumsum(np.where(good, x, 0.0))))
    count = np.concatenate(([0.0], np.cumsum(good.astype(float))))
    sums = total[seconds:] - total[:-seconds]
    counts = count[seconds:] - count[:-seconds]
    enough = counts >= seconds / 2.0
    if not enough.any():
        return 0.0
    return float(level - np.min(sums[enough] / counts[enough]))


def _fall_speed(dev, events):
    speeds = []
    for a, b in events:
        if a == 0:
            continue
        nadir = a + int(np.argmin(dev[a:b]))
        speeds.append((-dev[nadir] - 5.0) / (nadir - a + 1.0))
    return float(np.median(speeds)) if speeds else 0.0


def _after_mask(events, dip):
    after = np.zeros(dip.size, dtype=bool)
    for _, b in events:
        after[b + 5:b + 45] = True
    return after & ~dip


def _slow_fast_ratio(x, calm, lag=8):
    # Changes over 32 s against changes over 4 s, only across unbroken calm data.
    means = _blocks(x, 4)
    if means.size <= lag:
        return 0.0
    usable = _blocks(calm.astype(float), 4) > 0.99
    count = np.concatenate(([0], np.cumsum(usable.astype(int))))
    whole = (count[lag + 1:] - count[:-lag - 1]) == lag + 1
    slow = np.abs(means[lag:] - means[:-lag])[whole]
    if slow.size < 10:
        return 0.0
    fast = _short_steps(x, calm)
    return float(np.log((slow.mean() + 0.1) / (fast + 0.1)))


def _range_contrast(x, calm):
    # Liveliest against quietest minutes, with half-overlapping minutes.
    spans = []
    for a in range(0, max(x.size - 59, 1), 30):
        part = x[a:a + 60][calm[a:a + 60]]
        if part.size >= 30:
            low, high = np.percentile(part, [5, 95])
            spans.append(high - low)
    if len(spans) < 4:
        return 0.0
    quiet, lively = np.percentile(spans, [10, 90])
    return float(np.log((lively + 0.5) / (quiet + 0.5)))


def _wave_duty(x):
    coarse = _blocks(x, 4)
    if coarse.size < 30:
        return 0.0
    smooth = ndimage.gaussian_filter1d(coarse, 2.5, mode="nearest")
    floor = ndimage.percentile_filter(smooth, 10, size=75, mode="nearest")
    wave = smooth - ndimage.uniform_filter1d(floor, 25, mode="nearest")
    low, high = np.percentile(wave, [5, 95])
    if high - low < 1e-6:
        return 0.0
    return float(np.mean(wave > low + 0.4 * (high - low)))


def round_3(signal, fs):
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
    calm = good & ~ndimage.binary_dilation(dip, iterations=5)
    if calm.sum() < 60:
        calm = good

    level = float(np.median(base[calm])) if calm.any() else float(np.median(base))
    falls = _fall_capacity(x, good)
    rises = _fall_capacity(-x, good)

    return {
        "end_drop": _finite(_end_drop(x, good, level)),  # How far the mean of the last five minutes lies below the window's own usual baseline, because a low heart rate near the end of the recording leaves the least time to recover before birth.
        "worst_stretch": _finite(_worst_stretch(x, good, level)),  # How far the lowest three minute mean lies below the usual baseline, because one long slowing can cause acidosis even when the average deceleration burden is modest.
        "dip_fall_speed": _finite(_fall_speed(dev, events)),  # Usual speed in beats per minute per second from the start of a deceleration to its lowest point, because abrupt falls suggest cord compression while gradual ones suggest a lack of oxygen from the placenta.
        "after_dip_roughness": _finite(_dip_roughness(x, _after_mask(events, dip), calm, good)),  # Log ratio of the fast fluctuation just after decelerations to that in the other calm parts, because a baby that loses variability after each deceleration is recovering poorly.
        "calm_slow_fast_ratio": _finite(_slow_fast_ratio(x, calm)),  # Log ratio of heart rate changes over 32 seconds to changes over 4 seconds outside decelerations, because acidosis alters the balance between slow and fast nervous control.
        "calm_range_contrast": _finite(_range_contrast(x, calm)),  # Log ratio of the range in the liveliest minutes to that in the quietest minutes, because a healthy baby alternates between quiet and active periods while a depressed one stays uniform.
        "fall_rise_balance": _finite(np.log((falls + 0.1) / (rises + 0.1))),  # Log ratio of the average size of falls to that of rises over 5 seconds, because falls that are steeper than the recoveries show a reflex slowing that the baby reverses only slowly.
        "wave_duty": _finite(_wave_duty(x)),  # Share of time spent high up in slow waves, which in the contraction channel is the time under contraction, because the placenta receives less blood during that time.
    }
