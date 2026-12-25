import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _clean(x):
    x = np.asarray(x, dtype=float).ravel()
    good = np.isfinite(x)
    if not good.any():
        return np.zeros(max(x.size, 1))
    if not good.all():
        idx = np.arange(x.size)
        x = np.interp(idx, idx[good], x[good])
    return x


def _finite(v):
    v = float(v)
    return v if np.isfinite(v) else 0.0


def _pieces(x, size):
    # Cut into equal pieces, one per row; leftovers at the end are dropped.
    size = int(max(2, size))
    n = x.size // size
    if n < 1:
        return x.reshape(1, -1)
    return x[:n * size].reshape(n, size)


def _band(x, fs, low, high):
    high = min(high, 0.45 * fs)
    if x.size < 64 or high <= low:
        return np.zeros_like(x)
    sos = sps.butter(2, [low, high], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x - np.median(x))


def _cycles(x, fs):
    # Peaks of heart beats or pedal strokes, with the local size evened out.
    narrow = _band(x, fs, 0.7, 3.5)
    power = ndimage.uniform_filter1d(narrow ** 2, int(max(3, 4 * fs)))
    local = np.sqrt(np.maximum(power, 0.0))
    top = np.max(local)
    if top <= 1e-9 * (1.0 + np.max(np.abs(x))):
        return np.zeros(0, dtype=int)
    even = narrow / (local + 0.01 * top)
    peaks, _ = sps.find_peaks(even, distance=max(1, int(0.27 * fs)),
                              prominence=0.7)
    return peaks


def _similarity(wave, peaks, fs):
    # Usual correlation between the shapes of neighbouring cycles.
    half = int(max(2, round(0.4 * fs)))
    p = peaks[(peaks >= half) & (peaks < wave.size - half)]
    if p.size < 4:
        return 0.0
    rows = wave[p[:, None] + np.arange(-half, half + 1)[None, :]]
    rows = rows - rows.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(rows ** 2, axis=1))
    den = norm[1:] * norm[:-1]
    ok = den > 1e-20
    if not ok.any():
        return 0.0
    num = np.sum(rows[1:] * rows[:-1], axis=1)
    return np.median(num[ok] / den[ok])


def _rise_share(wave, peaks):
    # Usual part of a cycle spent going from the lowest point to the next peak.
    if peaks.size < 4:
        return 0.5
    shares = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        low = a + int(np.argmin(wave[a:b + 1]))
        shares.append((b - low) / float(b - a))
    return np.median(shares)


def round_1(signal, fs):
    x = _clean(signal)
    fs = float(fs)
    tiny = 1e-9 * (1.0 + np.max(np.abs(x)))

    # Local activity: spread inside each 2-second piece.
    act = np.std(_pieces(x, round(2 * fs)), axis=1)
    calm, usual, busy = np.percentile(act, [10, 50, 90])
    soft = 0.01 * busy + tiny
    burst_contrast = np.log((busy + soft) / (calm + soft))

    third = max(1, act.size // 3)
    first, last = np.mean(act[:third]), np.mean(act[-third:])
    soft = 0.01 * np.mean(act) + tiny
    activity_trend = np.log((last + soft) / (first + soft))

    level = np.median(np.abs(x))
    relative_activity = np.log10(usual / (level + usual + tiny) + 1e-5)

    # Slow course: 1-second averages.
    slow = np.mean(_pieces(x, round(fs)), axis=1)
    path = np.sum(np.abs(np.diff(slow)))
    drift_directness = (slow[-1] - slow[0]) / (path + tiny)

    # Cycles: heart beats in the pulse wave, pedalling in the acceleration.
    peaks = _cycles(x, fs)
    cycle_rate, cycle_irregularity = 0.0, 1.0
    if peaks.size >= 4:
        gaps = np.diff(peaks) / fs
        mid = np.median(gaps)
        cycle_rate = 60.0 / max(mid, 1e-6)
        cycle_irregularity = np.median(np.abs(gaps - mid)) / max(mid, 1e-6)
    wave = _band(x, fs, 0.6, 8.0)
    cycle_similarity = _similarity(wave, peaks, fs)
    rise_share = _rise_share(wave, peaks)

    return {
        "burst_contrast": _finite(burst_contrast),  # Log ratio of the most active to the calmest 2-second pieces, which should be high when sprints alternate with rest and low in steady cycling.
        "activity_trend": _finite(activity_trend),  # Log ratio of activity in the last third to the first third, which should move away from zero when a sprint starts or stops inside the window.
        "relative_activity": _finite(relative_activity),  # Usual 2-second variation relative to the signal level on a log scale, which should be small for the wrist of a person sitting at a desk.
        "drift_directness": _finite(drift_directness),  # Net change divided by the whole path of the 1-second averages, which shows whether skin conductance or temperature moves steadily up or down as in exercise and sweating.
        "cycle_rate": _finite(cycle_rate),  # Usual number of cycles per minute, which reflects heart rate or pedalling rhythm and should be higher in exercise than at a desk.
        "cycle_irregularity": _finite(cycle_irregularity),  # Typical deviation of the time between cycles relative to its usual value, which should be low for even pedalling and higher for desk movements or a disturbed pulse.
        "cycle_similarity": _finite(cycle_similarity),  # Usual correlation between the shapes of neighbouring cycles, which should be high for a clean pulse at a desk and lower when arm movement disturbs it.
        "rise_share": _finite(rise_share),  # Usual share of a cycle spent rising to its peak, which describes the pulse shape that changes with blood vessel tension in stress and with a fast heart in exercise.
    }


def _rate_trend(peaks):
    # Log ratio of the cycle rate late in the window to the rate early on.
    if peaks.size < 10:
        return 0.0
    gaps = np.diff(peaks).astype(float)
    third = gaps.size // 3
    early = np.median(gaps[:third])
    late = np.median(gaps[-third:])
    return np.log(max(early, 1.0) / max(late, 1.0))


def _height_variation(wave, peaks, tiny):
    # Spread of the cycle heights relative to their usual height.
    if peaks.size < 5:
        return 1.0
    heights = np.array([wave[b] - np.min(wave[a:b + 1])
                        for a, b in zip(peaks[:-1], peaks[1:])])
    q1, mid, q3 = np.percentile(heights, [25, 50, 75])
    return min((q3 - q1) / (abs(mid) + tiny), 5.0)


def _alternate_gain(wave, peaks, fs):
    # Are cycles more like the next but one than like their neighbour?
    if peaks.size < 10:
        return 0.0
    skip = 0.5 * (_similarity(wave, peaks[::2], fs)
                  + _similarity(wave, peaks[1::2], fs))
    return skip - _similarity(wave, peaks, fs)


def _activity_step(x, fs, tiny):
    # Largest lasting change of log activity between two parts of the window.
    act = np.std(_pieces(x, round(fs)), axis=1)
    logs = np.log(act + 0.02 * np.max(act) + tiny)
    n = logs.size
    edge = 5
    if n < 2 * edge + 1:
        return 0.0
    k = np.arange(edge, n - edge + 1)
    total = np.cumsum(logs)
    before = total[k - 1] / k
    after = (total[-1] - total[k - 1]) / (n - k)
    jump = np.abs(after - before)
    weight = np.sqrt(k * (n - k)) / n
    return jump[np.argmax(jump * weight)]


def _still_share(x, fs, level, tiny):
    # Share of half-second pieces that hardly move compared with the level.
    parts = _pieces(x, round(0.5 * fs))
    spans = np.max(parts, axis=1) - np.min(parts, axis=1)
    return np.mean(spans <= 0.04 * level + tiny)


def round_2(signal, fs):
    x = _clean(signal)
    fs = float(fs)
    tiny = 1e-9 * (1.0 + np.max(np.abs(x)))
    level = np.median(np.abs(x))

    # Cycles: heart beats in the pulse wave, pedalling in the acceleration.
    peaks = _cycles(x, fs)
    wave = _band(x, fs, 0.6, 8.0)
    rate_trend = _rate_trend(peaks)
    height_variation = _height_variation(wave, peaks, tiny)
    alternate_gain = _alternate_gain(wave, peaks, fs)

    # Movement: sudden changes of effort and moments of stillness.
    activity_step = _activity_step(x, fs, tiny)
    still_share = _still_share(x, fs, level, tiny)

    # Slow waves: smoothed course without its straight trend.
    smooth = ndimage.gaussian_filter1d(x, 0.75 * fs)
    if smooth.size >= 3:
        waves = sps.detrend(smooth)
    else:
        waves = np.zeros_like(smooth)
    span = np.max(waves) - np.min(waves)
    needed = max(0.1 * span, 0.002 * level, tiny)
    tops, _ = sps.find_peaks(waves, prominence=needed)
    minutes = max(x.size / fs / 60.0, 1e-6)
    slow_wave_rate = tops.size / minutes

    # Speed of the fastest rises against the speed of the fastest falls.
    rise_fall_balance = 0.0
    step = int(max(1, round(0.5 * fs)))
    speed = np.sort(np.diff(waves[::step]))
    if speed.size >= 10:
        count = max(1, speed.size // 10)
        up = max(np.mean(speed[-count:]), 0.0)
        down = max(-np.mean(speed[:count]), 0.0)
        soft = 0.05 * (up + down) + tiny
        rise_fall_balance = np.log((up + soft) / (down + soft))

    # Size of the slow change between the start and the end.
    part = int(max(1, min(round(10 * fs), x.size // 2)))
    change = np.median(x[-part:]) - np.median(x[:part])
    relative_drift = change / (level + np.std(x) + tiny)

    return {
        "rate_trend": _finite(rate_trend),  # Log ratio of the cycle rate in the last third to the first third, which should leave zero when heart rate or pedalling speeds up in a sprint or slows down after it.
        "height_variation": _finite(height_variation),  # Spread of the cycle heights relative to their usual height, which should be low for even beats or strokes and high when changing effort or arm movement disturbs them.
        "alternate_gain": _finite(alternate_gain),  # How much more a cycle resembles the next but one than its neighbour, which should be positive when left and right pedal strokes alternate and near zero for heart beats.
        "activity_step": _finite(activity_step),  # Largest lasting jump of log activity at any split of the window, which should be high when a sprint starts or stops at any moment and low in steady cycling.
        "still_share": _finite(still_share),  # Share of half-second pieces that move less than four percent of the signal level, which should be high for a wrist resting at a desk and low on a bicycle.
        "slow_wave_rate": _finite(slow_wave_rate),  # Number of clear slow waves per minute after removing the trend, which counts skin conductance responses that become frequent under mental stress.
        "rise_fall_balance": _finite(rise_fall_balance),  # Log ratio of the fastest slow rises to the fastest slow falls, which should be positive for nervous skin conductance responses that rise quickly and recover slowly, unlike smooth sweating in exercise.
        "relative_drift": _finite(relative_drift),  # Change from the first to the last ten seconds relative to the signal level, which shows how strongly sweating builds up or the skin cools or warms during exercise compared with sitting.
    }


def _fine_times(x, peaks, fs):
    # Peak times in seconds, placed between samples with a parabola.
    p = peaks[(peaks >= 1) & (peaks < x.size - 1)]
    if p.size < 2:
        return np.zeros(0)
    narrow = _band(x, fs, 0.7, 3.5)
    left, mid, right = narrow[p - 1], narrow[p], narrow[p + 1]
    bend = left - 2.0 * mid + right
    ok = bend < 0
    safe = np.where(ok, bend, -1.0)
    shift = np.where(ok, 0.5 * (left - right) / safe, 0.0)
    return (p + np.clip(shift, -0.5, 0.5)) / fs


def _part_rates(times, seconds):
    # Cycle rate and unevenness in overlapping 10-second parts.
    rates, uneven = [], []
    if times.size < 6:
        return np.zeros(0), np.zeros(0)
    gaps = np.diff(times)
    centres = 0.5 * (times[1:] + times[:-1])
    for start in np.arange(0.0, max(seconds - 10.0, 0.0) + 0.1, 5.0):
        g = gaps[(centres >= start) & (centres < start + 10.0)]
        if g.size < 5:
            continue
        mid = max(np.median(g), 1e-3)
        rates.append(60.0 / mid)
        uneven.append(np.mean(np.abs(g - mid)) / mid)
    return np.array(rates), np.array(uneven)


def _usual_cycle(wave, peaks):
    # Median cycle from peak to peak on 41 phases, scaled from 0 to 1.
    if peaks.size < 5:
        return None
    phase = np.linspace(0.0, 1.0, 41)
    where = peaks[:-1, None] + np.diff(peaks)[:, None] * phase[None, :]
    rows = np.interp(where.ravel(), np.arange(wave.size), wave)
    rows = rows.reshape(where.shape)
    low = np.min(rows, axis=1, keepdims=True)
    height = np.max(rows, axis=1, keepdims=True) - low
    ok = height[:, 0] > 1e-12
    if np.sum(ok) < 4:
        return None
    shape = np.median((rows[ok] - low[ok]) / height[ok], axis=0)
    span = np.max(shape) - np.min(shape)
    if span <= 1e-9:
        return None
    return (shape - np.min(shape)) / span


def _longest_run(flags):
    # Length of the longest unbroken run of true values.
    edges = np.diff(np.concatenate(([0], flags.astype(int), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int(np.max(ends - starts)) if starts.size else 0


def round_3(signal, fs):
    x = _clean(signal)
    fs = float(fs)
    tiny = 1e-9 * (1.0 + np.max(np.abs(x)))
    level = np.median(np.abs(x))

    # Cycle rate, taken where the cycles are most believable.
    peaks = _cycles(x, fs)
    times = _fine_times(x, peaks, fs)
    rates, uneven = _part_rates(times, x.size / fs)
    steady_part_rate, rate_range, best_unevenness = 0.0, 0.0, 1.0
    if rates.size:
        best = int(np.argmin(uneven))
        steady_part_rate = rates[best]
        best_unevenness = uneven[best]
        high, low = np.percentile(rates, [90, 10])
        rate_range = np.log(max(high, 1.0) / max(low, 1.0))

    beat_jitter = 0.5
    if times.size >= 6:
        gaps = np.diff(times)
        beat_jitter = (np.median(np.abs(np.diff(gaps)))
                       / max(np.median(gaps), 1e-3))

    # Shape of the falling side of the usual cycle.
    fall_fullness = 0.0
    shape = _usual_cycle(_band(x, fs, 0.6, 8.0), peaks)
    if shape is not None:
        bottom = int(np.argmin(shape))
        if bottom >= 2:
            fall = shape[:bottom + 1]
            line = np.linspace(fall[0], fall[-1], fall.size)
            fall_fullness = np.mean(fall - line)

    # Longest unbroken effort, judged against the window's own strongest part.
    act = np.std(_pieces(x, round(fs)), axis=1)
    act = ndimage.median_filter(act, size=3, mode="nearest")
    strong = np.percentile(act, 95)
    longest_effort = 0.0
    if strong > tiny:
        longest_effort = _longest_run(act > 0.5 * strong) / float(act.size)

    # Slow course: size of the waves and bend of the whole curve.
    smooth = ndimage.gaussian_filter1d(x, 0.75 * fs)
    slow_wave_size, course_bend = -4.0, 0.0
    if smooth.size >= 9:
        waves = sps.detrend(smooth)
        span = np.max(waves) - np.min(waves)
        needed = max(0.1 * span, tiny)
        tops, info = sps.find_peaks(waves, prominence=needed)
        if tops.size:
            size = np.median(info["prominences"])
            slow_wave_size = np.log10(size / (level + tiny) + 1e-4)
        third = smooth.size // 3
        start = np.mean(smooth[:third])
        middle = np.mean(smooth[third:-third])
        end = np.mean(smooth[-third:])
        reach = np.max(smooth) - np.min(smooth)
        course_bend = (middle - 0.5 * (start + end)) / (reach + tiny)

    return {
        "steady_part_rate": _finite(steady_part_rate),  # Cycles per minute in the 10-second part with the most even cycles, which should give a truer heart rate or pedalling rate than the whole window because disturbed parts are ignored.
        "best_unevenness": _finite(best_unevenness),  # Relative deviation of the cycle times in the most even 10-second part, which should be low if there is any stretch of regular pedalling or clean pulse and stay high for random desk movements.
        "rate_range": _finite(rate_range),  # Log ratio of the high to the low cycle rate among 10-second parts, which should be large when sprints and recovery change the rate in either direction and small in steady cycling.
        "beat_jitter": _finite(beat_jitter),  # Usual change from one cycle time to the next relative to the cycle time with peaks placed between samples, which should be larger for the naturally varying heart at a desk than for the very regular heart or legs in exercise.
        "fall_fullness": _finite(fall_fullness),  # How far the falling side of the usual cycle lies above a straight line, which reflects the second bump of the pulse that changes with vessel tension in stress and widened vessels in exercise.
        "longest_effort": _finite(longest_effort),  # Longest unbroken share of the window with at least half of its strongest activity, which should be long in steady cycling, medium for a sprint and short for brief hand movements at a desk.
        "slow_wave_size": _finite(slow_wave_size),  # Log of the usual height of slow waves relative to the signal level, which should separate clear skin conductance responses under stress or hard effort from the smooth course of steady exercise.
        "course_bend": _finite(course_bend),  # How far the middle of the window lies above the average of its start and end relative to the full range, which should leave zero when sweating or skin temperature turns around after a sprint instead of drifting steadily.
    }
