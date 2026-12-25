import math
import numpy as np
from scipy import signal as sps


def _finite(value, default=0.0):
    value = float(value)
    return value if math.isfinite(value) else float(default)


def _filter(x, fs, cut, kind):
    nyq = 0.5 * fs
    edges = np.clip(np.atleast_1d(np.asarray(cut, dtype=float)) / nyq, 1e-4, 0.98)
    if x.size < 30 or np.any(np.diff(edges) <= 0):
        return x - np.mean(x) if kind == "bandpass" else x.copy()
    wn = edges if edges.size > 1 else edges[0]
    sos = sps.butter(2, wn, btype=kind, output="sos")
    return sps.sosfiltfilt(sos, x)


def _msd(x, fs, seconds):
    out = []
    for sec in seconds:
        lag = int(max(1, min(round(sec * fs), x.size - 1)))
        d = x[lag:] - x[:-lag]
        out.append(np.mean(d * d))
    return np.asarray(out)


def _loglog_slope(seconds, values):
    lx = np.log(np.asarray(seconds))
    ly = np.log(np.asarray(values) + 1e-10)
    lx = lx - lx.mean()
    return float(np.sum(lx * (ly - ly.mean())) / (np.sum(lx * lx) + 1e-12))


def _turning_points(x, threshold):
    # Zigzag: a turn counts only after the sway has come back by the threshold.
    values = x.tolist()
    hi = lo = values[0]
    hi_i = lo_i = 0
    direction = 0
    turns = []
    for i, v in enumerate(values):
        if v > hi:
            hi, hi_i = v, i
        if v < lo:
            lo, lo_i = v, i
        if direction >= 0 and hi - v > threshold:
            turns.append(hi_i)
            direction = -1
            lo, lo_i = v, i
            hi, hi_i = v, i
        elif direction <= 0 and v - lo > threshold:
            turns.append(lo_i)
            direction = 1
            hi, hi_i = v, i
            lo, lo_i = v, i
    return np.asarray(turns, dtype=int)


def _return_strength(x, fs):
    past = int(max(2, round(3.0 * fs)))
    ahead = int(max(1, round(0.5 * fs)))
    if x.size < past + ahead + 10:
        return 0.0
    c = np.concatenate(([0.0], np.cumsum(x)))
    now = np.arange(past - 1, x.size - ahead)
    offset = x[now] - (c[now + 1] - c[now + 1 - past]) / past
    move = x[now + ahead] - x[now]
    offset = offset - offset.mean()
    move = move - move.mean()
    power = np.sum(offset * offset)
    if power < 1e-10:
        return 0.0
    return float(-np.sum(offset * move) / power)


def round_1(signal, fs):
    names = ("short_sway_slope", "long_sway_slope", "log_half_second_drift",
             "fast_to_slow_speed", "swing_duration", "swing_size_spread",
             "active_to_calm_speed", "return_strength")
    x = np.asarray(signal, dtype=float).ravel()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs) if fs and fs > 0 else 50.0
    if x.size < 50 or np.ptp(x) < 1e-9:
        flat = dict.fromkeys(names, 0.0)
        flat["log_half_second_drift"] = -10.0
        return flat

    x = x - np.median(x)
    smooth = _filter(x, fs, 6.0, "lowpass")
    total = x.size / fs

    short_t = np.array([0.1, 0.16, 0.24, 0.36, 0.5])
    long_t = np.array([0.08, 0.12, 0.17, 0.23, 0.3]) * total
    short_slope = _loglog_slope(short_t, _msd(smooth, fs, short_t))
    long_slope = _loglog_slope(long_t, _msd(smooth, fs, long_t))
    drift = 0.5 * math.log(float(_msd(smooth, fs, [0.5])[0]) + 1e-8)

    fast_v = np.diff(_filter(x, fs, [1.5, 6.0], "bandpass")) * fs
    slow_v = np.diff(_filter(x, fs, 0.5, "lowpass")) * fs
    fast_rms = math.sqrt(float(np.mean(fast_v ** 2)))
    slow_rms = math.sqrt(float(np.mean(slow_v ** 2)))
    fast_slow = math.log((fast_rms + 1e-4) / (slow_rms + 1e-4))

    # The swing threshold follows the usual size of one-second movements.
    lag = int(max(1, min(round(fs), x.size - 1)))
    threshold = 0.5 * float(np.median(np.abs(smooth[lag:] - smooth[:-lag])))
    turns = _turning_points(smooth, max(threshold, 1e-6))
    if turns.size >= 3:
        duration = float(np.median(np.diff(turns))) / fs
        sizes = np.abs(np.diff(smooth[turns]))
        q25, q50, q75 = np.percentile(sizes, [25, 50, 75])
        spread = float((q75 - q25) / (q50 + 1e-6))
    else:
        duration = total
        spread = 0.0

    speed = np.abs(np.diff(smooth)) * fs
    block = int(max(1, round(2.0 * fs)))
    count = speed.size // block
    if count >= 3:
        blocks = speed[:count * block].reshape(count, block).mean(axis=1)
        low, high = np.percentile(blocks, [15, 85])
        active_calm = math.log((high + 1e-4) / (low + 1e-4))
    else:
        active_calm = 0.0

    return {
        "short_sway_slope": _finite(short_slope),
        # Growth rate of the squared displacement over 0.1 to 0.5 s, which shows how long the sway drifts on before it is corrected and tends to rise with age.
        "long_sway_slope": _finite(long_slope),
        # Growth rate of the squared displacement over about 2.4 to 9 s, which is low when balance is held around one point and high when the person wanders.
        "log_half_second_drift": _finite(drift, -10.0),
        # Logarithm of the typical distance in cm moved within half a second, which is often larger in older adults because their sway is faster.
        "fast_to_slow_speed": _finite(fast_slow),
        # Log ratio of the sway speed at 1.5 to 6 Hz to the speed below 0.5 Hz, which rises when stiff ankles and muscle activity add quick corrections.
        "swing_duration": _finite(duration),
        # Usual time in seconds between two clear changes of sway direction, which reflects how quickly the person reacts to a loss of balance.
        "swing_size_spread": _finite(spread),
        # Spread of the swing sizes relative to the usual swing, which is high when small sways are mixed with occasional large corrections.
        "active_to_calm_speed": _finite(active_calm),
        # Log ratio of the sway speed in the most active 2 s blocks to that in the calmest ones, which shows whether balance control is steady or comes in bursts.
        "return_strength": _finite(_return_strength(smooth, fs)),
        # Share of the offset from the last 3 s average that is undone in the next half second, which measures how firmly the body is pulled back to its balance point.
    }


def _block_rms(v, size):
    count = v.size // size
    if count < 1:
        return np.array([math.sqrt(float(np.mean(v * v)))])
    parts = v[:count * size].reshape(count, size)
    return np.sqrt(np.mean(parts * parts, axis=1))


def _band_speed(x, fs, cut, kind):
    return np.diff(_filter(x, fs, cut, kind)) * fs


def _log_ratio(a, b):
    return math.log((float(a) + 1e-4) / (float(b) + 1e-4))


def _crossover_time(x, fs):
    # First lag at which the squared displacement grows more slowly than for a random walk.
    longest = min(6.0, 0.25 * x.size / fs)
    if longest <= 0.2:
        return longest
    lags = np.unique(np.round(np.geomspace(0.1, longest, 18) * fs).astype(int))
    lags = lags[lags >= 1]
    if lags.size < 4:
        return longest
    times = lags / fs
    log_t = np.log(times)
    log_d = np.log(_msd(x, fs, times) + 1e-10)
    slopes = np.diff(log_d) / np.diff(log_t)
    mids = 0.5 * (log_t[1:] + log_t[:-1])
    below = np.flatnonzero(slopes < 1.0)
    if below.size == 0:
        return longest
    k = int(below[0])
    if k == 0:
        return float(math.exp(mids[0]))
    part = (slopes[k - 1] - 1.0) / (slopes[k - 1] - slopes[k] + 1e-12)
    return float(math.exp(mids[k - 1] + part * (mids[k] - mids[k - 1])))


def _far_near_return(x, fs):
    past = int(max(2, round(3.0 * fs)))
    ahead = int(max(1, round(0.5 * fs)))
    if x.size < past + ahead + 20:
        return 0.0
    c = np.concatenate(([0.0], np.cumsum(x)))
    now = np.arange(past - 1, x.size - ahead)
    offset = x[now] - (c[now + 1] - c[now + 1 - past]) / past
    move = x[now + ahead] - x[now]
    far = np.abs(offset) > np.median(np.abs(offset))
    gains = []
    for mask in (far, ~far):
        power = float(np.sum(offset[mask] ** 2))
        if power < 1e-8:
            return 0.0
        gains.append(-float(np.sum(offset[mask] * move[mask])) / power)
    return float(np.clip(gains[0] - gains[1], -5.0, 5.0))


def round_2(signal, fs):
    names = ("log_calm_fast_speed", "tremor_to_correction_speed",
             "correction_to_drift_speed", "fast_slow_coupling",
             "crossover_time", "speed_bursts_per_second",
             "swing_peak_speed_ratio", "far_to_near_return")
    x = np.asarray(signal, dtype=float).ravel()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs) if fs and fs > 0 else 50.0
    if x.size < 50 or np.ptp(x) < 1e-9:
        flat = dict.fromkeys(names, 0.0)
        flat["log_calm_fast_speed"] = -10.0
        return flat

    x = x - np.median(x)
    smooth = _filter(x, fs, 6.0, "lowpass")
    second = int(max(2, round(fs)))

    fast_v = _band_speed(x, fs, [2.0, 8.0], "bandpass")
    calm_fast = math.log(float(np.percentile(_block_rms(fast_v, second), 20)) + 1e-5)

    # Medians over one-second blocks keep single large sways from ruling the ratios.
    tremor = np.median(_block_rms(_band_speed(x, fs, [3.5, 8.0], "bandpass"), second))
    correction = np.median(_block_rms(_band_speed(x, fs, [1.0, 3.0], "bandpass"), second))
    middle = np.median(_block_rms(_band_speed(x, fs, [0.5, 1.5], "bandpass"), second))
    drift = np.median(_block_rms(_band_speed(x, fs, 0.4, "lowpass"), second))

    slow_blocks = np.log(_block_rms(_band_speed(x, fs, 1.0, "lowpass"), second) + 1e-4)
    fast_blocks = np.log(_block_rms(fast_v, second) + 1e-4)
    coupling = 0.0
    if slow_blocks.size >= 5:
        a = slow_blocks - slow_blocks.mean()
        b = fast_blocks - fast_blocks.mean()
        scale = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
        if scale > 1e-9:
            coupling = float(np.sum(a * b)) / scale

    speed = np.abs(np.diff(smooth)) * fs
    usual_speed = float(np.median(speed))
    bursts = 0.0
    if usual_speed > 1e-8:
        peaks, _ = sps.find_peaks(speed, prominence=0.3 * usual_speed)
        bursts = peaks.size * fs / speed.size

    # Same swing definition as in round 1: the threshold follows the person's own sway.
    lag = int(max(1, min(round(fs), x.size - 1)))
    threshold = 0.5 * float(np.median(np.abs(smooth[lag:] - smooth[:-lag])))
    turns = _turning_points(smooth, max(threshold, 1e-6))
    ratios = []
    for start, stop in zip(turns[:-1], turns[1:]):
        size = abs(float(smooth[stop] - smooth[start]))
        if stop - start >= 3 and size > 1e-6:
            mean_speed = size * fs / float(stop - start)
            ratios.append(float(np.max(speed[start:stop])) / mean_speed)
    peak_ratio = float(np.median(ratios)) if len(ratios) >= 2 else 0.0

    return {
        "log_calm_fast_speed": _finite(calm_fast, -10.0),
        # Logarithm of the 2 to 8 Hz sway speed in the calmest seconds, which shows the background muscle activity of older adults without the effect of large sways.
        "tremor_to_correction_speed": _finite(_log_ratio(tremor, correction)),
        # Log ratio of the usual speed at 3.5 to 8 Hz to that at 1 to 3 Hz, which separates stiff, trembling muscles from ordinary balance corrections.
        "correction_to_drift_speed": _finite(_log_ratio(middle, drift)),
        # Log ratio of the usual speed at 0.5 to 1.5 Hz to that below 0.4 Hz, which shows whether balance relies on active corrections or on slow wandering.
        "fast_slow_coupling": _finite(coupling),
        # Correlation over the seconds between slow and fast sway speed, which is high when quick corrections come only with large sways and low when stiffness is constant.
        "crossover_time": _finite(_crossover_time(smooth, fs)),
        # Time in seconds after which the sway stops drifting on and starts to be corrected, which tends to be later when ageing slows the feedback.
        "speed_bursts_per_second": _finite(bursts),
        # Number of clear speed peaks per second, which counts the separate small pushes that are used to keep balance and may change with age.
        "swing_peak_speed_ratio": _finite(peak_ratio),
        # Usual ratio of the peak speed to the mean speed within a swing, which is low for one smooth movement and high for abrupt or hesitant ones.
        "far_to_near_return": _finite(_far_near_return(smooth, fs)),
        # Pull back to the recent average when far from it minus the pull when near it, which shows whether the person corrects only after a large deviation.
    }


def _band_level(freqs, power, low, high):
    # Mean log power in a band, which one strong frequency cannot dominate.
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.log(power[mask] + 1e-12)))


def _push_hold_time(v, fs):
    # Time until the velocity keeps only 30 percent of its similarity to itself.
    v = v - v.mean()
    longest = int(min(round(2.0 * fs), v.size // 3))
    power = float(np.mean(v * v))
    if power < 1e-12 or longest < 2:
        return 0.0
    previous = 1.0
    for lag in range(1, longest + 1):
        current = float(np.mean(v[lag:] * v[:-lag])) / power
        if current < 0.3:
            part = (previous - 0.3) / (previous - current + 1e-12)
            return (lag - 1 + part) / fs
        previous = current
    return longest / fs


def _away_return_ratio(x, v, fs):
    # Compares the speed away from the local centre with the speed back to it.
    size = int(max(3, round(4.0 * fs)))
    size = min(size, x.size)
    kernel = np.ones(size)
    weight = np.convolve(np.ones(x.size), kernel, mode="same")
    centre = np.convolve(x, kernel, mode="same") / np.maximum(weight, 1.0)
    offset = (x - centre)[:-1]
    far = np.abs(offset) > np.median(np.abs(offset))
    outward = v * np.sign(offset)
    away = outward[far & (outward > 0)]
    back = -outward[far & (outward < 0)]
    if away.size < 10 or back.size < 10:
        return 0.0
    return _log_ratio(np.mean(away), np.mean(back))


def _base_shift(x, fs):
    # Steps between the centres of 3 s blocks, relative to the sway inside them.
    size = int(max(2, round(3.0 * fs)))
    count = x.size // size
    if count < 3:
        return 0.0
    parts = x[:count * size].reshape(count, size)
    steps = np.abs(np.diff(np.median(parts, axis=1)))
    inside = np.median(np.std(parts, axis=1))
    return _log_ratio(np.mean(steps), inside)


def round_3(signal, fs):
    names = ("calm_movement_pace", "active_to_calm_pace",
             "breathing_band_hump", "one_hertz_hump", "fast_band_fall",
             "push_hold_time", "away_to_return_speed", "base_shift_to_sway")
    x = np.asarray(signal, dtype=float).ravel()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs) if fs and fs > 0 else 50.0
    if x.size < 50 or np.ptp(x) < 1e-9:
        return dict.fromkeys(names, 0.0)

    x = x - np.median(x)
    smooth = _filter(x, fs, 6.0, "lowpass")
    v = np.diff(smooth) * fs
    a = np.diff(v) * fs

    # Pace is acceleration divided by speed, so the size of the sway cancels out.
    size = int(max(2, round(2.0 * fs)))
    speed_blocks = _block_rms(v[:-1], size)
    acc_blocks = _block_rms(a, size)
    pace = np.log((acc_blocks + 1e-3) / (speed_blocks + 1e-4))
    order = np.argsort(speed_blocks)
    third = max(1, order.size // 3)
    calm_pace = float(np.mean(pace[order[:third]]))
    active_pace = float(np.mean(pace[order[-third:]]))

    # The velocity spectrum is flatter than that of the position, so bands compare well.
    raw_v = np.diff(x) * fs
    raw_v = raw_v - raw_v.mean()
    power = np.abs(np.fft.rfft(raw_v * np.hanning(raw_v.size))) ** 2 / raw_v.size
    freqs = np.fft.rfftfreq(raw_v.size, 1.0 / fs)
    breathing = _band_level(freqs, power, 0.2, 0.4) - 0.5 * (
        _band_level(freqs, power, 0.08, 0.2) + _band_level(freqs, power, 0.4, 0.65))
    one_hertz = _band_level(freqs, power, 0.8, 1.6) - 0.5 * (
        _band_level(freqs, power, 0.35, 0.7) + _band_level(freqs, power, 1.8, 3.0))
    fall = _band_level(freqs, power, 5.5, 9.0) - _band_level(freqs, power, 2.5, 4.5)

    return {
        "calm_movement_pace": _finite(calm_pace),
        # Log ratio of acceleration to speed in the calmest third of the 2 s blocks, which shows how quick the small background corrections are whatever the size of the sway.
        "active_to_calm_pace": _finite(active_pace - calm_pace),
        # Pace in the most active blocks minus the pace in the calmest ones, which shows whether large sways are smooth or are also broken up by quick corrections.
        "breathing_band_hump": _finite(breathing),
        # Log power of the sway velocity at 0.2 to 0.4 Hz above its neighbouring bands, which rises when breathing moves the body and is compensated less well with age.
        "one_hertz_hump": _finite(one_hertz),
        # Log power of the sway velocity at 0.8 to 1.6 Hz above its neighbouring bands, which shows the active ankle and hip corrections that may grow with age.
        "fast_band_fall": _finite(fall),
        # Log power of the sway velocity at 5.5 to 9 Hz minus that at 2.5 to 4.5 Hz, which shows whether the fast activity is tremor-like or fades quickly.
        "push_hold_time": _finite(_push_hold_time(v, fs)),
        # Time in seconds for which a movement keeps its speed and direction, which is shorter when stiff muscles break the sway into many small pushes.
        "away_to_return_speed": _finite(_away_return_ratio(smooth, v, fs)),
        # Log ratio of the speed away from the local centre to the speed back to it when far from it, which shows whether recovery is brisk or slow compared with the fall.
        "base_shift_to_sway": _finite(_base_shift(smooth, fs)),
        # Log ratio of the usual shift of the resting point between 3 s blocks to the sway inside a block, which separates free wandering from holding one position.
    }
