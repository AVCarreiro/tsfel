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
