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


def _rhythm_track(x, fs):
    # Main rhythm (cycles per minute) and its share of power in 10-second windows.
    size = int(min(x.size, max(8, round(10 * fs))))
    step = max(1, size // 2)
    narrow = _band(x, fs, 0.7, 3.5)
    if x.size < 64 or np.max(np.abs(narrow)) <= 1e-9 * (1.0 + np.max(np.abs(x))):
        return np.zeros(1), np.zeros(1)
    starts = np.arange(0, x.size - size + 1, step)
    rows = narrow[starts[:, None] + np.arange(size)[None, :]]
    rows = (rows - rows.mean(axis=1, keepdims=True)) * np.hanning(size)[None, :]
    nfft = int(max(size, round(32 * fs)))
    freq = np.fft.rfftfreq(nfft, 1.0 / fs)
    keep = (freq >= 0.7) & (freq <= 3.5)
    if not keep.any():
        return np.zeros(1), np.zeros(1)
    freq = freq[keep]
    power = np.abs(np.fft.rfft(rows, nfft, axis=1))[:, keep] ** 2
    main = freq[np.argmax(power, axis=1)]
    near = np.abs(freq[None, :] - main[:, None]) <= 0.2
    total = np.sum(power, axis=1)
    share = np.sum(power * near, axis=1) / np.maximum(total, 1e-30)
    return 60.0 * main, share


def _largest_step(values):
    # Difference of means at the split that best divides the values in two.
    n = values.size
    if n < 6:
        return 0.0
    best_gain, best_jump = -1.0, 0.0
    for k in range(3, n - 2):
        jump = abs(np.mean(values[k:]) - np.mean(values[:k]))
        gain = k * (n - k) * jump ** 2
        if gain > best_gain:
            best_gain, best_jump = gain, jump
    return best_jump


def _height_spread(wave, peaks, tiny):
    # Interquartile range of the cycle heights relative to the usual height.
    if peaks.size < 5:
        return 0.0
    heights = np.array([wave[a] - np.min(wave[a:b + 1])
                        for a, b in zip(peaks[:-1], peaks[1:])])
    q1, mid, q3 = np.percentile(heights, [25, 50, 75])
    return (q3 - q1) / (abs(mid) + tiny)


def round_2(signal, fs):
    x = _clean(signal)
    fs = float(fs)
    tiny = 1e-9 * (1.0 + np.max(np.abs(x)))

    # Course of the heart rate or pedalling rhythm through the window.
    rate, share = _rhythm_track(x, fs)
    third = max(1, rate.size // 3)
    rate_trend = np.log((np.median(rate[-third:]) + 1.0)
                        / (np.median(rate[:third]) + 1.0))
    low, mid, high = np.percentile(rate, [20, 50, 80])
    rate_wander = (high - low) / (mid + 1.0)
    top_rate = np.percentile(rate, 90)
    weakest_rhythm = np.percentile(share, 20)

    # Sudden change between a calm and an active part.
    act = np.std(_pieces(x, round(2 * fs)), axis=1)
    soft = 0.01 * np.max(act) + tiny
    activity_step = _largest_step(np.log(act + soft))

    # Evenness of the single beats or strokes.
    wave = _band(x, fs, 0.6, 8.0)
    height_variation = min(_height_spread(wave, _cycles(x, fs), tiny), 10.0)

    # Slow course: 1-second averages.
    slow = np.mean(_pieces(x, round(fs)), axis=1)
    p5, p50, p95 = np.percentile(slow, [5, 50, 95])
    slow_range = p95 - p5
    slow_change = np.log10(slow_range / (abs(p50) + slow_range + tiny) + 1e-5)
    slow_bend = 0.0
    if slow.size >= 6 and slow_range > tiny:
        part = slow.size // 3
        ends = 0.5 * (np.mean(slow[:part]) + np.mean(slow[-part:]))
        slow_bend = (np.mean(slow[part:-part]) - ends) / slow_range

    return {
        "rate_trend": _finite(rate_trend),  # Log ratio of the main rhythm at the end to that at the start, which should leave zero when the heart speeds up in a sprint or recovers after it but stay near zero in steady cycling.
        "rate_wander": _finite(rate_wander),  # Spread of the main rhythm over 10-second windows relative to its usual value, which should be small for a steady effort and larger when sprints and rest alternate.
        "top_rate": _finite(top_rate),  # Nearly the highest rhythm per minute reached in any 10-second window, which catches the short peak of heart rate or cadence in a sprint that the usual rate hides.
        "weakest_rhythm": _finite(weakest_rhythm),  # Share of rhythmic power at the main rhythm in the least regular windows, which should be high for even pedalling or a clean desk pulse and fall when a sprint disturbs part of the window.
        "activity_step": _finite(activity_step),  # Size of the log activity jump at the best single split of the window, which should be large when a sprint starts or stops at any moment and small in steady cycling.
        "height_variation": _finite(height_variation),  # Spread of the cycle heights relative to the usual height, which should be low for steady pedalling and higher when effort or arm movement changes the strokes and pulse beats.
        "slow_change": _finite(slow_change),  # Range of the 1-second averages relative to the signal level on a log scale, which shows how strongly sweating, skin temperature or arm posture shifts within a minute regardless of the person's own level.
        "slow_bend": _finite(slow_bend),  # Height of the middle third above the two ends relative to the slow range, which shows a rise that turns around as after a sprint instead of the straight drift of steady cycling.
    }
