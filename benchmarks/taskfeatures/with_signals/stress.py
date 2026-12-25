import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _band(x, fs, low, high):
    high = min(high, 0.45 * fs)
    sos = sps.butter(2, [low, high], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def _second_blocks(x, fs):
    n = max(2, int(round(fs)))
    k = len(x) // n
    return x[:k * n].reshape(k, n)


def _segment_rhythm(seg, fs):
    # Height and lag of the first strong autocorrelation peak at heart-beat lags
    seg = seg - np.mean(seg)
    n = len(seg)
    energy = float(np.dot(seg, seg)) / n
    if energy < 1e-12:
        return 0.0, 0.0
    ac = np.correlate(seg, seg, mode="full")[n - 1:]
    ac = ac / (n - np.arange(n)) / energy
    lo = max(1, int(0.29 * fs))
    hi = min(n - 2, int(1.4 * fs))
    lags = np.arange(lo, hi + 1)
    if len(lags) == 0:
        return 0.0, 0.0
    is_peak = (ac[lags] > ac[lags - 1]) & (ac[lags] >= ac[lags + 1]) & (ac[lags] > 0.1)
    lags = lags[is_peak]
    if len(lags) == 0:
        return 0.0, 0.0
    best = float(np.max(ac[lags]))
    lag = int(lags[ac[lags] >= 0.8 * best][0])
    a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
    den = a - 2.0 * b + c
    shift = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
    shift = float(np.clip(shift, -0.5, 0.5))
    return 60.0 * fs / (lag + shift), float(np.clip(b, 0.0, 1.0))


def _calm_rhythm(beat, fs):
    # Usual rate and regularity in the calmer half of 8 s segments
    n = min(len(beat), int(8 * fs))
    hop = max(1, n // 2)
    segs = [beat[i:i + n] for i in range(0, len(beat) - n + 1, hop)]
    if not segs:
        return 0.0, 0.0
    size = np.array([np.std(s) for s in segs])
    order = np.argsort(size)[:max(1, (len(segs) + 1) // 2)]
    res = np.array([_segment_rhythm(segs[i], fs) for i in order])
    good = res[:, 0] > 0
    rate = float(np.median(res[good, 0])) if np.any(good) else 0.0
    return rate, float(np.median(res[:, 1]))


def _rise_share(beat, rate, fs):
    # Usual share of a beat that is spent rising from trough to peak
    if rate <= 0 or np.std(beat) < 1e-6:
        return 0.5
    gap = max(1, int(0.6 * 60.0 * fs / rate))
    mad = float(np.median(np.abs(beat)))
    peaks, _ = sps.find_peaks(beat, distance=gap, prominence=max(0.5 * mad, 1e-9))
    shares = []
    for p, q in zip(peaks[:-1], peaks[1:]):
        if q - p > 2.0 * 60.0 * fs / rate:
            continue
        trough = p + int(np.argmin(beat[p:q + 1]))
        shares.append((q - trough) / float(q - p))
    return float(np.median(shares)) if len(shares) >= 3 else 0.5


def _clean(v, low, high):
    v = float(v)
    return float(np.clip(v, low, high)) if np.isfinite(v) else 0.0


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    level = max(float(np.median(np.abs(x))), 1e-3)

    blocks = _second_blocks(x, fs)
    t = np.arange(blocks.shape[1]) - (blocks.shape[1] - 1) / 2.0
    centred = blocks - blocks.mean(axis=1, keepdims=True)
    slope = centred @ t / np.dot(t, t)
    rough = np.std(centred - slope[:, None] * t[None, :], axis=1)
    calm = float(np.percentile(rough, 10))
    active = float(np.percentile(rough, 90))

    beat = _band(x - np.median(x), fs, 0.6, 5.0)
    rate, regular = _calm_rhythm(beat, fs)

    seconds = np.median(blocks, axis=1)
    step = float(np.percentile(np.abs(np.diff(seconds)), 75))
    ten = max(1, min(10, len(seconds) // 2))
    drift = float(np.median(seconds[-ten:]) - np.median(seconds[:ten]))

    slow = ndimage.gaussian_filter1d(x, 0.5 * fs)
    spread = float(np.percentile(slow, 95) - np.percentile(slow, 5))
    if spread > 1e-6:
        bumps, _ = sps.find_peaks(slow, prominence=0.15 * spread, width=0.7 * fs)
        bump_rate = 60.0 * len(bumps) * fs / max(len(x), 1)
    else:
        bump_rate = 0.0

    out = {}
    out["calm_vibration_log"] = _clean(np.log10(calm + 1e-3), -3, 6)  # Fast movement left in the calmest seconds (log scale), because a hand at a desk becomes truly still while a handlebar keeps vibrating.
    out["active_calm_log_ratio"] = _clean(np.log10((active + 1e-3) / (calm + 1e-3)), 0, 6)  # How much rougher the most active seconds are than the calmest ones, because sprints and desk gestures come in bursts while steady cycling is even.
    out["calm_beat_rate"] = _clean(rate, 0, 300)  # Usual beats per minute in the calmer half of the window, because the heart beats faster in exercise than in stress at a desk.
    out["calm_beat_regularity"] = _clean(regular, 0, 1)  # How well one beat repeats the previous one in the calmer half, because the pulse wave is clean at a desk and disturbed by cycling.
    out["beat_rise_share"] = _clean(_rise_share(beat, rate, fs), 0, 1)  # Usual share of a beat spent rising from trough to peak, because exercise changes the pulse shape through faster beats and altered vessel tone.
    out["second_step_log"] = _clean(np.log10(step / level + 1e-6), -6, 6)  # Size of the larger second-to-second level changes relative to the usual level, because airflow and sensor movement in sprints make temperature and conductance jump.
    out["end_start_drift"] = _clean(drift / level, -5, 5)  # Relative level change from the first to the last ten seconds, because sweating and skin cooling drift differently in exercise and in stress.
    out["slow_bumps_per_minute"] = _clean(bump_rate, 0, 200)  # Number of clear slow bumps per minute, because mental stress causes repeated separate skin conductance responses.
    return out


def _second_roughness(x, fs):
    # Standard deviation around a straight line in each second
    blocks = _second_blocks(x, fs)
    t = np.arange(blocks.shape[1]) - (blocks.shape[1] - 1) / 2.0
    centred = blocks - blocks.mean(axis=1, keepdims=True)
    slope = centred @ t / np.dot(t, t)
    return np.std(centred - slope[:, None] * t[None, :], axis=1)


def _longest_run(flags):
    best = 0
    run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def _clean_segments(beat, fs):
    # Rates and skewness of the 8 s segments with the most regular beats
    n = min(len(beat), int(8 * fs))
    hop = max(1, int(2 * fs))
    rows = []
    for i in range(0, len(beat) - n + 1, hop):
        seg = beat[i:i + n]
        rate, regular = _segment_rhythm(seg, fs)
        if rate <= 0:
            continue
        dev = seg - np.mean(seg)
        sd = float(np.std(dev))
        skew = float(np.mean(dev ** 3)) / sd ** 3 if sd > 1e-6 else 0.0
        rows.append((regular, rate, skew))
    if not rows:
        return np.zeros(1), np.zeros(1)
    rows = np.array(rows)
    order = np.argsort(-rows[:, 0])[:max(1, (len(rows) + 1) // 2)]
    return rows[order, 1], rows[order, 2]


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    level = max(float(np.median(np.abs(x))), 1e-3)

    rough = _second_roughness(x, fs)
    count = max(len(rough), 1)
    still_share = float(np.mean(rough < 0.007 * level))
    calm = float(np.percentile(rough, 10))
    active = rough > 3.0 * calm + 0.003 * level
    active = ndimage.binary_closing(np.pad(active, 2), structure=np.ones(3))[2:-2]
    longest = _longest_run(active) / float(count)
    third = max(1, count // 3)
    floor = 1e-3 * level + 1e-6
    early = float(np.median(rough[:third])) + floor
    late = float(np.median(rough[-third:])) + floor

    beat = _band(x - np.median(x), fs, 0.6, 5.0)
    rates, skews = _clean_segments(beat, fs)
    clean_rate = float(np.median(rates[:max(1, (len(rates) + 1) // 2)]))
    if clean_rate > 0:
        rate_spread = float(np.percentile(rates, 75) - np.percentile(rates, 25)) / clean_rate
    else:
        rate_spread = 0.0

    seconds = np.median(_second_blocks(x, fs), axis=1)
    path = float(np.sum(np.abs(np.diff(seconds))))
    span = float(np.max(seconds) - np.min(seconds))
    wander = path / span if span > 1e-6 else 0.0

    slow = ndimage.gaussian_filter1d(x, 0.5 * fs)
    speed = np.diff(slow) * fs
    up = float(np.percentile(np.maximum(speed, 0.0), 95))
    down = float(np.percentile(np.maximum(-speed, 0.0), 95))
    tiny = 1e-4 * level + 1e-9

    out = {}
    out["still_seconds_share"] = _clean(still_share, 0, 1)  # Share of seconds with almost no fast movement relative to the usual level, because a hand at a desk rests most of the time while a hand on a handlebar rarely does.
    out["longest_active_share"] = _clean(longest, 0, 1)  # Longest unbroken active stretch as a share of the window, because a sprint lasts many seconds while desk gestures are short.
    out["late_early_rough_log_ratio"] = _clean(np.log10(late / early), -6, 6)  # Roughness in the last third compared with the first third, because sprints start and stop within a window while steady cycling stays even.
    out["clean_beat_rate"] = _clean(clean_rate, 0, 300)  # Usual beats per minute in the segments with the most regular beats, because this heart rate is less disturbed by motion and is higher in exercise.
    out["clean_beat_rate_spread"] = _clean(rate_spread, 0, 5)  # Relative spread of the rate between the more regular segments, because the rate is stable in steady cycling but changes in sprints and recovery.
    out["clean_beat_skew"] = _clean(np.median(skews), -10, 10)  # Lopsidedness of the wave in the more regular segments, because resting pulses have broad tops and sharp troughs while fast or disturbed pulses are more even.
    out["slow_wander_ratio"] = _clean(wander, 0, 1000)  # Total second-to-second travel divided by the full range, because separate stress responses move smoothly while cycling makes skin signals jitter back and forth.
    out["rise_fall_speed_log_ratio"] = _clean(np.log10((up + tiny) / (down + tiny)), -6, 6)  # Speed of the fastest slow rises compared with the fastest falls, because true skin conductance responses rise quickly and recover slowly while contact artefacts do not.
    return out


def _beat_segments(beat, fs):
    # 8 s segments that start every 2 s
    n = min(len(beat), int(8 * fs))
    hop = max(1, int(2 * fs))
    return [beat[i:i + n] for i in range(0, len(beat) - n + 1, hop)]


def _pooled_rate(segs, fs):
    # Rate from the median autocorrelation of all segments, each with equal weight
    curves = []
    for seg in segs:
        dev = seg - np.mean(seg)
        n = len(dev)
        energy = float(np.dot(dev, dev)) / max(n, 1)
        if energy < 1e-9:
            continue
        ac = np.correlate(dev, dev, mode="full")[n - 1:]
        curves.append(ac / (n - np.arange(n)) / energy)
    if not curves:
        return 0.0
    ac = np.median(np.array(curves), axis=0)
    lo = max(1, int(0.29 * fs))
    hi = min(len(ac) - 2, int(1.4 * fs))
    if hi < lo:
        return 0.0
    lags = np.arange(lo, hi + 1)
    top = (ac[lags] > ac[lags - 1]) & (ac[lags] >= ac[lags + 1]) & (ac[lags] > 0.03)
    lags = lags[top]
    if len(lags) == 0:
        return 0.0
    lag = int(lags[ac[lags] >= 0.75 * np.max(ac[lags])][0])
    a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
    den = a - 2.0 * b + c
    shift = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
    return 60.0 * fs / (lag + float(np.clip(shift, -0.5, 0.5)))


def _rate_trend(rhythm):
    # Relative rate change from the first to the last third, from regular segments only
    k = len(rhythm)
    if k < 6:
        return 0.0
    good = (rhythm[:, 0] > 0) & (rhythm[:, 1] >= 0.3)
    third = k // 3
    first = rhythm[:third, 0][good[:third]]
    last = rhythm[-third:, 0][good[-third:]]
    if len(first) < 2 or len(last) < 2:
        return 0.0
    middle = float(np.median(rhythm[good, 0]))
    return float(np.median(last) - np.median(first)) / max(middle, 1.0)


def _harmonic_log_ratio(segs, rhythm, fs):
    # Power at twice the beat frequency compared with the beat frequency itself
    if len(segs) == 0:
        return 0.0
    order = np.argsort(-rhythm[:, 1])[:max(1, (len(segs) + 1) // 2)]
    values = []
    for i in order:
        f0 = rhythm[i, 0] / 60.0
        if f0 <= 0:
            continue
        seg = segs[i] - np.mean(segs[i])
        power = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 2048)) ** 2
        freqs = np.fft.rfftfreq(2048, 1.0 / fs)
        base = float(np.sum(power[np.abs(freqs - f0) <= 0.25]))
        double = float(np.sum(power[np.abs(freqs - 2.0 * f0) <= 0.25]))
        if base > 1e-9:
            values.append(np.log10((double + 1e-4 * base) / base))
    return float(np.median(values)) if values else 0.0


def _second_sizes(x, fs):
    return np.std(_second_blocks(x, fs), axis=1)


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    level = max(float(np.median(np.abs(x))), 1e-3)
    centred = x - np.median(x)

    rough = _second_roughness(x, fs)
    typical = float(np.median(rough))
    calm = float(np.percentile(rough, 10))
    active = rough > 3.0 * calm + 0.003 * level
    active = ndimage.binary_closing(np.pad(active, 2), structure=np.ones(3))[2:-2]
    starts = int(np.sum(np.diff(np.concatenate(([0], active.astype(int)))) == 1))
    bouts = 60.0 * starts * fs / max(len(x), 1)

    fast = _second_sizes(_band(centred, fs, 5.0, 14.0), fs)
    slower = _second_sizes(_band(centred, fs, 1.0, 5.0), fs)
    quiet = np.argsort(rough)[:max(1, (len(rough) + 1) // 2)]
    fast_size = float(np.median(fast[quiet]))
    slow_size = float(np.median(slower[quiet]))
    fast_share = fast_size / (fast_size + slow_size + 1e-6 * level + 1e-9)

    segs = _beat_segments(_band(centred, fs, 0.6, 5.0), fs)
    rhythm = np.array([_segment_rhythm(s, fs) for s in segs]).reshape(-1, 2)
    wide = _beat_segments(_band(centred, fs, 0.6, 9.0), fs)

    # The first two seconds are left out because the sensor may still be settling
    edge = int(2 * fs) if len(x) > int(10 * fs) else 0
    smooth = ndimage.gaussian_filter1d(x, 0.1 * fs)[edge:]
    size = max(3, 2 * int(2.5 * fs) + 1)
    # Work at about 8 Hz to keep the running median quick
    skip = max(1, int(round(fs / 8.0)))
    coarse = smooth[::skip]
    base = ndimage.median_filter(coarse, size=max(3, 2 * (size // (2 * skip)) + 1), mode="nearest")
    dip = float(np.max(base - coarse))

    trend = ndimage.gaussian_filter1d(x, 2.0 * fs)[edge:]
    middle = ndimage.gaussian_filter1d(x, 0.25 * fs)[edge:]
    jitter = float(np.median(np.abs(middle - trend)))
    wave = float(np.percentile(trend, 90) - np.percentile(trend, 10))
    tiny = 1e-5 * level + 1e-9

    out = {}
    out["typical_vibration_log"] = _clean(np.log10(typical + 1e-3), -3, 6)  # Fast movement in the middle-ranked second (log scale), because constant riding shakes the wrist in most seconds while desk gestures touch only a few.
    out["calm_fast_vibration_share"] = _clean(fast_share, 0, 1)  # Share of movement above 5 Hz in the calmer half of the seconds, because vibration of a bike is faster than pulse waves and slow hand movements.
    out["active_bouts_per_minute"] = _clean(bouts, 0, 60)  # Number of separate active stretches per minute, because desk gestures come as several short bouts while a sprint is one long bout.
    out["pooled_beat_rate"] = _clean(_pooled_rate(segs, fs), 0, 300)  # Beats per minute from the evidence of all segments together, because one motion burst cannot change it and the heart is faster in exercise than at a desk.
    out["beat_rate_trend"] = _clean(_rate_trend(rhythm), -2, 2)  # Relative change of the beat rate from the first to the last third, because the rate climbs in a sprint and falls in recovery but stays level in steady cycling.
    out["beat_harmonic_log_ratio"] = _clean(_harmonic_log_ratio(wide, rhythm, fs), -6, 6)  # Strength of the second harmonic compared with the main beat in regular segments, because the detailed pulse shape at a desk differs from the simpler fast pulse in exercise.
    out["sharpest_dip_log"] = _clean(np.log10(max(dip, 0.0) / level + 1e-5), -5, 6)  # Deepest short drop below the local level relative to the usual level (log scale), because arm movement in cycling makes a skin sensor lose contact for a moment.
    out["jitter_wave_log_ratio"] = _clean(np.log10((jitter + tiny) / (wave + tiny)), -6, 6)  # Usual quick wobble compared with the size of the slow waves, because stress responses are smooth slow waves while sweat and movement in cycling add quick wobble.
    return out
