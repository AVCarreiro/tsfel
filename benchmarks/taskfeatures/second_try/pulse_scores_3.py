import numpy as np
from scipy import signal as sps


def _band(x, fs, lo, hi):
    hi = min(hi, 0.45 * fs)
    sos = sps.butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def _spectrum(x, fs):
    n_fft = max(2048, len(x))
    y = (x - np.mean(x)) * np.hanning(len(x))
    power = np.abs(np.fft.rfft(y, n_fft)) ** 2
    return np.fft.rfftfreq(n_fft, 1.0 / fs), power


def _main_rate(x, fs):
    freqs, power = _spectrum(x, fs)
    band = (freqs >= 0.7) & (freqs <= 3.5)
    return float(freqs[band][np.argmax(power[band])])


def _harmonic_share(x, fs, rate):
    freqs, power = _spectrum(x, fs)
    total = np.sum(power[(freqs >= 0.5) & (freqs <= 8.0)])
    if total <= 0:
        return 0.0
    near = np.zeros(len(freqs), dtype=bool)
    for k in (1, 2, 3):
        near |= np.abs(freqs - k * rate) <= 0.2
    near &= (freqs >= 0.5) & (freqs <= 8.0)
    return float(np.sum(power[near]) / total)


def _periodicity(seg, fs):
    # Height of the best true local maximum of the lagged correlation.
    lags = np.arange(max(2, int(0.25 * fs)), int(1.5 * fs) + 1)
    lags = lags[lags < len(seg) - 10]
    if len(lags) < 3:
        return 0.0
    r = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        a = seg[:-lag] - np.mean(seg[:-lag])
        b = seg[lag:] - np.mean(seg[lag:])
        den = np.sqrt(np.dot(a, a) * np.dot(b, b))
        r[i] = np.dot(a, b) / den if den > 1e-12 else 0.0
    tops = (r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:])
    if not np.any(tops):
        return 0.0
    return float(max(0.0, np.max(r[1:-1][tops])))


def _feet(x, fs, rate):
    # Beat starts are the valleys of the pulse band, refined between samples.
    idx, _ = sps.find_peaks(-x, distance=max(1, int(0.55 * fs / rate)),
                            prominence=0.3 * np.std(x))
    times = []
    for i in idx:
        den = x[i - 1] - 2 * x[i] + x[i + 1]
        shift = 0.5 * (x[i - 1] - x[i + 1]) / den if den > 1e-12 else 0.0
        times.append(i + float(np.clip(shift, -0.5, 0.5)))
    return np.array(times)


def _beats(x, feet, fs):
    shapes, heights = [], []
    grid = np.arange(len(x))
    for a, b in zip(feet[:-1], feet[1:]):
        if not 0.25 * fs <= b - a <= 2.0 * fs:
            continue
        beat = np.interp(np.linspace(a, b, 40), grid, x)
        beat = beat - np.linspace(beat[0], beat[-1], 40)
        height = np.max(beat) - np.min(beat)
        if height > 1e-9:
            shapes.append(beat / height)
            heights.append(height)
    return np.array(shapes), np.array(heights)


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)

    beat_corr = 0.0
    interval_jitter = 1.0
    height_var = 1.0
    rise_part = 0.5
    rate_spread = 1.0
    worst_period = 0.0
    harmonic = 0.0
    pulse_drift = 0.0

    scale = np.std(x)
    if n >= 3 * fs and scale > 1e-9 * (1.0 + np.abs(np.mean(x))):
        x = sps.detrend(x) / scale
        wide = _band(x, fs, 0.5, 8.0)
        narrow = _band(x, fs, 0.7, 3.5)

        # A pulse rises faster than it falls, so flip inverted recordings.
        if np.sum(np.diff(wide) ** 3) < 0:
            wide, narrow = -wide, -narrow

        if np.std(narrow) > 1e-9:
            rate = _main_rate(narrow, fs)
            harmonic = _harmonic_share(wide, fs, rate)

            sos = sps.butter(2, 0.5, btype="lowpass", fs=fs, output="sos")
            drift = sps.sosfiltfilt(sos, x)
            pulse_drift = np.log10((np.std(narrow) + 1e-4)
                                   / (np.std(drift) + 1e-4))

            size = min(n, int(4 * fs))
            rates, periods = [], []
            for start in np.linspace(0, n - size, 5).astype(int):
                rates.append(_main_rate(narrow[start:start + size], fs))
                periods.append(_periodicity(wide[start:start + size], fs))
            rate_spread = np.std(rates) / max(np.mean(rates), 0.1)
            worst_period = np.min(periods)

            feet = _feet(narrow, fs, rate)
            if len(feet) >= 4:
                gaps = np.diff(feet)
                interval_jitter = min(
                    1.0, np.mean(np.abs(np.diff(gaps))) / np.median(gaps))
                shapes, heights = _beats(wide, feet, fs)
                if len(shapes) >= 3:
                    typical = np.median(shapes, axis=0)
                    t = typical - np.mean(typical)
                    s = shapes - np.mean(shapes, axis=1, keepdims=True)
                    den = np.sqrt(np.sum(s ** 2, axis=1) * np.sum(t ** 2))
                    beat_corr = np.mean(np.dot(s, t) / (den + 1e-12))
                    height_var = min(3.0, np.std(heights) / np.mean(heights))
                    rise_part = np.argmax(typical) / 39.0

    out = {
        "beat_template_corr": beat_corr,  # Mean correlation of each beat with the median beat, which is high when clean beats repeat and low when movement distorts them.
        "beat_interval_jitter": interval_jitter,  # Mean change between neighbouring beat intervals relative to the median interval, which grows when beats are missed or falsely found.
        "beat_height_variation": height_var,  # Spread of the beat heights relative to their mean, which grows when movement or changing finger pressure disturbs some beats.
        "rise_time_fraction": rise_part,  # Part of the median beat spent before its top, which is short for a real pulse and near or above one half for noise.
        "segment_rate_spread": rate_spread,  # Relative spread of the main pulse rate over five overlapping 4-second parts, which is small when a single heart rate can be trusted.
        "worst_segment_periodicity": worst_period,  # Repetition strength at the best beat lag in the least regular 4-second part, which drops if even a part of the window is damaged.
        "heart_harmonic_share": harmonic,  # Share of the 0.5 to 8 Hz power lying at the pulse rate and its next two multiples, which is high when the heartbeat dominates over noise.
        "pulse_to_drift_log_ratio": pulse_drift,  # Log ratio of pulse-band size to slow drift below 0.5 Hz, which is low when movement or pressure changes swamp the pulse.
    }
    return {k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
            for k, v in out.items()}


def _lag_rate(x, fs):
    # Rate from the first strong top of the autocorrelation of the window.
    n = len(x)
    y = x - np.mean(x)
    power = np.abs(np.fft.rfft(y, 2 * n)) ** 2
    r = np.fft.irfft(power, 2 * n)[:n] / (n - np.arange(n))
    lo, hi = max(2, int(0.27 * fs)), min(n - 2, int(1.5 * fs))
    lags = np.arange(lo, hi + 1)
    mid = r[lags]
    tops = (mid >= r[lags - 1]) & (mid > r[lags + 1]) & (mid > 0)
    if not np.any(tops):
        return 0.0
    strong = tops & (mid >= 0.85 * np.max(mid[tops]))
    return float(fs / lags[strong][0])


def _peak_rate(x, fs):
    # Rate from the median distance of tops, found without a known rate.
    idx, _ = sps.find_peaks(x, distance=max(1, int(0.27 * fs)),
                            prominence=0.4 * np.std(x))
    if len(idx) < 3:
        return 0.0
    return float(fs / np.median(np.diff(idx)))


def _rival_ratio(x, fs, rate):
    # Strongest pulse-band power away from the rate, its half and its double.
    freqs, power = _spectrum(x, fs)
    band = (freqs >= 0.7) & (freqs <= 3.5)
    main = np.max(power[band])
    away = band.copy()
    for k in (0.5, 1.0, 2.0, 3.0):
        away &= np.abs(freqs - k * rate) > 0.3
    if main <= 0 or not np.any(away):
        return 1.0
    return float(np.sqrt(np.max(power[away]) / main))


def _phase_error(x, fs, rate):
    # Deviation of the pulse phase from a smooth curve, in beats.
    y = _band(x, fs, max(0.5, 0.6 * rate), 1.5 * rate)
    phase = np.unwrap(np.angle(sps.hilbert(y))) / (2 * np.pi)
    cut = int(0.5 * fs)
    phase = phase[cut:len(phase) - cut]
    t = np.linspace(-1.0, 1.0, len(phase))
    smooth = np.polyval(np.polyfit(t, phase, 2), t)
    return float(min(2.0, np.std(phase - smooth)))


def _row_corr(a, b):
    a = a - np.mean(a, axis=-1, keepdims=True)
    b = b - np.mean(b, axis=-1, keepdims=True)
    den = np.sqrt(np.sum(a ** 2, axis=-1) * np.sum(b ** 2, axis=-1))
    return np.sum(a * b, axis=-1) / (den + 1e-12)


def _clean_run(x, feet, fs):
    # Longest time covered by neighbouring beats of usual shape and length.
    gaps = np.diff(feet)
    usual = np.median(gaps)
    grid = np.arange(len(x))
    shapes = []
    for a, b in zip(feet[:-1], feet[1:]):
        beat = np.interp(np.linspace(a, b, 40), grid, x)
        beat = beat - np.linspace(beat[0], beat[-1], 40)
        shapes.append(beat / max(np.max(beat) - np.min(beat), 1e-9))
    shapes = np.array(shapes)
    corr = _row_corr(shapes, np.median(shapes, axis=0)[None, :])
    good = (corr > 0.85) & (np.abs(gaps - usual) < 0.2 * usual)
    best = run = 0.0
    for ok, gap in zip(good, gaps):
        run = run + gap if ok else 0.0
        best = max(best, run)
    return float(best / len(x))


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)

    clean_run = 0.0
    disagreement = 2.0
    typical_period = 0.0
    rival = 1.0
    neighbour_corr = 0.0
    burst = 0.0
    phase_error = 2.0
    turns = 0.0

    scale = np.std(x)
    if n >= 4 * fs and scale > 1e-9 * (1.0 + np.abs(np.mean(x))):
        x = sps.detrend(x) / scale
        wide = _band(x, fs, 0.5, 8.0)
        narrow = _band(x, fs, 0.7, 3.5)
        if np.sum(np.diff(wide) ** 3) < 0:
            wide, narrow = -wide, -narrow

        if np.std(narrow) > 1e-9:
            rate = _main_rate(narrow, fs)
            rival = _rival_ratio(narrow, fs, rate)
            phase_error = _phase_error(x, fs, rate)

            others = [_lag_rate(narrow, fs), _peak_rate(narrow, fs)]
            if min(others) > 0:
                logs = np.log2([rate] + others)
                disagreement = min(2.0, np.max(logs) - np.min(logs))

            size = int(3 * fs)
            periods = [_periodicity(wide[s:s + size], fs)
                       for s in np.linspace(0, n - size, 5).astype(int)]
            typical_period = np.median(periods)

            parts = np.array_split(wide, max(3, int(n / fs)))
            sizes = np.array([np.std(p) for p in parts])
            burst = np.log10((np.max(sizes) + 1e-6)
                             / (np.median(sizes) + 1e-6))

            tops, _ = sps.find_peaks(wide, prominence=0.05 * np.std(wide))
            turns = min(10.0, len(tops) / max(rate * n / fs, 1.0))

            feet = _feet(narrow, fs, rate)
            if len(feet) >= 4:
                clean_run = _clean_run(wide, feet, fs)
                shapes, _ = _beats(wide, feet, fs)
                if len(shapes) >= 3:
                    pairs = _row_corr(shapes[:-1], shapes[1:])
                    neighbour_corr = np.percentile(pairs, 20)

    out = {
        "longest_clean_run": clean_run,  # Share of the window covered by the longest unbroken row of beats with usual shape and length, which shows whether enough clean pulse remains to count the heart rate despite some movement.
        "rate_method_disagreement": disagreement,  # Largest difference in octaves between the pulse rates from the spectrum, the autocorrelation and the peak distances, which is near zero when the heart rate can be trusted.
        "typical_segment_periodicity": typical_period,  # Median repetition strength over five 3-second parts, which stays high for a usable window even if one short part is damaged.
        "rival_rhythm_ratio": rival,  # Height of the strongest pulse-band rhythm unrelated to the main rate relative to the main one, which is high when movement competes with the heartbeat.
        "weak_neighbour_beat_corr": neighbour_corr,  # Low-end (20th percentile) correlation between beats that follow each other, which allows slow shape changes but drops when several beats are distorted.
        "motion_burst_log_ratio": burst,  # Log ratio of the largest to the median one-second signal size, which is high when a sudden movement creates a spike among normal beats.
        "pulse_phase_error": phase_error,  # Deviation in beats of the pulse phase from a smoothly changing rhythm, which is small for a real heartbeat and large when beats slip or vanish.
        "tops_per_beat": turns,  # Number of tops in the wider band per expected heartbeat, which is about one or two for a clean pulse with a second wave and larger for noise.
    }
    return {k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
            for k, v in out.items()}


def _rate_path(x, fs):
    # Smoothest strong path of the pulse rate through a short-time spectrum.
    size = int(4 * fs)
    starts = np.arange(0, len(x) - size + 1, max(1, int(0.5 * fs)))
    frames = x[starts[:, None] + np.arange(size)[None, :]]
    frames = (frames - np.mean(frames, axis=1, keepdims=True)) * np.hanning(size)
    n_fft = int(16 * fs)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)
    power = np.abs(np.fft.rfft(frames, n_fft, axis=1)) ** 2
    band = (freqs >= 0.7) & (freqs <= 3.5)
    freqs, power = freqs[band], power[:, band]
    power = power / (np.sum(power, axis=1, keepdims=True) + 1e-12)
    gain = np.sqrt(power / (np.max(power, axis=1, keepdims=True) + 1e-12))

    count, bins = gain.shape
    steps = np.arange(-3, 4)
    score = gain[0].copy()
    back = np.zeros((count, bins), dtype=int)
    for i in range(1, count):
        padded = np.concatenate([np.full(3, -1e9), score, np.full(3, -1e9)])
        options = np.array([padded[3 + s:3 + s + bins] - 0.03 * abs(s)
                            for s in steps])
        pick = np.argmax(options, axis=0)
        back[i] = np.clip(np.arange(bins) + steps[pick], 0, bins - 1)
        score = gain[i] + options[pick, np.arange(bins)]
    path = np.zeros(count, dtype=int)
    path[-1] = int(np.argmax(score))
    for i in range(count - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return freqs, power, freqs[path]


def _phase_lock(x, fs, rate):
    # Stability of the phase between the pulse and its second harmonic.
    if 2.4 * rate >= 0.45 * fs:
        return 0.0
    first = sps.hilbert(_band(x, fs, 0.7 * rate, 1.3 * rate))
    second = sps.hilbert(_band(x, fs, 1.6 * rate, 2.4 * rate))
    cut = int(0.5 * fs)
    turn = np.angle(second[cut:-cut]) - 2.0 * np.angle(first[cut:-cut])
    return float(np.abs(np.mean(np.exp(1j * turn))))


def _matching_beats(shapes, expected):
    # Share of beats that look like the beat with the most look-alikes.
    s = shapes - np.mean(shapes, axis=1, keepdims=True)
    s = s / (np.sqrt(np.sum(s ** 2, axis=1, keepdims=True)) + 1e-12)
    alike = np.sum(np.dot(s, s.T) > 0.85, axis=1)
    best = np.max(alike)
    if best < 2:
        return 0.0
    return float(min(1.0, best / max(expected - 1.0, len(shapes), 1.0)))


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)

    best_period = 0.0
    typical_period = 0.0
    path_share = 0.0
    path_agreement = 0.0
    lock = 0.0
    alike_share = 0.0
    interval_spread = 1.0
    noise_ratio = 1.0

    scale = np.std(x)
    if n >= 5 * fs and scale > 1e-9 * (1.0 + np.abs(np.mean(x))):
        x = sps.detrend(x) / scale
        wide = _band(x, fs, 0.5, 8.0)
        narrow = _band(x, fs, 0.7, 3.5)
        if np.sum(np.diff(wide) ** 3) < 0:
            wide, narrow = -wide, -narrow

        if np.std(narrow) > 1e-9:
            slope = np.gradient(wide)

            size = int(4 * fs)
            periods = [_periodicity(slope[s:s + size], fs)
                       for s in np.linspace(0, n - size, 5).astype(int)]
            best_period = np.max(periods)
            typical_period = np.median(periods)

            freqs, power, path = _rate_path(narrow, fs)
            apart = np.abs(freqs[None, :] - path[:, None])
            apart_double = np.abs(freqs[None, :] - 2.0 * path[:, None])
            near = (apart <= 0.35) | (apart_double <= 0.35)
            path_share = np.mean(np.sum(power * near, axis=1))
            free = freqs[np.argmax(power, axis=1)]
            path_agreement = np.mean(np.abs(free - path) <= 0.2)
            rate = float(np.median(path))

            lock = _phase_lock(x, fs, rate)

            # The steep rise is a sharper time mark than the valley.
            rises = _feet(-slope, fs, rate)
            if len(rises) >= 4:
                gaps = np.diff(rises)
                q1, q2, q3 = np.percentile(gaps, [25, 50, 75])
                interval_spread = min(1.0, (q3 - q1) / max(q2, 1e-9))
                shapes, _ = _beats(wide, rises, fs)
                if len(shapes) >= 3:
                    alike_share = _matching_beats(shapes, rate * n / fs)

            if 0.45 * fs > 7.0:
                fine = _band(x, fs, 6.0, 12.0)
                count = max(3, int(n / fs))
                noise = np.median([np.std(p) for p in np.array_split(fine, count)])
                pulse = np.median([np.std(p) for p in np.array_split(narrow, count)])
                noise_ratio = np.log10((noise + 1e-4) / (pulse + 1e-4))

    out = {
        "best_segment_slope_periodicity": best_period,  # Repetition strength of the slope in the most regular 4-second part, which stays high when a usable window still holds one clean stretch beside movement.
        "typical_segment_slope_periodicity": typical_period,  # Median repetition strength of the slope over five 4-second parts, which reveals steady steep pulse rises even when slow drift hides them in the signal itself.
        "rate_path_power_share": path_share,  # Mean share of pulse-band power close to a smoothly changing rate path and its double, which is high for a true heartbeat even if its rate changes during the window.
        "rate_path_peak_agreement": path_agreement,  # Share of short parts whose strongest rhythm lies on the smooth rate path, which is high when nearly every part of the window shows the same heartbeat.
        "harmonic_phase_lock": lock,  # Stability of the phase between the pulse and its second harmonic, which is high for a repeating pulse shape and low for noise or movement of similar frequency.
        "matching_beat_share": alike_share,  # Share of expected beats that resemble the beat with the most look-alikes, which recognises usable windows whose good beats are interrupted by damaged ones.
        "rise_interval_robust_spread": interval_spread,  # Interquartile range of the times between steepest rises relative to their median, which stays small when a few beats are missed but the heart rate is still clear.
        "typical_noise_to_pulse_log_ratio": noise_ratio,  # Log ratio of the median one-second size of 6 to 12 Hz noise to that of the pulse, which is high when camera noise hides a weak pulse throughout and ignores short bursts.
    }
    return {k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
            for k, v in out.items()}
