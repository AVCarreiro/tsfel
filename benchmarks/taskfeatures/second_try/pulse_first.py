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
