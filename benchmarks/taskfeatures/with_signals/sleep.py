import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _bandpass(x, fs, low, high):
    high = min(high, 0.45 * fs)
    if low >= high:
        return np.zeros_like(x)
    sos = sps.butter(2, [low, high], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def _runs(mask):
    padded = np.concatenate(([0], mask.astype(int), [0]))
    change = np.diff(padded)
    return np.flatnonzero(change == 1), np.flatnonzero(change == -1)


def _log_ratio(a, b, eps):
    return float(np.log10((a + eps) / (b + eps)))


def _band_density(freqs, power, low, high):
    # One mean density for each short piece
    use = (freqs >= low) & (freqs < high)
    if not np.any(use):
        return np.zeros(power.shape[1])
    return np.mean(power[use], axis=0)


def _slow_wave_time(slow, fs, min_height):
    # Share of the window inside full waves of 0.4 to 2 s that are high enough
    falls = np.flatnonzero((slow[:-1] >= 0) & (slow[1:] < 0))
    total = 0
    for a, b in zip(falls[:-1], falls[1:]):
        if 0.4 * fs <= b - a <= 2.0 * fs:
            if np.ptp(slow[a:b + 1]) >= min_height:
                total += b - a
    return float(total / len(slow))


def _spindle_time(x, fs):
    size = max(int(0.4 * fs), 1)
    sigma = ndimage.uniform_filter1d(_bandpass(x, fs, 11.0, 15.5) ** 2, size)
    lower = ndimage.uniform_filter1d(_bandpass(x, fs, 4.0, 10.0) ** 2, size)
    upper = ndimage.uniform_filter1d(_bandpass(x, fs, 17.0, 30.0) ** 2, size)
    mask = (sigma > 0.7 * lower) & (sigma > 1.5 * upper) & (sigma > 1e-3)
    starts, ends = _runs(mask)
    length = (ends - starts) / fs
    good = (length >= 0.4) & (length <= 2.5)
    return float(np.sum(length[good]) * fs / len(x))


def round_1(signal, fs):
    names = ["slow_wave_time", "spindle_time", "alpha_peak", "theta_vs_alpha",
             "beta_vs_delta", "slow_roll_ratio", "fast_jump_ratio",
             "biggest_slow_wave_ratio"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 6 * fs or np.ptp(x) < 1e-6:
        return {name: 0.0 for name in names}
    x = x - np.median(x)

    # Spectra of short pieces; medians over them limit blinks and movements
    piece = int(2 * fs)
    freqs, _, power = sps.spectrogram(x, fs=fs, window="hann", nperseg=piece,
                                      noverlap=piece // 2, detrend="linear")
    delta = np.median(_band_density(freqs, power, 0.5, 4.0))
    theta = np.median(_band_density(freqs, power, 4.0, 7.5))
    alpha = np.median(_band_density(freqs, power, 8.0, 12.0))
    beta = np.median(_band_density(freqs, power, 18.0, 30.0))
    below = np.median(_band_density(freqs, power, 5.0, 7.5))
    above = np.median(_band_density(freqs, power, 14.0, 18.0))
    eps = 1e-4
    # Background at 10 Hz, on a straight line in log-log axes
    weight = np.log(10.0 / 6.2) / np.log(16.0 / 6.2)
    background = np.exp((1 - weight) * np.log(below + eps)
                        + weight * np.log(above + eps))

    slow = _bandpass(x, fs, 0.5, 3.0)

    # Very slow movements against the faster part of the low frequencies
    roll = np.mean(_bandpass(x, fs, 0.12, 0.6) ** 2)
    quicker = np.mean(_bandpass(x, fs, 0.8, 4.0) ** 2)

    # Change over 100 ms, after removing drift and muscle noise
    smooth = _bandpass(x, fs, 0.3, 8.0)
    lag = max(int(round(0.1 * fs)), 1)
    jumps = np.abs(smooth[lag:] - smooth[:-lag])

    # Slow-wave height in separate pieces of 2 s
    count = len(slow) // piece
    heights = np.ptp(slow[:count * piece].reshape(count, piece), axis=1)

    out = {
        "slow_wave_time": _slow_wave_time(slow, fs, 50.0),  # Share of time inside 0.5 to 2.5 Hz waves higher than 50 microvolts, which is the scoring rule for N3 and is small in N1, REM and wake.
        "spindle_time": _spindle_time(x, fs),  # Share of time in bursts of 0.4 to 2.5 s where 11 to 15.5 Hz stands out from both neighbouring bands, which marks the sleep spindles of N2.
        "alpha_peak": _log_ratio(alpha, background, eps),  # Log height of the 8 to 12 Hz power above the background line, which is high in relaxed wake and fades from N1 onward.
        "theta_vs_alpha": _log_ratio(theta, alpha, eps),  # Log ratio of typical theta to alpha power, which rises when alpha gives way to theta in N1 and REM.
        "beta_vs_delta": _log_ratio(beta, delta, eps),  # Log ratio of typical beta to delta power, which falls steadily from wake through REM and N1 to N2 and N3.
        "slow_roll_ratio": _log_ratio(roll, quicker, 1e-3),  # Log power of 0.12 to 0.6 Hz against 0.8 to 4 Hz movements, which is high in the eye channel for the slow rolling eyes of N1 and drowsiness.
        "fast_jump_ratio": _log_ratio(np.percentile(jumps, 99), np.median(jumps), 1e-2),  # Log ratio of the largest to the typical change over 100 ms, which is high for rapid eye movements and blinks on a quiet trace in REM and wake.
        "biggest_slow_wave_ratio": _log_ratio(np.max(heights), np.median(heights), 1e-2),  # Log ratio of the highest to the typical slow wave in 2 s pieces, which is high for isolated K-complexes in N2 and low for the continuous waves of N3.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _despike(x):
    # Removes spikes of one or two samples and keeps eye movements
    return ndimage.median_filter(x, size=5, mode="nearest")


def _merged_count(mask, gap):
    # Number of events, where events closer than the gap count as one
    starts, ends = _runs(mask)
    if len(starts) == 0:
        return 0
    return int(1 + np.sum(starts[1:] - ends[:-1] > gap))


def _background_slope(freqs, spectrum, eps):
    # Straight line in log-log axes, without the alpha and spindle range
    use = ((freqs >= 2.0) & (freqs <= 7.0)) | ((freqs >= 16.0) & (freqs <= 35.0))
    if np.sum(use) < 3:
        return 0.0
    lx = np.log10(freqs[use])
    ly = np.log10(spectrum[use] + eps)
    lx = lx - np.mean(lx)
    return float(np.sum(lx * (ly - np.mean(ly))) / (np.sum(lx ** 2) + 1e-12))


def _alpha_time(x, fs):
    # Share of 1 s pieces in which alpha is the leading rhythm
    size = int(fs)
    freqs, _, power = sps.spectrogram(x, fs=fs, window="hann", nperseg=size,
                                      noverlap=size // 2, detrend="linear")
    alpha = _band_density(freqs, power, 8.0, 12.5)
    theta = _band_density(freqs, power, 4.0, 7.5)
    beta = _band_density(freqs, power, 15.0, 25.0)
    return float(np.mean((alpha > theta) & (alpha > 2.0 * beta) & (alpha > 1e-3)))


def _sigma_contrast(x, fs):
    # Strongest against typical share of the spindle band, over 0.5 s
    size = max(int(0.5 * fs), 1)
    sigma = ndimage.uniform_filter1d(_bandpass(x, fs, 11.5, 15.5) ** 2, size)
    lower = ndimage.uniform_filter1d(_bandpass(x, fs, 4.0, 10.0) ** 2, size)
    upper = ndimage.uniform_filter1d(_bandpass(x, fs, 17.0, 30.0) ** 2, size)
    share = (sigma + 1e-4) / (lower + upper + 1e-2)
    return _log_ratio(np.percentile(share, 95), np.median(share), 1e-3)


def round_2(signal, fs):
    names = ["slow_wave_height", "sigma_burst_contrast", "background_slope",
             "fast_level", "alpha_time", "alpha_speed", "sharp_move_rate",
             "move_steepness"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 6 * fs or np.ptp(x) < 1e-6:
        return {name: 0.0 for name in names}
    x = x - np.median(x)
    clean = _despike(x)
    eps = 1e-4

    # Median spectrum of 2 s pieces, so that short artefacts count little
    piece = int(2 * fs)
    freqs, _, power = sps.spectrogram(x, fs=fs, window="hann", nperseg=piece,
                                      noverlap=piece // 2, detrend="linear")
    spectrum = np.median(power, axis=1)
    fast = np.median(_band_density(freqs, power, 20.0, 40.0))
    slow_alpha = np.median(_band_density(freqs, power, 7.0, 9.5))
    quick_alpha = np.median(_band_density(freqs, power, 10.0, 13.0))

    # Typical slow-wave height
    slow = _bandpass(clean, fs, 0.5, 3.0)
    count = len(slow) // piece
    heights = np.ptp(slow[:count * piece].reshape(count, piece), axis=1)

    # Quick deflections over 100 ms, without spikes and muscle noise
    smooth = _bandpass(clean, fs, 0.2, 8.0)
    lag = max(int(round(0.1 * fs)), 1)
    jumps = np.abs(smooth[lag:] - smooth[:-lag])
    limit = max(5.0 * float(np.median(jumps)), 12.0)
    moves = _merged_count(jumps > limit, 0.3 * fs)
    low, high = np.percentile(smooth, [1, 99])

    out = {
        "slow_wave_height": float(np.log10(np.median(heights) + 0.1)),  # Log of the typical 0.5 to 3 Hz wave height in microvolts over 2 s pieces, which grows from REM and N1 to N2 and N3 without a hard limit.
        "sigma_burst_contrast": _sigma_contrast(x, fs),  # Log ratio of the strongest to the typical share of 11.5 to 15.5 Hz power, which is high when spindles stand out for a short time in N2.
        "background_slope": _background_slope(freqs, spectrum, eps),  # Slope of the log spectrum against log frequency without the alpha and spindle range, which is steepest in N3 and flattest in wake.
        "fast_level": float(np.log10(fast + eps)),  # Log of the typical absolute 20 to 40 Hz power, which is high with the muscle tone of wake and low in REM and deep sleep.
        "alpha_time": _alpha_time(x, fs),  # Share of 1 s pieces led by alpha, which is above about half in relaxed wake and below half in N1 by the scoring rule.
        "alpha_speed": _log_ratio(quick_alpha, slow_alpha, eps),  # Log ratio of 10 to 13 Hz to 7 to 9.5 Hz power, which is lower in REM and N1, where alpha is slower, than in wake or in N2 with spindles.
        "sharp_move_rate": float(moves * 60.0 * fs / len(x)),  # Number per minute of separate quick deflections far above the typical change, which counts the blinks of wake and the rapid eye movements of REM and is near zero for slow rolling eyes.
        "move_steepness": _log_ratio(np.percentile(jumps, 99), high - low, 1e-2),  # Log ratio of the steepest 100 ms change to the whole range of movement, which is high for rapid eye movements and low for the slow rolling eyes of N1.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _line_height(low_power, mid_power, high_power, low_f, mid_f, high_f, eps):
    # Log height of the middle band above a log-log line between its neighbours
    weight = np.log(mid_f / low_f) / np.log(high_f / low_f)
    line = ((1 - weight) * np.log10(low_power + eps)
            + weight * np.log10(high_power + eps))
    return np.log10(mid_power + eps) - line


def _isolated_wave_rate(slow, fs):
    # Waves of 0.4 to 2 s, much higher than the typical wave, per minute
    falls = np.flatnonzero((slow[:-1] >= 0) & (slow[1:] < 0))
    heights = []
    for a, b in zip(falls[:-1], falls[1:]):
        if 0.4 * fs <= b - a <= 2.0 * fs:
            heights.append(float(np.ptp(slow[a:b + 1])))
    if len(heights) < 3:
        return 0.0
    heights = np.array(heights)
    limit = max(2.5 * float(np.median(heights)), 30.0)
    return float(np.sum(heights > limit) * 60.0 * fs / len(slow))


def _still_time(smooth, fs):
    # Share of 1 s pieces with little movement against the largest pieces
    size = int(fs)
    count = len(smooth) // size
    ranges = np.ptp(smooth[:count * size].reshape(count, size), axis=1)
    top = float(np.percentile(ranges, 95))
    if top < 1e-6:
        return 0.0
    return float(np.mean(ranges < 0.3 * top))


def round_3(signal, fs):
    names = ["quiet_slow_height", "delta_speed", "theta_peak", "sigma_peak",
             "alpha_dropout", "fast_burst_ratio", "isolated_wave_rate",
             "still_time"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 6 * fs or np.ptp(x) < 1e-6:
        return {name: 0.0 for name in names}
    x = x - np.median(x)
    clean = _despike(x)
    eps = 1e-4

    # Spectra of 2 s pieces
    piece = int(2 * fs)
    freqs, _, power = sps.spectrogram(x, fs=fs, window="hann", nperseg=piece,
                                      noverlap=piece // 2, detrend="linear")
    slow_delta = np.median(_band_density(freqs, power, 0.5, 2.0))
    quick_delta = np.median(_band_density(freqs, power, 2.0, 4.0))

    # Theta against the line between delta and low beta, without alpha
    theta_height = _line_height(
        np.median(_band_density(freqs, power, 2.0, 3.6)),
        np.median(_band_density(freqs, power, 4.5, 7.6)),
        np.median(_band_density(freqs, power, 14.0, 18.1)),
        2.7, 5.8, 15.9, eps)

    # Sigma against its close neighbours in each piece
    sigma_height = _line_height(
        _band_density(freqs, power, 8.5, 11.1),
        _band_density(freqs, power, 12.0, 15.1),
        _band_density(freqs, power, 17.0, 20.1),
        9.7, 13.4, 18.5, eps)

    # Alpha share over time
    alpha = _band_density(freqs, power, 8.0, 12.1)
    around = (_band_density(freqs, power, 4.0, 7.1)
              + _band_density(freqs, power, 15.0, 25.0))
    alpha_share = np.log10((alpha + eps) / (around + eps))
    alpha_high, alpha_low = np.percentile(alpha_share, [85, 15])

    # Fast activity over time
    fast = _band_density(freqs, power, 20.0, 40.0)

    # Slow waves in 2 s pieces
    slow = _bandpass(clean, fs, 0.5, 3.0)
    count = len(slow) // piece
    heights = np.ptp(slow[:count * piece].reshape(count, piece), axis=1)

    smooth = _bandpass(clean, fs, 0.3, 8.0)

    out = {
        "quiet_slow_height": float(np.log10(np.percentile(heights, 20) + 0.1)),  # Log height of the 0.5 to 3 Hz waves in the quietest fifth of the window, which stays high only when slow waves are continuous as in N3.
        "delta_speed": _log_ratio(quick_delta, slow_delta, eps),  # Log ratio of 2 to 4 Hz to 0.5 to 2 Hz power, which is low for the slow waves of N3 and for eye movements and higher for the mixed activity of light sleep and REM.
        "theta_peak": float(theta_height),  # Log height of 4.5 to 7.5 Hz power above the background line, which shows real theta activity as in N1 and REM.
        "sigma_peak": float(np.percentile(sigma_height, 80)),  # Height of 12 to 15 Hz power above its close neighbours in the pieces where it is strongest, which is high for the spindles of N2 and low when alpha leads in wake.
        "alpha_dropout": float(alpha_high - alpha_low),  # Difference between the high and low alpha share over the window, which is large when alpha comes and goes at the change from wake to N1.
        "fast_burst_ratio": _log_ratio(np.percentile(fast, 90), np.median(fast), eps),  # Log ratio of the strongest to the typical 20 to 40 Hz power over 2 s pieces, which is high for the muscle bursts and movements of wake and arousals.
        "isolated_wave_rate": _isolated_wave_rate(slow, fs),  # Number per minute of slow waves at least 2.5 times as high as the typical one, which counts K-complexes in N2 and is low for the even waves of N3.
        "still_time": _still_time(smooth, fs),  # Share of 1 s pieces with a range below 30 percent of the largest ones, which is high when rapid eye movements or blinks interrupt a quiet trace in REM and wake and low for continuous waves.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
