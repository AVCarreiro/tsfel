import numpy as np
from scipy import signal as sps


def _median_spectrum(x, fs):
    # Median over short overlapping pieces, so that a blink or a muscle burst in a few pieces has little effect.
    n = min(len(x), int(round(2 * fs)))
    f, _, s = sps.spectrogram(x, fs=fs, window="hann", nperseg=n, noverlap=n // 2,
                              nfft=max(n, int(round(4 * fs))), detrend="linear",
                              scaling="density", mode="psd")
    return f, np.median(s, axis=1)


def _band_mean(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(np.mean(p[m])) if np.any(m) else 0.0


def _envelope(x, fs, lo, hi):
    sos = sps.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return np.abs(sps.hilbert(sps.sosfiltfilt(sos, x)))


def _longest_run(mask):
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return int(np.max(ends - starts)) if len(starts) else 0


def round_1(signal, fs):
    names = ["alpha_theta_ratio", "fast_slow_rhythm_ratio", "rhythm_center_hz", "background_slope",
             "alpha_over_background", "theta_over_background", "alpha_dominant_time", "longest_alpha_burst_s"]
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or fs < 80 or np.std(x) < 1e-9:
        return {k: 0.0 for k in names}
    x = x - np.median(x)
    x = x / np.std(x)

    f, p = _median_spectrum(x, fs)
    eps = 1e-10
    p = p + eps

    # The background is a line in log-log axes, fitted outside the theta and alpha rhythms.
    fit = ((f >= 2.0) & (f <= 3.5)) | ((f >= 15.0) & (f <= 35.0))
    lf = np.log10(np.maximum(f, 0.25))
    lp = np.log10(p)
    # Weights give the few slow bins and the many fast bins the same total influence.
    low = fit & (f < 5)
    high = fit & (f > 5)
    w = np.zeros(len(f))
    w[low] = 1.0 / np.sqrt(max(int(np.sum(low)), 1))
    w[high] = 1.0 / np.sqrt(max(int(np.sum(high)), 1))
    slope, offset = np.polyfit(lf[fit], lp[fit], 1, w=w[fit])
    line = offset + slope * lf
    excess = lp - line

    theta = _band_mean(f, p, 4.0, 8.0)
    alpha = _band_mean(f, p, 8.0, 13.0)
    slow = _band_mean(f, p, 5.0, 8.5)
    fast = _band_mean(f, p, 8.5, 12.0)

    # Centre of the rhythmic part between 5 and 13 Hz, after removal of the background.
    m = (f >= 5.0) & (f <= 13.0)
    pos = np.maximum(excess[m], 0.0) ** 2
    center = float((np.sum(f[m] * pos) + 9.0 * 1e-3) / (np.sum(pos) + 1e-3))

    # Envelopes smoothed over a quarter of a second.
    k = max(1, int(round(0.25 * fs)))
    kernel = np.ones(k) / k
    env_t = np.convolve(_envelope(x, fs, 4.0, 8.0), kernel, mode="same")
    env_a = np.convolve(_envelope(x, fs, 8.0, 13.0), kernel, mode="same")
    dominant = float(np.mean(env_a > env_t))

    # A burst is alpha power at least twice the power that the background alone would give in this band.
    band = (f >= 8.0) & (f <= 13.0)
    expected = float(np.mean(10.0 ** line[band])) * 5.0
    burst = (env_a ** 2) / 2.0 > 2.0 * expected + eps
    longest = _longest_run(burst) / float(fs)

    out = {
        "alpha_theta_ratio": float(np.log10(alpha / theta)),  # Log ratio of alpha to theta power in the median spectrum; it falls when the EEG slows, most strongly in Alzheimer's disease.
        "fast_slow_rhythm_ratio": float(np.log10(fast / slow)),  # Log ratio of power at 8.5-12 Hz to power at 5-8.5 Hz; it detects an alpha rhythm that has moved below its healthy frequency.
        "rhythm_center_hz": center,  # Centre frequency of the 5-13 Hz power that stands above the background; the dominant rhythm is often slower in Alzheimer's disease than in healthy people and frontotemporal dementia.
        "background_slope": float(slope),  # Slope of the background spectrum in log-log axes, fitted without theta and alpha; it shows the balance of slow and fast activity, which dementia can change.
        "alpha_over_background": float(np.mean(excess[(f >= 8.0) & (f < 13.0)])),  # Mean log height of alpha above the fitted background; healthy people with closed eyes should have a clear alpha peak, mainly at the back of the head.
        "theta_over_background": float(np.mean(excess[(f >= 4.0) & (f < 8.0)])),  # Mean log height of theta above the fitted background; a true theta increase points to dementia and is not confused with slow drift.
        "alpha_dominant_time": dominant,  # Share of the time in which the alpha envelope is larger than the theta envelope; it shows how steadily alpha leads and one large artifact changes it little.
        "longest_alpha_burst_s": float(longest),  # Longest time in seconds with alpha power above twice the background level; healthy alpha comes in long trains, while dementia tends to break them up.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}


def _local_excess(f, p):
    # Height of the log spectrum above a line through the bands just below and just above the rhythms.
    lf = np.log10(np.maximum(f, 0.25))
    lp = np.log10(p)
    low = (f >= 2.5) & (f <= 4.5)
    high = (f >= 14.0) & (f <= 20.0)
    x0, y0 = float(np.mean(lf[low])), float(np.mean(lp[low]))
    x1, y1 = float(np.mean(lf[high])), float(np.mean(lp[high]))
    slope = (y1 - y0) / (x1 - x0)
    excess = lp - (y0 + slope * (lf - x0))
    return np.convolve(excess, np.array([0.25, 0.5, 0.25]), mode="same")


def _lagged_coherence(x, fs, freq, cycles=3):
    # Consistency of the phase step between neighbouring pieces of three cycles; 1 is a perfect rhythm.
    n = int(round(cycles * fs / freq))
    step = max(1, n // 2)
    starts = np.arange(0, len(x) - 2 * n + 1, step)
    if n < 4 or len(starts) < 3:
        return 0.0
    t = np.arange(n)
    wave = np.hanning(n) * np.exp(-2j * np.pi * freq * t / fs)
    first = x[starts[:, None] + t[None, :]] @ wave
    second = x[starts[:, None] + n + t[None, :]] @ wave
    den = np.sqrt(np.sum(np.abs(first) ** 2) * np.sum(np.abs(second) ** 2))
    if den < 1e-12:
        return 0.0
    # The expected phase step is removed by nature of the sum: a constant step does not lower its size.
    return float(np.abs(np.sum(second * np.conj(first))) / den)


def round_2(signal, fs):
    names = ["rhythm_peak_hz", "rhythm_peak_height", "upper_lower_alpha_ratio", "beta_theta_ratio",
             "delta_theta_ratio", "alpha_waxing_contrast", "alpha_lagged_coherence", "rhythm_amplitude_log_uv"]
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or fs < 80 or np.std(x) < 1e-9:
        return {k: 0.0 for k in names}
    x = x - np.median(x)
    scale = float(np.std(x))
    z = x / scale

    f, p = _median_spectrum(z, fs)
    p = p + 1e-10

    excess = _local_excess(f, p)
    m = (f >= 5.0) & (f <= 13.0)
    e = excess[m]
    # Sharp weights follow the highest peak, but give a middle value when there is no peak.
    w = np.exp((e - np.max(e)) / 0.08)
    peak_hz = float(np.sum(w * f[m]) / np.sum(w))
    peak_height = float(np.max(e) - np.median(e))

    delta = _band_mean(f, p, 1.0, 4.0)
    theta = _band_mean(f, p, 4.0, 8.0)
    beta = _band_mean(f, p, 13.0, 25.0)
    lower = _band_mean(f, p, 7.5, 9.5)
    upper = _band_mean(f, p, 9.5, 12.5)

    # Envelopes without the ends, where the filter is less reliable.
    cut = int(round(0.25 * fs))
    k = max(1, int(round(0.25 * fs)))
    env_a = np.convolve(_envelope(z, fs, 8.0, 13.0), np.ones(k) / k, mode="same")[cut:-cut]
    q20, q90 = np.percentile(env_a, [20, 90])
    contrast = float(np.log10((q90 + 1e-6) / (q20 + 1e-6)))

    env_r = _envelope(z, fs, 5.0, 13.0)[cut:-cut]
    amplitude = float(np.log10(np.median(env_r) * scale + 1e-3))

    sos = sps.butter(2, [4.0, 20.0], btype="bandpass", fs=fs, output="sos")
    y = sps.sosfiltfilt(sos, z)
    coherence = float(np.mean([_lagged_coherence(y, fs, fr) for fr in (8.0, 9.0, 10.0, 11.0)]))

    out = {
        "rhythm_peak_hz": peak_hz,  # Frequency of the highest peak between 5 and 13 Hz above the local background; healthy people are often near 9-10 Hz and Alzheimer's disease shifts it lower.
        "rhythm_peak_height": peak_height,  # Height of that peak over the typical level between 5 and 13 Hz; a narrow, clear peak suggests a preserved rhythm and a low value means a flat spectrum, as in dementia.
        "upper_lower_alpha_ratio": float(np.log10(upper / lower)),  # Log ratio of power at 9.5-12.5 Hz to power at 7.5-9.5 Hz; it shows a mild slowing inside the alpha band that the alpha to theta ratio misses.
        "beta_theta_ratio": float(np.log10(beta / theta)),  # Log ratio of beta power up to 25 Hz to theta power; loss of beta with a rise of theta is typical of Alzheimer's disease and does not depend on alpha.
        "delta_theta_ratio": float(np.log10(delta / theta)),  # Log ratio of delta to theta power in the median spectrum; it shows which kind of slow activity dominates, which may separate the two dementias.
        "alpha_waxing_contrast": contrast,  # Log ratio of the strong to the weak moments of the alpha envelope; healthy alpha waxes and wanes in clear spindles, while weak alpha stays at a noise level.
        "alpha_lagged_coherence": coherence,  # How well the phase of 8-11 Hz activity predicts the phase three cycles later; it measures a true sustained rhythm independently of the total signal size.
        "rhythm_amplitude_log_uv": amplitude,  # Log of the median 5-13 Hz envelope in microvolts; it gives the real rhythm size that round 1 removed by scaling, and the median limits blinks.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}


def _cycle_table(y, fs):
    # Length in seconds and peak size of each cycle, between upward zero crossings with sub-sample positions.
    up = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if len(up) < 2:
        return np.zeros(0), np.zeros(0)
    pos = up + y[up] / (y[up] - y[up + 1])
    length = np.diff(pos) / float(fs)
    size = np.maximum.reduceat(np.abs(y), up)[:-1]
    ok = (length > 1.0 / 16.0) & (length < 1.0 / 3.0)
    return length[ok], size[ok]


def round_3(signal, fs):
    names = ["theta_amplitude_log_uv", "beta_amplitude_log_uv", "fast_background_slope", "rhythm_median_hz",
             "upper_lower_theta_ratio", "strong_cycle_hz", "strong_cycle_spread", "best_alpha_burst_over_beta"]
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or fs < 80 or np.std(x) < 1e-9:
        return {k: 0.0 for k in names}
    x = x - np.median(x)

    # The signal stays in microvolts, because its total size is mostly slow drift.
    f, p = _median_spectrum(x, fs)
    p = p + 1e-8

    # Slope of the fast background only, far from drift, theta and alpha.
    m = (f >= 18.0) & (f <= 38.0)
    fast_slope = float(np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0])

    # Frequency that halves the power between 4 and 20 Hz.
    m = (f >= 4.0) & (f <= 20.0)
    c = np.cumsum(p[m])
    median_hz = float(np.interp(0.5 * c[-1], c, f[m]))

    theta_low = _band_mean(f, p, 4.0, 6.0)
    theta_high = _band_mean(f, p, 6.0, 8.0)

    # Envelopes without the ends, where the filters are less reliable.
    cut = int(round(0.25 * fs))
    env_t = _envelope(x, fs, 4.0, 8.0)[cut:-cut]
    env_b = _envelope(x, fs, 13.0, 30.0)[cut:-cut]
    k = max(1, int(round(0.5 * fs)))
    env_a = np.convolve(_envelope(x, fs, 8.0, 13.0), np.ones(k) / k, mode="same")[cut:-cut]
    beta_size = float(np.median(env_b))
    burst = float(np.log10((np.percentile(env_a, 95) + 1e-3) / (beta_size + 1e-3)))

    # Single cycles of the 4-13 Hz activity; only the stronger half is used, where a rhythm is really present.
    sos = sps.butter(3, [4.0, 13.0], btype="bandpass", fs=fs, output="sos")
    y = sps.sosfiltfilt(sos, x)[cut:-cut]
    length, size = _cycle_table(y, fs)
    cycle_hz, spread = 0.0, 0.0
    if len(length) >= 4:
        strong = length[size >= np.median(size)]
        q25, q50, q75 = np.percentile(strong, [25, 50, 75])
        cycle_hz = float(1.0 / q50)
        spread = float((q75 - q25) / q50)

    out = {
        "theta_amplitude_log_uv": float(np.log10(np.median(env_t) + 1e-3)),  # Log of the median 4-8 Hz envelope in microvolts; real theta size rises in dementia, and drift or alpha cannot hide it as in a ratio.
        "beta_amplitude_log_uv": float(np.log10(beta_size + 1e-3)),  # Log of the median 13-30 Hz envelope in microvolts; fast activity tends to be lost in Alzheimer's disease and better kept in frontotemporal dementia.
        "fast_background_slope": fast_slope,  # Log-log slope of the spectrum from 18 to 38 Hz only; it describes the fast background without slow drift, and a flat value also reveals muscle activity.
        "rhythm_median_hz": median_hz,  # Frequency that splits the power between 4 and 20 Hz into two equal halves; it is a stable measure of general slowing that needs no clear peak and ignores drift.
        "upper_lower_theta_ratio": float(np.log10(theta_high / theta_low)),  # Log ratio of power at 6-8 Hz to power at 4-6 Hz; it separates an alpha rhythm that has slowed into theta from a true increase of slow theta.
        "strong_cycle_hz": cycle_hz,  # Typical frequency of the larger single cycles between 4 and 13 Hz; it reads the rhythm in its best moments, which are slower in dementia even when bursts are short.
        "strong_cycle_spread": spread,  # Relative spread of the lengths of these larger cycles; a healthy alpha train repeats the same length, while mixed theta and alpha gives irregular cycles.
        "best_alpha_burst_over_beta": burst,  # Log ratio of the strongest half-second alpha level to the median beta level; it finds the short alpha trains of healthy people without any threshold.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}
