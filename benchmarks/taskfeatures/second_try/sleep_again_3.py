import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _clean(x, fs):
    x = np.nan_to_num(np.asarray(x, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    need = int(4 * fs) + 1
    if x.size < need:
        x = np.pad(x, (0, need - x.size))
    return x - np.median(x)


def _band(x, fs, lo, hi):
    hi = min(hi, 0.45 * fs)
    lo = min(lo, 0.5 * hi)
    sos = sps.butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def _pieces_psd(x, fs):
    # Power density of 2 s pieces with a step of 1 s.
    n = int(2 * fs)
    step = max(1, int(fs))
    starts = np.arange(0, x.size - n + 1, step)
    seg = x[starts[:, None] + np.arange(n)[None, :]]
    seg = seg - seg.mean(axis=1, keepdims=True)
    win = np.hanning(n)
    p = np.abs(np.fft.rfft(seg * win, axis=1)) ** 2 * 2.0 / (fs * np.sum(win ** 2))
    return np.fft.rfftfreq(n, 1.0 / fs), p


def _density(f, p, lo, hi):
    m = (f >= lo) & (f <= hi)
    if not np.any(m):
        return np.zeros(p.shape[0])
    return p[:, m].mean(axis=1)


def _runs(mask):
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _slow_wave_share(x, fs):
    s = _band(x, fs, 0.5, 4.0)
    up = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    covered = 0
    for a, b in zip(up[:-1], up[1:]):
        if 0.4 * fs <= b - a <= 2.0 * fs:
            part = s[a:b + 1]
            if part.max() - part.min() > 75.0:
                covered += b - a
    return covered / x.size


def _spindle_share(x, fs):
    size = max(1, int(0.5 * fs))
    sigma = ndimage.uniform_filter1d(_band(x, fs, 11.5, 15.5) ** 2, size) / 4.0
    low = ndimage.uniform_filter1d(_band(x, fs, 7.5, 10.0) ** 2, size) / 2.5
    high = ndimage.uniform_filter1d(_band(x, fs, 17.5, 22.5) ** 2, size) / 5.0
    mask = sigma > 3.0 * (0.5 * (low + high) + 1e-6)
    a, b = _runs(mask)
    length = b - a
    good = (length >= 0.5 * fs) & (length <= 3.0 * fs)
    return float(np.sum(length[good])) / x.size


def _jump_rate(x, fs):
    s = _band(x, fs, 0.3, 8.0)
    lag = max(1, int(0.2 * fs))
    jump = np.abs(s[lag:] - s[:-lag])
    limit = max(4.0 * float(np.median(jump)), 20.0)
    peaks, _ = sps.find_peaks(jump, height=limit, distance=max(1, int(0.3 * fs)))
    return 60.0 * fs * len(peaks) / x.size


def _slope(f, spec):
    m = ((f >= 2) & (f <= 7)) | ((f >= 17) & (f <= min(40.0, 0.45 * f[-1] * 2)))
    if np.sum(m) < 3 or np.max(spec[m]) < 1e-9:
        return 0.0
    lx = np.log10(f[m])
    ly = np.log10(spec[m] + 1e-9)
    # Weights give equal importance to equal steps of log frequency.
    w = 1.0 / f[m]
    w = w / w.sum()
    dx = lx - np.sum(w * lx)
    dy = ly - np.sum(w * ly)
    return float(np.sum(w * dx * dy) / (np.sum(w * dx * dx) + 1e-12))


def round_1(signal, fs):
    fs = float(fs)
    x = _clean(signal, fs)
    f, p = _pieces_psd(x, fs)
    eps = 1e-6

    theta = _density(f, p, 4.0, 7.0) + eps
    alpha = _density(f, p, 8.0, 11.5) + eps
    beta = _density(f, p, 16.0, 25.0) + eps
    fast = _density(f, p, 25.0, 40.0) + eps
    alpha_excess = alpha / np.sqrt(theta * beta)

    roll = float(np.median(np.abs(_band(x, fs, 0.2, 0.7))))
    quick = float(np.median(np.abs(_band(x, fs, 1.0, 5.0))))

    out = {
        "slow_wave_time": _slow_wave_share(x, fs),  # Share of the window covered by single 0.5 to 2.5 Hz waves larger than 75 microvolts, which is the scoring rule for N3 and is low but not zero in N2.
        "spindle_time": _spindle_share(x, fs),  # Share of the window in 0.5 to 3 s bursts where 11.5 to 15.5 Hz power stands out from the bands on both sides, which marks the sleep spindles of N2.
        "alpha_time": float(np.mean(alpha_excess > 2.0)),  # Share of short pieces where alpha rises clearly above the background between theta and beta, which is high in relaxed wake and falls below half in N1.
        "theta_alpha_log_ratio": float(np.median(np.log10(theta / alpha))),  # Typical log ratio of theta to alpha power over short pieces, which grows when alpha gives way to theta from wake to N1 and REM.
        "background_slope": _slope(f, np.median(p, axis=0)),  # Slope of the log spectrum without the alpha and spindle range, which gets steeper from wake through N1 and N2 to N3.
        "fast_level_log": float(np.log10(np.median(fast))),  # Log of the typical 25 to 40 Hz power over short pieces, which is high with the muscle tone of wake and low in deep sleep and REM.
        "rapid_jump_rate": _jump_rate(x, fs),  # Number per minute of 0.2 s jumps much larger than the usual jump in the same window, which counts the rapid eye movements of REM and wake and the K-complexes of N2.
        "slow_roll_log_ratio": float(np.log10((roll + 0.01) / (quick + 0.01))),  # Log ratio of the typical 0.2 to 0.7 Hz size to the typical 1 to 5 Hz size, which rises with the slow rolling eye movements of N1.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _swing_sizes(s, n):
    # Peak-to-peak size of consecutive pieces with n samples.
    n = max(2, min(int(n), s.size))
    count = s.size // n
    parts = s[:count * n].reshape(count, n)
    return parts.max(axis=1) - parts.min(axis=1)


def _alpha_centre(f, spec):
    # Mean frequency of the power above a straight log-log background.
    low = float(np.mean(spec[(f >= 4.0) & (f <= 6.0)])) + 1e-6
    high = float(np.mean(spec[(f >= 16.0) & (f <= 20.0)])) + 1e-6
    slope = np.log(high / low) / np.log(17.9 / 4.9)
    m = (f >= 7.0) & (f <= 12.0)
    ground = low * (f[m] / 4.9) ** slope
    excess = np.maximum(spec[m] / ground - 1.0, 0.0)
    # The small constant pulls the result to 9.5 Hz when there is no peak.
    return float((np.sum(f[m] * excess) + 9.5 * 0.5) / (np.sum(excess) + 0.5))


def _shift_sharpness(x, fs):
    # Fastest 0.15 s change against the largest 1 s change, in the pieces with the largest shifts.
    s = _band(x, fs, 0.2, 8.0)
    short = max(1, int(0.15 * fs))
    long = max(2, int(fs))
    size = s.size - long
    quick = np.abs(s[short:] - s[:-short])[:size]
    wide = np.abs(s[long:] - s[:-long])[:size]
    n = max(1, min(int(3 * fs), size))
    count = size // n
    quick = quick[:count * n].reshape(count, n).max(axis=1)
    wide = wide[:count * n].reshape(count, n).max(axis=1)
    top = np.argsort(wide)[-max(1, int(np.ceil(0.4 * count))):]
    return float(np.median(quick[top] / (wide[top] + 1.0)))


def round_2(signal, fs):
    fs = float(fs)
    x = _clean(signal, fs)
    f, p = _pieces_psd(x, fs)
    eps = 1e-4

    delta = _density(f, p, 0.5, 3.0) + eps
    alpha = _density(f, p, 8.0, 11.5) + eps
    theta = _density(f, p, 4.0, 7.0) + eps
    sigma = _density(f, p, 11.5, 15.5) + eps
    below = _density(f, p, 8.0, 10.0) + eps
    above = _density(f, p, 17.5, 22.5) + eps
    beta = _density(f, p, 16.0, 25.0) + eps
    fast = _density(f, p, 30.0, 45.0) + eps

    swings = _swing_sizes(_band(x, fs, 0.5, 4.0), 2 * fs)
    typical_swing = float(np.median(swings))
    largest_swing = float(np.max(swings))

    alpha_log = np.log10(alpha / np.sqrt(theta * beta))
    spindle_log = np.log10(sigma / np.sqrt(below * above))

    out = {
        "delta_beta_log_ratio": float(np.median(np.log10(delta / beta))),  # Typical log ratio of 0.5 to 3 Hz power to 16 to 25 Hz power over short pieces, which rises steadily with sleep depth and does not depend on the overall size of a person's EEG.
        "typical_slow_swing_log": float(np.log10(typical_swing + 0.1)),  # Log of the typical peak-to-peak size of the 0.5 to 4 Hz signal in 2 s pieces, which grades N3 against N2 even in people or channels whose waves stay below the strict 75 microvolt limit.
        "isolated_swing_log_ratio": float(np.log10((largest_swing + 1.0) / (typical_swing + 1.0))),  # Log ratio of the largest slow swing to the typical one, which is high for the lone K-complexes of N2 and for single eye movements but low for the continuous slow waves of N3.
        "spindle_peak_excess": float(np.percentile(spindle_log, 90)),  # Strength of 11.5 to 15.5 Hz power over its neighbour bands in the strongest pieces, which detects even one weak spindle of N2 that a fixed threshold would miss.
        "alpha_peak_frequency": _alpha_centre(f, np.median(p, axis=0)),  # Centre frequency of the 7 to 12 Hz power above the background, which tends to be 1 to 2 Hz slower in REM and drowsy N1 than in wake.
        "alpha_change_range": float(np.percentile(alpha_log, 85) - np.percentile(alpha_log, 15)),  # Spread over time of the log alpha excess, which is large when alpha comes and goes in drowsy wake and N1 and small when it is steadily present or absent.
        "fast_beta_log_ratio": float(np.median(np.log10(fast / beta))),  # Typical log ratio of 30 to 45 Hz to 16 to 25 Hz power, which is raised by the flat muscle spectrum of wake and lower when the muscles relax in REM and other sleep.
        "shift_sharpness": _shift_sharpness(x, fs),  # Part of the largest 1 s shifts that is completed within 0.15 s, which is high for the rapid eye movements of REM and wake and low for the slow rolling eyes of N1.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _piece_swings(s, fs):
    # Peak-to-peak size in the same 2 s pieces with 1 s step as _pieces_psd.
    n = int(2 * fs)
    step = max(1, int(fs))
    starts = np.arange(0, s.size - n + 1, step)
    seg = s[starts[:, None] + np.arange(n)[None, :]]
    return seg.max(axis=1) - seg.min(axis=1)


def _k_contrast(x, fs):
    # Best match to a one-second, two-phase wave against the usual match.
    s = _band(x, fs, 0.4, 6.0)
    n = max(8, int(1.2 * fs))
    t = (np.arange(n) + 0.5) / n
    shape = np.sin(2 * np.pi * t) * np.sin(np.pi * t)
    shape = shape / np.sum(np.abs(shape))
    match = np.abs(sps.fftconvolve(s, shape, mode="same"))
    return float(np.log10((np.max(match) + 1.0) / (np.median(match) + 1.0)))


def _sigma_contrast(x, fs):
    # Strongest sigma moment against the usual one, after removing broadband bursts.
    size = max(1, int(0.6 * fs))
    sigma = ndimage.uniform_filter1d(_band(x, fs, 11.5, 15.5) ** 2, size) / 4.0
    high = ndimage.uniform_filter1d(_band(x, fs, 18.0, 25.0) ** 2, size) / 7.0
    low = ndimage.uniform_filter1d(_band(x, fs, 6.0, 9.5) ** 2, size) / 3.5
    sigma = np.maximum(sigma, 0.0)
    around = np.sqrt(np.maximum(high, 0.0) * np.maximum(low, 0.0))
    usual_sigma = float(np.median(sigma)) + 0.01
    usual_around = float(np.median(around)) + 0.01
    gain = np.log10((sigma + 0.01) / usual_sigma)
    gain_around = np.log10((around + 0.01) / usual_around)
    return float(np.percentile(gain - np.maximum(gain_around, 0.0), 98))


def _step_hold(x, fs):
    # Part of the fastest shifts that is still present shortly afterwards.
    s = _band(x, fs, 0.2, 10.0)
    lag = max(1, int(0.15 * fs))
    a = max(1, int(0.2 * fs))
    b = max(a + 1, int(0.45 * fs))
    jump = np.abs(s[lag:] - s[:-lag])
    jump[:b] = 0.0
    jump[max(0, s.size - lag - b):] = 0.0
    peaks, info = sps.find_peaks(jump, height=1e-3, distance=max(1, int(0.8 * fs)))
    if len(peaks) == 0:
        return 0.0
    top = peaks[np.argsort(info["peak_heights"])[-6:]]
    held = []
    for i in top:
        before = np.median(s[i - b:i - a + lag // 2 + 1])
        after = np.median(s[i + lag + a // 2:i + lag + b])
        change = s[i + lag] - s[i]
        held.append((after - before) * np.sign(change) / (abs(change) + 1.0))
    return float(np.clip(np.median(held), -2.0, 2.0))


def round_3(signal, fs):
    fs = float(fs)
    x = _clean(signal, fs)
    f, p = _pieces_psd(x, fs)
    eps = 1e-4

    slow = _density(f, p, 0.5, 2.0) + eps
    delta = _density(f, p, 0.5, 4.0) + eps
    theta = _density(f, p, 4.0, 7.5) + eps
    alpha = _density(f, p, 8.0, 11.5) + eps
    beta = _density(f, p, 16.0, 25.0) + eps
    fast = _density(f, p, 28.0, 45.0) + eps

    swings = _piece_swings(_band(x, fs, 0.5, 4.0), fs)
    mixed = (swings < 50.0) & (theta > 1.2 * alpha)

    # A median over three pieces bridges single gaps in the alpha rhythm.
    alpha_excess = ndimage.median_filter(alpha / np.sqrt(theta * beta), size=3, mode="nearest")
    a, b = _runs(alpha_excess > 1.6)
    longest = float(np.max(b - a)) if len(a) else 0.0

    delta_log = np.log10(delta)
    fast_log = np.log10(fast)

    out = {
        "theta_slow_log_ratio": float(np.median(np.log10(theta / slow))),  # Typical log ratio of 4 to 7.5 Hz to 0.5 to 2 Hz power over short pieces, which is higher in the mixed theta activity of N1 and REM than in the slow activity of N2 and N3.
        "low_mixed_time": float(np.mean(mixed)),  # Share of short pieces with slow swings below 50 microvolts and theta above alpha, which follows the scoring rule for the low-voltage mixed EEG of N1 and REM.
        "k_complex_contrast": _k_contrast(x, fs),  # Log ratio of the best to the usual match with a two-phase wave of about one second, which is high when a lone K-complex of N2 stands out from a quieter background.
        "spindle_burst_contrast": _sigma_contrast(x, fs),  # Log rise of the strongest 11.5 to 15.5 Hz moments above the usual level of the same window after subtracting broadband bursts, which shows the brief spindles of N2 regardless of a person's EEG size.
        "delta_unsteadiness": float(np.percentile(delta_log, 85) - np.percentile(delta_log, 15)),  # Spread over time of the log 0.5 to 4 Hz power, which is large when K-complexes come and go in N2 and smaller in the continuous slow waves of N3.
        "muscle_burst_contrast": float(np.percentile(fast_log, 95) - np.median(fast_log)),  # Log rise of the strongest 28 to 45 Hz pieces above the typical piece, which is high for the movements and brief arousals of wake and N1 and low in steady deep sleep.
        "longest_alpha_run": longest / max(1, alpha_excess.size),  # Longest unbroken stretch of clear alpha as a share of the window, which is long in relaxed wake but short when alpha breaks up in N1.
        "fast_shift_hold": _step_hold(x, fs),  # Part of the fastest shifts that remains a few tenths of a second later, which is higher for eye movements that jump and stay in REM and wake than for blinks and K-complexes that swing back.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
