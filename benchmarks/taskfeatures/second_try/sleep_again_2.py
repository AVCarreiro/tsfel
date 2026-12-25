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
