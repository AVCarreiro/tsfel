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


def _wave_sizes(x, fs):
    # Peak-to-peak size of the 0.5 to 3 Hz waves in a sliding 1.5 s window.
    s = _band(x, fs, 0.5, 3.0)
    size = max(3, int(1.5 * fs))
    span = ndimage.maximum_filter1d(s, size) - ndimage.minimum_filter1d(s, size)
    return span[::max(1, int(0.1 * fs))]


def _sigma_peak(x, fs):
    # Strongest 0.5 s of spindle power against the bands on both sides, in log units.
    size = max(1, int(0.5 * fs))
    sigma = ndimage.uniform_filter1d(_band(x, fs, 11.5, 15.5) ** 2, size) / 4.0
    low = ndimage.uniform_filter1d(_band(x, fs, 7.5, 10.0) ** 2, size) / 2.5
    high = ndimage.uniform_filter1d(_band(x, fs, 17.5, 22.5) ** 2, size) / 5.0
    sigma, low, high = [np.maximum(v, 0.0) + 1e-3 for v in (sigma, low, high)]
    ratio = np.log10(sigma) - 0.5 * (np.log10(low) + np.log10(high))
    return float(np.percentile(ratio, 97))


def _step_sharpness(x, fs):
    # Part of each large, lasting level change that is finished within about 0.12 s.
    s = _band(x, fs, 0.1, 15.0)
    n = s.size
    far = max(2, int(0.2 * fs))
    near = max(1, int(0.06 * fs))
    level = ndimage.uniform_filter1d(s, max(1, int(0.3 * fs)))
    mid = np.arange(far, n - far)
    step = level[mid + far] - level[mid - far]
    fast = s[mid + near] - s[mid - near]
    peaks, _ = sps.find_peaks(np.abs(step), distance=max(1, int(0.5 * fs)))
    if len(peaks) == 0:
        return 0.0
    top = peaks[np.argsort(np.abs(step[peaks]))[-6:]]
    part = fast[top] * np.sign(step[top]) / (np.abs(step[top]) + 1.0)
    return float(np.clip(np.median(part), -3.0, 3.0))


def round_2(signal, fs):
    fs = float(fs)
    x = _clean(signal, fs)
    f, p = _pieces_psd(x, fs)
    eps = 1e-3

    slow = _density(f, p, 0.5, 1.5) + eps
    saw = _density(f, p, 2.5, 6.0) + eps
    theta = _density(f, p, 4.0, 7.0) + eps
    alpha = _density(f, p, 8.0, 11.5) + eps
    alpha_low = _density(f, p, 7.5, 9.0) + eps
    alpha_high = _density(f, p, 10.0, 11.5) + eps
    sigma = _density(f, p, 12.0, 15.0) + eps
    beta = _density(f, p, 18.0, 30.0) + eps

    sizes = _wave_sizes(x, fs)
    quiet = float(np.percentile(sizes, 20))
    typical = float(np.median(sizes))
    largest = float(np.max(sizes))

    # Three pieces in a row are averaged, so one odd piece counts less.
    alpha_course = ndimage.uniform_filter1d(np.log10(alpha / np.sqrt(theta * beta)), 3)
    saw_course = ndimage.uniform_filter1d(np.log10(saw / np.sqrt(slow * alpha)), 3)

    out = {
        "quiet_wave_size_log": float(np.log10(quiet + 1.0)),  # Log of the 0.5 to 3 Hz wave size in the calmest fifth of the window, which rises steadily from REM and N1 through N2 to N3 and ignores single blinks and movements.
        "largest_wave_contrast": float(np.log10((largest + 1.0) / (typical + 1.0))),  # Log ratio of the largest slow wave to the typical one, which is high when a K-complex stands alone on a calm background as in N2 but not in N1 or REM.
        "sigma_peak_excess": _sigma_peak(x, fs),  # Log height of the strongest spindle-band moments over the bands on both sides, which shows even one weak or short spindle and so separates N2 from N1 and REM without a fixed threshold.
        "beta_sigma_log_ratio": float(np.median(np.log10(beta / sigma))),  # Typical log ratio of 18 to 30 Hz power to 12 to 15 Hz power, which is high in wake, N1 and REM and drops in N2 when spindle activity grows and beta fades.
        "alpha_speed_log_ratio": float(np.median(np.log10(alpha_high / alpha_low))),  # Typical log ratio of fast alpha to slow alpha power, which is lower in REM and drowsiness because their alpha is about 1 to 2 Hz slower than in wake.
        "alpha_swing": float(np.percentile(alpha_course, 90) - np.percentile(alpha_course, 10)),  # Spread over the window of alpha above its background, which is large in N1 when alpha breaks off or returns and small when it is steadily present in wake or absent in REM.
        "sawtooth_peak": float(np.max(saw_course)),  # Strongest 4 s stretch of 2.5 to 6 Hz power against slow delta and alpha, which rises with the sawtooth waves of REM and the theta runs of N1 but not with the slow waves of N2.
        "step_sharpness": _step_sharpness(x, fs),  # Share of the largest lasting level shifts that is completed within 0.12 s, which is high for the rapid eye movements of REM and wake and low for the slow rolling eyes of N1.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _line_slope(f, spec, lo, hi):
    # Slope of the log spectrum against log frequency between lo and hi.
    m = (f >= lo) & (f <= hi)
    if np.sum(m) < 3:
        return 0.0
    lx = np.log10(f[m])
    ly = np.log10(spec[m] + 1e-6)
    dx = lx - lx.mean()
    return float(np.sum(dx * (ly - ly.mean())) / (np.sum(dx * dx) + 1e-12))


def _lone_wave_rate(x, fs):
    # Large slow waves per minute whose neighbours on both sides are much smaller.
    s = _band(x, fs, 0.5, 4.0)
    up = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    if len(up) < 4:
        return 0.0
    size = np.array([np.ptp(s[a:b + 1]) for a, b in zip(up[:-1], up[1:])])
    length = np.diff(up) / fs
    padded = np.concatenate(([0.0, 0.0], size, [0.0, 0.0]))
    before = np.maximum(padded[:-4], padded[1:-3])
    after = np.maximum(padded[3:-1], padded[4:])
    # One neighbour may be fairly large, because a K-complex can spread over two waves.
    calm = np.minimum(before, after) < 0.5 * size
    calm &= np.maximum(before, after) < 0.8 * size
    big = size > max(50.0, 2.0 * float(np.median(size)))
    good = big & calm & (length >= 0.4) & (length <= 2.0)
    return 60.0 * fs * float(np.sum(good)) / x.size


def _longest_calm(x, fs):
    # Longest part of the window without a rapid jump, as a share of the window.
    s = _band(x, fs, 0.3, 8.0)
    lag = max(1, int(0.2 * fs))
    jump = np.abs(s[lag:] - s[:-lag])
    limit = max(4.0 * float(np.median(jump)), 20.0)
    peaks, _ = sps.find_peaks(jump, height=limit, distance=max(1, int(0.3 * fs)))
    edges = np.concatenate(([0], peaks, [jump.size]))
    return float(np.max(np.diff(edges))) / max(1, jump.size)


def _burst_contrast(x, fs, lo, hi, seconds, top):
    # Log ratio of the strongest moments of a band to its usual level.
    size = max(1, int(seconds * fs))
    power = ndimage.uniform_filter1d(_band(x, fs, lo, hi) ** 2, size)
    power = np.maximum(power, 0.0) + 1e-3
    return float(np.log10(np.percentile(power, top) / np.median(power)))


def round_3(signal, fs):
    fs = float(fs)
    x = _clean(signal, fs)
    f, p = _pieces_psd(x, fs)
    eps = 1e-3

    slowest = _density(f, p, 0.5, 1.0) + eps
    delta = _density(f, p, 1.0, 3.0) + eps
    delta_fast = _density(f, p, 2.0, 4.0) + eps
    theta = _density(f, p, 4.0, 7.5) + eps
    beta = _density(f, p, 16.0, 30.0) + eps

    # The third of the pieces with the least delta has few blinks, eye movements and K-complexes.
    calm = delta <= np.percentile(delta, 33)
    calm_ratio = np.log10(theta[calm] / delta[calm])

    out = {
        "high_background_slope": _line_slope(f, np.median(p, axis=0), 25.0, min(45.0, 0.45 * fs)),  # Slope of the log spectrum from 25 to 45 Hz alone, which reflects arousal and muscle tone and so should separate REM from wake and N1 where the wide slope mixes in slow waves.
        "lone_wave_rate": _lone_wave_rate(x, fs),  # Number per minute of large slow waves with much smaller neighbours, which counts the K-complexes of N2 but not the rows of slow waves in N3 or the low waves of N1 and REM.
        "slow_delta_log_ratio": float(np.median(np.log10(slowest / delta_fast))),  # Typical log ratio of 0.5 to 1 Hz power to 2 to 4 Hz power, which describes the speed of the slow waves without their size and should help to separate N3 from N2 when amplitude differs between people.
        "calm_theta_delta_log_ratio": float(np.median(calm_ratio)),  # Log ratio of theta to delta power in the third of the window with the least delta, which shows the background without blinks and K-complexes and should be higher in N1 and REM than in N2.
        "sigma_burst_contrast": _burst_contrast(x, fs, 11.5, 15.5, 0.5, 96),  # Log ratio of the strongest 12 to 15 Hz moments to the usual level of the same band, which is high when spindles come and go in N2 and lower when the band is steady in REM and N1.
        "sharp_theta_contrast": _burst_contrast(x, fs, 3.5, 9.0, 0.25, 98),  # Log ratio of the strongest quarter seconds of 3.5 to 9 Hz power to the usual level, which rises with the single sharp vertex waves of late N1 and is lower in the even background of REM.
        "longest_calm_share": _longest_calm(x, fs),  # Longest stretch without a rapid jump as a share of the window, which is long in N1 and quiet sleep, short with the constant eye movements of wake and in between when REM has them in clusters.
        "beta_floor_log": float(np.log10(np.percentile(beta, 15))),  # Log of the 16 to 30 Hz power in the quietest pieces, which ignores short movements and arousals and falls from wake through N1 to the deeper stages.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
