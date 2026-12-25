import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _median_psd(x, fs):
    # Median over short overlapping pieces, so that a blink or a muscle burst has little weight.
    nper = int(min(len(x), max(8, round(2 * fs))))
    nfft = int(max(nper, round(4 * fs)))
    f, p = sps.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2,
                     nfft=nfft, detrend="linear", average="median")
    return f, p + 1e-6 * np.mean(p) + 1e-12


def _band(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(np.mean(p[m])) if np.any(m) else 1e-12


def _log_ratio(a, b):
    return float(np.log((a + 1e-12) / (b + 1e-12)))


def _background(f, p):
    # Straight line in log-log axes, fitted outside the 5-14 Hz range where the main rhythm sits.
    m = ((f >= 2) & (f <= 5)) | ((f >= 14) & (f <= 35))
    if np.sum(m) < 3:
        return 0.0, float(np.mean(np.log(p)))
    # Weights of 1/sqrt(f) give each octave equal influence in the squared error.
    slope, offset = np.polyfit(np.log(f[m]), np.log(p[m]), 1, w=1.0 / np.sqrt(f[m]))
    return float(slope), float(offset)


def _main_peak(f, p, slope, offset):
    # Frequency and height of the largest bump above the background between 5 and 13 Hz.
    m = (f >= 5) & (f <= 13)
    if np.sum(m) < 3:
        return 9.0, 0.0
    ff = f[m]
    excess = np.log(p[m]) - (slope * np.log(ff) + offset)
    k = int(np.argmax(excess))
    height = float(excess[k])
    near = np.abs(ff - ff[k]) <= 1.5
    w = np.maximum(excess[near], 0.0) ** 2
    if height <= 0 or np.sum(w) <= 1e-12:
        return 9.0, height
    return float(np.sum(w * ff[near]) / np.sum(w)), height


def _envelope(x, fs, lo, hi):
    # Size of one rhythm over time: band-pass with soft 1 Hz edges and analytic signal, in one FFT.
    n = len(x)
    f = np.fft.fftfreq(n, 1.0 / fs)
    gain = np.interp(f, [lo - 0.5, lo + 0.5, hi - 0.5, hi + 0.5], [0.0, 1.0, 1.0, 0.0])
    env = np.abs(np.fft.ifft(2.0 * gain * np.fft.fft(x)))
    # The FFT joins the end to the start, so the borders are left out.
    cut = int(min(round(0.4 * fs), n // 4))
    return env[cut:n - cut]


def _mean_run(mask, fs, shortest):
    # Mean length in seconds of the runs of True that last at least `shortest` seconds.
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    runs = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) / fs
    runs = runs[runs >= shortest]
    return float(np.mean(runs)) if len(runs) else 0.0


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    peak_freq, peak_height, slope = 9.0, 0.0, 0.0
    theta_alpha, alpha_split, beta_slow = 0.0, 0.0, 0.0
    alpha_time, alpha_run = 0.0, 0.0

    if len(x) >= 16 and np.std(x) > 1e-9:
        x = sps.detrend(x)
        f, p = _median_psd(x, fs)

        slope, offset = _background(f, p)
        peak_freq, peak_height = _main_peak(f, p, slope, offset)

        theta_alpha = _log_ratio(_band(f, p, 4, 8), _band(f, p, 8, 13))
        alpha_split = _log_ratio(_band(f, p, 10, 13), _band(f, p, 7, 10))
        beta_slow = _log_ratio(_band(f, p, 13, 25), _band(f, p, 2, 8))

        env_theta = _envelope(x, fs, 4, 8)
        env_alpha = _envelope(x, fs, 8, 13)
        alpha_time = float(np.mean(env_alpha > env_theta))
        alpha_run = _mean_run(env_alpha > np.median(env_alpha), fs, 0.1)

    feats = {
        "main_rhythm_freq": peak_freq,  # Frequency in Hz of the strongest bump above the background from 5 to 13 Hz, which should help because the resting rhythm slows clearly in Alzheimer's disease and less in frontotemporal dementia.
        "main_rhythm_height": peak_height,  # Log height of that bump above the fitted background, which should help because the eyes-closed rhythm is weaker in dementia, whatever the overall signal size of the person.
        "background_slope": slope,  # Slope of the background in log-log axes, fitted outside the main rhythm, which should help because dementia can change the balance of slow and fast non-rhythmic activity.
        "theta_alpha_log_ratio": theta_alpha,  # Log of theta power over alpha power from a median spectrum, which should help because a shift from alpha to theta is the best-known EEG sign of Alzheimer's disease.
        "fast_slow_alpha_log_ratio": alpha_split,  # Log of power at 10-13 Hz over power at 7-10 Hz, which should help because mild slowing moves power inside the alpha range before theta clearly rises.
        "beta_slow_log_ratio": beta_slow,  # Log of beta power at 13-25 Hz over slow power at 2-8 Hz, which should help because Alzheimer's disease loses fast activity and gains slow activity, while the limit of 25 Hz keeps out much of the muscle noise.
        "alpha_dominant_time": alpha_time,  # Share of time in which the alpha envelope is larger than the theta envelope, which should help because healthy people hold alpha for most of the window and a few large bursts or blinks cannot dominate a share of time.
        "alpha_burst_seconds": alpha_run,  # Mean length in seconds of the periods with alpha above its own median, which should help because healthy alpha waxes and wanes in long spindles while weak alpha breaks into short pieces.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in feats.items()}


# Second look at round 1:
# - The slowing of the rhythm is the strongest idea, but one spectral peak jumps when the rhythm is weak or double.
#   Here the frequency is followed over time instead, which also shows how stable it is.
# - Theta over alpha rises in healthy people who get drowsy, so it is measured again in the best moments only.
# - Splitting alpha misses rhythms that already slowed below 7 Hz, and one slope mixes delta, theta and beta changes.
# - The run length above the median depends mostly on the filter width, so the depth of waxing and waning is added.


def _rhythm_freq_track(x, fs, lo, hi, seconds):
    # Frequency in Hz over time inside a band, averaged over short pieces with weight on the large cycles.
    n = len(x)
    f = np.fft.fftfreq(n, 1.0 / fs)
    gain = np.interp(f, [lo - 0.5, lo + 0.5, hi - 0.5, hi + 0.5], [0.0, 1.0, 1.0, 0.0])
    z = np.fft.ifft(2.0 * gain * np.fft.fft(x))
    step = z[1:] * np.conj(z[:-1])
    size = int(max(1, min(round(seconds * fs), len(step))))
    re = ndimage.uniform_filter1d(step.real, size, mode="nearest")
    im = ndimage.uniform_filter1d(step.imag, size, mode="nearest")
    cut = int(min(round(0.4 * fs), n // 4))
    track = np.arctan2(im, re)[cut:len(step) - cut] * fs / (2.0 * np.pi)
    return np.clip(track, lo - 0.5, hi + 0.5)


def _smooth(v, fs, seconds):
    size = int(max(1, min(round(seconds * fs), len(v))))
    return ndimage.uniform_filter1d(v, size, mode="nearest")


def _safe_corr(a, b):
    a = a - np.mean(a)
    b = b - np.mean(b)
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 1e-12 else 0.0


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    freq_mid, freq_spread = 8.5, 0.0
    theta_split, delta_theta, beta_split = 0.0, 0.0, 0.0
    best_ratio, alpha_depth, alpha_beta = 0.0, 0.0, 0.0

    if len(x) >= 16 and np.std(x) > 1e-9:
        x = sps.detrend(x)
        f, p = _median_psd(x, fs)

        theta_split = _log_ratio(_band(f, p, 6, 8), _band(f, p, 4, 6))
        delta_theta = _log_ratio(_band(f, p, 2, 4), _band(f, p, 4, 8))
        beta_split = _log_ratio(_band(f, p, 20, 30), _band(f, p, 13, 20))

        track = _rhythm_freq_track(x, fs, 4, 13, 0.5)
        q25, freq_mid, q75 = np.percentile(track, [25, 50, 75])
        freq_spread = q75 - q25

        env_theta = _envelope(x, fs, 4, 8)
        env_alpha = _envelope(x, fs, 8, 13)
        env_beta = _envelope(x, fs, 15, 25)

        # Power in 1 s pieces, so that single cycles do not decide which moments are the best.
        pow_theta = _smooth(env_theta ** 2, fs, 1.0)
        pow_alpha = _smooth(env_alpha ** 2, fs, 1.0)
        tiny = 1e-6 * float(np.mean(x ** 2)) + 1e-12
        ratio = np.log((np.maximum(pow_theta, 0.0) + tiny) / (np.maximum(pow_alpha, 0.0) + tiny))
        best_ratio = np.percentile(ratio, 15)

        slow_alpha = _smooth(env_alpha, fs, 0.5)
        a10, a50, a90 = np.percentile(slow_alpha, [10, 50, 90])
        alpha_depth = (a90 - a10) / (a50 + np.sqrt(tiny))

        small = np.sqrt(tiny)
        log_alpha = np.log(np.maximum(_smooth(env_alpha, fs, 0.25), 0.0) + small)
        log_beta = np.log(np.maximum(_smooth(env_beta, fs, 0.25), 0.0) + small)
        alpha_beta = _safe_corr(log_alpha, log_beta)

    feats = {
        "rhythm_freq_median": freq_mid,  # Median over time of the momentary frequency in Hz between 4 and 13 Hz, which should help because it shows the slowing in Alzheimer's disease without depending on one clear spectral peak.
        "rhythm_freq_spread": freq_spread,  # Interquartile range in Hz of that momentary frequency, which should help because a healthy rhythm stays near one frequency while a weak rhythm in dementia wanders between theta and alpha.
        "upper_lower_theta_log_ratio": theta_split,  # Log of power at 6-8 Hz over power at 4-6 Hz, which should help because a main rhythm that has slowed below alpha fills upper theta, unlike a general rise of slow activity.
        "delta_theta_log_ratio": delta_theta,  # Log of delta power at 2-4 Hz over theta power at 4-8 Hz, which should help because the two dementias may differ in which slow band rises, and starting at 2 Hz limits blinks.
        "high_low_beta_log_ratio": beta_split,  # Log of power at 20-30 Hz over power at 13-20 Hz, which should help because the loss of fast activity may differ between the dementias and round 1 only used beta as a whole.
        "best_moment_theta_alpha": best_ratio,  # The 15th percentile over time of the log ratio of theta to alpha power, which should help because healthy people reach clear alpha in their best moments even when drowsy, while Alzheimer's patients do not.
        "alpha_waxing_depth": alpha_depth,  # Range from the 10th to the 90th percentile of the smoothed alpha envelope divided by its median, which should help because healthy alpha swells and fades strongly while reduced alpha stays flat.
        "alpha_beta_envelope_corr": alpha_beta,  # Correlation over time between the log sizes of alpha and beta at 15-25 Hz, which should help because in healthy people beta partly rises and falls with alpha, and this link may weaken in dementia.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in feats.items()}
