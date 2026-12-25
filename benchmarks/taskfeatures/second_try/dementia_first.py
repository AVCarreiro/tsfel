import numpy as np
from scipy import signal as sps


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
