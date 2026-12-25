import numpy as np


def _log_ratio(a, b, eps):
    return float(np.log((a + eps) / (b + eps)))


def _clean_emg(x, fs):
    # Keep 20-450 Hz and remove narrow lines at the 50 and 60 Hz mains harmonics.
    n = x.size
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    spec = np.fft.rfft(x - np.mean(x))
    keep = (freqs >= 20.0) & (freqs <= min(450.0, 0.48 * fs))
    for mains in (50.0, 60.0):
        order = np.round(freqs / mains)
        near = np.abs(freqs - order * mains) <= 1.0
        keep &= ~(near & (order >= 1))
    spec = np.where(keep, spec, 0.0)
    return np.fft.irfft(spec, n), freqs, np.abs(spec) ** 2, keep


def _band_density(freqs, power, keep, lo, hi):
    mask = keep & (freqs >= lo) & (freqs < hi)
    if not np.any(mask):
        return 0.0
    return float(np.mean(power[mask]))


def _moving_rms(x, width):
    width = int(max(1, min(width, x.size)))
    total = np.concatenate(([0.0], np.cumsum(x ** 2)))
    mean_sq = (total[width:] - total[:-width]) / width
    return np.sqrt(np.maximum(mean_sq, 0.0))


def _turn_rate(x, fs, threshold):
    # Count successive peak-to-trough swings that are larger than the threshold.
    d = np.diff(x)
    idx = np.flatnonzero(d[:-1] * d[1:] < 0) + 1
    if idx.size < 2:
        return 0.0
    swings = np.abs(np.diff(x[idx]))
    return float(np.sum(swings > threshold) * fs / x.size)


def _local_fullness(x, width):
    width = int(max(4, min(width, x.size)))
    count = x.size // width
    parts = x[:count * width].reshape(count, width)
    rms = np.sqrt(np.mean(parts ** 2, axis=1))
    mav = np.mean(np.abs(parts), axis=1)
    good = rms > 1e-12
    if not np.any(good):
        return 0.0
    return float(np.median(mav[good] / rms[good]))


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    level = low_mid = high_mid = top_high = 0.0
    unsteady = drift = turns = fullness = 0.0
    level = float(np.log(1e-9))

    if x.size >= 64 and np.ptp(x) > 1e-12:
        y, freqs, power, keep = _clean_emg(x, fs)
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms > 1e-12:
            env = _moving_rms(y, round(0.1 * fs))
            mid_env = float(np.median(env))
            level = float(np.log(mid_env + 1e-9))

            low = _band_density(freqs, power, keep, 20.0, 60.0)
            mid = _band_density(freqs, power, keep, 60.0, 130.0)
            high = _band_density(freqs, power, keep, 130.0, 250.0)
            top = _band_density(freqs, power, keep, 250.0, 450.0)
            eps = 1e-6 * (low + mid + high + top) + 1e-300
            low_mid = _log_ratio(low, mid, eps)
            high_mid = _log_ratio(high, mid, eps)
            top_high = _log_ratio(top, high, eps)

            p10, p90 = np.percentile(env, [10, 90])
            unsteady = _log_ratio(float(p90), float(p10), 1e-3 * rms)

            third = max(1, y.size // 3)
            early = float(np.sqrt(np.mean(y[:third] ** 2)))
            late = float(np.sqrt(np.mean(y[-third:] ** 2)))
            drift = _log_ratio(late, early, 1e-3 * rms)

            turns = _turn_rate(y, fs, 0.5 * rms)
            fullness = _local_fullness(y, round(0.125 * fs))

    features = {
        "log_hold_level": level,
        # The log of the typical 20-450 Hz envelope, without mains hum or drift, says how hard the muscle under this electrode works, and the pattern of this over the four electrodes separates the gestures.
        "low_to_mid_band": low_mid,
        # The log ratio of power density at 20-60 Hz to 60-130 Hz is higher for deep or distant muscles, whose signal is smoothed by tissue, so it hints at which muscle is active whatever the gain.
        "high_to_mid_band": high_mid,
        # The log ratio of power density at 130-250 Hz to 60-130 Hz is higher when a muscle close to the electrode is active, which differs between wrist, finger and thumb gestures.
        "top_to_high_band": top_high,
        # The log ratio of power density at 250-450 Hz to 130-250 Hz rises when flat electrode noise dominates over muscle activity, so it marks the channels that are at rest in a gesture.
        "envelope_unsteadiness": unsteady,
        # The log ratio of the strong to the weak parts of the envelope shows how unevenly the force is held, which may differ between fine pinches and strong wrist or fist postures.
        "late_to_early_level": drift,
        # The log ratio of the level in the last third to the first third shows whether the muscle builds up or relaxes during the hold, which can differ between brief finger efforts and stable wrist postures.
        "large_turns_per_second": turns,
        # The number of swings per second larger than half the RMS counts substantial motor unit activity relative to the window itself, so it reflects recruitment without depending on the gain.
        "interference_fullness": fullness,
        # The typical ratio of mean absolute value to RMS in short pieces is high for a dense interference pattern and low for a few separate spikes, so it separates strongly from weakly recruited muscles.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in features.items()}
