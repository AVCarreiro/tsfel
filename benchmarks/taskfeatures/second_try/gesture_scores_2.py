import numpy as np
from scipy.signal import find_peaks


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


def _band_signal(y, fs, lo, hi):
    # Keep only one band of the already cleaned signal.
    freqs = np.fft.rfftfreq(y.size, 1.0 / fs)
    spec = np.fft.rfft(y)
    spec = np.where((freqs >= lo) & (freqs < hi), spec, 0.0)
    return np.fft.irfft(spec, y.size)


def _spike_shape(y, fs, count):
    # Average the largest spikes, turned upright, and return the width of the
    # main peak in ms and the depth of the deepest opposite lobe next to it.
    half = max(3, int(round(0.012 * fs)))
    if y.size < 4 * half:
        return 0.0, 0.0
    gap = max(1, int(round(0.01 * fs)))
    size = np.abs(y)
    peaks, _ = find_peaks(size, distance=gap)
    peaks = peaks[(peaks >= half) & (peaks < y.size - half)]
    if peaks.size < 3:
        return 0.0, 0.0
    best = peaks[np.argsort(size[peaks])[::-1][:count]]
    parts = y[best[:, None] + np.arange(-half, half + 1)[None, :]]
    height = size[best]
    good = height > 1e-12
    if not np.any(good):
        return 0.0, 0.0
    shape = np.mean(parts[good] / y[best][good][:, None], axis=0)

    width = 0.0
    for side in (shape[half:], shape[half::-1]):
        below = np.flatnonzero(side < 0.5)
        if below.size == 0 or below[0] == 0:
            width += float(half)
            continue
        k = int(below[0])
        step = float(side[k - 1] - side[k])
        width += k - 1 + (float(side[k - 1]) - 0.5) / max(step, 1e-9)
    return float(1000.0 * width / fs), float(max(0.0, -np.min(shape)))


def _polarity(y, fs, eps):
    # Compare the typical largest upward peaks with the largest downward ones.
    gap = max(1, int(round(0.01 * fs)))
    tops = []
    for z in (y, -y):
        peaks, _ = find_peaks(z, height=0.0, distance=gap)
        if peaks.size < 3:
            return 0.0
        heights = np.sort(z[peaks])[::-1]
        tops.append(float(np.mean(heights[:max(3, heights.size // 5)])))
    return _log_ratio(tops[0], tops[1], eps)


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    fast_level = float(np.log(1e-9))
    low_split = mid_split = high_split = 0.0
    fast_fullness = width = lobe = polarity = 0.0

    if x.size >= 64 and np.ptp(x) > 1e-12:
        y, freqs, power, keep = _clean_emg(x, fs)
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms > 1e-12:
            fast = _band_signal(y, fs, 130.0, 450.0)
            env = _moving_rms(fast, round(0.1 * fs))
            fast_level = float(np.log(float(np.median(env)) + 1e-9))
            fast_fullness = _local_fullness(fast, round(0.125 * fs))

            edges = (20.0, 35.0, 60.0, 90.0, 130.0, 180.0, 250.0)
            dens = [_band_density(freqs, power, keep, lo, hi)
                    for lo, hi in zip(edges[:-1], edges[1:])]
            eps = 1e-6 * sum(dens) + 1e-300
            low_split = _log_ratio(dens[0], dens[1], eps)
            mid_split = _log_ratio(dens[3], dens[2], eps)
            high_split = _log_ratio(dens[5], dens[4], eps)

            width, lobe = _spike_shape(y, fs, 25)
            polarity = _polarity(y, fs, 1e-3 * rms)

    features = {
        "log_fast_hold_level": fast_level,
        # The log of the typical 130-450 Hz envelope says how hard the muscle right under the electrode works, with less crosstalk from deep or distant muscles, so it should localise finger and thumb activity better than the full-band level.
        "upper_to_lower_mid_band": mid_split,
        # The log ratio of power density at 90-130 Hz to 60-90 Hz shows on which side of the main EMG hump the energy lies, which refines the useful mid band and should shift between a fist, a pinch and an open hand.
        "upper_to_lower_high_band": high_split,
        # The log ratio of power density at 180-250 Hz to 130-180 Hz tells how steeply the spectrum falls after its hump, which depends on the depth and fibre speed of the active muscle and so on the gesture.
        "lower_to_upper_low_band": low_split,
        # The log ratio of power density at 20-35 Hz to 35-60 Hz is higher when slow firing rhythm and smoothed distant activity dominate, which should separate light finger efforts from a full grip.
        "fast_band_fullness": fast_fullness,
        # The typical ratio of mean absolute value to RMS in short pieces of the 130-450 Hz signal is low when a few near motor units stand out as spikes, as in a light pinch, and high for dense activity or plain noise.
        "large_spike_width_ms": width,
        # The width at half height of the average large spike is short for near muscles and long for deep ones, so it indicates which muscle makes the strongest activity without depending on the gain.
        "opposite_lobe_depth": lobe,
        # The depth of the opposite lobe beside the average large spike, relative to its peak, describes the shape of the motor unit potentials, which changes with the position of the active muscle under the electrode.
        "peak_polarity_balance": polarity,
        # The log ratio of the largest upward peaks to the largest downward peaks shows which way the strongest potentials point, which can differ between the finger, thumb and wrist muscles seen by the same electrode.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in features.items()}
