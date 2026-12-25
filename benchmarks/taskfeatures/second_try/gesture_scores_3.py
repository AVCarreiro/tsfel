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


def _hump(freqs, power, keep, fs):
    # Peak frequency of the smoothed spectrum, and log width of its middle half.
    mask = keep & (freqs >= 20.0) & (freqs <= 250.0)
    if np.count_nonzero(mask) < 8:
        return 0.0, 0.0
    step = float(freqs[1] - freqs[0])
    half = max(1, int(round(10.0 / step)))
    kernel = np.hanning(2 * half + 3)
    used = mask.astype(float)
    total = np.convolve(power * used, kernel)[half + 1:half + 1 + power.size]
    weight = np.convolve(used, kernel)[half + 1:half + 1 + power.size]
    smooth = np.where(mask, total / np.maximum(weight, 1e-9), 0.0)
    peak = float(freqs[int(np.argmax(smooth))])

    cum = np.cumsum(smooth)
    if cum[-1] <= 0.0:
        return peak, 0.0
    last = freqs.size - 1
    q25 = float(freqs[min(last, int(np.searchsorted(cum, 0.25 * cum[-1])))])
    q75 = float(freqs[min(last, int(np.searchsorted(cum, 0.75 * cum[-1])))])
    return peak, float(np.log(max(q75, 1.0) / max(q25, 1.0)))


def _safe_corr(a, b):
    a = a - np.mean(a)
    b = b - np.mean(b)
    scale = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
    if scale < 1e-24:
        return 0.0
    return float(np.sum(a * b) / scale)


def _loud_quiet_tilt(y, mid, fast, width):
    # Fast-to-mid power ratio in the loudest pieces against the quietest pieces.
    width = int(max(4, width))
    count = y.size // width
    if count < 6:
        return 0.0
    used = count * width
    p_all, p_mid, p_fast = [
        np.mean(z[:used].reshape(count, width) ** 2, axis=1) for z in (y, mid, fast)]
    order = np.argsort(p_all)
    third = count // 3
    quiet, loud = order[:third], order[-third:]
    eps = 1e-6 * float(np.mean(p_all)) + 1e-300
    loud_tilt = _log_ratio(float(np.mean(p_fast[loud])), float(np.mean(p_mid[loud])), eps)
    quiet_tilt = _log_ratio(float(np.mean(p_fast[quiet])), float(np.mean(p_mid[quiet])), eps)
    return loud_tilt - quiet_tilt


def _ranked_spike(y, fs, start, stop):
    # Average upright spike for the peaks ranked start to stop by size, or None.
    half = max(3, int(round(0.012 * fs)))
    if y.size < 4 * half:
        return None
    size = np.abs(y)
    peaks, _ = find_peaks(size, distance=max(1, int(round(0.01 * fs))))
    peaks = peaks[(peaks >= half) & (peaks < y.size - half)]
    chosen = peaks[np.argsort(size[peaks])[::-1][start:stop]]
    chosen = chosen[size[chosen] > 1e-12]
    if chosen.size < 3:
        return None
    parts = y[chosen[:, None] + np.arange(-half, half + 1)[None, :]]
    return np.mean(parts / y[chosen][:, None], axis=0)


def _half_width(shape):
    # Width of the central peak at half height, in samples.
    half = shape.size // 2
    width = 0.0
    for side in (shape[half:], shape[half::-1]):
        below = np.flatnonzero(side < 0.5)
        if below.size == 0 or below[0] == 0:
            width += float(half)
            continue
        k = int(below[0])
        step = float(side[k - 1] - side[k])
        width += k - 1 + (float(side[k - 1]) - 0.5) / max(step, 1e-9)
    return float(width)


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    deep_level = float(np.log(1e-9))
    hump_freq = hump_width = tail = 0.0
    co_change = tilt_change = width_ratio = lobe_side = 0.0

    if x.size >= 64 and np.ptp(x) > 1e-12:
        y, freqs, power, keep = _clean_emg(x, fs)
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms > 1e-12:
            deep = _band_signal(y, fs, 20.0, 60.0)
            mid = _band_signal(y, fs, 60.0, 130.0)
            fast = _band_signal(y, fs, 130.0, 450.0)

            env = _moving_rms(deep, round(0.15 * fs))
            deep_level = float(np.log(float(np.median(env)) + 1e-9))

            hump_freq, hump_width = _hump(freqs, power, keep, fs)

            high = _band_density(freqs, power, keep, 180.0, 250.0)
            higher = _band_density(freqs, power, keep, 250.0, 350.0)
            tail = _log_ratio(higher, high, 1e-6 * float(np.mean(power)) + 1e-300)

            wide = round(0.1 * fs)
            floor = 1e-3 * rms
            co_change = _safe_corr(np.log(_moving_rms(mid, wide) + floor),
                                   np.log(_moving_rms(fast, wide) + floor))
            tilt_change = _loud_quiet_tilt(y, mid, fast, round(0.1 * fs))

            large = _ranked_spike(y, fs, 0, 25)
            medium = _ranked_spike(y, fs, 25, 75)
            if large is not None:
                centre = large.size // 2
                before = max(0.0, -float(np.min(large[:centre])))
                after = max(0.0, -float(np.min(large[centre + 1:])))
                lobe_side = after - before
                if medium is not None:
                    width_ratio = _log_ratio(_half_width(medium), _half_width(large), 1e-6)

    features = {
        "log_deep_hold_level": deep_level,
        # The log of the typical 20-60 Hz envelope says how hard the deep or distant muscles work, which should separate a fist using the deep finger flexors from a light pinch and complements the fast-band level.
        "hump_frequency_hz": hump_freq,
        # The frequency where the smoothed, hum-free spectrum is highest marks the main EMG hump without choosing fixed bands, and it moves with the depth and type of the muscle that dominates in each gesture.
        "log_hump_width": hump_width,
        # The log ratio of the upper to the lower quartile frequency within 20-250 Hz is large when muscles of different depth are active together, as in a fist, and small when one muscle dominates.
        "upper_tail_to_high_band": tail,
        # The log ratio of power density at 250-350 Hz to 180-250 Hz continues the useful description of the spectral fall and is flatter for very near muscles or for a channel close to its noise floor.
        "mid_fast_envelope_match": co_change,
        # The correlation between the 60-130 Hz and 130-450 Hz envelopes is high when one muscle makes both bands and lower when separate near and distant muscles or noise share them, which may separate a pinch from a fist.
        "loud_to_quiet_tilt_change": tilt_change,
        # The change in the log ratio of fast to mid power from the quietest to the loudest pieces shows whether bursts come from a nearer muscle than the background, which can differ between pinches and a full grip.
        "medium_to_large_spike_width": width_ratio,
        # The log ratio of the width of medium spikes to that of the largest spikes shows whether the weaker activity comes from a deeper muscle than the strongest units, extending the useful spike width to a mix of muscles.
        "lobe_after_minus_before": lobe_side,
        # The depth of the opposite lobe after the average large spike minus the depth before it describes the time asymmetry of the potentials, which depends on where the active finger, thumb or wrist muscle lies relative to the electrode.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in features.items()}
