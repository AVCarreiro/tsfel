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


def _band_signal(y, fs, lo, hi):
    freqs = np.fft.rfftfreq(y.size, 1.0 / fs)
    spec = np.fft.rfft(y)
    spec = np.where((freqs >= lo) & (freqs < hi), spec, 0.0)
    return np.fft.irfft(spec, y.size)


def _denoised_shape(freqs, power, keep):
    # Centre and width, in octaves, of the muscle spectrum after removing a flat noise floor.
    tail = keep & (freqs >= 380.0) & (freqs <= 450.0)
    floor = float(np.median(power[tail]) / np.log(2.0)) if np.any(tail) else 0.0
    edges = np.arange(20.0, 381.0, 15.0)
    centres = []
    weights = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        p = _band_density(freqs, power, keep, lo, hi)
        centres.append(np.log2(0.5 * (lo + hi)))
        weights.append(max(p - floor, 0.05 * p))
    centres = np.array(centres)
    weights = np.array(weights)
    total = float(np.sum(weights))
    if not total > 0.0:
        return 0.0, 0.0
    weights = weights / total
    centre = float(np.sum(weights * centres))
    width = float(np.sqrt(np.sum(weights * (centres - centre) ** 2)))
    return centre, width


def _slope_spikiness(d, width):
    # Large versus typical slopes, after dividing out slow changes of the level.
    width = int(max(4, min(width, d.size)))
    count = d.size // width
    parts = d[:count * width].reshape(count, width)
    rms = np.sqrt(np.mean(parts ** 2, axis=1))
    good = rms > 1e-12
    if not np.any(good):
        return 0.0
    z = np.abs(parts[good] / rms[good][:, None])
    return _log_ratio(float(np.percentile(z, 98)), float(np.median(z)), 1e-3)


def _tremor_balance(y, fs):
    env = _moving_rms(y, round(0.04 * fs))
    mean = float(np.mean(env))
    if env.size < 32 or mean <= 1e-12:
        return 0.0
    env = env / mean - 1.0
    t = np.linspace(-1.0, 1.0, env.size)
    env = env - np.mean(env)
    env = env - t * np.sum(t * env) / np.sum(t * t)
    power = np.abs(np.fft.rfft(env * np.hanning(env.size))) ** 2
    freqs = np.fft.rfftfreq(env.size, 1.0 / fs)
    keep = np.ones(freqs.size, dtype=bool)
    fast = _band_density(freqs, power, keep, 6.0, 14.0)
    slow = _band_density(freqs, power, keep, 1.0, 5.0)
    return _log_ratio(fast, slow, 1e-3 * (fast + slow) + 1e-12)


def _envelope_agreement(a, b, width):
    ea = _moving_rms(a, width)
    eb = _moving_rms(b, width)
    ea = ea - np.mean(ea)
    eb = eb - np.mean(eb)
    scale = float(np.sqrt(np.sum(ea ** 2) * np.sum(eb ** 2)))
    if scale <= 1e-18:
        return 0.0
    return float(np.sum(ea * eb) / scale)


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    near_level = float(np.log(1e-9))
    centre = width = peak_split = 0.0
    spikiness = asymmetry = tremor = agreement = 0.0

    if x.size >= 64 and np.ptp(x) > 1e-12:
        y, freqs, power, keep = _clean_emg(x, fs)
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms > 1e-12:
            env_width = round(0.1 * fs)

            near = _band_signal(y, fs, 150.0, 350.0)
            near_level = float(np.log(np.median(_moving_rms(near, env_width)) + 1e-9))

            centre, width = _denoised_shape(freqs, power, keep)

            below = _band_density(freqs, power, keep, 60.0, 90.0)
            above = _band_density(freqs, power, keep, 90.0, 130.0)
            peak_split = _log_ratio(above, below, 1e-6 * (above + below) + 1e-300)

            d = np.diff(y)
            spikiness = _slope_spikiness(d, round(0.125 * fs))
            d_rms = float(np.sqrt(np.mean(d ** 2)))
            if d_rms > 1e-12:
                asymmetry = float(np.mean(np.clip(d / d_rms, -5.0, 5.0) ** 3))

            tremor = _tremor_balance(y, fs)

            deep = _band_signal(y, fs, 20.0, 80.0)
            shallow = _band_signal(y, fs, 120.0, 300.0)
            agreement = _envelope_agreement(deep, shallow, env_width)

    features = {
        "log_near_muscle_level": near_level,
        # The log of the typical 150-350 Hz envelope mostly reflects muscle right under the electrode, because tissue removes high frequencies from distant muscles, so it gives a sharper activity pattern over the forearm than the full-band level.
        "denoised_centre_octave": centre,
        # The centre of the 20-380 Hz spectrum on an octave scale, after subtracting the flat noise floor, says how fast the muscle activity itself is, so it stays comparable between weak pinches and strong wrist postures.
        "denoised_width_octaves": width,
        # The spread of that noise-corrected spectrum in octaves is larger when near and distant muscles are mixed under one electrode, which should differ between whole-hand and single-muscle gestures.
        "upper_to_lower_peak_band": peak_split,
        # The log ratio of power density at 90-130 Hz to 60-90 Hz shows on which side of the usual EMG peak the energy lies, a finer cue to the active muscle than the wide bands of the first round.
        "slope_spikiness": spikiness,
        # The log ratio of very steep to typical slopes, scaled in short pieces, is high when a few sharp motor unit potentials stand out, so it separates light finger and thumb efforts from dense strong contractions.
        "rise_fall_asymmetry": asymmetry,
        # The clipped mean cube of the scaled slope is positive when rises are steeper than falls, which depends on the shape of the motor unit potentials and so on which muscle lies under the electrode.
        "tremor_to_slow_envelope": tremor,
        # The log ratio of envelope fluctuation at 6-14 Hz to 1-5 Hz compares tremor-like grouping of motor units with slow force corrections, which may differ between fine pinches and wrist postures.
        "deep_shallow_agreement": agreement,
        # The correlation between the 20-80 Hz and 120-300 Hz envelopes is high when one muscle makes both and low when different muscles or noise mix, so it tells single-muscle from shared activity.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in features.items()}
