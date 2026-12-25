import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _band(x, fs, lo, hi):
    hi = min(hi, 0.45 * fs)
    sos = sps.butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def _spectrum(x, fs):
    n_fft = max(2048, len(x))
    y = (x - np.mean(x)) * np.hanning(len(x))
    power = np.abs(np.fft.rfft(y, n_fft)) ** 2
    return np.fft.rfftfreq(n_fft, 1.0 / fs), power


def _main_rate(x, fs):
    freqs, power = _spectrum(x, fs)
    band = (freqs >= 0.7) & (freqs <= 3.5)
    return float(freqs[band][np.argmax(power[band])])


def _harmonic_share(x, fs, rate):
    freqs, power = _spectrum(x, fs)
    total = np.sum(power[(freqs >= 0.5) & (freqs <= 8.0)])
    if total <= 0:
        return 0.0
    near = np.zeros(len(freqs), dtype=bool)
    for k in (1, 2, 3):
        near |= np.abs(freqs - k * rate) <= 0.2
    near &= (freqs >= 0.5) & (freqs <= 8.0)
    return float(np.sum(power[near]) / total)


def _periodicity(seg, fs):
    # Height of the best true local maximum of the lagged correlation.
    lags = np.arange(max(2, int(0.25 * fs)), int(1.5 * fs) + 1)
    lags = lags[lags < len(seg) - 10]
    if len(lags) < 3:
        return 0.0
    r = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        a = seg[:-lag] - np.mean(seg[:-lag])
        b = seg[lag:] - np.mean(seg[lag:])
        den = np.sqrt(np.dot(a, a) * np.dot(b, b))
        r[i] = np.dot(a, b) / den if den > 1e-12 else 0.0
    tops = (r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:])
    if not np.any(tops):
        return 0.0
    return float(max(0.0, np.max(r[1:-1][tops])))


def _feet(x, fs, rate):
    # Beat starts are the valleys of the pulse band, refined between samples.
    idx, _ = sps.find_peaks(-x, distance=max(1, int(0.55 * fs / rate)),
                            prominence=0.3 * np.std(x))
    times = []
    for i in idx:
        den = x[i - 1] - 2 * x[i] + x[i + 1]
        shift = 0.5 * (x[i - 1] - x[i + 1]) / den if den > 1e-12 else 0.0
        times.append(i + float(np.clip(shift, -0.5, 0.5)))
    return np.array(times)


def _beats(x, feet, fs):
    shapes, heights = [], []
    grid = np.arange(len(x))
    for a, b in zip(feet[:-1], feet[1:]):
        if not 0.25 * fs <= b - a <= 2.0 * fs:
            continue
        beat = np.interp(np.linspace(a, b, 40), grid, x)
        beat = beat - np.linspace(beat[0], beat[-1], 40)
        height = np.max(beat) - np.min(beat)
        if height > 1e-9:
            shapes.append(beat / height)
            heights.append(height)
    return np.array(shapes), np.array(heights)


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)

    beat_corr = 0.0
    interval_jitter = 1.0
    height_var = 1.0
    rise_part = 0.5
    rate_spread = 1.0
    worst_period = 0.0
    harmonic = 0.0
    pulse_drift = 0.0

    scale = np.std(x)
    if n >= 3 * fs and scale > 1e-9 * (1.0 + np.abs(np.mean(x))):
        x = sps.detrend(x) / scale
        wide = _band(x, fs, 0.5, 8.0)
        narrow = _band(x, fs, 0.7, 3.5)

        # A pulse rises faster than it falls, so flip inverted recordings.
        if np.sum(np.diff(wide) ** 3) < 0:
            wide, narrow = -wide, -narrow

        if np.std(narrow) > 1e-9:
            rate = _main_rate(narrow, fs)
            harmonic = _harmonic_share(wide, fs, rate)

            sos = sps.butter(2, 0.5, btype="lowpass", fs=fs, output="sos")
            drift = sps.sosfiltfilt(sos, x)
            pulse_drift = np.log10((np.std(narrow) + 1e-4)
                                   / (np.std(drift) + 1e-4))

            size = min(n, int(4 * fs))
            rates, periods = [], []
            for start in np.linspace(0, n - size, 5).astype(int):
                rates.append(_main_rate(narrow[start:start + size], fs))
                periods.append(_periodicity(wide[start:start + size], fs))
            rate_spread = np.std(rates) / max(np.mean(rates), 0.1)
            worst_period = np.min(periods)

            feet = _feet(narrow, fs, rate)
            if len(feet) >= 4:
                gaps = np.diff(feet)
                interval_jitter = min(
                    1.0, np.mean(np.abs(np.diff(gaps))) / np.median(gaps))
                shapes, heights = _beats(wide, feet, fs)
                if len(shapes) >= 3:
                    typical = np.median(shapes, axis=0)
                    t = typical - np.mean(typical)
                    s = shapes - np.mean(shapes, axis=1, keepdims=True)
                    den = np.sqrt(np.sum(s ** 2, axis=1) * np.sum(t ** 2))
                    beat_corr = np.mean(np.dot(s, t) / (den + 1e-12))
                    height_var = min(3.0, np.std(heights) / np.mean(heights))
                    rise_part = np.argmax(typical) / 39.0

    out = {
        "beat_template_corr": beat_corr,  # Mean correlation of each beat with the median beat, which is high when clean beats repeat and low when movement distorts them.
        "beat_interval_jitter": interval_jitter,  # Mean change between neighbouring beat intervals relative to the median interval, which grows when beats are missed or falsely found.
        "beat_height_variation": height_var,  # Spread of the beat heights relative to their mean, which grows when movement or changing finger pressure disturbs some beats.
        "rise_time_fraction": rise_part,  # Part of the median beat spent before its top, which is short for a real pulse and near or above one half for noise.
        "segment_rate_spread": rate_spread,  # Relative spread of the main pulse rate over five overlapping 4-second parts, which is small when a single heart rate can be trusted.
        "worst_segment_periodicity": worst_period,  # Repetition strength at the best beat lag in the least regular 4-second part, which drops if even a part of the window is damaged.
        "heart_harmonic_share": harmonic,  # Share of the 0.5 to 8 Hz power lying at the pulse rate and its next two multiples, which is high when the heartbeat dominates over noise.
        "pulse_to_drift_log_ratio": pulse_drift,  # Log ratio of pulse-band size to slow drift below 0.5 Hz, which is low when movement or pressure changes swamp the pulse.
    }
    return {k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
            for k, v in out.items()}


def _rival_peak(x, fs, rate):
    # Strongest pulse-band peak that is not the main rate or a multiple of it.
    freqs, power = _spectrum(x, fs)
    band = (freqs >= 0.7) & (freqs <= 3.5)
    main = np.max(power[band])
    other = band.copy()
    for k in (1, 2, 3):
        other &= np.abs(freqs - k * rate) > 0.3
    if main <= 0 or not np.any(other):
        return 1.0
    return float(np.max(power[other]) / main)


def _phase_error(x, fs, rate):
    # Deviation of the pulse phase from a smooth, slowly changing rhythm.
    y = _band(x, fs, max(0.4, rate - 0.6), rate + 0.6)
    phase = np.unwrap(np.angle(sps.hilbert(y))) / (2 * np.pi)
    edge = int(0.5 * fs)
    phase = phase[edge:len(phase) - edge]
    t = np.linspace(-1.0, 1.0, len(phase))
    fit = np.polyval(np.polyfit(t, phase, 2), t)
    return float(min(2.0, np.std(phase - fit)))


def _beat_scores(x, feet, fs):
    # Similarity of every foot-to-foot interval to the median beat, 0 if unusable.
    scores = np.zeros(max(0, len(feet) - 1))
    shapes, _ = _beats(x, feet, fs)
    if len(shapes) < 3:
        return scores, None
    typical = np.median(shapes, axis=0)
    t = typical - np.mean(typical)
    for i in range(len(scores)):
        one, _ = _beats(x, feet[i:i + 2], fs)
        if len(one) == 1:
            s = one[0] - np.mean(one[0])
            den = np.sqrt(np.dot(s, s) * np.dot(t, t))
            scores[i] = np.dot(s, t) / den if den > 1e-12 else 0.0
    return scores, typical


def _longest_clean_run(scores, gaps, n):
    # Longest unbroken stretch of similar, evenly spaced beats, as a window share.
    usual = np.median(gaps)
    good = (scores > 0.85) & (np.abs(gaps - usual) < 0.2 * usual)
    best, run = 0.0, 0.0
    for ok, gap in zip(good, gaps):
        run = run + gap if ok else 0.0
        best = max(best, run)
    return float(best / n)


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)

    weak_corr = 0.0
    clean_run = 0.0
    rate_gap = 1.0
    rival = 1.0
    phase_err = 2.0
    burst = 1.0
    fine_noise = 1.0
    steepness = 0.0

    scale = np.std(x)
    if n >= 3 * fs and scale > 1e-9 * (1.0 + np.abs(np.mean(x))):
        x = sps.detrend(x) / scale
        wide = _band(x, fs, 0.5, 8.0)
        narrow = _band(x, fs, 0.7, 3.5)

        # Same orientation rule as in the first round.
        if np.sum(np.diff(wide) ** 3) < 0:
            wide, narrow = -wide, -narrow

        if np.std(narrow) > 1e-9:
            rate = _main_rate(narrow, fs)
            rival = _rival_peak(narrow, fs, rate)
            phase_err = _phase_error(x, fs, rate)

            sizes = np.array([np.std(p) for p in np.array_split(wide, 10)])
            burst = np.log10((np.max(sizes) + 1e-6)
                             / (np.median(sizes) + 1e-6))

            sos = sps.butter(2, min(6.0, 0.4 * fs), btype="highpass",
                             fs=fs, output="sos")
            fine = sps.sosfiltfilt(sos, x)
            fine_noise = np.log10((np.std(fine) + 1e-4)
                                  / (np.std(narrow) + 1e-4))

            # A fixed short distance keeps this count independent of the spectrum.
            free_feet = _feet(narrow, fs, 2.0)
            if len(free_feet) >= 3:
                beat_rate = fs / np.median(np.diff(free_feet))
                rate_gap = min(1.0, np.abs(np.log2(beat_rate / rate)))

            feet = _feet(narrow, fs, rate)
            if len(feet) >= 4:
                scores, typical = _beat_scores(wide, feet, fs)
                if typical is not None:
                    weak_corr = np.percentile(scores, 20)
                    clean_run = _longest_clean_run(scores, np.diff(feet), n)
                    slope = np.diff(typical)
                    steepness = np.log2((np.max(slope) + 1e-3)
                                        / (np.max(-slope) + 1e-3))

    out = {
        "weak_beat_corr": weak_corr,  # Similarity to the median beat that only the worst fifth of the beats fall below, which exposes a few damaged beats that an average hides.
        "longest_clean_run": clean_run,  # Share of the window covered by the longest unbroken run of similar and evenly spaced beats, which should be long when the heart rate can be measured.
        "beat_vs_spectrum_rate_gap": rate_gap,  # Distance in octaves between the rate from beat intervals and the rate from the spectrum, which is near zero only when both methods see the same heartbeat.
        "rival_peak_ratio": rival,  # Height of the strongest pulse-band peak unrelated to the main rate, relative to the main peak, which is high when movement or noise makes the rate ambiguous.
        "phase_rhythm_error": phase_err,  # Deviation in cycles of the pulse phase from a smooth rhythm, which stays small for a steady heartbeat and grows with skipped or false cycles.
        "burst_size_log_ratio": burst,  # Log ratio of the largest to the median signal size over ten short parts, which is high when a sudden movement creates a burst.
        "fine_noise_to_pulse_log_ratio": fine_noise,  # Log ratio of the signal size above about 6 Hz to the pulse-band size, which is high when camera noise hides a weak pulse.
        "upstroke_steepness_log_ratio": steepness,  # Log ratio of the steepest rise to the steepest fall in the median beat, which is clearly positive for a real pulse and near zero for symmetric noise waves.
    }
    return {k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
            for k, v in out.items()}


def _corr(a, b):
    a = a - np.mean(a)
    b = b - np.mean(b)
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / den) if den > 1e-12 else 0.0


def _far_repeat(x, fs, rate, beats):
    # Best correlation of the signal with itself about `beats` beats later.
    period = fs / rate
    lo = int(round((beats - 0.35) * period))
    hi = int(round((beats + 0.35) * period))
    hi = min(hi, len(x) - int(2 * fs))
    if lo < 1 or hi < lo:
        return 0.0
    return max(_corr(x[:-lag], x[lag:]) for lag in range(lo, hi + 1))


def _harmonic_lock(x, fs, rate):
    # Stability of the second harmonic's phase relative to the main wave.
    if 2 * rate + 0.5 >= 0.45 * fs:
        return 0.0
    first = sps.hilbert(_band(x, fs, max(0.35, rate - 0.4), rate + 0.4))
    second = sps.hilbert(_band(x, fs, 2 * rate - 0.5, 2 * rate + 0.5))
    edge = int(0.5 * fs)
    first = first[edge:len(first) - edge]
    second = second[edge:len(second) - edge]
    weight = np.abs(first) * np.abs(second)
    total = np.sum(weight)
    if total <= 1e-12:
        return 0.0
    turn = np.angle(second) - 2 * np.angle(first)
    return float(np.abs(np.sum(weight * np.exp(1j * turn))) / total)


def _odd_even_detail(shapes):
    # Agreement of two independent median beats after removing the plain hump
    # that any foot-to-foot piece has, even in noise.
    if len(shapes) < 4:
        return 0.0
    hump = np.sin(np.pi * np.linspace(0.0, 1.0, shapes.shape[1]))
    hump = hump - np.mean(hump)
    rest = []
    for part in (shapes[0::2], shapes[1::2]):
        beat = np.median(part, axis=0)
        beat = beat - np.mean(beat)
        rest.append(beat - hump * np.dot(beat, hump) / np.dot(hump, hump))
    return _corr(rest[0], rest[1])


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)

    log_rate = 0.0
    far_repeat = 0.0
    lock = 0.0
    detail = 0.0
    agree = 0.0
    weak_part = 0.0
    asymmetry = 0.0
    perfusion = -6.0

    level = np.abs(np.mean(x))
    scale = np.std(x)
    if n >= 3 * fs and scale > 1e-9 * (1.0 + level):
        x = sps.detrend(x) / scale
        wide = _band(x, fs, 0.5, 8.0)
        narrow = _band(x, fs, 0.7, 3.5)

        # Keep the sign here: the recording direction itself is informative.
        steps = np.diff(wide)
        total = np.sum(np.abs(steps) ** 3)
        if total > 1e-15:
            asymmetry = np.sum(steps ** 3) / total
        if asymmetry < 0:
            wide, narrow = -wide, -narrow

        if np.std(narrow) > 1e-9:
            perfusion = np.clip(
                np.log10((np.std(narrow) * scale + 1e-12) / (level + 1e-9)),
                -6.0, 3.0)

            rate = _main_rate(narrow, fs)
            log_rate = np.log2(rate)
            far_repeat = _far_repeat(wide, fs, rate, 4)
            lock = _harmonic_lock(x, fs, rate)

            size = min(n, int(3 * fs))
            hits = []
            for start in np.linspace(0, n - size, 8).astype(int):
                local = _main_rate(narrow[start:start + size], fs)
                hits.append(np.abs(local - rate) <= 0.2)
            agree = np.mean(hits)

            envelope = np.abs(sps.hilbert(narrow))
            envelope = ndimage.uniform_filter1d(envelope, max(1, int(fs)))
            weak_part = np.percentile(envelope, 10) / (np.median(envelope) + 1e-9)

            feet = _feet(narrow, fs, rate)
            if len(feet) >= 5:
                shapes, _ = _beats(wide, feet, fs)
                detail = _odd_even_detail(shapes)

    out = {
        "log_pulse_rate": log_rate,  # Main pulse-band rate in octaves relative to 1 Hz, which helps because damaged windows often land on rates near the band edges instead of a usual heart rate.
        "four_beat_repeat": far_repeat,  # Correlation of the signal with itself about four beats later, which stays high for a steady heartbeat but fades quickly for noise that only looks periodic for a moment.
        "harmonic_phase_lock": lock,  # Steadiness of the phase between the pulse wave and its second harmonic, which is high for a real beat with a fixed shape and low when the two bands hold unrelated noise.
        "odd_even_beat_detail_corr": detail,  # Agreement of the fine shape of the median odd beat and the median even beat after removing a plain hump, which is high only when a true pulse shape returns in every beat.
        "local_rate_agreement": agree,  # Share of eight 3-second parts whose main rate lies within 0.2 Hz of the rate of the whole window, which shows how much of the window supports one heart rate.
        "weak_part_pulse_size": weak_part,  # Pulse size in the weakest tenth of the window relative to its median size, which drops when the pulse fades out for a while through lost skin contact.
        "signed_slope_asymmetry": asymmetry,  # Balance between steep rises and steep falls with its original sign, which is far from zero for a real pulse and also shows whether the recording has its usual direction.
        "log_pulse_to_light_level": perfusion,  # Log ratio of the pulse-band size to the mean raw level, which separates a normal small pulse from a missing pulse or an oversized movement change if the raw brightness is kept.
    }
    return {k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
            for k, v in out.items()}
