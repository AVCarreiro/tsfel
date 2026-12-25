import math
import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _band(x, fs, lo, hi):
    hi = min(hi, 0.45 * fs)
    if len(x) < 40 or hi <= lo:
        return np.zeros(len(x))
    sos = sps.butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    pad = min(len(x) - 1, int(2 * fs))
    return sps.sosfiltfilt(sos, x, padlen=pad)


def _spectrum(x, fs):
    n = len(x)
    nfft = max(2048, n)
    power = np.abs(np.fft.rfft((x - np.mean(x)) * np.hanning(n), nfft)) ** 2
    return np.fft.rfftfreq(nfft, 1.0 / fs), power


def _main_rate(x, fs):
    f, p = _spectrum(x, fs)
    idx = np.where((f >= 0.7) & (f <= 3.5))[0]
    if len(idx) == 0 or np.sum(p[idx]) <= 1e-20:
        return 0.0
    return float(f[idx[np.argmax(p[idx])]])


def _beat_starts(pulse, fs, rate):
    sd = np.std(pulse)
    if sd <= 1e-9 or rate <= 0:
        return np.array([], dtype=int)
    distance = max(1, int(0.55 * fs / rate))
    feet, _ = sps.find_peaks(-pulse, distance=distance, prominence=0.4 * sd)
    return feet


def _beat_similarity(wave, feet):
    beats = []
    grid = np.linspace(0.0, 1.0, 40)
    for a, b in zip(feet[:-1], feet[1:]):
        if b - a < 5:
            continue
        beat = np.interp(grid, np.linspace(0.0, 1.0, b - a + 1), wave[a:b + 1])
        beat = beat - (beat[0] + (beat[-1] - beat[0]) * grid)
        beat = beat - np.mean(beat)
        sd = np.std(beat)
        if sd > 1e-9:
            beats.append(beat / sd)
    if len(beats) < 3:
        return 0.0
    beats = np.array(beats)
    scores = []
    for i in range(len(beats)):
        template = np.median(np.delete(beats, i, axis=0), axis=0)
        template = template - np.mean(template)
        sd = np.std(template)
        scores.append(np.mean(beats[i] * template) / sd if sd > 1e-9 else 0.0)
    return float(np.mean(scores))


def _finite(value, default=0.0):
    value = float(value)
    return value if math.isfinite(value) else default


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 40:
        x = np.concatenate([x, np.full(40 - len(x), x[-1] if len(x) else 0.0)])
    level = float(np.median(x))
    n = len(x)
    centred = x - level
    flat = np.std(centred) <= 1e-9

    pulse = np.zeros(n) if flat else _band(centred, fs, 0.7, 3.5)
    wave = np.zeros(n) if flat else _band(centred, fs, 0.5, 8.0)
    rate = 0.0 if flat else _main_rate(pulse, fs)
    feet = _beat_starts(pulse, fs, rate)

    similarity = _beat_similarity(wave, feet)

    irregularity = 1.0
    rate_gap = 1.0
    if len(feet) >= 4:
        gaps = np.diff(feet) / fs
        middle = float(np.median(gaps))
        irregularity = min(1.0, float(np.mean(np.abs(gaps - middle))) / max(middle, 1e-6))
        rate_gap = min(1.0, abs(1.0 / max(middle, 1e-6) - rate) / max(rate, 1e-6))

    # Heart rate in overlapping parts of half a window
    half = n // 2
    rates = [_main_rate(pulse[s:s + half], fs) for s in np.linspace(0, n - half, 5).astype(int)]
    rate_spread = 3.0 if min(rates) <= 0 else max(rates) - min(rates)

    pulse_drift = 0.0
    harmonic_share = 0.0
    if rate > 0:
        t = np.linspace(-1.0, 1.0, n)
        f, p = _spectrum(centred - np.polyval(np.polyfit(t, centred, 1), t), fs)
        slow = float(np.sum(p[(f > 0.05) & (f < 0.6)]))
        fast = float(np.sum(p[(f >= 0.7) & (f <= 3.5)]))
        pulse_drift = math.log10((fast + 1e-12) / (slow + 1e-12))
        f2, p2 = _spectrum(wave, fs)
        near = (np.abs(f2 - rate) <= 0.2) | (np.abs(f2 - 2 * rate) <= 0.25)
        whole = (f2 >= 0.7) & (f2 <= 8.0)
        harmonic_share = float(np.sum(p2[near & whole])) / max(float(np.sum(p2[whole])), 1e-12)

    # Pulse size in ten equal parts, each about one second
    sizes = np.array([np.sqrt(np.mean(part ** 2)) for part in np.array_split(pulse, 10)])
    typical = float(np.median(sizes))
    burst = 10.0 if typical <= 1e-9 else min(10.0, float(np.max(sizes)) / typical)
    perfusion = math.log10(typical / (abs(level) + 1e-6) + 1e-6)

    return {
        "beat_similarity": _finite(similarity),  # Mean correlation of each beat with the median of the other beats, which is high when a clean pulse repeats and low when movement distorts it.
        "beat_gap_irregularity": _finite(irregularity, 1.0),  # Mean deviation of the time between beats relative to the median time, which grows when false or missed beats make the heart rate unreliable.
        "rate_spread_over_parts": _finite(rate_spread, 3.0),  # Difference in Hz between the highest and lowest heart rate found in parts of the window, which is small only when one steady rhythm is present throughout.
        "beat_vs_spectrum_rate_gap": _finite(rate_gap, 1.0),  # Relative difference between the heart rate from beat times and from the spectrum, because two methods agree only on a good pulse.
        "pulse_to_drift_log_ratio": _finite(pulse_drift),  # Logarithm of the power in the heart rate band relative to slower changes, which drops when movement or finger pressure dominates the pulse.
        "heart_harmonic_share": _finite(harmonic_share),  # Share of the power from 0.7 to 8 Hz that lies at the heart rate and its double, which is high for a true pulse and low for noise.
        "worst_burst_ratio": _finite(burst, 10.0),  # Pulse size in the strongest second relative to the typical second, which is large when a sudden movement disturbs the window.
        "log_perfusion": _finite(perfusion, -6.0),  # Logarithm of the typical pulse size relative to the brightness level, which shows whether the camera picks up a pulse of plausible strength.
    }


def _limit_jumps(x):
    d = np.diff(x)
    middle = float(np.median(d))
    spread = 1.4826 * float(np.median(np.abs(d - middle)))
    if spread <= 1e-9:
        spread = float(np.std(d))
    if spread <= 1e-9:
        return np.zeros(len(x))
    d = np.clip(d - middle, -5.0 * spread, 5.0 * spread)
    y = np.concatenate([[0.0], np.cumsum(d)])
    return y - np.mean(y)


def _local_size(x, width):
    kernel = np.ones(width) / width
    padded = np.pad(x ** 2, (width // 2, width - 1 - width // 2), mode="reflect")
    return np.sqrt(np.maximum(np.convolve(padded, kernel, mode="valid"), 0.0))


def _repeat_peak(part, fs):
    # Correlation of a part with itself one beat later, and the rate it implies
    lo = max(2, int(fs / 3.5))
    hi = min(int(math.ceil(fs / 0.7)), len(part) - 10)
    if hi - lo < 3 or np.std(part) <= 1e-9:
        return 0.0, 0.0
    lags = np.arange(lo - 1, hi + 2)
    c = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        a = part[:-lag] - np.mean(part[:-lag])
        b = part[lag:] - np.mean(part[lag:])
        c[i] = np.dot(a, b) / (math.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12)
    peaks = np.where((c[1:-1] >= c[:-2]) & (c[1:-1] > c[2:]) & (c[1:-1] > 0))[0] + 1
    if len(peaks) == 0:
        return 0.0, 0.0
    best = float(np.max(c[peaks]))
    first = peaks[c[peaks] >= 0.85 * best][0]
    return float(c[first]), float(fs / lags[first])


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 40:
        x = np.concatenate([x, np.full(40 - len(x), x[-1] if len(x) else 0.0)])
    n = len(x)
    x = x - np.median(x)

    typical_repeat = 0.0
    best_repeat = 0.0
    agreeing = 0.0
    rival = 1.0
    steady = 0.0
    jump = 0.0
    noise = 0.0
    asymmetry = 0.0

    if np.std(x) > 1e-9:
        calm = _limit_jumps(x)
        pulse = _band(calm, fs, 0.7, 5.0)
        size = _local_size(pulse, min(n // 2, max(3, int(1.5 * fs))))
        typical = float(np.median(size))

        if typical > 1e-9:
            even = pulse / np.maximum(size, 0.2 * typical)

            # Overlapping parts of four seconds, judged separately
            length = min(n, max(30, int(4 * fs)))
            starts = np.linspace(0, n - length, 7).astype(int)
            found = [_repeat_peak(even[s:s + length], fs) for s in starts]
            values = np.array([v for v, _ in found])
            rates = np.array([r for _, r in found])
            typical_repeat = float(np.median(values))
            best_repeat = float(np.max(values))
            good = rates > 0
            if np.any(good):
                centre = float(np.median(rates[good]))
                close = good & (np.abs(rates - centre) <= 0.12 * centre) & (values >= 0.4)
                agreeing = float(np.mean(close))

            # Strongest rival rhythm that is neither the main rate nor its double or half
            f, p = _spectrum(even, fs)
            idx = np.where((f >= 0.7) & (f <= 3.5))[0]
            if len(idx) and np.max(p[idx]) > 1e-20:
                main = float(f[idx[np.argmax(p[idx])]])
                other = (f >= 0.7) & (f <= 3.5)
                for centre_f in (0.5 * main, main, 2.0 * main):
                    other = other & (np.abs(f - centre_f) > 0.3)
                top = float(np.max(p[idx]))
                rival = float(np.max(p[other])) / top if np.any(other) else 0.0

            steady = float(np.mean((size > 0.6 * typical) & (size < 1.6 * typical)))

            slope = np.gradient(even)
            slope_sd = float(np.std(slope))
            if slope_sd > 1e-9:
                asymmetry = float(np.mean(((slope - np.mean(slope)) / slope_sd) ** 3))

        # Largest lasting change of level between neighbouring half seconds
        w = max(2, int(0.5 * fs))
        if n > 2 * w:
            sums = np.concatenate([[0.0], np.cumsum(x)])
            means = (sums[w:] - sums[:-w]) / w
            jump = math.log10((float(np.max(np.abs(means[w:] - means[:-w]))) + 1e-6) / (typical + 1e-6))

        # The second difference keeps only the fast jitter between samples
        jitter = float(np.median(np.abs(np.diff(x, 2)))) if n > 3 else 0.0
        noise = math.log10((jitter + 1e-4) / (typical + 1e-4))

    return {
        "typical_part_repeat": _finite(typical_repeat),  # Median over four-second parts of the correlation of the pulse with itself one beat later, which stays high in a usable window even when one moment is disturbed.
        "best_part_repeat": _finite(best_repeat),  # The same beat-to-beat correlation in the best four-second part, because one clean stretch can be enough to measure the heart rate.
        "agreeing_parts_share": _finite(agreeing),  # Share of the parts that repeat clearly and give nearly the same heart rate, which is high only when one true rhythm runs through the window.
        "rival_rhythm_ratio": _finite(rival, 1.0),  # Power of the strongest unrelated rhythm relative to the main one after evening out the pulse size, which is high when the heart rate is ambiguous.
        "steady_pulse_share": _finite(steady),  # Share of the time in which the local pulse size is close to its typical size, which is low when movement or lost contact changes the pulse.
        "largest_jump_log_ratio": _finite(jump),  # Logarithm of the largest level change between neighbouring half seconds relative to the pulse size, which is large when the finger moves on the camera.
        "jitter_to_pulse_log_ratio": _finite(noise),  # Logarithm of the typical sample-to-sample jitter relative to the pulse size, which is high when camera noise hides the beats.
        "rise_fall_asymmetry": _finite(asymmetry),  # Skewness of the slope of the evened pulse, which differs from zero when beats have the fast and slow sides of a real pulse and is near zero for random waves.
    }


def _follow_rhythm(even, fs):
    # Follow the strongest smoothly changing rhythm through overlapping four-second parts
    n = len(even)
    length = min(n, max(30, int(4 * fs)))
    starts = np.linspace(0, n - length, 13).astype(int)
    parts = np.array([even[s:s + length] for s in starts])
    parts = (parts - np.mean(parts, axis=1, keepdims=True)) * np.hanning(length)
    freqs = np.arange(0.7, 3.5001, 0.05)
    t = np.arange(length) / fs
    main = np.abs(np.dot(parts, np.exp(-2j * np.pi * np.outer(t, freqs)))) ** 2
    double = np.abs(np.dot(parts, np.exp(-4j * np.pi * np.outer(t, freqs)))) ** 2
    average = np.mean(main, axis=1, keepdims=True) + 1e-9
    gain = np.log(main / average + 1e-3)
    penalty = 8.0 * np.abs(freqs[:, None] - freqs[None, :])
    score = gain[0].copy()
    back = []
    for row in gain[1:]:
        options = score[:, None] - penalty
        best = np.argmax(options, axis=0)
        back.append(best)
        score = options[best, np.arange(len(freqs))] + row
    path = [int(np.argmax(score))]
    for best in back[::-1]:
        path.append(int(best[path[-1]]))
    path = np.array(path[::-1])
    rows = np.arange(len(path))
    contrast = float(np.mean(gain[rows, path]))
    support = float(np.median(np.log10((double[rows, path] + 1e-6) / (main[rows, path] + 1e-6))))
    return float(np.median(freqs[path])), contrast, support


def _longest_regular_run(feet, fs):
    # Duration of the longest chain of beats whose neighbouring gaps are similar
    if len(feet) < 3:
        return 0.0
    gaps = np.diff(feet) / fs
    best = 0.0
    total = float(gaps[0])
    count = 1
    for before, after in zip(gaps[:-1], gaps[1:]):
        if 0.8 <= after / max(before, 1e-6) <= 1.25:
            total += float(after)
            count += 1
        else:
            total = float(after)
            count = 1
        if count >= 2:
            best = max(best, total)
    return best


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 40:
        x = np.concatenate([x, np.full(40 - len(x), x[-1] if len(x) else 0.0)])
    n = len(x)
    level = abs(float(np.median(x))) + 1e-6
    x = x - np.median(x)

    rate = 0.0
    contrast = -7.0
    support = 0.0
    run = 0.0
    calm_repeat = 0.0
    calm_size = -6.0
    calm_share = 0.0
    movement = -6.0

    if np.std(x) > 1e-9:
        limited = _limit_jumps(x)
        width = min(n // 2, max(3, int(1.5 * fs)))

        # The slope weakens slow wander, and dividing by the local size evens out bursts
        slope = np.gradient(_band(limited, fs, 0.6, 7.0))
        slope_size = _local_size(slope, width)
        slope_typical = float(np.median(slope_size))
        if slope_typical > 1e-9:
            even = slope / np.maximum(slope_size, 0.2 * slope_typical)
            rate, contrast, support = _follow_rhythm(even, fs)

        pulse = _band(limited, fs, 0.8, 5.0)
        size = _local_size(pulse, width)
        typical = float(np.median(size))
        if typical > 1e-9 and rate > 0:
            even_pulse = pulse / np.maximum(size, 0.2 * typical)
            run = _longest_regular_run(_beat_starts(even_pulse, fs, rate), fs)

        # Slow part of the original signal, which shows movement and pressure
        sos = sps.butter(2, min(0.6, 0.2 * fs), btype="lowpass", fs=fs, output="sos")
        slow = sps.sosfiltfilt(sos, x, padlen=min(n - 1, int(2 * fs)))
        spread = float(np.percentile(slow, 95) - np.percentile(slow, 5))
        movement = math.log10(spread / level + 1e-6)

        second = max(3, int(fs))
        local_range = ndimage.maximum_filter1d(slow, second) - ndimage.minimum_filter1d(slow, second)
        if typical > 1e-9:
            calm_share = float(np.mean(local_range < 3.0 * typical))

        # The four seconds with the least slow movement
        length = min(n, max(30, int(4 * fs)))
        starts = np.linspace(0, n - length, 13).astype(int)
        ranges = [float(np.ptp(slow[s:s + length])) for s in starts]
        s = int(starts[int(np.argmin(ranges))])
        own_pulse = _band(x[s:s + length], fs, 0.8, 5.0)
        calm_repeat = _repeat_peak(own_pulse, fs)[0]
        calm_size = math.log10(float(np.std(own_pulse)) / level + 1e-6)

    return {
        "followed_rhythm_contrast": _finite(contrast, -7.0),  # Mean log strength of the best smoothly changing rhythm relative to the rest of the heart band, which is high when one pulse can be followed through the whole window.
        "followed_heart_rate": _finite(rate),  # Median rate in Hz of the followed rhythm, because values at the edges of the heart band point to movement or noise instead of a pulse.
        "followed_double_support": _finite(support),  # Log strength at twice the followed rate relative to the rate itself, because a real pulse has a moderate second harmonic while smooth sway has little and noise has much.
        "longest_regular_run_s": _finite(run),  # Seconds covered by the longest chain of beats with similar neighbouring gaps, because a long regular stretch is enough to count the heart rate.
        "calmest_part_repeat": _finite(calm_repeat),  # Correlation of the pulse with itself one beat later in the four seconds with the least slow movement, which is low if no pulse is visible even at rest.
        "calmest_part_perfusion": _finite(calm_size, -6.0),  # Logarithm of the pulse size relative to the brightness in the calmest four seconds, which shows the true pulse strength without movement bursts.
        "calm_time_share": _finite(calm_share),  # Share of the time in which the slow change within one second stays below three pulse sizes, which is high when the beats are not buried in movement.
        "movement_to_brightness_log": _finite(movement, -6.0),  # Logarithm of the range of the slow changes relative to the brightness level, which is large when the finger slides or lifts from the camera.
    }
