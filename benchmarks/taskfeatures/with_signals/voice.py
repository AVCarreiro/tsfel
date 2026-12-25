import math
import numpy as np
from scipy import signal as sps
from scipy import linalg


def _finite(value, default=0.0):
    value = float(value)
    return value if math.isfinite(value) else float(default)


def _voiced_part(x, fs):
    # Longest run of 20 ms frames that are loud compared with the loudest frames.
    n = max(8, int(0.02 * fs))
    count = len(x) // n
    if count < 4:
        return 0, len(x), 0.0
    frames = x[:count * n].reshape(count, n)
    level = np.sqrt(np.mean((frames - frames.mean(axis=1, keepdims=True)) ** 2, axis=1))
    top = np.percentile(level, 90)
    if top < 1e-9:
        return 0, len(x), 0.0
    active = level > 0.2 * top
    best_start, best_len, start = 0, 0, None
    for i in range(count + 1):
        if i < count and active[i]:
            if start is None:
                start = i
        elif start is not None:
            if i - start > best_len:
                best_start, best_len = start, i - start
            start = None
    fraction = float(np.mean(active))
    if best_len * n < 0.08 * fs:
        return 0, len(x), fraction
    return best_start * n, (best_start + best_len) * n, fraction


def _usual_period(x, fs):
    # Average normalised autocorrelation of short frames, corrected for the taper.
    size = min(len(x), int(0.064 * fs))
    low = max(4, int(fs / 500.0))
    high = min(int(fs / 65.0), int(size * 0.7))
    if high <= low + 3:
        return 0
    hop = max(1, size // 3)
    starts = np.arange(0, len(x) - size + 1, hop)
    frames = x[starts[:, None] + np.arange(size)[None, :]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    window = np.hanning(size)
    nfft = int(2 ** math.ceil(math.log2(2 * size)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames * window, nfft, axis=1)) ** 2, axis=1)
    wac = np.fft.irfft(np.abs(np.fft.rfft(window, nfft)) ** 2)
    keep = ac[:, 0] > 1e-12
    if not np.any(keep):
        return 0
    r = np.mean(ac[keep, :high + 2] / ac[keep, :1], axis=0)
    r = r / np.maximum(wac[:high + 2] / wac[0], 1e-3)
    lags = np.arange(low, high + 1)
    peaks = lags[(r[lags] >= r[lags - 1]) & (r[lags] > r[lags + 1])]
    if len(peaks) == 0:
        return 0
    top = np.max(r[peaks])
    if top <= 0:
        return 0
    # The shortest lag that is nearly as good as the best one avoids octave errors.
    return int(peaks[r[peaks] >= 0.87 * top][0])


def _match(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return float(np.dot(a, b)) / den if den > 1e-12 else 0.0


def _track_cycles(x, period):
    # Step from cycle to cycle with the lag that best matches the next cycle.
    size = int(period)
    lag_low = max(2, int(math.floor(0.8 * period)))
    lag_high = int(math.ceil(1.2 * period))
    offsets = np.arange(lag_low, lag_high + 1)
    # One row of sample positions for each candidate lag.
    rows = offsets[:, None] + np.arange(size)[None, :]
    marks, periods, matches = [0], [], []
    pos = 0
    while pos + lag_high + size <= len(x) and len(periods) < 160:
        a = x[pos:pos + size]
        a = a - a.mean()
        cand = x[pos + rows]
        cand = cand - cand.mean(axis=1, keepdims=True)
        den = np.sqrt(np.dot(a, a) * np.sum(cand * cand, axis=1))
        c = np.dot(cand, a) / np.maximum(den, 1e-12)
        k = int(np.argmax(c))
        shift, best = 0.0, float(c[k])
        if 0 < k < len(c) - 1:
            curve = c[k - 1] - 2.0 * c[k] + c[k + 1]
            if curve < -1e-12:
                shift = float(np.clip(0.5 * (c[k - 1] - c[k + 1]) / curve, -0.5, 0.5))
                best = float(c[k] - 0.25 * (c[k - 1] - c[k + 1]) * shift)
        periods.append(float(offsets[k]) + shift)
        matches.append(min(best, 1.0))
        pos += int(offsets[k])
        marks.append(pos)
    return np.array(marks, dtype=int), np.array(periods), np.array(matches)


def _cepstral_peak(x, fs):
    # Height of the cepstral peak in the voice range above its straight trend, in dB.
    size = min(len(x), int(0.128 * fs))
    q_low, q_high = int(fs / 500.0), min(int(fs / 65.0), size // 2 - 1)
    if q_high <= q_low + 5:
        return 0.0
    starts = np.arange(0, len(x) - size + 1, max(1, size // 2))
    frames = x[starts[:, None] + np.arange(size)[None, :]]
    frames = (frames - frames.mean(axis=1, keepdims=True)) * np.hanning(size)
    nfft = int(2 ** math.ceil(math.log2(size)))
    power = np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2
    floor = 1e-8 * np.max(power, axis=1, keepdims=True) + 1e-15
    cep = np.fft.irfft(10.0 * np.log10(power + floor), axis=1)
    cep = np.mean(np.abs(cep), axis=0)
    q = np.arange(q_low, q_high + 1)
    values = cep[q]
    trend = np.polyval(np.polyfit(q.astype(float), values, 1), q)
    return float(np.max(values - trend))


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    f0 = jitter = shimmer = hnr = alternation = high_match = cpp = fraction = 0.0
    if len(x) >= int(0.1 * fs) and np.ptp(x) > 1e-9:
        x = x - np.mean(x)
        x = x / (np.max(np.abs(x)) + 1e-12)
        start, stop, fraction = _voiced_part(x, fs)
        voiced = x[start:stop]
        cpp = _cepstral_peak(voiced, fs)
        sos_low = sps.butter(2, min(1000.0, 0.4 * fs), btype="low", fs=fs, output="sos")
        period = _usual_period(sps.sosfiltfilt(sos_low, voiced), fs)
        if period > 0:
            marks, periods, matches = _track_cycles(voiced, period)
            if len(periods) >= 4:
                f0 = fs / max(float(np.median(periods)), 1.0)
                jitter = 100.0 * np.mean(np.abs(np.diff(periods))) / max(np.mean(periods), 1.0)
                heights = np.array([np.ptp(voiced[m:m + period]) for m in marks[:-1]])
                shimmer = 100.0 * np.mean(np.abs(np.diff(heights))) / max(np.mean(heights), 1e-9)
                c = float(np.clip(np.median(matches), 0.01, 0.9999))
                hnr = 10.0 * math.log10(c / (1.0 - c))
                next_one = [_match(voiced[a:a + period], voiced[b:b + period])
                            for a, b in zip(marks[:-2], marks[1:-1])]
                next_two = [_match(voiced[a:a + period], voiced[b:b + period])
                            for a, b in zip(marks[:-2], marks[2:])]
                alternation = float(np.mean(next_two) - np.mean(next_one))
                sos_high = sps.butter(4, min(1800.0, 0.35 * fs), btype="high", fs=fs, output="sos")
                upper = sps.sosfiltfilt(sos_high, voiced)
                high_match = float(np.median([
                    _match(upper[a:a + period], upper[b:b + period])
                    for a, b in zip(marks[:-1], marks[1:])]))
    return {
        "f0_median_hz": _finite(f0),
        # Usual vocal fold vibration rate, which helps because disorders can shift the pitch and the other measures depend on it.
        "jitter_percent": _finite(jitter),
        # Mean change in length between neighbouring cycles relative to the usual length, which rises when the vocal folds vibrate irregularly.
        "shimmer_percent": _finite(shimmer),
        # Mean change in height between neighbouring cycles relative to the usual height, which rises when the folds close unevenly.
        "cycle_hnr_db": _finite(hnr),
        # Harmonic-to-noise ratio from how well each cycle matches the next, which falls in breathy or hoarse voices.
        "alternate_cycle_gain": _finite(alternation),
        # How much better a cycle matches the second next cycle than the next one, which rises in rough voices with period doubling.
        "high_band_cycle_match": _finite(high_match),
        # Usual similarity of neighbouring cycles above about 1800 Hz, which falls when air leaking through the folds adds noise there.
        "cepstral_peak_prominence_db": _finite(cpp),
        # Height of the cepstral pitch peak above its trend, which is low in dysphonic voices and does not need exact cycle marks.
        "voiced_fraction": _finite(fraction),
        # Share of the window that is loud compared with its loudest part, which falls with late voice onset or breaks in the held vowel.
    }


def _steady_part(x, fs):
    # Voiced part without the 40 ms next to an onset or an offset inside the window.
    start, stop, _ = _voiced_part(x, fs)
    trim = int(0.04 * fs)
    if start > 0 and stop - start - trim >= int(0.12 * fs):
        start += trim
    if len(x) - stop > int(0.02 * fs) and stop - start - trim >= int(0.12 * fs):
        stop -= trim
    return x[start:stop]


def _local_perturbation(values):
    # Median distance of each value from the mean of the five values around it, in percent.
    if len(values) < 7:
        return 0.0
    smooth = np.convolve(values, np.ones(5) / 5.0, mode="valid")
    return float(100.0 * np.median(np.abs(values[2:-2] - smooth) / np.maximum(np.abs(smooth), 1e-9)))


def _pitch_wander(periods):
    # Spread of the smoothed pitch around its straight trend, in semitones.
    if len(periods) < 10:
        return 0.0
    smooth = np.convolve(periods, np.ones(5) / 5.0, mode="valid")
    tones = 12.0 * np.log2(np.maximum(smooth, 1.0))
    t = np.linspace(-1.0, 1.0, len(tones))
    return float(np.std(tones - np.polyval(np.polyfit(t, tones, 1), t)))


def _harmonic_levels(x, fs, marks, periods):
    # Level of harmonic 1 against 2, and of the points halfway between harmonics against the harmonics, in dB.
    usual = float(np.median(periods))
    size = min(len(x), int(10 * usual))
    if size < 5 * usual:
        return 0.0, 0.0
    nfft = int(2 ** math.ceil(math.log2(4 * size)))
    window = np.hanning(size)
    freqs = np.arange(nfft // 2 + 1) * fs / nfft
    first_second, between = [], []
    for s in range(0, len(x) - size + 1, max(1, size // 2)):
        frame = x[s:s + size]
        power = np.abs(np.fft.rfft((frame - frame.mean()) * window, nfft)) ** 2
        inside = (marks[:-1] >= s) & (marks[:-1] < s + size)
        local = float(np.median(periods[inside])) if np.any(inside) else usual
        ratio = freqs * max(local, 1.0) / fs
        harmonics = [float(np.sum(power[np.abs(ratio - k) < 0.15])) for k in range(1, 7)]
        halves = [float(np.sum(power[np.abs(ratio - k - 0.5) < 0.15])) for k in range(1, 6)]
        total = sum(harmonics)
        if total <= 1e-12:
            continue
        tiny = 1e-6 * total
        first_second.append(10.0 * math.log10((harmonics[0] + tiny) / (harmonics[1] + tiny)))
        between.append(10.0 * math.log10((sum(halves) + tiny) / total))
    if not between:
        return 0.0, 0.0
    return float(np.median(first_second)), float(np.median(between))


def _closure_sharpness(x, marks, period):
    # Share of the energy of each cycle of the inverse filtered voice that lies close to its main pulse.
    order = 10
    if len(x) < 8 * order:
        return 0.0
    tapered = x * np.hanning(len(x))
    r = np.array([float(np.dot(tapered[:len(x) - k], tapered[k:])) for k in range(order + 1)])
    if r[0] <= 1e-12:
        return 0.0
    r[0] *= 1.0001
    coefs = linalg.solve_toeplitz(r[:order], r[1:order + 1])
    residual = sps.lfilter(np.concatenate(([1.0], -coefs)), [1.0], x)
    energy = residual ** 2
    half = period // 2
    near = max(1, int(round(0.08 * period)))
    shares = []
    for m in marks[:-1]:
        p = int(m) + int(np.argmax(energy[m:m + period]))
        if p - half < order or p + half + 1 > len(x):
            continue
        whole = float(np.sum(energy[p - half:p + half + 1]))
        if whole > 1e-12:
            shares.append(float(np.sum(energy[p - near:p + near + 1])) / whole)
    return float(np.median(shares)) if shares else 0.0


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    period_change = energy_change = wander = weak = mid_hnr = h1_h2 = sub = sharp = 0.0
    if len(x) >= int(0.1 * fs) and np.ptp(x) > 1e-9:
        x = x - np.mean(x)
        x = x / (np.max(np.abs(x)) + 1e-12)
        sos_rumble = sps.butter(2, 50.0, btype="high", fs=fs, output="sos")
        voiced = _steady_part(sps.sosfiltfilt(sos_rumble, x), fs)
        sos_low = sps.butter(2, min(1000.0, 0.4 * fs), btype="low", fs=fs, output="sos")
        period = _usual_period(sps.sosfiltfilt(sos_low, voiced), fs)
        if period > 0:
            marks, periods, matches = _track_cycles(voiced, period)
            if len(periods) >= 4:
                period_change = _local_perturbation(periods)
                levels = np.array([np.std(voiced[m:m + period]) for m in marks[:-1]])
                energy_change = _local_perturbation(levels)
                wander = _pitch_wander(periods)
                weak = float(np.percentile(matches, 10))
                band = [min(500.0, 0.1 * fs), min(1500.0, 0.3 * fs)]
                sos_mid = sps.butter(2, band, btype="band", fs=fs, output="sos")
                middle = sps.sosfiltfilt(sos_mid, voiced)
                c = float(np.median([_match(middle[a:a + period], middle[b:b + period])
                                     for a, b in zip(marks[:-1], marks[1:])]))
                c = min(max(c, 0.01), 0.9999)
                mid_hnr = 10.0 * math.log10(c / (1.0 - c))
                h1_h2, sub = _harmonic_levels(voiced, fs, marks, periods)
                sharp = _closure_sharpness(voiced, marks, period)
    return {
        "period_perturbation_5": _finite(period_change),
        # Usual percent distance of a cycle length from the mean of five cycles, which shows irregular vibration without counting slow pitch drift.
        "energy_perturbation_5": _finite(energy_change),
        # Usual percent distance of a cycle's strength from the mean of five cycles, which rises with unsteady closure but ignores a slow swell or onset.
        "pitch_wander_semitones": _finite(wander),
        # Spread of the smoothed pitch around its straight trend, which rises with tremor or poor control of the held vowel.
        "weak_cycle_match": _finite(weak),
        # Similarity to the next cycle reached by all but the worst tenth of cycles, which falls when the voice breaks briefly.
        "mid_band_hnr_db": _finite(mid_hnr),
        # Harmonic-to-noise ratio of neighbouring cycles between 500 and 1500 Hz, which falls when noise is strong enough to reach the main vowel resonances.
        "h1_h2_db": _finite(h1_h2),
        # Level of the first harmonic against the second, which tends to be high in breathy voices and low in pressed voices.
        "subharmonic_level_db": _finite(sub),
        # Energy halfway between the harmonics against the harmonics themselves, which rises with period doubling, roughness and noise.
        "closure_sharpness": _finite(sharp),
        # Share of a cycle's inverse filtered energy close to its main pulse, which falls when the vocal folds close softly or incompletely.
    }


def _inverse_filtered(x):
    # Voice with its resonances removed by linear prediction, which leaves the glottal pulses and the noise.
    order = 10
    if len(x) < 8 * order:
        return np.zeros(len(x))
    tapered = x * np.hanning(len(x))
    r = np.array([float(np.dot(tapered[:len(x) - k], tapered[k:])) for k in range(order + 1)])
    if r[0] <= 1e-12:
        return np.zeros(len(x))
    r[0] *= 1.0001
    coefs = linalg.solve_toeplitz(r[:order], r[1:order + 1])
    return sps.lfilter(np.concatenate(([1.0], -coefs)), [1.0], x)


def _band_bank(x):
    # Complex band signals: seven overlapping bands, each an eighth of the sampling frequency wide.
    n = len(x)
    nfft = int(2 ** math.ceil(math.log2(max(n, 16))))
    spectrum = np.fft.fft(x, nfft)
    position = np.arange(nfft) / nfft
    centres = np.arange(1, 8) / 16.0
    distance = np.abs(position[None, :] - centres[:, None]) * 16.0
    weights = np.where(distance < 1.0, 0.5 + 0.5 * np.cos(np.pi * np.minimum(distance, 1.0)), 0.0)
    return np.fft.ifft(2.0 * spectrum[None, :] * weights, axis=1)[:, :n]


def _excitation_ratio(bank, fs):
    # Best correlation between the envelopes of two separate bands, averaged over 64 ms frames.
    envelopes = np.abs(bank)
    n = envelopes.shape[1]
    size = min(n, int(0.064 * fs))
    most = max(1, int(round(0.0003 * fs)))
    if size < 4 * most + 16:
        return 0.0
    count = envelopes.shape[0]
    far = np.abs(np.arange(count)[:, None] - np.arange(count)[None, :]) >= 2
    total = np.zeros((2 * most + 1, count, count))
    frames = 0
    for s in range(0, n - size + 1, max(1, size // 2)):
        part = envelopes[:, s:s + size]
        a = part[:, most:size - most]
        a = a - a.mean(axis=1, keepdims=True)
        a = a / np.maximum(np.sqrt(np.sum(a * a, axis=1, keepdims=True)), 1e-9)
        for j in range(2 * most + 1):
            b = part[:, j:j + size - 2 * most]
            b = b - b.mean(axis=1, keepdims=True)
            b = b / np.maximum(np.sqrt(np.sum(b * b, axis=1, keepdims=True)), 1e-9)
            total[j] += np.dot(a, b.T)
        frames += 1
    best = np.max(total, axis=0) / max(frames, 1)
    return float(np.max(best[far]))


def _band_coherence(bank, marks, period):
    # Usual similarity of neighbouring cycles in each band, not changed by small timing errors.
    steps = np.arange(period)[None, :]
    a = bank[:, marks[:-1][:, None] + steps]
    b = bank[:, marks[1:][:, None] + steps]
    top = np.abs(np.sum(np.conj(a) * b, axis=2))
    den = np.sqrt(np.sum(np.abs(a) ** 2, axis=2) * np.sum(np.abs(b) ** 2, axis=2))
    return np.median(top / np.maximum(den, 1e-15), axis=1)


def _glottal_pulses(residual, marks, period):
    # Time and height of the main pulse of each cycle, searched close to its usual place in the cycle.
    smooth = np.convolve(residual, [0.25, 0.5, 0.25], mode="same")
    n = len(smooth)
    template = np.mean(smooth[marks[:, None] + np.arange(period)[None, :]], axis=0)
    place = int(np.argmax(np.abs(template)))
    if template[place] < 0:
        smooth = -smooth
    reach = max(2, int(round(0.15 * period)))
    places, times, heights = [], [], []
    for m in marks:
        low = max(1, int(m) + place - reach)
        high = min(n - 1, int(m) + place + reach + 1)
        if high - low < reach:
            continue
        k = low + int(np.argmax(smooth[low:high]))
        left, mid, right = float(smooth[k - 1]), float(smooth[k]), float(smooth[k + 1])
        curve = left - 2.0 * mid + right
        shift = 0.0
        if curve < -1e-12:
            shift = min(max(0.5 * (left - right) / curve, -0.5), 0.5)
        places.append(k)
        times.append(k + shift)
        heights.append(mid - 0.25 * (left - right) * shift)
    return np.array(places, dtype=int), np.array(times), np.array(heights)


def _alternation(heights):
    # Log ratio of the change to the next pulse and the change to the second next pulse.
    if len(heights) < 6:
        return 0.0
    tiny = 0.005 * float(np.mean(np.abs(heights))) + 1e-12
    one = float(np.mean(np.abs(heights[1:] - heights[:-1])))
    two = float(np.mean(np.abs(heights[2:] - heights[:-2])))
    return math.log((one + tiny) / (two + tiny))


def _aligned_cycles(x, places, period):
    # One row per cycle, each starting a tenth of a cycle before its main pulse.
    starts = places - period // 10
    starts = starts[(starts >= 0) & (starts + period <= len(x))]
    if len(starts) < 4:
        return None
    return x[starts[:, None] + np.arange(period)[None, :]]


def _quiet_noise(cycles):
    # Cycle to cycle noise in the quietest third of the cycle against the mean energy of the voice, in dB.
    noise = cycles[1:-1] - 0.5 * (cycles[:-2] + cycles[2:])
    noise = np.median(noise ** 2, axis=0) / 1.5
    energy = np.mean(cycles ** 2, axis=0)
    around = np.concatenate((energy[-2:], energy, energy[:2]))
    order = np.argsort(np.convolve(around, np.ones(5) / 5.0, mode="valid"))
    quiet = order[:max(3, len(order) // 3)]
    whole = float(np.mean(energy))
    if whole <= 1e-12:
        return 0.0
    return 10.0 * math.log10(float(np.mean(noise[quiet])) / whole + 1e-6)


def _shape_loss(cycles, fs, period):
    # How much less alike cycles 40 ms apart are than neighbouring cycles.
    far = max(2, int(round(0.04 * fs / period)))
    if len(cycles) < far + 3:
        return 0.0
    z = cycles - cycles.mean(axis=1, keepdims=True)
    z = z / np.maximum(np.sqrt(np.sum(z * z, axis=1, keepdims=True)), 1e-9)
    near_match = float(np.median(np.sum(z[1:] * z[:-1], axis=1)))
    far_match = float(np.median(np.sum(z[far:] * z[:-far], axis=1)))
    return near_match - far_match


def _cycle_decay(cycles, period):
    # Energy soon after the pulse against the energy late in the cycle, in dB.
    lead = period // 10
    z = cycles - cycles.mean(axis=1, keepdims=True)
    early = np.mean(z[:, lead:lead + max(2, int(0.3 * period))] ** 2, axis=1)
    late = np.mean(z[:, lead + int(0.55 * period):lead + max(int(0.85 * period), int(0.55 * period) + 2)] ** 2, axis=1)
    tiny = 1e-4 * np.mean(z ** 2, axis=1) + 1e-12
    return float(np.median(10.0 * np.log10((early + tiny) / (late + tiny))))


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    gne = upper = drop = pulse_jitter = alternate = quiet = loss = decay = 0.0
    if len(x) >= int(0.1 * fs) and np.ptp(x) > 1e-9:
        x = x - np.mean(x)
        x = x / (np.max(np.abs(x)) + 1e-12)
        sos_rumble = sps.butter(2, 50.0, btype="high", fs=fs, output="sos")
        voiced = _steady_part(sps.sosfiltfilt(sos_rumble, x), fs)
        residual = _inverse_filtered(voiced)
        bank = _band_bank(residual)
        gne = _excitation_ratio(bank, fs)
        sos_low = sps.butter(2, min(1000.0, 0.4 * fs), btype="low", fs=fs, output="sos")
        period = _usual_period(sps.sosfiltfilt(sos_low, voiced), fs)
        if period > 0:
            marks, periods, _ = _track_cycles(voiced, period)
            if len(periods) >= 4:
                coherence = _band_coherence(bank, marks, period)
                upper = float(np.mean(coherence[4:]))
                drop = float(np.mean(coherence[:2])) - upper
                places, times, heights = _glottal_pulses(residual, marks, period)
                pulse_jitter = _local_perturbation(np.diff(times))
                alternate = _alternation(heights)
                cycles = _aligned_cycles(voiced, places, period)
                if cycles is not None:
                    quiet = _quiet_noise(cycles)
                    loss = _shape_loss(cycles, fs, period)
                    decay = _cycle_decay(cycles, period)
    return {
        "glottal_noise_excitation": _finite(gne),
        # Best agreement between the envelopes of separate frequency bands, which is high when sharp glottal pulses excite all bands together and low when air noise does.
        "upper_band_coherence": _finite(upper),
        # Similarity of neighbouring cycles above about 2000 Hz that tolerates small timing errors, which falls when breath noise replaces the upper harmonics.
        "coherence_drop": _finite(drop),
        # Loss of cycle similarity from the lowest bands to the upper bands, which separates breath noise at high frequencies from irregular vibration that hurts all bands.
        "pulse_jitter_percent": _finite(pulse_jitter),
        # Usual percent distance of the time between glottal pulses from its five-cycle mean, which shows irregular closing without the influence of the vowel shape.
        "pulse_alternation": _finite(alternate),
        # Log ratio of the height change to the next pulse and to the second next pulse, which rises above its usual level when strong and weak pulses alternate in a rough voice.
        "quiet_phase_noise_db": _finite(quiet),
        # Cycle to cycle noise in the quietest third of the cycle against the voice energy, which rises when air leaks between the pulses.
        "shape_loss_40ms": _finite(loss),
        # How much less alike cycles 40 ms apart are than neighbouring ones, which rises when the vibration pattern does not stay stable.
        "cycle_decay_db": _finite(decay),
        # Energy soon after the glottal pulse against the energy late in the cycle, which changes when incomplete closure damps the resonances or softens the pulse.
    }
