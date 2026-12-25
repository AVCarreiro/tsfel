import math
import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _band(x, fs, low, high):
    high = min(high, 0.45 * fs)
    sos = sps.butter(2, [low / (fs / 2), high / (fs / 2)], btype="band", output="sos")
    return sps.sosfiltfilt(sos, x)


def _find_beats(x, fs):
    # QRS energy envelope with a threshold that one large artefact cannot raise
    q = _band(x, fs, 8.0, 25.0)
    width = max(3, int(0.10 * fs))
    env = np.sqrt(np.maximum(np.convolve(q * q, np.ones(width) / width, mode="same"), 0.0))
    chunk = int(2 * fs)
    tops = [np.max(env[i:i + chunk]) for i in range(0, len(env) - chunk // 2, chunk)]
    level = float(np.median(tops)) if tops else 0.0
    if level < 1e-7:
        return np.array([], dtype=int)
    peaks, _ = sps.find_peaks(env, height=0.45 * level, distance=max(1, int(0.27 * fs)))
    if len(peaks) == 0:
        return np.array([], dtype=int)
    # align all beats on the same polarity of the QRS
    h = int(0.07 * fs)
    spans = [(max(0, p - h), min(len(q), p + h + 1)) for p in peaks]
    up = np.median([np.max(q[a:b]) for a, b in spans])
    down = np.median([-np.min(q[a:b]) for a, b in spans])
    s = 1.0 if up >= down else -1.0
    r = np.array([a + int(np.argmax(s * q[a:b])) for a, b in spans], dtype=int)
    return np.unique(r)


def _blank_qrs(x, beats, fs):
    # replace each QRS complex with a straight line
    y = x.copy()
    h = int(0.07 * fs)
    n = len(y)
    for r in beats:
        a, b = max(0, r - h), min(n - 1, r + h)
        if b > a:
            left = np.mean(x[max(0, a - 2):a + 1])
            right = np.mean(x[b:min(n, b + 3)])
            y[a:b + 1] = np.linspace(left, right, b - a + 1)
    return y


def _median_beat(x, beats, before, after):
    rows = [x[r - before:r + after] for r in beats if r - before >= 0 and r + after <= len(x)]
    if len(rows) < 3:
        return None, None
    rows = np.array(rows)
    return rows, np.median(rows, axis=0)


def _subtract_beats(x, beats, template, before):
    # remove the median P-QRS-T of every beat, up to the start of the next beat
    y = x.copy()
    n = len(x)
    ramp = np.linspace(template[0], template[-1], len(template))
    t = template - ramp
    for i, r in enumerate(beats):
        a = r - before
        stop = min(n, a + len(t))
        if i + 1 < len(beats):
            stop = min(stop, beats[i + 1] - before)
        start = max(0, a)
        if stop > start:
            y[start:stop] -= t[start - a:stop - a]
    return y


def _peak_share(x, fs):
    z = _band(x, fs, 2.0, 15.0)
    f, p = sps.periodogram(z, fs, window="hann")
    m = (f >= 3.0) & (f <= 10.0)
    total = float(np.sum(p[m]))
    if total < 1e-14:
        return 0.0
    centre = f[m][int(np.argmax(p[m]))]
    return float(np.sum(p[m & (np.abs(f - centre) <= 0.4)]) / total)


def _flutter_repeat(x, fs):
    z = _band(x, fs, 3.0, 15.0)
    best = -1.0
    if np.std(z) < 1e-7:
        return 0.0
    for lag in range(int(0.17 * fs), int(0.28 * fs) + 1):
        a, b = z[:-lag], z[lag:]
        den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
        if den > 1e-14:
            best = max(best, float(np.dot(a, b)) / den)
    return best


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    rate, irregular, steady = 0.0, 0.0, 0.0
    p_height, p_repeat = 0.0, 0.0
    share, size, repeat = 0.0, 0.0, 0.0

    if len(x) >= 2 * fs and np.std(x) > 1e-7:
        x = _band(x - np.median(x), fs, 0.5, 40.0)
        beats = _find_beats(x, fs)

        if len(beats) >= 3:
            rr = np.diff(beats) / fs
            mid = max(float(np.median(rr)), 1e-3)
            rate = 60.0 / mid
            steady = float(np.mean(np.abs(rr - mid) <= 0.06 * mid))
            if len(rr) >= 2:
                irregular = float(np.median(np.abs(np.diff(rr)))) / mid

        blanked = _blank_qrs(x, beats, fs)
        repeat = _flutter_repeat(blanked, fs)
        rest = blanked

        before, after = int(0.28 * fs), int(0.50 * fs)
        rows, beat = _median_beat(x, beats, before, after)
        if rows is not None:
            h = int(0.07 * fs)
            qrs = float(np.ptp(beat[before - h:before + h + 1]))

            # P wave region, from 280 to 60 ms before the R peak
            seg = rows[:, :before - int(0.06 * fs)]
            m = np.median(seg, axis=0)
            line = np.linspace(np.mean(m[:4]), np.mean(m[-4:]), len(m))
            bump = m - line
            if qrs > 1e-6:
                p_height = float(bump[int(np.argmax(np.abs(bump)))]) / qrs

            z = sps.detrend(seg, axis=1)
            norm = np.sqrt(np.sum(z * z, axis=1))
            z = z[norm > 1e-7] / norm[norm > 1e-7][:, None]
            if len(z) >= 3:
                c = z @ z.T
                p_repeat = float(np.median(c[np.triu_indices(len(z), 1)]))

            rest = _blank_qrs(_subtract_beats(x, beats, beat, before), beats, fs)
            if qrs > 1e-6:
                waves = _band(rest, fs, 3.0, 12.0)
                size = float(np.median(np.abs(waves))) / qrs
        share = _peak_share(rest, fs)

    out = {
        "heart_rate": rate,  # Beats per minute from the median RR interval; it separates sinus tachycardia (above 100) from normal sinus rhythm.
        "rr_irregularity": irregular,  # Typical change between neighbouring RR intervals relative to the median RR; it is high in fibrillation and low in sinus rhythms.
        "rr_steady_share": steady,  # Share of RR intervals within 6 percent of the median; flutter with fixed or switching block keeps more equal intervals than fibrillation.
        "p_wave_height": p_height,  # Signed height of the bump before the QRS in the median beat relative to QRS size; a clear P wave points to a sinus rhythm.
        "p_wave_repeat": p_repeat,  # Median correlation between beats of the part before the QRS; it is high when a P wave is locked to each QRS and low in fibrillation.
        "atrial_peak_share": share,  # Share of 3 to 10 Hz power in one narrow peak after the median beat is removed; regular flutter waves give a sharper peak than fibrillation.
        "atrial_wave_size": size,  # Size of the 3 to 12 Hz activity left after removing the median beat, relative to QRS size; flutter and fibrillation waves raise it.
        "flutter_repeat": repeat,  # Best self-similarity at 0.17 to 0.28 s with the QRS blanked; flutter waves repeat at this atrial cycle length, even with 2:1 conduction.
    }
    return {k: (float(v) if math.isfinite(v) else 0.0) for k, v in out.items()}


def _envelope_rhythm(x, fs):
    # rate and regularity from the autocorrelation of the clipped QRS envelope
    q = _band(x, fs, 8.0, 25.0)
    width = max(3, int(0.10 * fs))
    env = np.sqrt(np.maximum(np.convolve(q * q, np.ones(width) / width, mode="same"), 0.0))
    chunk = int(2 * fs)
    tops = [np.max(env[i:i + chunk]) for i in range(0, len(env) - chunk // 2, chunk)]
    level = float(np.median(tops)) if tops else 0.0
    if level < 1e-7:
        return 0.0, 0.0
    e = np.minimum(env, level)
    e = e - np.mean(e)
    low, high = int(0.30 * fs), min(int(1.7 * fs), len(e) // 2)
    if high - low < 5:
        return 0.0, 0.0
    ac = np.zeros(high - low)
    for k in range(low, high):
        a, b = e[:-k], e[k:]
        den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
        if den > 1e-14:
            ac[k - low] = float(np.dot(a, b)) / den
    peaks, _ = sps.find_peaks(ac)
    if len(peaks) == 0:
        return 0.0, 0.0
    top = float(np.max(ac[peaks]))
    if top <= 0.0:
        return 0.0, 0.0
    # the first high peak is one beat, later ones are multiples of it
    first = int(peaks[ac[peaks] >= 0.8 * top][0])
    return 60.0 * fs / (first + low), float(ac[first])


def _cycle_misfit(rr):
    # smallest mean distance of RR / cycle from a whole number (0.25 is chance)
    cycles = np.arange(0.17, 0.301, 0.004)
    ratio = rr[None, :] / cycles[:, None]
    return float(np.min(np.mean(np.abs(ratio - np.round(ratio)), axis=1)))


def _flutter_comb(x, beats, fs):
    z = _band(_blank_qrs(x, beats, fs), fs, 3.0, 15.0)
    keep = np.ones(len(z))
    h = int(0.08 * fs)
    for r in beats:
        keep[max(0, r - h):r + h + 1] = 0.0
    if np.sum(keep) < fs:
        return 0.0
    # clip so that T waves and artefacts cannot dominate
    limit = 3.0 * float(np.median(np.abs(z[keep > 0])))
    if limit < 1e-7:
        return 0.0
    z = np.clip(z, -limit, limit) * keep
    zz = z * z
    longest = min(int(0.92 * fs) + 2, len(z) // 2)
    ac = np.zeros(longest)
    ac[0] = 1.0
    for k in range(1, longest):
        den = math.sqrt(float(np.dot(zz[:-k], keep[k:])) * float(np.dot(zz[k:], keep[:-k])))
        if den > 1e-14:
            ac[k] = float(np.dot(z[:-k], z[k:])) / den
    lags = np.arange(0.16 * fs, 0.30 * fs, 0.5)
    grid = np.arange(longest)
    score = np.zeros(len(lags))
    for m in (1.0, 2.0, 3.0):
        score += np.interp(m * lags, grid, ac) / 3.0
        score -= np.interp((m - 0.5) * lags, grid, ac) / 3.0
    return float(np.max(score))


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    spread, misfit = 0.0, 0.0
    env_rate, env_repeat = 0.0, 0.0
    p_clear, p_jitter = 0.0, 0.05
    quiet, comb = 0.0, 0.0

    if len(x) >= 2 * fs and np.std(x) > 1e-7:
        x = _band(x - np.median(x), fs, 0.5, 40.0)
        smooth = _band(x, fs, 0.5, 20.0)
        beats = _find_beats(x, fs)
        env_rate, env_repeat = _envelope_rhythm(x, fs)
        comb = _flutter_comb(x, beats, fs)

        if len(beats) >= 3:
            rr = np.diff(beats) / fs
            mid = max(float(np.median(rr)), 0.2)
            spread = float(np.percentile(rr, 85) - np.percentile(rr, 15)) / mid
            misfit = _cycle_misfit(rr)

            # P wave window that shrinks at fast rates to stay clear of the T wave
            before = int(min(0.24, 0.40 * mid) * fs)
            gap = int(0.055 * fs)
            rows = [smooth[r - before:r - gap] for r in beats if r - before >= 0]
            if len(rows) >= 3 and before - gap >= 6:
                rows = sps.detrend(np.array(rows), axis=1)
                typical = np.median(rows, axis=0)
                noise = float(np.median(np.std(rows - typical, axis=1)))
                size = float(np.std(typical))
                if size + noise > 1e-9:
                    p_clear = size / (size + noise)
                sign = 1.0 if np.max(typical) >= -np.min(typical) else -1.0
                places = np.argmax(sign * rows, axis=1) / fs
                p_jitter = float(np.mean(np.abs(places - np.median(places))))

            # flattest stretch between neighbouring QRS complexes
            h = int(0.07 * fs)
            heights = [np.ptp(smooth[max(0, r - h):r + h + 1]) for r in beats]
            qrs = float(np.median(heights))
            w = max(3, int(0.14 * fs))
            local = ndimage.maximum_filter1d(smooth, w) - ndimage.minimum_filter1d(smooth, w)
            flats = []
            for a, b in zip(beats[:-1], beats[1:]):
                start, stop = a + int(0.16 * fs), b - int(0.13 * fs)
                if stop - start >= 3:
                    flats.append(float(np.percentile(local[start:stop], 10)))
            if flats and qrs > 1e-6:
                quiet = float(np.median(flats)) / qrs

    out = {
        "rr_spread": spread,  # Distance between long and short RR intervals relative to the median; it is wide in fibrillation and also shows a switching block that neighbour differences can miss.
        "rr_cycle_misfit": misfit,  # Distance of the RR intervals from whole multiples of one atrial cycle; flutter with changing block fits better than the random intervals of fibrillation.
        "envelope_rate": env_rate,  # Beats per minute from the repetition of the QRS envelope; it separates sinus tachycardia from sinus rhythm even when single beats are missed.
        "envelope_repeat": env_repeat,  # How well the QRS pattern repeats after one beat; it is high for regular sinus rhythms and low for the irregular beats of fibrillation.
        "p_wave_clarity": p_clear,  # Size of the common wave before the QRS compared with its beat-to-beat change; a real P wave is the same in every beat, fibrillation waves are not.
        "p_time_jitter": p_jitter,  # Mean shift in seconds of the largest bump before the QRS; the PR interval is constant in sinus rhythms and has no fixed value in fibrillation.
        "flattest_gap": quiet,  # Movement in the calmest 140 ms between beats relative to QRS size; sinus rhythm has a flat rest line while flutter waves never pause.
        "flutter_comb": comb,  # Strength of peaks at 1, 2 and 3 atrial cycles against the troughs between them; regular flutter waves score high, and fibrillation loses its phase.
    }
    return {k: (float(v) if math.isfinite(v) else 0.0) for k, v in out.items()}


def _normal_beats(x, beats, fs):
    # True for beats whose QRS looks like the median QRS in shape and size
    h = int(0.08 * fs)
    good = np.zeros(len(beats), dtype=bool)
    inside = np.array([r - h >= 0 and r + h < len(x) for r in beats], dtype=bool)
    if np.sum(inside) < 3:
        return good
    rows = np.array([x[r - h:r + h + 1] for r in beats[inside]])
    rows = rows - np.mean(rows, axis=1, keepdims=True)
    typical = np.median(rows, axis=0)
    size = math.sqrt(float(np.dot(typical, typical)))
    if size < 1e-7:
        return good
    norms = np.sqrt(np.sum(rows * rows, axis=1))
    match = (rows @ typical) / (np.maximum(norms, 1e-9) * size)
    good[inside] = (match > 0.8) & (norms > 0.5 * size) & (norms < 2.0 * size)
    return good


def _two_group_spread(rr):
    # smallest mean distance to the group median when sorted RR are cut in two groups
    s = np.sort(rr)
    best = float(np.mean(np.abs(s - np.median(s))))
    for k in range(2, len(s) - 1):
        a, b = s[:k], s[k:]
        cost = np.sum(np.abs(a - np.median(a))) + np.sum(np.abs(b - np.median(b)))
        best = min(best, float(cost) / len(s))
    return best


def _waves_per_beat(blanked, beats, fs):
    z = _band(blanked, fs, 1.5, 12.0)
    ranges = [np.ptp(z[a:b]) for a, b in zip(beats[:-1], beats[1:]) if b - a > 2]
    if not ranges:
        return 0.0
    limit = 0.2 * float(np.median(ranges))
    if limit < 1e-7:
        return 0.0
    tops, _ = sps.find_peaks(z, prominence=limit)
    h = int(0.08 * fs)
    counts = []
    for a, b in zip(beats[:-1], beats[1:]):
        counts.append(np.sum((tops > a + h) & (tops < b - h)))
    return float(np.mean(counts))


def _atrial_sine(blanked, beats, fs):
    # one sine per 2.5 s, fitted only to the samples between T wave and next QRS
    z = _band(blanked, fs, 3.0, 15.0)
    keep = np.zeros(len(z))
    for a, b in zip(beats[:-1], beats[1:]):
        start = a + int(min(0.36 * fs, 0.6 * (b - a)))
        stop = b - int(0.06 * fs)
        if stop > start:
            keep[start:stop] = 1.0
    size = min(int(2.5 * fs), len(z))
    freqs = np.arange(3.2, 9.6, 0.1)
    angle = 2.0 * np.pi * freqs[:, None] * (np.arange(size) / fs)[None, :]
    cos, sin = np.cos(angle), np.sin(angle)
    fits = []
    for i in range(0, len(z) - size + 1, size):
        w = keep[i:i + size]
        n = float(np.sum(w))
        if n < 0.15 * size:
            continue
        v = z[i:i + size]
        v = (v - np.dot(v, w) / n) * w
        total = float(np.dot(v, v))
        if total < 1e-12:
            continue
        c = cos - ((cos @ w) / n)[:, None]
        s = sin - ((sin @ w) / n)[:, None]
        cc, ss, cs = (c * c) @ w, (s * s) @ w, (c * s) @ w
        cv, sv = c @ v, s @ v
        det = np.maximum(cc * ss - cs * cs, 1e-6 * n * n)
        fit = (ss * cv * cv - 2.0 * cs * cv * sv + cc * sv * sv) / (det * total)
        fits.append(np.clip(fit, 0.0, 1.0))
    if not fits:
        return 0.0, 0.0
    mean_fit = np.mean(np.array(fits), axis=0)
    k = int(np.argmax(mean_fit))
    return float(mean_fit[k]), float(freqs[k])


def _cycle_repeat(blanked, beats, mid, fs):
    # average all RR cycles, then test for whole numbers of atrial waves per cycle
    z = _band(blanked, fs, 3.0, 15.0)
    points = 120
    phase = np.arange(points) / points
    grid = np.arange(len(z))
    rows = []
    for a, b in zip(beats[:-1], beats[1:]):
        if abs((b - a) / fs - mid) <= 0.15 * mid:
            rows.append(np.interp(a + phase * (b - a), grid, z))
    if len(rows) < 3:
        return 0.0
    cycle = np.median(np.array(rows), axis=0)
    edge = 0.08 / mid
    keep = ((phase > edge) & (phase < 1.0 - edge)).astype(float)
    if np.sum(keep) < 20:
        return 0.0
    cycle = (cycle - np.sum(cycle * keep) / np.sum(keep)) * keep
    power = cycle * cycle
    if np.sum(power) < 1e-12:
        return 0.0
    scores = []
    for n in range(2, 9):
        if not 0.17 <= mid / n <= 0.30:
            continue
        shift = int(round(points / n))
        pair = []
        for k in (shift, shift // 2):
            other, mask = np.roll(cycle, k), np.roll(keep, k)
            den = math.sqrt(float(np.sum(power * mask)) * float(np.sum(other * other * keep)))
            pair.append(float(np.sum(cycle * other)) / den if den > 1e-14 else 0.0)
        scores.append(0.5 * (pair[0] - pair[1]))
    return max(scores) if scores else 0.0


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    change, groups, short = 0.0, 0.0, 0.0
    waves, sine_fit, sine_freq = 0.0, 0.0, 0.0
    p_bump, locked = 0.0, 0.0

    if len(x) >= 2 * fs and np.std(x) > 1e-7:
        x = _band(x - np.median(x), fs, 0.5, 40.0)
        beats = _find_beats(x, fs)

        if len(beats) >= 3:
            rr = np.diff(beats) / fs
            mid = max(float(np.median(rr)), 0.2)

            # RR intervals with a normal beat at both ends
            good = _normal_beats(x, beats, fs)
            clean = good[:-1] & good[1:]
            both = clean[:-1] & clean[1:]
            steps = np.abs(np.diff(rr))
            if np.sum(both) >= 3:
                steps = steps[both]
            change = float(np.mean(np.minimum(steps, mid))) / mid
            used = rr[clean] if np.sum(clean) >= 4 else rr
            groups = _two_group_spread(used) / mid
            short = float(np.percentile(used, 10))

            blanked = _blank_qrs(x, beats, fs)
            waves = _waves_per_beat(blanked, beats, fs)
            sine_fit, sine_freq = _atrial_sine(blanked, beats, fs)
            locked = _cycle_repeat(blanked, beats, mid, fs)

            # P wave height in a window that shrinks at fast rates
            smooth = _band(x, fs, 0.5, 20.0)
            before = int(min(0.24, 0.40 * mid) * fs)
            after = int(0.07 * fs)
            gap = int(0.055 * fs)
            rows, beat = _median_beat(smooth, beats, before, after)
            if rows is not None and before - gap >= 6:
                part = beat[:before - gap]
                line = np.linspace(np.mean(part[:3]), np.mean(part[-3:]), len(part))
                bump = part - line
                qrs = float(np.ptp(beat[max(0, before - after):]))
                if qrs > 1e-6:
                    p_bump = float(bump[int(np.argmax(np.abs(bump)))]) / qrs

    out = {
        "clean_rr_change": change,  # Mean change between neighbouring RR intervals of normally shaped beats relative to the median; it stays low in sinus rhythm with a few odd beats and high in fibrillation.
        "rr_two_group_spread": groups,  # Spread left inside the RR intervals after sorting them into two groups; flutter that switches between two blocks is tight, fibrillation is not.
        "short_rr": short,  # Tenth percentile of the RR intervals in seconds; irregular rhythms have some very short intervals even when their median rate is normal.
        "waves_per_beat": waves,  # Mean number of clear bumps between two QRS complexes; sinus rhythms have about two (T and P), flutter and fibrillation often have more.
        "atrial_sine_fit": sine_fit,  # Share of the activity between T wave and next QRS that one steady sine explains; regular flutter waves fit better than fibrillation waves.
        "atrial_frequency": sine_freq,  # Frequency in Hz of the best fitting sine between the beats; flutter lies near 4 to 5.5 Hz and fibrillation is usually faster.
        "p_bump_height": p_bump,  # Signed P wave height relative to the QRS in a window adapted to the rate; it shows a P wave in sinus tachycardia without taking the T wave for it.
        "locked_wave_repeat": locked,  # How well the average RR cycle repeats itself in 2 to 8 equal atrial cycles; it finds flutter with fixed block that looks like a regular sinus rhythm.
    }
    return {k: (float(v) if math.isfinite(v) else 0.0) for k, v in out.items()}
