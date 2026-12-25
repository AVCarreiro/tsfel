import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _band(x, fs, low, high):
    high = min(high, 0.45 * fs)
    sos = sps.butter(2, [low, high], btype="bandpass", fs=fs, output="sos")
    pad = min(len(x) - 1, int(fs))
    return sps.sosfiltfilt(sos, x, padlen=pad)


def _r_peaks(x, fs):
    # Steep-slope energy finds QRS complexes of either polarity.
    q = _band(x, fs, 6.0, 25.0)
    energy = np.sqrt(ndimage.uniform_filter1d(np.gradient(q) ** 2, max(3, int(0.09 * fs))))
    blocks = np.array_split(energy, max(1, int(len(x) / (2.0 * fs))))
    level = float(np.median([np.max(b) for b in blocks]))
    if not np.isfinite(level) or level < 1e-9:
        return np.array([], dtype=int)
    rough, _ = sps.find_peaks(energy, height=0.4 * level, distance=max(1, int(0.24 * fs)))
    if len(rough) == 0:
        return np.array([], dtype=int)
    half = max(1, int(0.07 * fs))
    spans = [(max(0, p - half), min(len(q), p + half + 1)) for p in rough]
    up = np.median([np.max(q[a:b]) for a, b in spans])
    down = np.median([-np.min(q[a:b]) for a, b in spans])
    # One polarity for all beats keeps them aligned on the same wave.
    s = q if up >= down else -q
    return np.unique([a + int(np.argmax(s[a:b])) for a, b in spans])


def _cut(x, peaks, before, after):
    rows = [x[p - before:p + after] for p in peaks if p - before >= 0 and p + after <= len(x)]
    return np.array(rows) if rows else np.zeros((0, before + after))


def _corr(a, b):
    a = a - np.mean(a)
    b = b - np.mean(b)
    d = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / d) if d > 1e-12 else 0.0


def _bridge_qrs(x, peaks, fs):
    # Replace each QRS by a straight line, so mostly atrial waves and T waves remain.
    keep = np.ones(len(x), dtype=bool)
    for p in peaks:
        keep[max(0, p - int(0.06 * fs)):p + int(0.09 * fs)] = False
    if np.sum(keep) < 0.2 * len(x):
        return x.copy(), np.ones(len(x), dtype=bool)
    t = np.arange(len(x))
    return np.interp(t, t[keep], x[keep]), keep


def _p_wave(x, peaks, before, gap, qrs_size):
    # Signed bump height and beat-to-beat repeatability of the part before the QRS.
    seg = _cut(x, peaks, before, 0)
    if len(seg) < 3 or before - gap < 5:
        return 0.0, 0.0
    seg = sps.detrend(seg[:, :before - gap], axis=1)
    mid = np.median(seg, axis=0)
    n = len(mid)
    k = max(1, n // 8)
    line = np.linspace(np.mean(mid[:k]), np.mean(mid[-k:]), n)
    bump = mid - line
    height = float(bump[np.argmax(np.abs(bump))]) / qrs_size
    total = np.sum(seg, axis=0)
    repeat = np.median([_corr(row, (total - row) / (len(seg) - 1)) for row in seg])
    return height, float(repeat)


def _flutter_repeat(w, keep, fs):
    # Correlation at one atrial cycle, which must also hold at two cycles.
    first, last = int(0.15 * fs), int(0.30 * fs)
    top = 2 * last + 1
    if len(w) <= top + 10:
        return 0.0
    r = np.zeros(top + 1)
    for lag in range(first - 1, top + 1):
        ok = keep[lag:] & keep[:len(keep) - lag]
        if np.sum(ok) > 0.1 * len(w):
            r[lag] = _corr(w[lag:][ok], w[:len(w) - lag][ok])
    best = 0.0
    for lag in range(first, last + 1):
        if r[lag] >= r[lag - 1] and r[lag] >= r[lag + 1]:
            twice = np.max(r[2 * lag - 1:2 * lag + 2])
            best = max(best, min(r[lag], twice))
    return float(best)


def _flutter_line(w, fs):
    # Share of atrial-band power that sits in one narrow line at flutter rates.
    nfft = max(4096, len(w))
    power = np.abs(np.fft.rfft(w * np.hanning(len(w)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    zone = np.where((f >= 3.5) & (f <= 6.0))[0]
    total = np.sum(power[(f >= 3.0) & (f <= 12.0)])
    if len(zone) == 0 or total < 1e-15:
        return 0.0
    peak = f[zone[np.argmax(power[zone])]]
    return float(np.sum(power[np.abs(f - peak) <= 0.25]) / total)


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    rate = irregular = p_height = p_repeat = 0.0
    fl_repeat = fl_line = residual = quiet = 0.0

    if len(x) > 2 * fs and np.ptp(x) > 1e-6:
        x = _band(x - np.median(x), fs, 0.5, 35.0)
        peaks = _r_peaks(x, fs)
        if len(peaks) >= 3:
            rr = np.diff(peaks) / fs
            mid_rr = max(float(np.median(rr)), 0.2)
            rate = 60.0 / mid_rr
            irregular = float(np.mean(np.minimum(np.abs(np.diff(rr)) / mid_rr, 1.0)))

            around = _cut(x, peaks, int(0.06 * fs), int(0.08 * fs))
            qrs_size = float(np.ptp(np.median(around, axis=0))) if len(around) else 0.0
            qrs_size = max(qrs_size, 0.05 * float(np.ptp(x)), 1e-6)

            before = int(min(0.26, 0.5 * mid_rr) * fs)
            p_height, p_repeat = _p_wave(x, peaks, before, int(0.05 * fs), qrs_size)

            bridged, keep = _bridge_qrs(x, peaks, fs)
            w = _band(bridged, fs, 3.0, 12.0)
            fl_repeat = _flutter_repeat(w, keep, fs)
            fl_line = _flutter_line(w, fs)

            beats = _cut(w, peaks, before, int(min(0.40, 0.5 * mid_rr) * fs))
            if len(beats) >= 3:
                left = beats - np.median(beats, axis=0)
                residual = float(np.median(np.sqrt(np.mean(left ** 2, axis=1)))) / qrs_size

            size = max(3, int(0.08 * fs))
            local = ndimage.maximum_filter1d(bridged, size) - ndimage.minimum_filter1d(bridged, size)
            quiet = float(np.mean(local[keep] < 0.04 * qrs_size))

    out = {
        "heart_rate": rate,
        # Median ventricular rate in beats per minute, which separates sinus tachycardia (above 100) from normal sinus rhythm.
        "rr_irregularity": irregular,
        # Mean change between neighbouring RR intervals relative to the median RR, which is high in fibrillation because conduction is random.
        "p_wave_height": p_height,
        # Signed height of the median bump before the QRS relative to QRS size, which shows a P wave in sinus rhythms and little in fibrillation.
        "p_wave_repeat": p_repeat,
        # Typical correlation of each pre-QRS segment with the average of the others, which is high when a P wave is locked to every QRS and low in fibrillation.
        "flutter_repeat": fl_repeat,
        # Self-similarity of the QRS-free signal after one and two cycles of 0.15 to 0.30 s, which is high for the regular sawtooth waves of flutter.
        "flutter_line": fl_line,
        # Share of QRS-free atrial-band power in one narrow line between 3.5 and 6 Hz, which is high for flutter at about 300 per minute and spread out in fibrillation.
        "unlocked_atrial_size": residual,
        # Size of the 3 to 12 Hz activity left after removing the median beat, relative to QRS size, which is high when atrial waves are not tied to the QRS.
        "quiet_baseline_share": quiet,
        # Share of the time outside the QRS with an almost flat line, which is high in normal sinus rhythm and low when flutter or fibrillation waves never stop.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _tq_mask(n, peaks, fs):
    # Marks only the time between the end of the T wave and the next QRS.
    mask = np.zeros(n, dtype=bool)
    for a, b in zip(peaks[:-1], peaks[1:]):
        start = a + int(min(0.36 * fs, 0.55 * (b - a)))
        stop = b - int(0.08 * fs)
        if stop > start:
            mask[start:stop] = True
    return mask


def _sine_fit(w, mask, fs):
    # Best single sine through the masked samples of the whole window: frequency and explained share.
    step = max(1, int(fs / 50.0))
    idx = np.arange(0, len(w), step)
    idx = idx[mask[idx]]
    if len(idx) < 25:
        return 0.0, 0.0
    y = w[idx] - np.mean(w[idx])
    total = float(np.sum(y * y))
    if total < 1e-12:
        return 0.0, 0.0
    f = np.arange(3.5, 9.01, 0.05)
    waves = np.exp(-2j * np.pi * np.outer(f, idx / fs))
    share = 2.0 * np.abs(waves @ y) ** 2 / (len(y) * total)
    best = int(np.argmax(share))
    return float(f[best]), float(min(share[best], 1.0))


def _two_group_spread(rr):
    # Mean distance to the group median after the best split of the RR intervals into two groups.
    r = np.sort(rr)
    best = np.sum(np.abs(r - np.median(r)))
    for k in range(1, len(r)):
        a, b = r[:k], r[k:]
        cost = np.sum(np.abs(a - np.median(a))) + np.sum(np.abs(b - np.median(b)))
        best = min(best, cost)
    return float(best / len(r))


def _grid_fit(rr, freq):
    # Near 1 when every RR interval is a whole number of atrial cycles, near 0 by chance.
    if freq <= 0:
        return 0.0
    f = freq + np.linspace(-0.1, 0.1, 9)
    return float(np.max(np.mean(np.cos(2 * np.pi * np.outer(f, rr)), axis=1)))


def _hidden_ratio(y, mid_rr, fs):
    # Power at 2, 3 or 4 times the heart rate, if that is a flutter rate, against all beat harmonics.
    nfft = max(8192, len(y))
    power = np.abs(np.fft.rfft((y - np.mean(y)) * np.hanning(len(y)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    base = 1.0 / mid_rr
    parts = [float(np.sum(power[np.abs(f - k * base) <= 0.15])) for k in range(1, 7)]
    total = sum(parts)
    if total < 1e-12:
        return 0.0
    hits = [parts[k - 1] for k in (2, 3, 4) if 3.3 <= k * base <= 6.0]
    return max(hits) / total if hits else 0.0


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    typical = spread = grid = freq = 0.0
    fit = cycle_var = hidden = skew = 0.0

    if len(x) > 2 * fs and np.ptp(x) > 1e-6:
        x = _band(x - np.median(x), fs, 0.5, 35.0)
        peaks = _r_peaks(x, fs)
        if len(peaks) >= 4:
            rr = np.diff(peaks) / fs
            mid_rr = max(float(np.median(rr)), 0.2)
            typical = min(float(np.median(np.abs(np.diff(rr)))) / mid_rr, 1.0)
            spread = min(_two_group_spread(rr) / mid_rr, 1.0)

            bridged, _ = _bridge_qrs(x, peaks, fs)
            mask = _tq_mask(len(x), peaks, fs)
            w = _band(bridged, fs, 3.0, 12.0)
            freq, fit = _sine_fit(w, mask, fs)
            grid = _grid_fit(rr, freq)
            hidden = _hidden_ratio(bridged, mid_rr, fs)

            tops, _ = sps.find_peaks(w, distance=max(1, int(0.09 * fs)))
            if len(tops) >= 6:
                q1, q2, q3 = np.percentile(np.diff(tops), [25, 50, 75])
                cycle_var = float((q3 - q1) / max(q2, 1.0))

            if np.sum(mask) >= 50:
                slope = np.gradient(_band(bridged, fs, 1.5, 20.0))[mask]
                slope = slope - np.mean(slope)
                sd = float(np.std(slope))
                if sd > 1e-9:
                    skew = float(np.clip(np.mean((slope / sd) ** 3), -10.0, 10.0))

    out = {
        "rr_typical_change": typical,
        # Median change between neighbouring RR intervals relative to the median RR, which stays low in flutter with only a few block changes but is high in fibrillation.
        "rr_two_group_spread": spread,
        # Spread of RR intervals left after splitting them into two groups, which is small when flutter switches between two block ratios and large in fibrillation.
        "rr_atrial_grid": grid,
        # How well RR intervals equal whole numbers of the measured atrial cycle, which is high in flutter even with variable block and near zero in fibrillation.
        "tq_atrial_frequency": freq,
        # Best atrial frequency in Hz measured only between T wave end and QRS, which is about 4 to 5.5 in flutter and often faster in fibrillation.
        "tq_sine_fit": fit,
        # Share of the activity between T wave and QRS explained by one sine over the whole window, which is high when flutter waves keep their phase and low in fibrillation.
        "atrial_cycle_variation": cycle_var,
        # Relative spread of the time between neighbouring waves in the QRS-free signal, which is small for the steady circuit of flutter and larger in fibrillation.
        "hidden_flutter_ratio": hidden,
        # Share of beat-locked power at a multiple of the heart rate that is a flutter rate, which can reveal 2:1 flutter that looks like sinus tachycardia.
        "tq_slope_skew": skew,
        # Asymmetry between rising and falling slopes before the QRS, which is far from zero for sawtooth flutter waves and near zero for random fibrillation waves.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _share_curve(w, mask, fs, f):
    # Share of the masked samples explained by one sine, for each frequency in f.
    step = max(1, int(fs / 50.0))
    idx = np.arange(0, len(w), step)
    idx = idx[mask[idx]]
    if len(idx) < 25:
        return np.zeros(len(f))
    y = w[idx] - np.mean(w[idx])
    total = float(np.sum(y * y))
    if total < 1e-12:
        return np.zeros(len(f))
    waves = np.exp(-2j * np.pi * np.outer(f, idx / fs))
    return np.clip(2.0 * np.abs(waves @ y) ** 2 / (len(y) * total), 0.0, 1.0)


def _joint_atrial_score(w, mask, rr, fs):
    # One frequency must explain both the atrial waves and the RR intervals.
    f = np.arange(3.5, 6.51, 0.03)
    share = _share_curve(w, mask, fs, f)
    grid = np.mean(np.cos(2 * np.pi * np.outer(f, rr)), axis=1)
    return float(np.max(np.sqrt(share * np.maximum(grid, 0.0))))


def _wave_model_fit(y_all, mask, freq, fs):
    # Adjusted explained share of a repeating wave made of a base frequency and two overtones.
    step = max(1, int(fs / 50.0))
    idx = np.arange(0, len(y_all), step)
    idx = idx[mask[idx]]
    n = len(idx)
    if n < 30 or freq <= 0:
        return 0.0
    y = y_all[idx] - np.mean(y_all[idx])
    total = float(np.sum(y * y))
    if total < 1e-12:
        return 0.0
    t = idx / fs
    best = 0.0
    for f in (freq - 0.025, freq, freq + 0.025):
        cols = [np.ones(n)]
        for k in (1, 2, 3):
            cols.append(np.cos(2 * np.pi * k * f * t))
            cols.append(np.sin(2 * np.pi * k * f * t))
        a = np.column_stack(cols)
        coef = np.linalg.lstsq(a, y, rcond=None)[0]
        left = float(np.sum((y - a @ coef) ** 2)) / total
        best = max(best, 1.0 - left * (n - 1) / (n - 7))
    return float(best)


def _local_fits(w, mask, fs):
    # Best sine frequency and explained share in separate pieces of 2.5 s.
    size = int(2.5 * fs)
    freqs, shares = [], []
    for a in range(0, len(w) - size + 1, size):
        f, s = _sine_fit(w[a:a + size], mask[a:a + size], fs)
        if f > 0:
            freqs.append(f)
            shares.append(s)
    return np.array(freqs), np.array(shares)


def _shifted_match(w, peaks, fs):
    # Best correlation of each pre-QRS piece with the next diastole when a time shift is allowed.
    n = int(0.20 * fs)
    gap = int(0.06 * fs)
    reach = int(0.16 * fs)
    rows = _cut(w, peaks, n + gap + reach, 0)
    if len(rows) < 3 or n < 5:
        return 0.0
    rows = rows[:, :n + reach]
    ref = rows[:-1, reach:]
    ref = ref - np.mean(ref, axis=1, keepdims=True)
    ref_size = np.sqrt(np.sum(ref ** 2, axis=1))
    best = np.zeros(len(ref))
    for start in range(reach, -1, -max(1, int(0.012 * fs))):
        other = rows[1:, start:start + n]
        other = other - np.mean(other, axis=1, keepdims=True)
        size = ref_size * np.sqrt(np.sum(other ** 2, axis=1))
        r = np.sum(ref * other, axis=1) / np.maximum(size, 1e-12)
        best = np.maximum(best, r)
    return float(np.median(best))


def _extra_wave_match(w, peaks, mid_rr, fs):
    # Compares the wave before the QRS with the median beat one half, third or quarter RR earlier.
    n = int(0.16 * fs)
    gap = int(0.05 * fs)
    before = int((mid_rr + 0.10) * fs)
    rows = _cut(w, peaks, before, 0)
    if len(rows) < 3 or n < 5:
        return 0.0
    beat = np.median(rows, axis=0)
    stop = before - gap
    if stop - n < 0:
        return 0.0
    ref = beat[stop - n:stop]
    best = 0.0
    for k in (2, 3, 4):
        cycle = mid_rr / k
        lag = int(round(cycle * fs))
        if 0.16 <= cycle <= 0.32 and stop - n - lag >= 0:
            best = max(best, _corr(ref, beat[stop - n - lag:stop - lag]))
    return float(best)


def _close_pairs(rr, tol):
    # Share of all pairs of RR intervals that have practically the same length.
    if len(rr) < 3:
        return 0.0
    d = np.abs(rr[:, None] - rr[None, :])
    upper = np.triu_indices(len(rr), 1)
    return float(np.mean(d[upper] <= tol))


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    joint = model_fit = persist = freq_spread = 0.0
    shifted = size = pairs = extra = 0.0

    if len(x) > 3 * fs and np.ptp(x) > 1e-6:
        x = _band(x - np.median(x), fs, 0.5, 35.0)
        peaks = _r_peaks(x, fs)
        if len(peaks) >= 4:
            rr = np.diff(peaks) / fs
            mid_rr = max(float(np.median(rr)), 0.2)
            pairs = _close_pairs(rr, 0.02)

            around = _cut(x, peaks, int(0.06 * fs), int(0.08 * fs))
            qrs_size = float(np.ptp(np.median(around, axis=0))) if len(around) else 0.0
            qrs_size = max(qrs_size, 0.05 * float(np.ptp(x)), 1e-6)

            bridged, keep = _bridge_qrs(x, peaks, fs)
            mask = _tq_mask(len(x), peaks, fs)
            # At fast rates hardly any time is left before the QRS, so use all time outside the QRS.
            if np.mean(mask) < 0.25:
                mask = keep
            w = _band(bridged, fs, 3.0, 12.0)

            joint = _joint_atrial_score(w, mask, rr, fs)
            freq, fit = _sine_fit(w, mask, fs)
            model_fit = _wave_model_fit(_band(bridged, fs, 2.5, 20.0), mask, freq, fs)

            freqs, shares = _local_fits(w, mask, fs)
            if len(freqs) >= 2:
                freq_spread = float(np.std(freqs))
                persist = min(fit / max(float(np.median(shares)), 0.05), 2.0)

            shifted = _shifted_match(w, peaks, fs)
            extra = _extra_wave_match(w, peaks, mid_rr, fs)
            if np.any(mask):
                size = min(float(np.median(np.abs(w[mask]))) / qrs_size, 5.0)

    out = {
        "atrial_rr_joint": joint,
        # Best score of one atrial frequency that explains both the waves between beats and the RR intervals, which is high in flutter because the ventricles follow a fixed atrial clock and low in fibrillation.
        "atrial_wave_model_fit": model_fit,
        # Share of the activity between beats explained by one repeating wave with two overtones, which is high for the constant sawtooth of flutter and low for the changing waves of fibrillation.
        "atrial_phase_persistence": persist,
        # Sine fit over the whole window divided by the typical fit in 2.5 s pieces, which stays near one when flutter keeps its phase and drops when fibrillation waves drift.
        "atrial_frequency_spread": freq_spread,
        # Standard deviation in Hz of the best atrial frequency over 2.5 s pieces, which is small for the stable circuit of flutter and large in fibrillation.
        "diastole_shifted_match": shifted,
        # Typical best correlation between the waves before one QRS and those before the next with a time shift allowed, which is high in flutter even if the block varies and lower in fibrillation.
        "atrial_wave_size": size,
        # Typical size of the 3 to 12 Hz waves between beats relative to QRS size, which is often larger in flutter than in fine fibrillation and is small in sinus rhythm.
        "rr_close_pairs": pairs,
        # Share of all pairs of RR intervals that agree within 20 ms, which is high in flutter because only a few block ratios occur and low in fibrillation where any length can occur.
        "extra_atrial_wave_match": extra,
        # Similarity of the wave before the QRS to the one a half, third or quarter RR earlier, which is high when flutter hides a second atrial wave per beat and lower in sinus tachycardia with a single P wave.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
