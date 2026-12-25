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


def _fine_peaks(x, peaks, fs):
    # Parabola through the three samples at each peak gives beat times finer than one sample.
    q = _band(x, fs, 6.0, 25.0)
    times = []
    for p in peaks:
        shift = 0.0
        if 0 < p < len(q) - 1:
            a, b, c = q[p - 1], q[p], q[p + 1]
            bend = a - 2.0 * b + c
            if abs(bend) > 1e-12:
                shift = float(np.clip(0.5 * (a - c) / bend, -0.5, 0.5))
        times.append((p + shift) / fs)
    return np.array(times)


def _two_length_share(rr):
    # Share of intervals close to one of the two most common lengths.
    near = np.abs(rr[:, None] - rr[None, :]) <= 0.04 * rr[None, :]
    first = near[:, int(np.argmax(np.sum(near, axis=0)))]
    rest = near & ~first[:, None]
    second = rest[:, int(np.argmax(np.sum(rest, axis=0)))]
    return float(np.mean(first | second))


def _cycle_split(b, peaks, fs):
    # Compare the median R-to-R cycle with itself, shifted by a half, a third or a quarter.
    gaps = np.diff(peaks)
    mid = float(np.median(gaps))
    n = 120
    rows = []
    for p, g in zip(peaks[:-1], gaps):
        if abs(g - mid) <= 0.15 * mid:
            rows.append(np.interp(p + np.arange(n) * g / n, np.arange(len(b)), b))
    if len(rows) < 2:
        return 0.0
    cycle = np.median(np.array(rows), axis=0)
    best = -1.0
    for k in (2, 3, 4):
        if 0.16 <= mid / fs / k <= 0.34:
            best = max(best, _corr(cycle, np.roll(cycle, n // k)))
    return best


def _echo(b, peaks, fs):
    # Agreement in shape and size of the pre-QRS wave with the signal one flutter cycle earlier.
    before = int(0.52 * fs)
    rows = _cut(b, peaks, before, 0)
    if len(rows) < 3:
        return 0.0
    mid = np.median(rows, axis=0)
    start, stop = before - int(0.21 * fs), before - int(0.05 * fs)
    wave = mid[start:stop] - np.mean(mid[start:stop])
    best = -1.0
    for lag in range(int(0.15 * fs), int(0.30 * fs) + 1):
        if start - lag < 0:
            break
        old = mid[start - lag:stop - lag]
        old = old - np.mean(old)
        total = np.sum(wave ** 2) + np.sum(old ** 2)
        if total > 1e-12:
            best = max(best, float(2.0 * np.sum(wave * old) / total))
    return best


def _p_delay(x, peaks, before, gap, fs):
    # Time from the largest bump before the QRS to the R peak.
    rows = _cut(x, peaks, before, 0)
    if len(rows) < 3 or before - gap < 5:
        return 0.0
    mid = np.median(rows, axis=0)[:before - gap]
    k = max(1, len(mid) // 8)
    bump = mid - np.linspace(np.mean(mid[:k]), np.mean(mid[-k:]), len(mid))
    return float(before - int(np.argmax(np.abs(bump)))) / fs


def _diastole(b, peaks, fs):
    # Typical wave size between T end and P start, taken from the longer half of the pauses.
    gaps = np.diff(peaks)
    limit = np.median(gaps)
    sizes = []
    for p, g in zip(peaks[:-1], gaps):
        if g < limit:
            continue
        start, stop = p + int(0.42 * fs), p + g - int(0.24 * fs)
        if stop - start < int(0.12 * fs):
            start, stop = p + int(0.50 * g), p + int(0.75 * g)
        if stop - start >= 5:
            sizes.append(np.std(sps.detrend(b[start:stop])))
    return float(np.median(sizes)) if sizes else 0.0


def _atrial_peak(w, fs):
    # Strongest frequency of the QRS-free signal in the range of flutter and fibrillation waves.
    nfft = max(4096, len(w))
    power = np.abs(np.fft.rfft(w * np.hanning(len(w)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    zone = np.where((f >= 3.5) & (f <= 9.0))[0]
    if len(zone) == 0 or np.sum(power[zone]) < 1e-15:
        return 0.0
    return float(f[zone[np.argmax(power[zone])]])


def _slope_balance(b, keep):
    # Compare the steepest rises with the steepest falls outside the QRS.
    slope = np.gradient(b)[keep]
    if len(slope) < 20:
        return 0.0
    low, high = np.percentile(slope, [5, 95])
    return float((high + low) / (high - low)) if high - low > 1e-9 else 0.0


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    jitter = lengths = split = echo = 0.0
    delay = diastole = atrial = balance = 0.0

    if len(x) > 2 * fs and np.ptp(x) > 1e-6:
        x = _band(x - np.median(x), fs, 0.5, 35.0)
        peaks = _r_peaks(x, fs)
        if len(peaks) >= 4:
            rr = np.maximum(np.diff(_fine_peaks(x, peaks, fs)), 0.05)
            mid_rr = max(float(np.median(rr)), 0.2)
            jitter = 1000.0 * float(np.median(np.abs(np.diff(rr))))
            lengths = _two_length_share(rr)

            around = _cut(x, peaks, int(0.06 * fs), int(0.08 * fs))
            qrs_size = float(np.ptp(np.median(around, axis=0))) if len(around) else 0.0
            qrs_size = max(qrs_size, 0.05 * float(np.ptp(x)), 1e-6)

            bridged, keep = _bridge_qrs(x, peaks, fs)
            # The low edge keeps the beat rate itself, so one wave per beat does not look like two.
            b = _band(bridged, fs, 1.0, 15.0)
            split = _cycle_split(b, peaks, fs)
            echo = _echo(b, peaks, fs)
            diastole = _diastole(b, peaks, fs) / qrs_size
            balance = _slope_balance(b, keep)
            atrial = _atrial_peak(_band(bridged, fs, 3.0, 12.0), fs)

            before = int(min(0.26, 0.5 * mid_rr) * fs)
            delay = _p_delay(x, peaks, before, int(0.05 * fs), fs)

    out = {
        "rr_jitter_ms": jitter,
        # Median change between neighbouring RR intervals in milliseconds, which is tiny in flutter with fixed conduction, small in sinus rhythms and large in fibrillation, and ignores single early beats.
        "rr_two_length_share": lengths,
        # Share of RR intervals close to one of the two commonest lengths, which stays high in flutter that switches between conduction ratios but is low in the random rhythm of fibrillation.
        "cycle_split": split,
        # Similarity of the QRS-free median cycle to itself after a half, third or quarter of the RR interval, which is high when flutter hides several atrial waves in each beat and low in sinus tachycardia.
        "p_wave_echo": echo,
        # Agreement in shape and size of the wave before the QRS with the signal 0.15 to 0.30 s earlier, which is high for repeating flutter waves and low for a single sinus P wave.
        "p_to_r_time": delay,
        # Seconds from the largest bump before the QRS to the R peak, which falls in the normal PR range in sinus rhythms and at other places when there is no true P wave.
        "diastole_wave_size": diastole,
        # Size of the waves between T end and P start in the longer pauses relative to QRS size, which is near zero in sinus rhythm and raised by flutter or fibrillation waves.
        "atrial_peak_hz": atrial,
        # Strongest frequency of the QRS-free signal between 3.5 and 9 Hz, which is near 4 to 5 Hz in flutter and often higher in fibrillation.
        "slope_balance": balance,
        # Steepest rises compared with steepest falls outside the QRS, which moves away from zero for the lopsided sawtooth waves of flutter.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _roughness(rr):
    # Beat-to-beat change compared with the total spread; the floor absorbs timing error.
    spread = np.mean(np.abs(rr - np.median(rr)))
    return float(np.mean(np.abs(np.diff(rr))) / (spread + 0.004))


def _grid_error(rr):
    # Try all plausible flutter cycles and see how well the RR intervals are whole multiples.
    cycles = np.arange(0.17, 0.301, 0.002)
    turns = rr[:, None] / cycles[None, :]
    return float(np.min(np.mean(np.abs(turns - np.round(turns)), axis=0)))


def _masked_split(x, peaks, fs):
    # Shifted-cycle agreement that skips every phase touched by a QRS in either copy.
    gaps = np.diff(peaks)
    mid = float(np.median(gaps))
    n = 120
    t = np.arange(len(x))
    rows = []
    for p, g in zip(peaks[:-1], gaps):
        if abs(g - mid) <= 0.15 * mid:
            rows.append(np.interp(p + np.arange(n) * g / n, t, x))
    if len(rows) < 2:
        return 0.0
    cycle = np.median(np.array(rows), axis=0)
    after_r = np.arange(n) / n * mid / fs
    clean = (after_r > 0.08) & (after_r < mid / fs - 0.05)
    best = -1.0
    for k in (2, 3, 4):
        if not 0.16 <= mid / fs / k <= 0.34:
            continue
        both = clean & np.roll(clean, n // k)
        if np.sum(both) < 20:
            continue
        a = cycle[both]
        c = np.roll(cycle, n // k)[both]
        a = a - np.mean(a)
        c = c - np.mean(c)
        total = np.sum(a * a) + np.sum(c * c)
        if total > 1e-12:
            best = max(best, float(2.0 * np.sum(a * c) / total))
    return best


def _free_line(w, peaks, mid_rr, fs):
    # Subtract the median beat, then measure how narrow the remaining atrial spectrum is.
    before, after = int(0.35 * mid_rr * fs), int(0.60 * mid_rr * fs)
    rows = _cut(w, peaks, before, after)
    if len(rows) < 3:
        return 0.0
    beat = np.median(rows, axis=0)
    left = w.copy()
    for p in peaks:
        a, b = max(0, p - before), min(len(w), p + after)
        left[a:b] -= beat[a - (p - before):b - (p - before)]
    nfft = max(4096, len(left))
    power = np.abs(np.fft.rfft(left * np.hanning(len(left)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    zone = np.where((f >= 3.5) & (f <= 9.0))[0]
    total = np.sum(power[(f >= 3.0) & (f <= 12.0)])
    if len(zone) == 0 or total < 1e-15:
        return 0.0
    peak = f[zone[np.argmax(power[zone])]]
    return float(np.sum(power[np.abs(f - peak) <= 0.3]) / total)


def _wave_spacing_spread(w):
    # Relative spread of the times between neighbouring crests and neighbouring troughs.
    crests, _ = sps.find_peaks(w)
    troughs, _ = sps.find_peaks(-w)
    steps = np.concatenate([np.diff(crests), np.diff(troughs)]).astype(float)
    if len(steps) < 8:
        return 0.0
    low, mid, high = np.percentile(steps, [25, 50, 75])
    return float((high - low) / max(mid, 1.0))


def _waves_per_beat(b, peaks, fs):
    # Count clear crests and troughs between one QRS and the next.
    counts = []
    for p, q in zip(peaks[:-1], peaks[1:]):
        seg = b[p + int(0.09 * fs):q - int(0.04 * fs)]
        if len(seg) < 10:
            continue
        need = 0.25 * float(np.ptp(seg))
        if need < 1e-9:
            continue
        up, _ = sps.find_peaks(seg, prominence=need)
        down, _ = sps.find_peaks(-seg, prominence=need)
        counts.append(0.5 * (len(up) + len(down)))
    return float(np.mean(counts)) if counts else 0.0


def _t_height(x, peaks, mid_rr, fs):
    # Largest departure from the pre-QRS level in the T wave part of the median beat.
    before = int(0.08 * fs)
    start, stop = int(0.14 * fs), int(min(0.42, 0.65 * mid_rr) * fs)
    if stop - start < 5:
        return 0.0
    rows = _cut(x, peaks, before, stop)
    if len(rows) < 3:
        return 0.0
    beat = np.median(rows, axis=0)
    zero = np.median(beat[:max(1, int(0.04 * fs))])
    part = beat[before + start:] - zero
    return float(part[np.argmax(np.abs(part))])


def _p_time_spread(x, peaks, before, gap):
    # Find the P-like bump in every single beat and see how much its place moves.
    n = before - gap
    rows = _cut(x, peaks, before, 0)
    if len(rows) < 3 or n < 8:
        return 0.0
    rows = rows[:, :n]
    k = max(1, n // 8)
    ramp = np.linspace(0.0, 1.0, n)
    first = np.mean(rows[:, :k], axis=1)[:, None]
    last = np.mean(rows[:, -k:], axis=1)[:, None]
    bumps = rows - (first + (last - first) * ramp[None, :])
    typical = np.median(bumps, axis=0)
    sign = 1.0 if typical[np.argmax(np.abs(typical))] >= 0 else -1.0
    places = np.argmax(sign * bumps, axis=1)
    return float(np.mean(np.abs(places - np.median(places))) / n)


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    rough = grid = split = line = 0.0
    spacing = waves = t_height = p_spread = 0.0

    if len(x) > 2 * fs and np.ptp(x) > 1e-6:
        x = _band(x - np.median(x), fs, 0.5, 35.0)
        peaks = _r_peaks(x, fs)
        if len(peaks) >= 4:
            rr = np.maximum(np.diff(_fine_peaks(x, peaks, fs)), 0.05)
            mid_rr = max(float(np.median(rr)), 0.2)
            rough = _roughness(rr)
            grid = _grid_error(rr)
            split = _masked_split(x, peaks, fs)

            around = _cut(x, peaks, int(0.06 * fs), int(0.08 * fs))
            qrs_size = float(np.ptp(np.median(around, axis=0))) if len(around) else 0.0
            qrs_size = max(qrs_size, 0.05 * float(np.ptp(x)), 1e-6)

            bridged, _ = _bridge_qrs(x, peaks, fs)
            line = _free_line(_band(bridged, fs, 3.0, 12.0), peaks, mid_rr, fs)
            spacing = _wave_spacing_spread(_band(bridged, fs, 3.0, 9.0))
            waves = _waves_per_beat(_band(bridged, fs, 1.0, 12.0), peaks, fs)
            t_height = _t_height(x, peaks, mid_rr, fs) / qrs_size

            before = int(min(0.26, 0.5 * mid_rr) * fs)
            p_spread = _p_time_spread(x, peaks, before, int(0.05 * fs))

    out = {
        "rr_roughness": rough,
        # Mean change between neighbouring RR intervals divided by their overall spread, which is low when the sinus rate drifts smoothly with breathing and high when fibrillation makes each interval independent.
        "rr_grid_error": grid,
        # Smallest average distance of the RR intervals from whole multiples of one atrial cycle of 0.17 to 0.30 s, which is low in flutter even with changing conduction and higher in fibrillation.
        "masked_cycle_split": split,
        # Agreement in shape and size of the median cycle with itself after a half, third or quarter cycle using only QRS-free phases, which is high in flutter with fixed conduction and low in sinus tachycardia of the same rate.
        "free_atrial_line": line,
        # Share of atrial-band power in one narrow line after the median beat is subtracted, which removes harmonics of the heart rate and stays high for flutter with changing conduction but not for fibrillation.
        "atrial_spacing_spread": spacing,
        # Relative spread of the times between neighbouring crests or troughs in the QRS-free signal, which is small for the steady waves of flutter and larger for the changing waves of fibrillation.
        "waves_per_beat": waves,
        # Mean number of clear waves between two QRS complexes, which is about two in sinus rhythm (T and P) and higher when several flutter or fibrillation waves fit in one beat.
        "t_wave_height": t_height,
        # Signed T wave height above the pre-QRS level relative to QRS size, which is clear in normal sinus rhythm and often flattened or distorted by a fast rate or by atrial waves.
        "p_time_spread": p_spread,
        # Average shift of the P-like bump from beat to beat as a share of the search window, which is small when a true P wave leads every QRS and large in fibrillation where the bump is random.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
