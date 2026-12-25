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
