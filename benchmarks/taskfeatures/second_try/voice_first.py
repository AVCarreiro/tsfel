import numpy as np


_NAMES = ("jitter_log", "shimmer_db", "cycle_hnr_db", "high_band_hnr_db",
          "cepstral_prominence_db", "alternate_cycle_gain", "pitch_wander_semitones",
          "worst_cycle_gap_db")


def _hnr_db(r):
    r = np.clip(r, 0.01, 0.9999)
    return 10.0 * np.log10(r / (1.0 - r))


def _bands(x, fs, up):
    # One FFT gives upsampled copies of the full, low and high bands.
    n = len(x)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    out = []
    for lo, hi in ((50.0, 0.49 * fs), (50.0, 900.0), (1500.0, 0.45 * fs)):
        out.append(np.fft.irfft(spec * ((f >= lo) & (f <= hi)), n * up) * up)
    return out


def _period(x, fs):
    # Shortest lag whose normalised autocorrelation is close to the best one.
    n = len(x)
    lo = max(2, int(fs / 500.0))
    hi = min(int(fs / 60.0), n // 3)
    if hi <= lo + 2:
        return 0
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, nfft)) ** 2, nfft)
    cum = np.concatenate(([0.0], np.cumsum(x * x)))
    lags = np.arange(lo, hi + 1)
    den = np.sqrt(np.maximum(cum[n - lags] * (cum[n] - cum[lags]), 0.0))
    r = ac[lags] / (den + 1e-12 * cum[n] + 1e-30)
    peaks = np.flatnonzero((r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:])) + 1
    if len(peaks) == 0:
        return int(lags[np.argmax(r)])
    good = peaks[r[peaks] >= 0.87 * np.max(r[peaks])]
    if len(good) == 0:
        good = peaks[[np.argmax(r[peaks])]]
    return int(lags[good[0]])


def _match(x, cum, s, width, guess, radius):
    # Best similarity between a cycle and a later one, with a sub-sample lag.
    a = s + guess - radius
    b = s + guess + radius + width
    if a < 0 or b > len(x):
        return None
    ref = x[s:s + width]
    c = np.correlate(x[a:b], ref, "valid")
    e0 = cum[s + width] - cum[s]
    e = cum[a + width:b + 1] - cum[a:b - width + 1]
    c = c / (np.sqrt(np.maximum(e0 * e, 0.0)) + 1e-12 * cum[-1] + 1e-30)
    k = int(np.argmax(c))
    shift, best = 0.0, float(c[k])
    if 0 < k < len(c) - 1:
        curve = c[k - 1] - 2.0 * c[k] + c[k + 1]
        if curve < -1e-12:
            shift = float(np.clip(0.5 * (c[k - 1] - c[k + 1]) / curve, -0.5, 0.5))
            best = float(c[k] - 0.25 * (c[k - 1] - c[k + 1]) * shift)
    return guess - radius + k + shift, min(best, 1.0)


def _cepstral_prominence(x, fs):
    n = len(x)
    size = min(n, int(0.128 * fs))
    if size < 64:
        return 0.0
    starts = np.linspace(0, n - size, 7).astype(int)
    frames = np.stack([x[s:s + size] for s in starts]) * np.hanning(size)
    nfft = 2 * (1 << int(np.ceil(np.log2(size))))
    p = np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2
    p = p + 1e-9 * np.max(p) + 1e-30
    cep = np.abs(np.fft.irfft(10.0 * np.log10(p), nfft, axis=1))
    level = 20.0 * np.log10(np.mean(cep, axis=0) + 1e-9)
    lo, hi = max(2, int(fs / 500.0)), min(int(fs / 60.0), nfft // 2 - 1)
    if hi < lo + 5:
        return 0.0
    q = np.arange(lo, hi + 1, dtype=float)
    y = level[lo:hi + 1]
    k = int(np.argmax(y))
    qc = q - np.mean(q)
    slope = np.sum(qc * (y - np.mean(y))) / np.sum(qc * qc)
    return float(y[k] - np.mean(y) - slope * qc[k])


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    n = len(x)
    out = {name: 0.0 for name in _NAMES}
    if n < 200:
        return out
    t = np.linspace(-1.0, 1.0, n)
    x = x - np.mean(x)
    x = x - t * np.sum(t * x) / np.sum(t * t)
    scale = np.std(x)
    if scale < 1e-10:
        return out
    x = x / scale

    up = 4
    full, low, high = _bands(x, fs, up)
    width = _period(low, fs * up)

    lags, sims, sims_high, gains, amps = [], [], [], [], []
    if width > 0:
        cum = np.concatenate(([0.0], np.cumsum(full * full)))
        cum_high = np.concatenate(([0.0], np.cumsum(high * high)))
        radius = max(2, int(0.12 * width))
        s = 0
        for _ in range(260):
            m = _match(full, cum, s, width, width, radius)
            if m is None:
                break
            lag, sim = m
            lags.append(lag)
            sims.append(sim)
            cycle = full[s:s + width]
            amps.append(float(np.max(cycle) - np.min(cycle)))
            step = int(round(lag))
            mh = _match(high, cum_high, s, width, step, 3)
            if mh is not None:
                sims_high.append(mh[1])
            m2 = _match(full, cum, s, width, 2 * width, radius)
            if m2 is not None:
                gains.append(m2[1] - sim)
            s += max(1, step)

    jitter, shimmer, hnr, hnr_high = 0.0, 0.0, 0.0, 0.0
    gain, wander, gap = 0.0, 0.0, 0.0
    if len(lags) >= 4:
        lags = np.array(lags)
        sims = np.array(sims)
        amps = np.array(amps)
        mid = max(float(np.median(lags)), 1.0)
        jitter = float(np.log10(np.mean(np.abs(np.diff(lags))) / mid + 1e-4))
        db = 20.0 * np.log10(amps + 1e-6)
        shimmer = float(np.mean(np.abs(np.diff(db))))
        hnr = float(_hnr_db(np.median(sims)))
        gap = float(hnr - _hnr_db(np.percentile(sims, 10)))
        if sims_high:
            hnr_high = float(_hnr_db(np.median(sims_high)))
        if gains:
            gain = float(np.mean(gains))
        k = min(5, len(lags) - 1)
        smooth = np.convolve(lags, np.ones(k) / k, "valid")
        semis = 12.0 * np.log2(np.maximum(smooth, 1.0) / mid)
        wander = float(np.percentile(semis, 90) - np.percentile(semis, 10))

    out = {
        "jitter_log": jitter,  # Log of the average change in length between neighbouring vocal-fold cycles relative to the usual cycle, which rises when a disorder makes vibration irregular.
        "shimmer_db": shimmer,  # Average change in loudness between neighbouring cycles in decibels, which rises when the vocal folds close unevenly.
        "cycle_hnr_db": hnr,  # Harmonic-to-noise level from how closely each cycle repeats in the next one, which falls in hoarse or breathy voices.
        "high_band_hnr_db": hnr_high,  # The same cycle repeatability above 1500 Hz only, which falls early when air leaks through incompletely closed folds.
        "cepstral_prominence_db": _cepstral_prominence(x, fs),  # Height of the pitch peak in the cepstrum above its trend line, a measure of voice clarity that is low in dysphonia and does not need exact cycle marks.
        "alternate_cycle_gain": gain,  # How much better a cycle matches the second next cycle than the next one, which is positive when cycles alternate as in rough or double-pitched voices.
        "pitch_wander_semitones": wander,  # Range of the smoothed pitch over the held vowel in semitones, which grows with tremor or poor control of the vocal folds.
        "worst_cycle_gap_db": gap,  # Drop in repeatability from the usual cycle to the worst tenth of cycles, which reveals brief voice breaks that the usual value hides.
    }
    return {name: float(v) if np.isfinite(v) else 0.0 for name, v in out.items()}
