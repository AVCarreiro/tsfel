import numpy as np
from scipy import linalg, ndimage
from scipy import signal as sps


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


_NAMES_2 = ("glottal_noise_excitation", "pulse_energy_share", "first_harmonic_excess_db",
            "voiced_band_share", "five_cycle_loss_db", "pitch_semitones",
            "loudness_wander_db", "frame_pitch_disagreement")


def _lpc_residual(x, order):
    # Removes the vocal tract resonances and leaves an estimate of the glottal pulses.
    y = np.append(x[0], x[1:] - 0.95 * x[:-1])
    n = len(y)
    w = y * np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    r = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2, nfft)[:order + 1]
    if not r[0] > 1e-20:
        return y
    r = r / r[0]
    r[0] += 1e-5
    a = linalg.solve_toeplitz(r[:-1], r[1:])
    return sps.lfilter(np.concatenate(([1.0], -a)), [1.0], y)


def _excitation_ratio(res, fs):
    # Agreement in time between the envelopes of non-overlapping frequency bands.
    n = len(res)
    spec = np.fft.fft(res)
    f = np.fft.fftfreq(n, 1.0 / fs)
    half = fs / 16.0
    centres = np.arange(1, 8) * half
    envs = []
    for c in centres:
        d = np.abs(f - c) / half
        shape = np.where((d < 1.0) & (f > 0), 0.5 + 0.5 * np.cos(np.pi * np.minimum(d, 1.0)), 0.0)
        envs.append(np.abs(np.fft.ifft(2.0 * spec * shape)))
    nseg = max(1, int(round(n / (0.0625 * fs))))
    size = n // nseg
    env = np.array(envs)[:, :nseg * size].reshape(len(centres), nseg, size)
    env = env - np.mean(env, axis=2, keepdims=True)
    env = env / (np.sqrt(np.sum(env * env, axis=2, keepdims=True)) + 1e-12)
    env = np.transpose(env, (1, 0, 2))
    best = np.full((len(centres), len(centres)), -1.0)
    for lag in range(-2, 3):
        c = np.matmul(env, np.transpose(np.roll(env, lag, axis=2), (0, 2, 1)))
        best = np.maximum(best, np.median(c, axis=0))
    i, j = np.triu_indices(len(centres), 2)
    return float(np.mean(np.sort(best[i, j])[-3:]))


def _pulse_share(res, period):
    # Share of each cycle's residual energy that lies in its strongest fifth.
    p = int(round(period))
    m = len(res) // p if p >= 10 else 0
    if m < 3:
        return 0.2
    e = res * res
    w = max(3, int(round(0.2 * p)))
    near = ndimage.uniform_filter1d(e, w)
    around = ndimage.uniform_filter1d(e, p)
    ratio = near / (around + 1e-9 * np.mean(e) + 1e-30)
    near = near[:m * p].reshape(m, p)
    ratio = ratio[:m * p].reshape(m, p)
    at = ratio[np.arange(m), np.argmax(near, axis=1)]
    return float(np.clip(np.median(at) * w / p, 0.0, 1.0))


def _first_harmonic_excess(x, fs, f0):
    n = len(x)
    p = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    h1 = np.sum(p[np.abs(f - f0) <= 0.25 * f0])
    h2 = np.sum(p[np.abs(f - 2.0 * f0) <= 0.25 * f0])
    floor = 1e-6 * np.sum(p) + 1e-30
    return float(10.0 * np.log10((h1 + floor) / (h2 + floor)))


def _voiced_share(x, fs, up, starts, width):
    # Soft count of equally weighted 500 Hz bands that repeat from cycle to cycle.
    n = len(x)
    s = starts[:-1]
    t = starts[1:]
    ok = t + width <= n * up
    s, t = s[ok], t[ok]
    if len(s) < 3:
        return 0.0
    grid = np.arange(width)
    ia = s[:, None] + grid
    ib = t[:, None] + grid
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    top = 0.48 * fs
    scores = []
    lo = 250.0
    while lo + 400.0 <= top:
        hi = min(lo + 500.0, top)
        y = np.fft.irfft(spec * ((f >= lo) & (f < hi)), n * up) * up
        a, b = y[ia], y[ib]
        den = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
        r = float(np.median(np.sum(a * b, axis=1) / (den + 1e-12)))
        scores.append(min(max((r - 0.3) / 0.6, 0.0), 1.0))
        lo += 500.0
    return float(np.mean(scores)) if scores else 0.0


def _pitch_disagreement(low, fs):
    # Average distance in semitones between separate frame periods and their median.
    n = len(low)
    size = min(n, int(0.1 * fs))
    periods = []
    for s in np.linspace(0, n - size, 9).astype(int):
        frame = low[s:s + size]
        frame = frame - np.mean(frame)
        if np.std(frame) > 1e-6:
            p = _period(frame, fs)
            if p > 0:
                periods.append(p)
    if len(periods) < 3:
        return 0.0
    logs = 12.0 * np.log2(np.array(periods, dtype=float))
    return float(np.mean(np.abs(logs - np.median(logs))))


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    n = len(x)
    out = {name: 0.0 for name in _NAMES_2}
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
    full, low, _ = _bands(x, fs, up)
    width = _period(low, fs * up)
    res = _lpc_residual(x, 12)

    share, tilt, voiced, loss, pitch, loud = 0.2, 0.0, 0.0, 0.0, 0.0, 0.0
    if width > 0:
        cum = np.concatenate(([0.0], np.cumsum(full * full)))
        radius = max(2, int(0.12 * width))
        starts, lags, sims, levels = [0], [], [], []
        s = 0
        for _ in range(260):
            m = _match(full, cum, s, width, width, radius)
            if m is None:
                break
            lags.append(m[0])
            sims.append(m[1])
            power = max((cum[s + width] - cum[s]) / width, 0.0)
            levels.append(10.0 * np.log10(power + 1e-6))
            s += max(1, int(round(m[0])))
            starts.append(s)

        period = float(np.median(lags)) if lags else float(width)
        period = max(period, 1.0)
        f0 = fs * up / period
        pitch = float(12.0 * np.log2(f0 / 100.0))
        share = _pulse_share(res, period / up)
        tilt = _first_harmonic_excess(x, fs, f0)

        if len(lags) >= 4:
            voiced = _voiced_share(x, fs, up, np.array(starts, dtype=int), width)
            k = min(5, len(levels) - 1)
            smooth = np.convolve(levels, np.ones(k) / k, "valid")
            loud = float(np.percentile(smooth, 90) - np.percentile(smooth, 10))

        far, near = [], []
        for i in range(len(starts) - 5):
            m = _match(full, cum, starts[i], width, starts[i + 5] - starts[i], 4)
            if m is not None:
                far.append(m[1])
                near.append(sims[i])
        if len(far) >= 3:
            loss = float(_hnr_db(np.median(near)) - _hnr_db(np.median(far)))

    out = {
        "glottal_noise_excitation": _excitation_ratio(res, fs),  # Agreement in time between the envelopes of separate frequency bands after removing the vowel resonances, which is high when sharp fold closures excite all bands together and low when turbulent breath noise does.
        "pulse_energy_share": share,  # Share of each cycle's excitation energy packed into its strongest fifth, which falls towards an even spread when the folds close softly or incompletely.
        "first_harmonic_excess_db": tilt,  # Strength of the first harmonic over the second in decibels, which rises in breathy voices with a long open phase and falls in pressed voices.
        "voiced_band_share": voiced,  # Share of equally weighted 500 Hz bands that still repeat from cycle to cycle, which shrinks as noise replaces the weak upper harmonics that an overall noise ratio ignores.
        "five_cycle_loss_db": loss,  # Extra loss of waveform similarity between cycles five apart compared with neighbours, which shows unstable vibration that drifts instead of plain added noise.
        "pitch_semitones": pitch,  # Usual pitch in semitones relative to 100 Hz, which can shift with changed fold mass or stiffness and lets the model judge the other features for low and high voices.
        "loudness_wander_db": loud,  # Range of the smoothed cycle loudness over the held vowel in decibels, which grows with tremor or poor breath support that cycle-to-cycle shimmer misses.
        "frame_pitch_disagreement": _pitch_disagreement(low, fs * up),  # Average distance in semitones between pitch estimates made separately in short frames, which jumps when a rough voice has octave jumps or no clear pitch.
    }
    return {name: float(v) if np.isfinite(v) else 0.0 for name, v in out.items()}


def _walk_cycles(full, high, width):
    # Follows the vowel cycle by cycle: length, level and unrepeated high-band energy.
    cum = np.concatenate(([0.0], np.cumsum(full * full)))
    cum_high = np.concatenate(([0.0], np.cumsum(high * high)))
    radius = max(2, int(0.12 * width))
    lags, levels, noise = [], [], []
    s = 0
    for _ in range(260):
        m = _match(full, cum, s, width, width, radius)
        if m is None:
            break
        lags.append(m[0])
        power = max((cum[s + width] - cum[s]) / width, 0.0)
        levels.append(10.0 * np.log10(power + 1e-6))
        step = max(1, int(round(m[0])))
        mh = _match(high, cum_high, s, width, step, 3)
        if mh is not None:
            energy = max((cum_high[s + width] - cum_high[s]) / width, 0.0)
            noise.append(energy * (1.0 - min(max(mh[1], 0.0), 1.0)))
        s += step
    return np.array(lags), np.array(levels), np.array(noise)


def _local_deviation(v):
    # Average distance of each value from the mean of the five values around it.
    smooth = np.convolve(v, np.ones(5) / 5.0, "valid")
    return float(np.mean(np.abs(v[2:-2] - smooth)))


def _tract_filter(x, order):
    # Linear prediction polynomial of the pre-emphasised vowel.
    y = np.append(x[0], x[1:] - 0.95 * x[:-1])
    n = len(y)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    r = np.fft.irfft(np.abs(np.fft.rfft(y * np.hanning(n), nfft)) ** 2, nfft)[:order + 1]
    if not r[0] > 1e-20:
        return np.concatenate(([1.0], np.zeros(order)))
    r = r / r[0]
    r[0] += 1e-5
    return np.concatenate(([1.0], -linalg.solve_toeplitz(r[:-1], r[1:])))


def _closing_quotient(x, a, period):
    # Flow swing divided by the steepest closing slope and the cycle length.
    p = int(round(period))
    m = len(x) // p if p >= 10 else 0
    if m < 3:
        return 0.15
    slope = sps.lfilter(a, [1.0], x)
    slope = slope - np.mean(slope)
    if np.sum(slope ** 3) > 0:
        slope = -slope
    flow = sps.lfilter([1.0], [1.0, -0.99], slope)
    flow = flow - ndimage.uniform_filter1d(flow, p)
    slope = slope[:m * p].reshape(m, p)
    flow = flow[:m * p].reshape(m, p)
    steep = -np.min(slope, axis=1)
    swing = np.max(flow, axis=1) - np.min(flow, axis=1)
    q = swing / (np.maximum(steep, 0.0) * p + 1e-6 * p)
    return float(np.clip(np.median(q), 0.0, 1.0))


def _third_resonance(a, fs):
    # Frequency in kHz of the sharpest resonance in the usual third formant range.
    z = np.roots(a)
    z = z[(np.imag(z) > 1e-6) & (np.abs(z) > 1e-6)]
    if len(z) == 0:
        return 2.7
    f = np.angle(z) * fs / (2.0 * np.pi)
    keep = (f >= 2000.0) & (f <= 3500.0)
    if not np.any(keep):
        return 2.7
    return float(f[keep][np.argmax(np.abs(z[keep]))] / 1000.0)


def _subharmonic_db(x, fs, f0):
    # Energy halfway between harmonics against energy at the quarter positions.
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    half, quarter = 0.0, 0.0
    for k in range(1, 6):
        if (k + 1) * f0 > 0.48 * fs:
            break
        half += np.sum(p[np.abs(f - (k + 0.5) * f0) <= 0.12 * f0])
        quarter += 0.5 * np.sum(p[np.abs(f - (k + 0.25) * f0) <= 0.12 * f0])
        quarter += 0.5 * np.sum(p[np.abs(f - (k + 0.75) * f0) <= 0.12 * f0])
    floor = 1e-7 * np.sum(p) + 1e-30
    return float(10.0 * np.log10((half + floor) / (quarter + floor)))


def _return_time_entropy(x, fs):
    # Entropy of the time the waveform state needs to leave and come back.
    tau = max(1, int(round(0.001 * fs)))
    longest = int(fs / 50.0)
    m = len(x) - longest - 3 * tau
    if m < 100 or longest < 10:
        return 1.0
    dist = np.empty((longest, m))
    for lag in range(1, longest + 1):
        d = x[lag:lag + m + 3 * tau] - x[:m + 3 * tau]
        d = d * d
        dist[lag - 1] = d[:m] + d[tau:tau + m] + d[2 * tau:2 * tau + m] + d[3 * tau:3 * tau + m]
    near = dist <= 0.4 ** 2
    back = near & np.logical_or.accumulate(~near, axis=0)
    found = np.any(back, axis=0)
    counts = np.bincount(np.argmax(back, axis=0)[found], minlength=longest).astype(float)
    # States that never come back are spread evenly, as for a signal with no cycle.
    prob = (counts + np.sum(~found) / longest) / m
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log(prob)) / np.log(longest))


def _prominence_drop(x, fs):
    # Usual cepstral prominence of short frames minus that of the weakest frame.
    size = int(0.08 * fs)
    if len(x) < 2 * size:
        return 0.0
    vals = []
    for s in np.linspace(0, len(x) - size, 8).astype(int):
        frame = x[s:s + size]
        vals.append(_cepstral_prominence(frame - np.mean(frame), fs))
    return float(np.median(vals) - np.min(vals))


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    n = len(x)

    # Neutral values for windows that are flat or have no usable cycles.
    entropy, jitter, shimmer, breath = 1.0, -2.0, 0.3, -20.0
    sub, quotient, drop, third = 0.0, 0.15, 0.0, 2.7

    usable = n >= 200
    if usable:
        t = np.linspace(-1.0, 1.0, n)
        x = x - np.mean(x)
        x = x - t * np.sum(t * x) / np.sum(t * t)
        scale = np.std(x)
        usable = scale >= 1e-10
    if usable:
        x = x / scale
        up = 4
        full, low, high = _bands(x, fs, up)
        width = _period(low, fs * up)
        a = _tract_filter(x, 12)
        entropy = _return_time_entropy(full[::up], fs)
        drop = _prominence_drop(x, fs)
        third = _third_resonance(a, fs)
        if width > 0:
            lags, levels, noise = _walk_cycles(full, high, width)
            period = float(np.median(lags)) if len(lags) else float(width)
            period = max(period, 1.0)
            quotient = _closing_quotient(x, a, period / up)
            sub = _subharmonic_db(x, fs, fs * up / period)
            if len(lags) >= 7:
                jitter = float(np.log10(_local_deviation(lags) / period + 1e-4))
                shimmer = _local_deviation(levels)
            if len(noise) >= 3:
                base = float(np.mean(low * low))
                breath = float(10.0 * np.log10((np.median(noise) + 1e-7) / (base + 1e-7)))

    out = {
        "return_time_entropy": entropy,  # How unpredictable the time is until the waveform returns to the same state, which is low for steady vibration and rises with noisy or chaotic vibration without needing cycle marks.
        "trendless_jitter_log": jitter,  # Log of the average distance of each cycle length from its five-cycle local mean relative to the usual cycle, which keeps irregular vibration but ignores harmless pitch glides.
        "trendless_shimmer_db": shimmer,  # Average distance of each cycle's energy level from its five-cycle local mean in decibels, which is steadier than peak-based shimmer and rises when the folds close unevenly.
        "breath_noise_to_voice_db": breath,  # Unrepeated energy above 1500 Hz relative to the voice energy below 900 Hz, which measures how loud the breath noise is against the voice and rises with leaking folds.
        "subharmonic_peak_db": sub,  # Energy halfway between harmonics compared with the quarter positions beside it, which rises only for true period doubling in rough voices and not for plain noise.
        "closing_quotient": quotient,  # Estimated glottal flow swing divided by its steepest closing slope and the cycle length, which is larger when the folds close slowly or softly and smaller in pressed voices.
        "weakest_frame_clarity_drop": drop,  # Drop in cepstral pitch prominence from the usual short frame to the weakest one, which reveals moments when the voice breaks or turns hoarse.
        "third_resonance_khz": third,  # Frequency of the sharpest resonance between 2 and 3.5 kHz, which reflects vocal tract length and helps the model judge whether the pitch is unusual for the speaker's body size.
    }
    return {name: float(v) if np.isfinite(v) else 0.0 for name, v in out.items()}
