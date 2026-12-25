import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter
from scipy.ndimage import uniform_filter1d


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


_NAMES_2 = ("pitch_semitones", "first_harmonic_gain_db", "harmonic_reach_share",
            "glottal_noise_excitation", "closure_sharpness_db",
            "closure_strength_change_db", "high_band_pulse_depth",
            "tract_shape_drift_db")


def _inverse_filter(x, order):
    # Linear prediction coefficients of the vocal tract, as an inverse filter.
    y = x * np.hanning(len(x))
    r = np.array([np.dot(y[:len(y) - k], y[k:]) for k in range(order + 1)])
    r[0] = r[0] * (1.0 + 1e-5) + 1e-9
    a = solve_toeplitz(r[:-1], r[1:])
    return np.concatenate(([1.0], -a))


def _band_envelope(x, fs, lo, hi):
    # Magnitude of the analytic signal in one band with smooth edges.
    n = len(x)
    spec = np.fft.fft(x)
    f = np.fft.fftfreq(n, 1.0 / fs)
    pos = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    return np.abs(np.fft.ifft(2.0 * spec * np.sin(np.pi * pos)))


def _pulse_marks(env, period):
    # Follow the glottal pulses both ways from the strongest one.
    n = len(env)
    radius = max(1, int(0.25 * period))
    first = int(np.argmax(env))
    marks = [first]
    for direction in (1, -1):
        at = first
        for _ in range(400):
            guess = int(round(at + direction * period))
            a, b = guess - radius, guess + radius + 1
            if a < 0 or b > n:
                break
            at = a + int(np.argmax(env[a:b]))
            marks.append(at)
    return np.array(sorted(marks))


def _harmonics(x, fs, f0):
    # Peak level of each harmonic and its height above the gaps beside it.
    n = len(x)
    size = min(n, int(0.128 * fs))
    starts = np.linspace(0, n - size, 7).astype(int)
    frames = np.stack([x[s:s + size] for s in starts]) * np.hanning(size)
    nfft = 4 * (1 << int(np.ceil(np.log2(size))))
    p = np.mean(np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2, axis=0)
    db = 10.0 * np.log10(p + 1e-10 * np.max(p) + 1e-30)
    df = fs / nfft
    peaks, depths = [], []
    for k in range(1, 80):
        if (k + 0.65) * f0 > 0.46 * fs:
            break
        a, b = int((k - 0.25) * f0 / df), int((k + 0.25) * f0 / df) + 1
        top = float(np.max(db[a:b]))
        gaps = []
        for c in (k - 0.5, k + 0.5):
            a, b = int((c - 0.15) * f0 / df), int((c + 0.15) * f0 / df) + 1
            gaps.append(float(np.median(db[a:b])))
        peaks.append(top)
        depths.append(top - 0.5 * (gaps[0] + gaps[1]))
    return np.array(peaks), np.array(depths)


def _excitation_agreement(res, fs):
    # Mean best correlation between residual envelopes of separate bands.
    edges = np.linspace(100.0, 0.46 * fs, 5)
    envs = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        e = _band_envelope(res, fs, lo, hi)
        e = e - np.mean(e)
        envs.append(e / (np.sqrt(np.sum(e * e)) + 1e-12))
    reach = max(1, int(0.0004 * fs))
    n = len(res)
    best = []
    for i in range(len(envs)):
        for j in range(i + 1, len(envs)):
            vals = []
            for lag in range(-reach, reach + 1):
                a = envs[i][max(0, lag):n + min(0, lag)]
                b = envs[j][max(0, -lag):n + min(0, -lag)]
                vals.append(float(np.dot(a, b)))
            best.append(max(vals))
    return float(np.mean(best))


def _pulse_depth(env, marks):
    # Average the envelope over cycles at equal phase, then measure its swing.
    phase = np.arange(16) / 16.0
    grid = np.arange(len(env))
    rows = []
    for a, b in zip(marks[:-1], marks[1:]):
        if b - a < 4:
            continue
        row = np.interp(a + phase * (b - a), grid, env)
        rows.append(row / (np.mean(row) + 1e-12))
    if len(rows) < 4:
        return 0.0
    shape = np.mean(rows, axis=0)
    return float(np.max(shape) - np.min(shape))


def _tract_drift(x, fs, order):
    # Spread over time of the smooth spectral envelope, without its loudness.
    n = len(x)
    size = min(n, int(0.064 * fs))
    if size < 4 * order:
        return 0.0
    rows = []
    for s in np.linspace(0, n - size, 8).astype(int):
        a = _inverse_filter(x[s:s + size], order)
        db = -20.0 * np.log10(np.abs(np.fft.rfft(a, 128)) + 1e-9)
        rows.append(db - np.mean(db))
    return float(np.mean(np.std(np.array(rows), axis=0)))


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
    low = _bands(x, fs, up)[1]
    width = _period(low, fs * up)

    order = int(np.clip(round(fs / 1000.0) + 2, 8, 20))
    pre = np.append(x[0], x[1:] - 0.97 * x[:-1])
    res = lfilter(_inverse_filter(pre, order), [1.0], pre)
    res[:order + 1] = 0.0
    agreement = _excitation_agreement(res, fs)
    drift = _tract_drift(pre, fs, order)

    pitch, tilt, reach = 0.0, 0.0, 0.0
    sharp, change, depth = 0.0, 0.0, 0.0
    if width > 0:
        period = width / float(up)
        f0 = fs / period
        pitch = float(12.0 * np.log2(f0 / 100.0))
        peaks, depths = _harmonics(x, fs, f0)
        if len(peaks) >= 2:
            tilt = float(peaks[0] - peaks[1])
            reach = float(np.mean(depths > 10.0))
        env = _band_envelope(res, fs, 100.0, 0.48 * fs)
        marks = _pulse_marks(env, period)
        if len(marks) >= 5:
            tops = env[marks]
            level = 20.0 * np.log10(tops + 1e-6)
            sharp = float(20.0 * np.log10((np.median(tops) + 1e-6)
                                          / (np.median(env) + 1e-6)))
            change = float(np.mean(np.abs(np.diff(level))))
            high = _band_envelope(x, fs, 0.22 * fs, 0.47 * fs)
            depth = _pulse_depth(high, marks)

    out = {
        "pitch_semitones": pitch,  # Usual pitch of the vowel in semitones relative to 100 Hz, which shifts with swollen or stiff vocal folds and lets the model judge the other measures for low and high voices.
        "first_harmonic_gain_db": tilt,  # Level of the first harmonic above the second in decibels, which is high when the folds close weakly and low when the voice is pressed.
        "harmonic_reach_share": reach,  # Share of all harmonics that stand at least 10 dB above the gaps beside them, which shrinks when noise buries the upper harmonics of a hoarse voice.
        "glottal_noise_excitation": agreement,  # Agreement between the excitation envelopes of separate frequency bands, which is high when one glottal closure drives all bands and low when turbulent air does.
        "closure_sharpness_db": sharp,  # Height of the usual glottal pulse above the typical residual level after removing the vocal tract, which falls when the folds close slowly or incompletely.
        "closure_strength_change_db": change,  # Average change in glottal pulse strength between neighbouring cycles, which exposes uneven closure that the vocal tract resonances hide in ordinary shimmer.
        "high_band_pulse_depth": depth,  # Swing of the high-frequency envelope within the average cycle, which is large for clean bursts at closure and small when breath noise flows all the time.
        "tract_shape_drift_db": drift,  # Spread of the smooth spectral envelope over the window in decibels, which rises when a person cannot hold the vowel and voice quality steady.
    }
    return {name: float(v) if np.isfinite(v) else 0.0 for name, v in out.items()}


_NAMES_3 = ("fundamental_jitter_log", "cycle_memory_loss_db", "low_harmonic_depth_db",
            "harmonic_depth_slope", "upper_harmonic_drop_db",
            "first_resonance_damping", "quiet_phase_noise_db",
            "flow_amplitude_quotient")


def _fundamental_jitter(x, fs, f0):
    # Fast changes of the instantaneous frequency of the first harmonic alone.
    n = len(x)
    f = np.fft.fftfreq(n, 1.0 / fs)
    gain = np.exp(-0.5 * ((f - f0) / (0.25 * f0)) ** 2) * (f > 0)
    z = np.fft.ifft(2.0 * np.fft.fft(x) * gain)
    inst = np.angle(z[1:] * np.conj(z[:-1])) * fs / (2.0 * np.pi)
    size = max(3, int(round(5.0 * fs / f0)))
    fast = inst - uniform_filter1d(inst, size, mode="nearest")
    edge = min(int(2.0 * fs / f0), n // 5)
    fast = fast[edge:len(fast) - edge]
    if len(fast) < 10:
        return 0.0
    return float(np.log10(np.mean(np.abs(fast)) / f0 + 1e-5))


def _follow_cycles(x, cum, width):
    # Start, length and similarity to the next cycle for each cycle in turn.
    radius = max(2, int(0.12 * width))
    starts, lags, sims = [], [], []
    s = 0
    for _ in range(260):
        m = _match(x, cum, s, width, width, radius)
        if m is None:
            break
        starts.append(s)
        lags.append(m[0])
        sims.append(m[1])
        s += max(1, int(round(m[0])))
    return np.array(starts, dtype=int), np.array(lags), np.array(sims)


def _memory_loss(x, cum, starts, sims, width, ahead):
    # Repeatability of neighbouring cycles minus that of cycles further apart.
    count = len(starts) - ahead
    if count < 3:
        return 0.0
    far = []
    radius = max(2, int(0.06 * width))
    for i in range(0, count, max(1, count // 40)):
        guess = int(starts[i + ahead] - starts[i])
        m = _match(x, cum, int(starts[i]), width, guess, radius)
        if m is not None:
            far.append(m[1])
    if len(far) < 3:
        return 0.0
    return float(_hnr_db(np.median(sims)) - _hnr_db(np.median(far)))


def _quiet_phase_noise(high, starts, lags):
    # Cycle-to-cycle differences in the quiet and the loud part of the cycle.
    if len(starts) < 6:
        return 0.0
    phase = np.arange(32) / 32.0
    where = starts[:, None] + phase[None, :] * lags[:, None]
    rows = np.interp(where.ravel(), np.arange(len(high)), high).reshape(where.shape)
    noise = np.mean(np.diff(rows, axis=0) ** 2, axis=0) / 2.0
    power = np.mean(rows ** 2, axis=0)
    noise = uniform_filter1d(noise, 5, mode="wrap")
    order = np.argsort(uniform_filter1d(power, 5, mode="wrap"))
    quiet = np.mean(noise[order[:8]])
    loud = np.mean(noise[order[-8:]])
    floor = 1e-6 * np.mean(power) + 1e-20
    return float(10.0 * np.log10((quiet + floor) / (loud + floor)))


def _resonance_damping(pre, fs, order):
    # Bandwidth over frequency of the clearest resonance in the first-formant range.
    n = len(pre)
    size = min(n, int(0.064 * fs))
    if size < 4 * order:
        return 0.5
    vals = []
    for s in np.linspace(0, n - size, 6).astype(int):
        roots = np.roots(_inverse_filter(pre[s:s + size], order))
        roots = roots[np.imag(roots) > 1e-6]
        freq = np.angle(roots) * fs / (2.0 * np.pi)
        band = -np.log(np.clip(np.abs(roots), 1e-6, 0.99999)) * fs / np.pi
        ok = (freq > 300.0) & (freq < 1200.0)
        if np.any(ok):
            vals.append(float(np.min(band[ok] / freq[ok])))
    if not vals:
        return 0.5
    return float(np.clip(np.median(vals), 0.0, 1.0))


def _flow_quotient(x, pre, order, period):
    # Size of the estimated airflow pulse over its steepest fall and the period.
    slope = lfilter(_inverse_filter(pre, order), [1.0], x)[order + 1:]
    slope = slope - np.mean(slope)
    if np.mean(slope ** 3) > 0:
        slope = -slope
    flow = lfilter([1.0], [1.0, -0.99], slope)
    step = max(4, int(round(period)))
    flow = flow - uniform_filter1d(flow, step, mode="nearest")
    count = len(flow) // step
    if count < 4:
        return 0.0
    flow = flow[:count * step].reshape(count, step)
    slope = slope[:count * step].reshape(count, step)
    size = np.max(flow, axis=1) - np.min(flow, axis=1)
    fall = np.maximum(-np.min(slope, axis=1), 1e-6)
    return float(np.clip(np.median(size / (fall * step)), 0.0, 2.0))


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    n = len(x)
    out = {name: 0.0 for name in _NAMES_3}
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
    order = int(np.clip(round(fs / 1000.0) + 2, 8, 20))
    pre = np.append(x[0], x[1:] - 0.97 * x[:-1])
    damping = _resonance_damping(pre, fs, order)

    jitter, memory, depth_low, depth_slope = 0.0, 0.0, 0.0, 0.0
    drop, quiet_noise, quotient = 0.0, 0.0, 0.0
    if width > 0:
        period = width / float(up)
        f0 = fs / period
        jitter = _fundamental_jitter(x, fs, f0)
        quotient = _flow_quotient(x, pre, order, period)

        peaks, depths = _harmonics(x, fs, f0)
        if len(peaks) >= 1:
            depth_low = float(np.mean(depths[:4]))
        if len(peaks) >= 4:
            khz = f0 * np.arange(1, len(peaks) + 1) / 1000.0
            c = khz - np.mean(khz)
            depth_slope = float(np.sum(c * depths) / np.sum(c * c))
            bottom = peaks[khz < 1.0]
            top = peaks[(khz >= 2.0) & (khz <= 3.6)]
            if len(bottom) and len(top):
                drop = float(np.max(bottom) - np.mean(top))

        cum = np.concatenate(([0.0], np.cumsum(full * full)))
        starts, lags, sims = _follow_cycles(full, cum, width)
        if len(starts) >= 6:
            memory = _memory_loss(full, cum, starts, sims, width, 5)
            quiet_noise = _quiet_phase_noise(high, starts, lags)

    out = {
        "fundamental_jitter_log": jitter,  # Log of the fast frequency changes of the first harmonic alone relative to the pitch, which rises with irregular vocal-fold vibration and is hardly disturbed by breath noise or resonances.
        "cycle_memory_loss_db": memory,  # Drop in repeatability from neighbouring cycles to cycles five apart, which is large when vibration drifts irregularly and small when only steady noise is added.
        "low_harmonic_depth_db": depth_low,  # Average height of the first four harmonics above the gaps beside them, which falls when roughness or subharmonics disturb even the strongest part of the voice.
        "harmonic_depth_slope": depth_slope,  # Change in harmonic clarity per kilohertz, which is steeply negative when air leakage or jitter destroys the upper harmonics before the lower ones.
        "upper_harmonic_drop_db": drop,  # Level of the strongest harmonic below 1 kHz above the usual harmonic between 2 and 3.6 kHz, which grows when the folds close softly and excite little high-frequency sound.
        "first_resonance_damping": damping,  # Bandwidth of the first vocal-tract resonance relative to its frequency, which widens when the folds stay partly open and sound energy leaks into the windpipe.
        "quiet_phase_noise_db": quiet_noise,  # High-frequency cycle-to-cycle noise in the quietest quarter of the cycle compared with the loudest quarter, which rises when air keeps leaking between closures.
        "flow_amplitude_quotient": quotient,  # Size of the estimated airflow pulse relative to its steepest fall and the cycle length, which is high for breathy weak closure and low for a pressed voice.
    }
    return {name: float(v) if np.isfinite(v) else 0.0 for name, v in out.items()}
