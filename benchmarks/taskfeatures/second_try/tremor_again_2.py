import numpy as np
from scipy import signal as sps


def _piece_spectra(x, fs):
    # Power spectra of overlapping two-second pieces, one row per piece.
    n = min(int(round(2.0 * fs)), len(x))
    hop = max(1, n // 4)
    starts = np.arange(0, len(x) - n + 1, hop)
    pieces = x[starts[:, None] + np.arange(n)[None, :]]
    pieces = sps.detrend(pieces, axis=1) * np.hanning(n)[None, :]
    power = np.abs(np.fft.rfft(pieces, axis=1)) ** 2
    return np.fft.rfftfreq(n, 1.0 / fs), power


def _background(freqs, power, fs):
    # Straight line in log-log axes, refitted without the points that rise as rhythms.
    use = (freqs >= 2.0) & (freqs <= min(45.0, 0.45 * fs))
    lf = np.log10(freqs[use])
    lp = np.log10(power[use])
    keep = np.ones(len(lf), dtype=bool)
    slope, offset = 0.0, float(np.median(lp))
    for _ in range(4):
        slope, offset = np.polyfit(lf[keep], lp[keep], 1)
        resid = lp - (slope * lf + offset)
        keep = resid <= np.percentile(resid, 65)
    line = slope * np.log10(np.maximum(freqs, 0.5)) + offset
    return float(slope), line


def _mean_in(freqs, values, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return float(np.mean(values[m])) if np.any(m) else 0.0


def _bandpass(x, fs, lo, hi):
    hi = min(hi, 0.45 * fs)
    sos = sps.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def _mean_burst_ms(env, fs):
    # Mean length of the runs in which the envelope is above 1.5 times its median.
    above = env > 1.5 * np.median(env)
    edges = np.diff(np.concatenate(([0], above.astype(int), [0])))
    lengths = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) / fs
    lengths = lengths[lengths >= 0.05]
    return float(1000.0 * np.mean(lengths)) if len(lengths) else 0.0


def _sharpness_asymmetry(wide, beta, env):
    # Absolute log ratio of peak sharpness to trough sharpness in strong beta cycles.
    mid = beta[1:-1]
    strong = env[1:-1] > np.median(env)
    peaks = np.flatnonzero((mid > beta[:-2]) & (mid >= beta[2:]) & strong) + 1
    troughs = np.flatnonzero((mid < beta[:-2]) & (mid <= beta[2:]) & strong) + 1
    if len(peaks) < 5 or len(troughs) < 5:
        return 0.0
    bend = wide[1:-1] - 0.5 * (wide[:-2] + wide[2:])
    p = max(float(np.mean(bend[peaks - 1])), 0.0)
    t = max(float(np.mean(-bend[troughs - 1])), 0.0)
    floor = 0.05 * float(np.mean(np.abs(bend))) + 1e-12
    return float(abs(np.log((p + floor) / (t + floor))))


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    # Neutral values, kept when the window is flat or too short.
    theta_alpha = 0.0
    slow_centre = 8.5
    centre_spread = 0.0
    exponent = 0.0
    alpha_bump = 0.0
    beta_bump = 0.0
    burst_ms = 0.0
    asymmetry = 0.0

    if len(x) >= 3 * fs and np.std(x) > 1e-6:
        x = x - np.median(x)
        freqs, pieces = _piece_spectra(x, fs)
        spec = np.median(pieces, axis=0)
        spec = spec + 1e-9 * float(np.max(spec)) + 1e-12
        slope, line = _background(freqs, spec, fs)
        above = np.log10(spec) - line

        theta_alpha = np.log(_mean_in(freqs, spec, 4.0, 8.0)
                             / _mean_in(freqs, spec, 8.0, 13.0))
        exponent = -slope
        alpha_bump = _mean_in(freqs, above, 8.0, 13.0)
        beta_bump = _mean_in(freqs, above, 13.0, 30.0)

        band = (freqs >= 4.0) & (freqs <= 13.0)
        fb = freqs[band]
        excess = np.maximum(spec[band] - 10.0 ** line[band], 0.0)
        if np.sum(excess) > 1e-6 * np.sum(spec[band]):
            slow_centre = np.sum(fb * excess) / np.sum(excess)

        # Whitening by frequency keeps the background from pulling every centre down.
        white = pieces[:, band] / 10.0 ** line[band][None, :]
        centres = np.sum(white * fb[None, :], axis=1) / (np.sum(white, axis=1) + 1e-12)
        good = np.sum(white, axis=1) > 1e-9
        if np.sum(good) >= 4:
            q25, q75 = np.percentile(centres[good], [25, 75])
            centre_spread = q75 - q25

        beta = _bandpass(x, fs, 13.0, 30.0)
        wide = _bandpass(x, fs, 4.0, 48.0)
        env = np.abs(sps.hilbert(beta))
        cut = int(0.25 * fs)
        beta, wide, env = beta[cut:-cut], wide[cut:-cut], env[cut:-cut]
        if np.median(env) > 1e-9:
            burst_ms = _mean_burst_ms(env, fs)
            asymmetry = _sharpness_asymmetry(wide, beta, env)

    features = {
        "theta_alpha_log_ratio": theta_alpha,  # Log ratio of theta to alpha power in the median spectrum, which should be higher in Parkinson's disease because the resting EEG slows down.
        "slow_rhythm_centre_hz": slow_centre,  # Centre frequency of the 4 to 13 Hz power that rises above the background, which should be lower in Parkinson's disease because the dominant rhythm shifts from alpha towards theta.
        "slow_rhythm_centre_spread_hz": centre_spread,  # Interquartile range of the 4 to 13 Hz centre frequency across two-second pieces, which should help because the dominant rhythm can be less stable over time in Parkinson's disease.
        "background_exponent": exponent,  # Steepness of the background fall in power with rhythms left out, which should help because Parkinson's disease and its medication can change the balance of excitation and inhibition.
        "alpha_above_background": alpha_bump,  # Mean height of the alpha band above the fitted background in log10 units, which should help because a true loss of alpha rhythm is separated from a change in the background.
        "beta_above_background": beta_bump,  # Mean height of the beta band above the fitted background in log10 units, which should help because Parkinson's disease alters beta rhythms in the motor circuit.
        "beta_burst_mean_ms": burst_ms,  # Mean length in milliseconds of beta bursts above 1.5 times the median envelope, which should help because Parkinson's disease is linked to altered, often prolonged, beta bursts.
        "beta_sharpness_asymmetry": asymmetry,  # Absolute log ratio of peak to trough sharpness in strong beta cycles, which should help because over-synchronised motor cortex in Parkinson's disease gives beta waves with one side sharper than the other.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}


# Second look at round 1:
# - Slowing is the most reliable idea, so it is refined here with the peak itself, its share of time and its cycles.
# - The mean beta height is weak, because early disease raises low beta while muscle raises high beta, so they are split.
# - Burst length depends on a threshold, so a threshold-free measure of beta rhythmicity is added.
# - Missing so far: waxing of alpha, beta to gamma coupling, and a bend in the background.


def _peak_frequency(freqs, above, lo, hi):
    # Frequency of the highest point of the smoothed excess, refined with a parabola.
    smooth = np.convolve(above, [0.25, 0.5, 0.25], mode="same")
    idx = np.flatnonzero((freqs >= lo) & (freqs <= hi))
    if len(idx) == 0:
        return 0.5 * (lo + hi)
    k = int(idx[np.argmax(smooth[idx])])
    if k < 1 or k > len(freqs) - 2:
        return float(freqs[k])
    left, mid, right = smooth[k - 1], smooth[k], smooth[k + 1]
    bend = left - 2.0 * mid + right
    shift = 0.5 * (left - right) / bend if bend < -1e-9 else 0.0
    step = freqs[1] - freqs[0]
    return float(np.clip(freqs[k] + np.clip(shift, -0.5, 0.5) * step, lo, hi))


def _cycle_jitter(slow):
    # Median change between neighbouring cycle lengths, relative to the median length.
    k = np.flatnonzero((slow[:-1] < 0) & (slow[1:] >= 0))
    if len(k) < 8:
        return 0.0
    times = k - slow[k] / (slow[k + 1] - slow[k])
    periods = np.diff(times)
    return float(np.median(np.abs(np.diff(periods))) / max(np.median(periods), 1e-9))


def _lagged_coherence(x, fs, centres, cycles):
    # How well the phase of one short piece predicts the next piece, averaged over frequencies.
    values = []
    for f in centres:
        n = int(round(cycles * fs / f))
        starts = np.arange(0, len(x) - 2 * n + 1, max(1, n // 4))
        if n < 4 or len(starts) < 8:
            continue
        wave = np.hanning(n) * np.exp(-2j * np.pi * f * np.arange(n) / fs)
        grid = np.arange(n)[None, :]
        first = x[starts[:, None] + grid] @ wave
        second = x[starts[:, None] + n + grid] @ wave
        size = np.sqrt(np.sum(np.abs(first) ** 2) * np.sum(np.abs(second) ** 2))
        if size > 1e-12:
            values.append(np.abs(np.sum(first * np.conj(second))) / size)
    return float(np.mean(values)) if values else 0.0


def _coupling_ratio(phase_wave, amplitude, fs):
    # Phase-amplitude coupling divided by its typical value after shifting one series in time.
    n = len(amplitude)
    unit = phase_wave / (np.abs(phase_wave) + 1e-12)
    a = amplitude - np.mean(amplitude)
    c = np.abs(np.fft.ifft(np.conj(np.fft.fft(unit)) * np.fft.fft(a)))
    gap = int(0.5 * fs)
    shifted = c[gap:n - gap]
    if len(shifted) < 10:
        return 1.0
    typical = float(np.median(shifted))
    return float(min(c[0] / typical, 20.0)) if typical > 1e-12 else 1.0


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    # Neutral values, kept when the window is flat or too short.
    peak_hz = 8.5
    theta_lead = 0.5
    alpha_waxing = 0.0
    jitter = 0.0
    beta_balance = 0.0
    beta_rhythmicity = 0.0
    coupling = 1.0
    bend = 0.0

    if len(x) >= 3 * fs and np.std(x) > 1e-6:
        x = x - np.median(x)
        freqs, pieces = _piece_spectra(x, fs)
        spec = np.median(pieces, axis=0)
        spec = spec + 1e-9 * float(np.max(spec)) + 1e-12
        slope, line = _background(freqs, spec, fs)
        above = np.log10(spec) - line

        peak_hz = _peak_frequency(freqs, above, 4.0, 13.0)
        beta_balance = (_mean_in(freqs, above, 13.0, 20.0)
                        - _mean_in(freqs, above, 20.0, 30.0))

        fast = (freqs >= 20.0) & (freqs <= min(45.0, 0.45 * fs))
        if np.sum(fast) >= 5:
            fast_slope = np.polyfit(np.log10(freqs[fast]), np.log10(spec[fast]), 1)[0]
            bend = slope - fast_slope

        cut = int(0.25 * fs)
        theta_env = np.abs(sps.hilbert(_bandpass(x, fs, 4.0, 8.0)))[cut:-cut]
        alpha_env = np.abs(sps.hilbert(_bandpass(x, fs, 8.0, 13.0)))[cut:-cut]

        # Each envelope is measured in units of the background expected in its own band.
        base = 10.0 ** line
        theta_unit = np.sqrt(4.0 * _mean_in(freqs, base, 4.0, 8.0)) + 1e-12
        alpha_unit = np.sqrt(5.0 * _mean_in(freqs, base, 8.0, 13.0)) + 1e-12
        theta_lead = np.mean(theta_env / theta_unit > alpha_env / alpha_unit)

        middle = float(np.median(alpha_env))
        if middle > 1e-9:
            q25, q75 = np.percentile(alpha_env, [25, 75])
            alpha_waxing = (q75 - q25) / middle

        jitter = _cycle_jitter(_bandpass(x, fs, 4.0, 13.0)[cut:-cut])

        # The band is wider than beta, so the filter itself does not create the rhythm.
        wide = _bandpass(x, fs, 8.0, 45.0)[cut:-cut]
        beta_rhythmicity = _lagged_coherence(wide, fs, (14.0, 17.0, 20.0, 23.0, 26.0), 3.0)

        beta_wave = sps.hilbert(_bandpass(x, fs, 13.0, 30.0))[cut:-cut]
        gamma_env = np.abs(sps.hilbert(_bandpass(x, fs, 32.0, 48.0)))[cut:-cut]
        if np.median(np.abs(beta_wave)) > 1e-9 and np.median(gamma_env) > 1e-9:
            # The cap limits the pull of a single muscle twitch.
            gamma_env = np.minimum(gamma_env, 4.0 * np.median(gamma_env))
            coupling = _coupling_ratio(beta_wave, gamma_env, fs)

    features = {
        "dominant_peak_hz": peak_hz,  # Frequency of the highest 4 to 13 Hz peak above the background, which should be lower in Parkinson's disease because the resting rhythm slows, and which is not blurred by a second rhythm as a centre of power is.
        "theta_lead_time_share": theta_lead,  # Share of the time in which theta is stronger than alpha relative to the background, which should be higher in Parkinson's disease because slowing comes in episodes, and which a few large blinks can hardly change.
        "alpha_waxing_depth": alpha_waxing,  # Interquartile range of the alpha envelope divided by its median, which should help because the normal waxing and waning of resting alpha can be flatter in Parkinson's disease.
        "slow_cycle_jitter": jitter,  # Typical relative change in length from one 4 to 13 Hz cycle to the next, which should help because a weakened, slowed rhythm in Parkinson's disease keeps time less regularly than healthy alpha.
        "low_minus_high_beta": beta_balance,  # Height above the background of 13 to 20 Hz minus that of 20 to 30 Hz in log10 units, which should help because Parkinson's disease and its medication affect low and high beta differently.
        "beta_lagged_coherence": beta_rhythmicity,  # How well beta phase predicts itself three cycles later, which should help because Parkinson's disease can make beta more sustained, and this needs no burst threshold.
        "beta_gamma_coupling_ratio": coupling,  # Locking of 32 to 48 Hz amplitude to beta phase relative to time-shifted data, which should be higher in Parkinson's disease because motor cortex activity is over-synchronised to beta.
        "background_bend": bend,  # How much steeper the spectrum falls at 20 to 45 Hz than over the whole range, which should help because it separates a change in fast background activity or muscle tone from general slowing.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}
