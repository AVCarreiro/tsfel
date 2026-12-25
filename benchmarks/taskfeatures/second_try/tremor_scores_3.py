import numpy as np
from scipy import signal as sps
from scipy import ndimage, stats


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


def _tremor_modulation(env, fs):
    # Log ratio of the 3.5 to 7 Hz rhythm in an envelope to its neighbouring rates.
    log_env = np.log(env + 0.05 * np.median(env) + 1e-12)
    n = min(int(round(4.0 * fs)), len(log_env))
    f, p = sps.welch(log_env, fs=fs, nperseg=n, noverlap=n // 2, detrend="linear")
    inside = _mean_in(f, p, 3.5, 7.0)
    around = 0.5 * (_mean_in(f, p, 1.5, 3.5) + _mean_in(f, p, 7.0, 12.0))
    if inside <= 0.0 or around <= 0.0:
        return 0.0
    return float(np.log(inside / around))


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    # Neutral values, kept when the window is flat or too short.
    beta_vs_slow = 0.0
    low_high_beta = 0.0
    fast_slow_alpha = 0.0
    theta_lead = 0.5
    bend = 0.0
    tremor = 0.0
    alpha_variation = 0.0
    locking = 0.0

    if len(x) >= 3 * fs and np.std(x) > 1e-6:
        x = x - np.median(x)
        freqs, pieces = _piece_spectra(x, fs)
        spec = np.median(pieces, axis=0)
        spec = spec + 1e-9 * float(np.max(spec)) + 1e-12
        slope, line = _background(freqs, spec, fs)
        level = 10.0 ** line
        white = spec / level

        low_high_beta = np.log(_mean_in(freqs, white, 13.0, 20.0)
                               / _mean_in(freqs, white, 20.0, 30.0))
        fast_slow_alpha = np.log(_mean_in(freqs, white, 9.5, 13.0)
                                 / _mean_in(freqs, white, 6.0, 9.5))

        # One ratio per piece, so that a blink or a muscle burst spoils only a few of them.
        white_pieces = pieces / level[None, :]
        beta_bins = (freqs >= 13.0) & (freqs < 30.0)
        slow_bins = (freqs >= 4.0) & (freqs < 13.0)
        beta_part = np.mean(white_pieces[:, beta_bins], axis=1)
        slow_part = np.mean(white_pieces[:, slow_bins], axis=1)
        good = (beta_part > 1e-9) & (slow_part > 1e-9)
        if np.any(good):
            beta_vs_slow = np.median(np.log(beta_part[good] / slow_part[good]))

        fast = (freqs >= 20.0) & (freqs <= min(45.0, 0.45 * fs))
        if np.sum(fast) >= 5:
            bend = np.polyfit(np.log10(freqs[fast]), np.log10(spec[fast]), 1)[0] - slope

        cut = int(0.25 * fs)
        theta = sps.hilbert(_bandpass(x, fs, 4.0, 8.0))[cut:-cut]
        alpha = sps.hilbert(_bandpass(x, fs, 8.0, 13.0))[cut:-cut]
        beta = sps.hilbert(_bandpass(x, fs, 16.0, 26.0))[cut:-cut]
        muscle = np.abs(sps.hilbert(_bandpass(x, fs, 25.0, 48.0)))[cut:-cut]
        theta_env, alpha_env, beta_env = np.abs(theta), np.abs(alpha), np.abs(beta)

        # Each envelope is measured against the background expected in its own band.
        theta_ref = np.sqrt(_mean_in(freqs, level, 4.0, 8.0) * 4.0)
        alpha_ref = np.sqrt(_mean_in(freqs, level, 8.0, 13.0) * 5.0)
        if np.median(alpha_env) > 1e-9:
            theta_lead = np.mean(theta_env * alpha_ref > alpha_env * theta_ref)
            q25, q50, q75 = np.percentile(alpha_env, [25, 50, 75])
            alpha_variation = (q75 - q25) / q50
            if np.median(beta_env) > 1e-9:
                turn = np.exp(1j * (2.0 * np.angle(alpha) - np.angle(beta)))
                strong = alpha_env > q50
                if np.any(strong):
                    locking = np.abs(np.mean(turn[strong]))
        if np.median(muscle) > 1e-9:
            tremor = _tremor_modulation(muscle, fs)

    features = {
        "beta_vs_slow_rhythms": beta_vs_slow,  # Median over two-second pieces of the log ratio of beta to 4 to 13 Hz power after removing the background, which should help because it joins the two strongest earlier findings, changed beta and slowed rhythms, in one number that resists blinks.
        "low_vs_high_beta": low_high_beta,  # Log ratio of 13 to 20 Hz to 20 to 30 Hz power after removing the background, which should help because Parkinson's disease and its medication act differently on the two halves of the beta band.
        "fast_vs_slow_alpha": fast_slow_alpha,  # Log ratio of 9.5 to 13 Hz to 6 to 9.5 Hz power after removing the background, which should be lower in Parkinson's disease because a mild slowing moves the peak within the alpha range before theta clearly rises.
        "theta_lead_share": theta_lead,  # Share of time in which theta is larger than alpha, each relative to its background, which should be higher in Parkinson's disease because slow rhythms take over for longer periods.
        "background_bend": bend,  # Slope of the spectrum from 20 to 45 Hz minus the slope of the whole background, which should help because raised muscle tone or altered fast cortical activity flattens only the upper part.
        "tremor_rate_modulation": tremor,  # Log ratio of 3.5 to 7 Hz to neighbouring rates in the rise and fall of 25 to 48 Hz activity, which should be higher in Parkinson's disease because rest tremor can make muscle activity pulse at this rate.
        "alpha_envelope_variation": alpha_variation,  # Interquartile range of the alpha envelope divided by its median, which should help because healthy alpha waxes and wanes in clear bursts while a weakened rhythm varies more like noise.
        "alpha_beta_phase_locking": locking,  # Strength from 0 to 1 of the locking between beta phase and doubled alpha phase when alpha is strong, which should help because it tells beta that is only a harmonic of alpha or mu waves from an independent beta rhythm.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}


def _log_ratio(freqs, values, band_a, band_b):
    # Log ratio of the mean values in two bands, or zero when one of them is empty.
    a = _mean_in(freqs, values, band_a[0], band_a[1])
    b = _mean_in(freqs, values, band_b[0], band_b[1])
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return float(np.log(a / b))


def _strong_rhythm_hz(x, fs, cut):
    # Median instantaneous frequency of the 4 to 13 Hz rhythm while it is strong.
    # The derivative flattens the falling background before the filter.
    z = sps.hilbert(_bandpass(np.gradient(x), fs, 4.0, 13.0))[cut:-cut]
    env = np.abs(z)
    if np.median(env) <= 1e-9:
        return 8.5
    hz = np.angle(z[1:] * np.conj(z[:-1])) * fs / (2.0 * np.pi)
    strong = env[1:] >= np.percentile(env, 70)
    if not np.any(strong):
        return 8.5
    return float(np.clip(np.median(hz[strong]), 4.0, 13.0))


def _envelope_coupling(x, fs, cut):
    # Rank correlation between the smoothed envelopes of slow rhythms and beta.
    size = max(1, int(round(0.25 * fs)))
    slow = np.abs(sps.hilbert(_bandpass(x, fs, 4.0, 12.0)))
    beta = np.abs(sps.hilbert(_bandpass(x, fs, 15.0, 28.0)))
    slow = ndimage.uniform_filter1d(slow, size)[cut:-cut]
    beta = ndimage.uniform_filter1d(beta, size)[cut:-cut]
    if np.std(slow) <= 1e-9 or np.std(beta) <= 1e-9:
        return 0.0
    return float(stats.spearmanr(slow, beta)[0])


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    # Neutral values, kept when the window is flat or too short.
    clearest_slow = 0.0
    quiet_beta_slow = 0.0
    quiet_fast_beta = 0.0
    strong_hz = 8.5
    beta_centre = 20.0
    theta_low_alpha = 0.0
    peak_contrast = 0.0
    coupling = 0.0

    if len(x) >= 3 * fs and np.std(x) > 1e-6:
        x = x - np.median(x)
        top = min(45.0, 0.45 * fs)
        freqs, pieces = _piece_spectra(x, fs)
        spec = np.median(pieces, axis=0)
        spec = spec + 1e-9 * float(np.max(spec)) + 1e-12
        _, line = _background(freqs, spec, fs)
        level = 10.0 ** line
        white = spec / level
        above = np.log10(spec) - line

        # Beta against slow rhythms in each piece, read at its lowest moments.
        beta_bins = (freqs >= 13.0) & (freqs < 30.0)
        slow_bins = (freqs >= 4.0) & (freqs < 13.0)
        white_pieces = pieces / level[None, :]
        beta_part = np.mean(white_pieces[:, beta_bins], axis=1)
        slow_part = np.mean(white_pieces[:, slow_bins], axis=1)
        good = (beta_part > 1e-9) & (slow_part > 1e-9)
        if np.any(good):
            clearest_slow = np.percentile(np.log(beta_part[good] / slow_part[good]), 15)

        # The third of the pieces with the least fast power holds the least muscle.
        fast_bins = (freqs >= 30.0) & (freqs <= top)
        if np.any(fast_bins):
            order = np.argsort(np.mean(pieces[:, fast_bins], axis=1))
            count = min(len(order), max(3, len(order) // 3))
            quiet = np.median(pieces[order[:count]], axis=0)
            quiet = quiet + 1e-9 * float(np.max(quiet)) + 1e-12
            _, quiet_line = _background(freqs, quiet, fs)
            quiet_white = quiet / 10.0 ** quiet_line
            quiet_beta_slow = _log_ratio(freqs, quiet_white, (13.0, 30.0), (4.0, 13.0))
            quiet_fast_beta = _log_ratio(freqs, quiet, (30.0, top), (13.0, 30.0))

        # Centre of the beta power that rises above the background.
        fb = freqs[beta_bins]
        excess = np.maximum(white[beta_bins] - 1.0, 0.0)
        if np.sum(excess) > 1e-6:
            beta_centre = np.sum(fb * excess) / np.sum(excess)

        theta_low_alpha = _log_ratio(freqs, white, (5.0, 7.5), (7.5, 10.0))
        peak_contrast = np.max(above[slow_bins]) - np.median(above[slow_bins])

        cut = int(0.25 * fs)
        strong_hz = _strong_rhythm_hz(x, fs, cut)
        coupling = _envelope_coupling(x, fs, cut)

    features = {
        "beta_vs_slow_clearest_moments": clearest_slow,  # Low percentile over two-second pieces of the log ratio of beta to 4 to 13 Hz power without the background, which should help because a healthy person whose alpha is weak on average can still show it clearly at a few moments.
        "beta_vs_slow_quiet_pieces": quiet_beta_slow,  # Log ratio of beta to 4 to 13 Hz power above the background in the third of pieces with the least fast activity, which should help because muscle tension can no longer make a control look like a patient.
        "fast_vs_beta_quiet_pieces": quiet_fast_beta,  # Log ratio of power above 30 Hz to beta power in the pieces with the least fast activity, which should help because lasting muscle tone or altered fast cortical activity remains there while short muscle bursts do not.
        "strong_rhythm_hz": strong_hz,  # Median momentary frequency of the 4 to 13 Hz rhythm while it is strong, which should be lower in Parkinson's disease because the dominant rhythm itself slows and weak noisy moments are ignored.
        "beta_excess_centre_hz": beta_centre,  # Centre frequency of the beta power that rises above the background, which should help because Parkinson's disease and its medication can move beta activity between the low and high part of the band.
        "theta_vs_low_alpha": theta_low_alpha,  # Log ratio of 5 to 7.5 Hz to 7.5 to 10 Hz power without the background, which should be higher in Parkinson's disease because it separates real slowing from the slow alpha of healthy older people.
        "slow_peak_contrast": peak_contrast,  # Height of the highest 4 to 13 Hz peak over the typical level of that band in log10 units, which should help because healthy people tend to have one narrow peak while a slowed rhythm is broad and blurred.
        "slow_beta_envelope_coupling": coupling,  # Rank correlation between the strength of 4 to 12 Hz and 15 to 28 Hz activity over time, which should help because Parkinson's disease can change how beta rises and falls together with the slower rhythms.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}
