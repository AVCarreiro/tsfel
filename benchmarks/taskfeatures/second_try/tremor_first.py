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
