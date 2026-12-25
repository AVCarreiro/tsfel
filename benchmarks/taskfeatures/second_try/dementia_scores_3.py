import numpy as np
from scipy import signal as sps


def _median_psd(x, fs):
    # Median over short overlapping pieces, so that a blink or a muscle burst has little weight.
    nper = int(min(len(x), max(8, round(2 * fs))))
    nfft = int(max(nper, round(4 * fs)))
    f, p = sps.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2,
                     nfft=nfft, detrend="linear", average="median")
    return f, p + 1e-6 * np.mean(p) + 1e-12


def _band(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(np.mean(p[m])) if np.any(m) else 1e-12


def _log_ratio(a, b):
    return float(np.log((a + 1e-12) / (b + 1e-12)))


def _background(f, p):
    # Straight line in log-log axes, fitted outside the 5-14 Hz range where the main rhythm sits.
    m = ((f >= 2) & (f <= 5)) | ((f >= 14) & (f <= 35))
    if np.sum(m) < 3:
        return 0.0, float(np.mean(np.log(p)))
    # Weights of 1/sqrt(f) give each octave equal influence in the squared error.
    slope, offset = np.polyfit(np.log(f[m]), np.log(p[m]), 1, w=1.0 / np.sqrt(f[m]))
    return float(slope), float(offset)


def _main_peak(f, p, slope, offset):
    # Frequency and height of the largest bump above the background between 5 and 13 Hz.
    m = (f >= 5) & (f <= 13)
    if np.sum(m) < 3:
        return 9.0, 0.0
    ff = f[m]
    excess = np.log(p[m]) - (slope * np.log(ff) + offset)
    k = int(np.argmax(excess))
    height = float(excess[k])
    near = np.abs(ff - ff[k]) <= 1.5
    w = np.maximum(excess[near], 0.0) ** 2
    if height <= 0 or np.sum(w) <= 1e-12:
        return 9.0, height
    return float(np.sum(w * ff[near]) / np.sum(w)), height


def _envelope(x, fs, lo, hi):
    # Size of one rhythm over time: band-pass with soft 1 Hz edges and analytic signal, in one FFT.
    n = len(x)
    f = np.fft.fftfreq(n, 1.0 / fs)
    gain = np.interp(f, [lo - 0.5, lo + 0.5, hi - 0.5, hi + 0.5], [0.0, 1.0, 1.0, 0.0])
    env = np.abs(np.fft.ifft(2.0 * gain * np.fft.fft(x)))
    # The FFT joins the end to the start, so the borders are left out.
    cut = int(min(round(0.4 * fs), n // 4))
    return env[cut:n - cut]


def _mean_run(mask, fs, shortest):
    # Mean length in seconds of the runs of True that last at least `shortest` seconds.
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    runs = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) / fs
    runs = runs[runs >= shortest]
    return float(np.mean(runs)) if len(runs) else 0.0


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    peak_freq, peak_height, slope = 9.0, 0.0, 0.0
    theta_alpha, alpha_split, beta_slow = 0.0, 0.0, 0.0
    alpha_time, alpha_run = 0.0, 0.0

    if len(x) >= 16 and np.std(x) > 1e-9:
        x = sps.detrend(x)
        f, p = _median_psd(x, fs)

        slope, offset = _background(f, p)
        peak_freq, peak_height = _main_peak(f, p, slope, offset)

        theta_alpha = _log_ratio(_band(f, p, 4, 8), _band(f, p, 8, 13))
        alpha_split = _log_ratio(_band(f, p, 10, 13), _band(f, p, 7, 10))
        beta_slow = _log_ratio(_band(f, p, 13, 25), _band(f, p, 2, 8))

        env_theta = _envelope(x, fs, 4, 8)
        env_alpha = _envelope(x, fs, 8, 13)
        alpha_time = float(np.mean(env_alpha > env_theta))
        alpha_run = _mean_run(env_alpha > np.median(env_alpha), fs, 0.1)

    feats = {
        "main_rhythm_freq": peak_freq,  # Frequency in Hz of the strongest bump above the background from 5 to 13 Hz, which should help because the resting rhythm slows clearly in Alzheimer's disease and less in frontotemporal dementia.
        "main_rhythm_height": peak_height,  # Log height of that bump above the fitted background, which should help because the eyes-closed rhythm is weaker in dementia, whatever the overall signal size of the person.
        "background_slope": slope,  # Slope of the background in log-log axes, fitted outside the main rhythm, which should help because dementia can change the balance of slow and fast non-rhythmic activity.
        "theta_alpha_log_ratio": theta_alpha,  # Log of theta power over alpha power from a median spectrum, which should help because a shift from alpha to theta is the best-known EEG sign of Alzheimer's disease.
        "fast_slow_alpha_log_ratio": alpha_split,  # Log of power at 10-13 Hz over power at 7-10 Hz, which should help because mild slowing moves power inside the alpha range before theta clearly rises.
        "beta_slow_log_ratio": beta_slow,  # Log of beta power at 13-25 Hz over slow power at 2-8 Hz, which should help because Alzheimer's disease loses fast activity and gains slow activity, while the limit of 25 Hz keeps out much of the muscle noise.
        "alpha_dominant_time": alpha_time,  # Share of time in which the alpha envelope is larger than the theta envelope, which should help because healthy people hold alpha for most of the window and a few large bursts or blinks cannot dominate a share of time.
        "alpha_burst_seconds": alpha_run,  # Mean length in seconds of the periods with alpha above its own median, which should help because healthy alpha waxes and wanes in long spindles while weak alpha breaks into short pieces.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in feats.items()}


def _analytic(x, fs, lo, hi):
    # Complex band-passed signal with soft 1 Hz edges, without the borders, which the FFT distorts.
    n = len(x)
    f = np.fft.fftfreq(n, 1.0 / fs)
    gain = np.interp(f, [lo - 0.5, lo + 0.5, hi - 0.5, hi + 0.5], [0.0, 1.0, 1.0, 0.0])
    z = np.fft.ifft(2.0 * gain * np.fft.fft(x))
    cut = int(min(round(0.4 * fs), n // 4))
    return z[cut:n - cut]


def _freq_spread(z, fs):
    # Interquartile range of the momentary frequency, measured in pieces of a quarter of a second.
    step = z[1:] * np.conj(z[:-1])
    size = max(2, int(round(0.25 * fs)))
    count = len(step) // size
    if count < 4:
        return 0.0
    turn = np.sum(step[:count * size].reshape(count, size), axis=1)
    freq = np.angle(turn) * fs / (2.0 * np.pi)
    q25, q75 = np.percentile(freq, [25, 75])
    return float(q75 - q25)


def _phase_hold(z, fs, lag_seconds):
    # How constant the phase step over the lag is: 1 for a perfect rhythm, near 0 for noise.
    lag = max(1, int(round(lag_seconds * fs)))
    if len(z) <= 2 * lag:
        return 0.0
    c = z[lag:] * np.conj(z[:-lag])
    return float(np.abs(np.mean(c / (np.abs(c) + 1e-12))))


def _smooth_log(env, fs):
    # Log envelope averaged over pieces of a quarter of a second.
    size = max(1, int(round(0.25 * fs)))
    count = len(env) // size
    if count < 4:
        return np.zeros(4)
    pieces = np.mean(env[:count * size].reshape(count, size), axis=1)
    return np.log(pieces + 1e-9)


def _safe_corr(a, b):
    a = a - np.mean(a)
    b = b - np.mean(b)
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 1e-12 else 0.0


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    theta_bump, theta_split, delta_theta, beta_split = 0.0, 0.0, 0.0, 0.0
    freq_spread, phase_hold, alpha_depth, env_corr = 0.0, 0.0, 0.0, 0.0

    if len(x) >= 16 and np.std(x) > 1e-9:
        x = sps.detrend(x)
        f, p = _median_psd(x, fs)

        slope, offset = _background(f, p)
        m = (f >= 4) & (f < 7.5)
        if np.any(m):
            theta_bump = float(np.mean(np.log(p[m]) - (slope * np.log(f[m]) + offset)))

        theta_split = _log_ratio(_band(f, p, 6, 8), _band(f, p, 4, 6))
        delta_theta = _log_ratio(_band(f, p, 1, 4), _band(f, p, 4, 8))
        beta_split = _log_ratio(_band(f, p, 13, 20), _band(f, p, 20, 30))

        z = _analytic(x, fs, 4, 13)
        freq_spread = _freq_spread(z, fs)
        phase_hold = _phase_hold(z, fs, 0.4)

        log_theta = _smooth_log(_envelope(x, fs, 4, 8), fs)
        log_alpha = _smooth_log(_envelope(x, fs, 8, 13), fs)
        q10, q90 = np.percentile(log_alpha, [10, 90])
        alpha_depth = float(q90 - q10)
        env_corr = _safe_corr(log_theta, log_alpha)

    feats = {
        "theta_bump_height": theta_bump,  # Mean log height of the 4-7.5 Hz spectrum above the fitted background, which should help because it shows a true gain of theta rhythm, as in Alzheimer's disease, apart from a mere loss of alpha.
        "theta_split_log_ratio": theta_split,  # Log of power at 6-8 Hz over power at 4-6 Hz, which should help because a slowed main rhythm fills upper theta in Alzheimer's disease while other slowing spreads over all of theta.
        "delta_theta_log_ratio": delta_theta,  # Log of delta power over theta power from a median spectrum, which should help because the two dementias may differ in which slow band grows, and earlier features only compared slow with faster activity.
        "beta_split_log_ratio": beta_split,  # Log of power at 13-20 Hz over power at 20-30 Hz, which should help because loss of low beta can differ between the dementias and is hidden when beta is taken as one band.
        "rhythm_freq_spread": freq_spread,  # Interquartile range in Hz of the momentary frequency between 4 and 13 Hz, which should help because a healthy rhythm keeps its frequency while a weak or slowed one wanders between theta and alpha.
        "rhythm_phase_hold": phase_hold,  # Constancy from 0 to 1 of the phase step over 0.4 seconds in the 4-13 Hz signal, which should help because it shows how regular the rhythm is at any frequency, so a slow but intact rhythm differs from a lost one.
        "alpha_wax_wane_depth": alpha_depth,  # Log ratio of strong to weak alpha moments within the window, which should help because healthy alpha swells and fades deeply while damaged alpha may stay flat, whatever its overall size.
        "theta_alpha_env_corr": env_corr,  # Correlation over time between the log sizes of theta and alpha, which should help because a rhythm at the border of the two bands makes them rise together while separate rhythms replace each other.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in feats.items()}


def _line_slope(f, p, lo, hi):
    # Slope of the spectrum in log-log axes inside one range of frequencies.
    m = (f >= lo) & (f <= hi)
    if np.sum(m) < 3:
        return 0.0
    return float(np.polyfit(np.log(f[m]), np.log(p[m]), 1)[0])


def _mean_log(f, p, lo, hi):
    # Mean log power of a band, in which a single narrow peak has little weight.
    m = (f >= lo) & (f <= hi)
    return float(np.mean(np.log(p[m]))) if np.any(m) else 0.0


def _beta_bump(f, p):
    # Log power at 16-24 Hz above a straight log-log line between the bands on both sides.
    left, mid, right = np.log(14.0), np.log(19.6), np.log(31.0)
    a = _mean_log(f, p, 13, 15)
    b = _mean_log(f, p, 28, 34)
    line = a + (b - a) * (mid - left) / (right - left)
    return _mean_log(f, p, 16, 24) - line


def _burst_share(x, fs, slope, offset, lo, hi):
    # Share of time in which the band is clearly larger than the fitted background predicts.
    grid = np.linspace(lo, hi, 25)
    expected = 2.0 * (hi - lo) * float(np.mean(np.exp(slope * np.log(grid) + offset)))
    env = _envelope(x, fs, lo, hi)
    return float(np.mean(env ** 2 > 3.0 * expected + 1e-12))


def _harmonic_coupling(x, fs, freq):
    # Phase coupling between a rhythm and its double frequency: 0 for none, 1 for complete.
    z1 = _analytic(x, fs, freq - 1.5, freq + 1.5)
    z2 = _analytic(x, fs, 2.0 * freq - 2.0, 2.0 * freq + 2.0)
    num = np.abs(np.mean(z1 ** 2 * np.conj(z2)))
    den = np.sqrt(np.mean(np.abs(z1) ** 4) * np.mean(np.abs(z2) ** 2))
    return float(num / den) if den > 1e-12 else 0.0


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    slow_alpha, theta_own_peak, bend, beta_bump = 0.0, 0.0, 0.0, 0.0
    low_tail, theta_bursts, beta_mod, harmonic = 0.0, 0.0, 0.0, 0.0

    if len(x) >= 16 and np.std(x) > 1e-9:
        x = sps.detrend(x)
        f, p = _median_psd(x, fs)
        slope, offset = _background(f, p)
        peak, _ = _main_peak(f, p, slope, offset)

        sides = 0.5 * (_mean_log(f, p, 4, 6) + _mean_log(f, p, 10, 12))
        slow_alpha = _mean_log(f, p, 7, 9) - sides

        # The theta range ends 2 Hz below the peak of this person, so a slowed peak is not counted as theta.
        theta_top = max(4.5, peak - 2.0)
        theta_own_peak = _log_ratio(_band(f, p, 3.0, theta_top), _band(f, p, peak - 1.0, peak + 1.0))

        bend = _line_slope(f, p, 15, 35) - _line_slope(f, p, 1.5, 6)
        beta_bump = _beta_bump(f, p)

        # Alpha against theta over sliding pieces of one second.
        balance = _smooth_log(_envelope(x, fs, 8, 13), fs) - _smooth_log(_envelope(x, fs, 4, 8), fs)
        balance = np.convolve(balance, np.ones(4) / 4.0, mode="valid")
        low_tail = float(np.percentile(balance, 10))

        theta_bursts = _burst_share(x, fs, slope, offset, 4, 7)

        env_beta = _envelope(x, fs, 13, 30)
        level = float(np.mean(env_beta))
        if level > 1e-9 and len(env_beta) >= 16:
            fm, pm = _median_psd(env_beta / level - 1.0, fs)
            beta_mod = _log_ratio(_band(fm, pm, 4, 12), _band(fm, pm, 0.5, 4))

        harmonic = _harmonic_coupling(x, fs, peak)

    feats = {
        "slow_alpha_prominence": slow_alpha,  # Mean log power at 7-9 Hz above its neighbours at 4-6 and 10-12 Hz, which should help because a rhythm that has slowed but survives gathers here, while a lost rhythm leaves no bump.
        "theta_own_peak_log_ratio": theta_own_peak,  # Log of power from 3 Hz up to 2 Hz below the person's own main peak over the power around that peak, which should help because it separates added theta from a slowed alpha rhythm, which fixed bands mix up.
        "background_bend": bend,  # Slope of the log-log spectrum at 15-35 Hz minus its slope at 1.5-6 Hz, which should help because the dementias may change the slow and fast ends of the background differently, and one common slope hides that.
        "beta_bump_height": beta_bump,  # Log power at 16-24 Hz above a line between its neighbouring bands, which should help because it shows whether a true beta rhythm is preserved, apart from background slope and broad muscle noise.
        "alpha_theta_low_tail": low_tail,  # Tenth percentile over one-second pieces of the log ratio of alpha to theta size, which should help because short lapses into theta reveal an unstable rhythm even when the average still looks healthy.
        "theta_burst_share": theta_bursts,  # Share of time in which 4-7 Hz power exceeds three times the level predicted by the background, which should help because it tells repeated theta bursts from a steady small rise in slow activity.
        "beta_modulation_log_ratio": beta_mod,  # Log of fast (4-12 Hz) over slow (0.5-4 Hz) variation of the beta envelope, which should help because the way slower rhythms pace beta activity is reported to change in Alzheimer's disease.
        "rhythm_harmonic_coupling": harmonic,  # Phase coupling from 0 to 1 between the main rhythm and its double frequency, which should help because an intact rhythm has a steady, non-sinusoidal wave shape that may fade when the circuits degenerate.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in feats.items()}
