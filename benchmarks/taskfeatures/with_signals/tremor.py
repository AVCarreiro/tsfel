import math
import numpy as np
from scipy import signal as sps


_EPS = 1e-12


def _finite(value, default=0.0):
    value = float(value)
    return value if math.isfinite(value) else float(default)


def _median_psd(x, fs):
    # Median over 2 s pieces, so that a blink or a muscle burst spoils few of them.
    n = min(len(x), int(round(2 * fs)))
    freqs, _, pieces = sps.spectrogram(
        x, fs=fs, window="hann", nperseg=n, noverlap=n // 2,
        detrend="linear", scaling="density", mode="psd")
    return freqs, np.median(pieces, axis=1) + _EPS


def _line(u, v):
    du = u - np.mean(u)
    slope = np.sum(du * (v - np.mean(v))) / (np.sum(du ** 2) + _EPS)
    return slope, np.mean(v) - slope * np.mean(u)


def _background(freqs, psd):
    # Straight line in log-log axes, fitted without the theta/alpha range and without peaks.
    keep = (freqs >= 2) & (freqs <= 45) & ((freqs < 4.5) | (freqs > 14))
    u = np.log10(freqs[keep])
    v = np.log10(psd[keep])
    if len(u) < 4:
        return 0.0, float(np.mean(np.log10(psd)))
    slope, offset = _line(u, v)
    rest = v - (slope * u + offset)
    low = rest <= np.percentile(rest, 75)
    if np.sum(low) >= 4:
        slope, offset = _line(u[low], v[low])
    return slope, offset


def _band_power(freqs, psd, lo, hi):
    band = (freqs >= lo) & (freqs < hi)
    return float(np.sum(psd[band])) + _EPS if np.any(band) else _EPS


def _analytic(x, fs, lo, hi):
    hi = min(hi, 0.46 * fs)
    if hi <= lo:
        return np.zeros(len(x), dtype=complex)
    sos = sps.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    z = sps.hilbert(sps.sosfiltfilt(sos, x))
    edge = int(0.2 * fs)
    return z[edge:-edge] if len(z) > 4 * edge > 0 else z


def _bursts(envelope, fs, factor, shortest):
    # Lengths in seconds of the runs where the envelope exceeds factor times its median.
    level = factor * np.median(envelope)
    if level < 1e-9:
        return np.zeros(0)
    over = np.concatenate(([0], (envelope > level).astype(int), [0]))
    steps = np.diff(over)
    lengths = (np.where(steps == -1)[0] - np.where(steps == 1)[0]) / fs
    return lengths[lengths >= shortest]


def round_1(signal, fs):
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    shortest = int(2 * fs)
    if len(x) == 0:
        x = np.zeros(shortest)
    if len(x) < shortest:
        x = np.pad(x, (0, shortest - len(x)), mode="edge")
    x = x - np.median(x)

    freqs, psd = _median_psd(x, fs)
    slope, offset = _background(freqs, psd)
    excess = np.log10(psd) - (slope * np.log10(np.maximum(freqs, 0.5)) + offset)

    slow = (freqs >= 4) & (freqs <= 13)
    beta = (freqs >= 13) & (freqs <= 30)

    # The small constant pulls the frequency to the middle when there is no peak.
    weights = np.maximum(excess[slow], 0.0) + 0.02
    peak_freq = np.sum(freqs[slow] * weights) / np.sum(weights)

    slowing = math.log10(_band_power(freqs, psd, 4, 9)
                         / _band_power(freqs, psd, 9, 30))

    z_beta = _analytic(x, fs, 13, 30)
    beta_lengths = _bursts(np.abs(z_beta), fs, 1.5, 0.06)
    beta_length = np.mean(beta_lengths) if len(beta_lengths) else 0.0

    z_theta = _analytic(x, fs, 4, 8)
    theta_lengths = _bursts(np.abs(z_theta), fs, 1.5, 0.25)
    theta_share = np.sum(theta_lengths) * fs / len(z_theta)

    # Gamma size is capped, so that a short muscle burst does not decide the coupling.
    gamma = np.abs(_analytic(x, fs, 32, 48))
    gamma = np.minimum(gamma, 3 * np.median(gamma))
    total = np.sum(gamma)
    if total > 1e-6 and np.max(np.abs(z_beta)) > 1e-9:
        phase = np.exp(1j * np.angle(z_beta))
        phase = phase - np.mean(phase)
        coupling = np.abs(np.sum(gamma * phase)) / total
    else:
        coupling = 0.0

    return {
        "slowing_ratio": _finite(slowing),  # Log ratio of 4-9 Hz to 9-30 Hz power in the typical piece, which should rise because Parkinson's disease slows the EEG.
        "slow_rhythm_freq": _finite(peak_freq, 8.5),  # Centre frequency in Hz of the 4-13 Hz power that stands above the background, which should be lower in Parkinson's disease as alpha slows towards theta.
        "slow_rhythm_height": _finite(np.max(excess[slow]) if np.any(slow) else 0.0),  # Height in log units of the strongest 4-13 Hz peak above the background, which shows how clear the main resting rhythm is whatever the size of the signal.
        "background_slope": _finite(slope),  # Slope of the background spectrum in log-log axes without the rhythm peaks, which is often steeper in Parkinson's disease and is flattened by muscle activity.
        "beta_excess": _finite(np.mean(excess[beta]) if np.any(beta) else 0.0),  # Mean height in log units of 13-30 Hz power above the background, which separates true beta rhythm, altered in Parkinson's disease, from the general level.
        "beta_gamma_coupling": _finite(coupling),  # Strength from 0 to 1 with which 32-48 Hz size follows the phase of the beta wave, which should be higher in Parkinson's disease because its beta waves are sharper and more synchronous.
        "beta_burst_length": _finite(beta_length),  # Mean length in seconds of the beta bursts above 1.5 times the median envelope, which should help because beta bursts tend to last longer in Parkinson's disease.
        "theta_burst_share": _finite(theta_share),  # Share of the time spent in theta bursts of at least a quarter second, which tells intermittent slow rhythms from a steady slow background.
    }


def _prepare(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    shortest = int(2 * fs)
    if len(x) == 0:
        x = np.zeros(shortest)
    if len(x) < shortest:
        x = np.pad(x, (0, shortest - len(x)), mode="edge")
    return x - np.median(x)


def _robust_size(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def _blinks(x, fs):
    # Number of blink-like waves per minute, and the size of the largest against the fast activity.
    sos = sps.butter(2, [0.5, 5.0], btype="bandpass", fs=fs, output="sos")
    slow = sps.sosfiltfilt(sos, x)
    slow = slow - np.median(slow)
    # Blinks point down in some channels, so the side with the larger waves is used.
    if -np.percentile(slow, 0.5) > np.percentile(slow, 99.5):
        slow = -slow
    sos = sps.butter(2, 6.0, btype="highpass", fs=fs, output="sos")
    fast_size = _robust_size(sps.sosfiltfilt(sos, x))
    size = math.log10((max(float(np.max(slow)), 0.0) + 1e-3) / (fast_size + 1e-3))
    level = max(3.5 * _robust_size(slow), 1.5 * fast_size, 1e-3)
    peaks, _ = sps.find_peaks(slow, height=level, prominence=0.7 * level,
                              distance=max(1, int(0.3 * fs)))
    return 60.0 * len(peaks) * fs / len(x), size


def _sharpness(smooth, places, sizes, step):
    # Typical height of an extreme above its neighbours, for the larger half of the waves.
    inside = (places >= step) & (places < len(smooth) - step)
    places, sizes = places[inside], sizes[inside]
    if len(places) < 4:
        return 0.0
    places = places[sizes >= np.median(sizes)]
    bend = smooth[places] - 0.5 * (smooth[places - step] + smooth[places + step])
    return max(float(np.median(bend)), 0.0)


def _beta_asymmetry(x, fs):
    sos = sps.butter(3, min(45.0, 0.45 * fs), btype="lowpass", fs=fs, output="sos")
    smooth = sps.sosfiltfilt(sos, x)
    sos = sps.butter(3, [13.0, 30.0], btype="bandpass", fs=fs, output="sos")
    beta = sps.sosfiltfilt(sos, x)
    if np.max(np.abs(beta)) < 1e-9:
        return 0.0
    step = max(1, int(round(0.016 * fs)))
    tops, _ = sps.find_peaks(beta)
    dips, _ = sps.find_peaks(-beta)
    top = _sharpness(smooth, tops, beta[tops], step)
    dip = _sharpness(-smooth, dips, -beta[dips], step)
    return min(abs(math.log10((top + 1e-3) / (dip + 1e-3))), 1.0)


def _frequency_spread(x, fs, slope):
    # The centre of the 4-13 Hz power is found in each 2 s piece after the background is levelled.
    n = min(len(x), int(round(2 * fs)))
    freqs, _, pieces = sps.spectrogram(
        x, fs=fs, window="hann", nperseg=n, noverlap=n // 2,
        detrend="linear", scaling="density", mode="psd")
    slow = (freqs >= 4) & (freqs <= 13)
    f = freqs[slow][:, None]
    level = (pieces[slow] + _EPS) * f ** float(np.clip(-slope, 0.0, 3.0))
    weights = (level / np.max(level, axis=0, keepdims=True)) ** 2
    centres = np.sum(f * weights, axis=0) / np.sum(weights, axis=0)
    return np.percentile(centres, 80) - np.percentile(centres, 20)


def round_2(signal, fs):
    fs = float(fs)
    x = _prepare(signal, fs)

    freqs, psd = _median_psd(x, fs)
    slope, offset = _background(freqs, psd)
    excess = np.log10(psd) - (slope * np.log10(np.maximum(freqs, 0.5)) + offset)

    theta_alpha = math.log10(_band_power(freqs, psd, 4, 8)
                             / _band_power(freqs, psd, 8, 13))
    low_high_beta = math.log10(_band_power(freqs, psd, 13, 20)
                               / _band_power(freqs, psd, 20, 30))

    tremor = (freqs >= 3.5) & (freqs <= 6.5)
    beside = ((freqs >= 2) & (freqs < 3.5)) | ((freqs > 6.5) & (freqs <= 8))
    if np.any(tremor) and np.any(beside):
        tremor_peak = np.max(excess[tremor]) - np.mean(excess[beside])
    else:
        tremor_peak = 0.0

    # The upper limit of 45 Hz keeps mains hum out of the fit.
    fast = (freqs >= 20) & (freqs <= 45)
    if np.sum(fast) >= 4:
        fast_slope, _ = _line(np.log10(freqs[fast]), np.log10(psd[fast]))
    else:
        fast_slope = 0.0

    blink_rate, blink_size = _blinks(x, fs)

    return {
        "theta_alpha_ratio": _finite(theta_alpha),  # Log ratio of 4-8 Hz to 8-13 Hz power in the typical piece, which should rise in Parkinson's disease as theta grows and alpha slows, without being disturbed by beta or muscle.
        "low_high_beta_ratio": _finite(low_high_beta),  # Log ratio of 13-20 Hz to 20-30 Hz power, which should help because Parkinson's disease and its medication change low and high beta differently.
        "rhythm_freq_spread": _finite(_frequency_spread(x, fs, slope)),  # Range in Hz over which the centre of the 4-13 Hz rhythm moves between 2 s pieces, which should be larger when the main rhythm is unstable, as in Parkinson's disease with slowing.
        "tremor_band_peak": _finite(tremor_peak),  # Height in log units of the strongest 3.5-6.5 Hz peak above the neighbouring frequencies, which can show rest tremor or a theta rhythm of Parkinson's disease.
        "fast_slope": _finite(fast_slope),  # Slope of the spectrum from 20 to 45 Hz in log-log axes, which is near zero with muscle tension and steeper with clean EEG, so it adds the fast background that the wide fit hides.
        "blink_rate": _finite(blink_rate),  # Number of large slow blink-like waves per minute, which should be lower in Parkinson's disease because low dopamine reduces spontaneous blinking.
        "blink_size": _finite(blink_size),  # Log ratio of the largest slow wave to the typical activity above 6 Hz, which shows how strong blinks are and should be lower when blinks are weak or absent.
        "beta_sharpness_asymmetry": _finite(_beta_asymmetry(x, fs)),  # Absolute log ratio of the sharpness of beta peaks to that of beta troughs, which should be higher in Parkinson's disease because its beta waves are less like a sine.
    }


def _slow_waves(x, fs):
    # Frequency in Hz and height of every single wave of the 4-13 Hz activity.
    sos = sps.butter(2, [4.0, 13.0], btype="bandpass", fs=fs, output="sos")
    y = sps.sosfiltfilt(sos, x)
    edge = int(0.2 * fs)
    if edge > 0 and len(y) > 4 * edge:
        y = y[edge:-edge]
    if np.max(np.abs(y)) < 1e-6:
        return np.zeros(0), np.zeros(0)
    up = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    if len(up) < 4:
        return np.zeros(0), np.zeros(0)
    # Interpolation gives the crossing times more finely than one sample.
    times = up + y[up] / (y[up] - y[up + 1])
    rates = fs / np.maximum(np.diff(times), 1.0)
    tops = np.maximum.reduceat(y, up)[:-1]
    dips = np.minimum.reduceat(y, up)[:-1]
    return rates, tops - dips


def _longest_regular_run(rates, heights):
    # Largest number of neighbouring waves of similar length that are not small.
    if len(rates) < 2:
        return 0.0
    large = heights >= 0.8 * np.median(heights)
    alike = np.abs(np.log(rates[1:] / rates[:-1])) < 0.22
    linked = alike & large[1:] & large[:-1]
    steps = np.diff(np.concatenate(([0], linked.astype(int), [0])))
    starts, ends = np.where(steps == 1)[0], np.where(steps == -1)[0]
    return float(np.max(ends - starts)) + 1.0 if len(starts) else 1.0


def _quiet_delta(x, fs):
    # Only the half of the 1 s pieces with the smallest slow swings is used, to avoid blinks and drifts.
    n = min(len(x), int(round(fs)))
    hop = max(1, n // 2)
    starts = np.arange(0, len(x) - n + 1, hop)
    pieces = x[starts[:, None] + np.arange(n)[None, :]]
    width = max(1, int(round(0.1 * fs)))
    smooth = _row_average(pieces, width)
    swing = np.ptp(smooth, axis=1)
    quiet = pieces[swing <= np.median(swing)]
    freqs, power = sps.periodogram(quiet, fs=fs, window="hann",
                                   detrend="linear", nfft=2 * n, axis=-1)
    typical = np.median(power, axis=0) + _EPS
    return math.log10(_band_power(freqs, typical, 2, 4)
                      / _band_power(freqs, typical, 8, 13))


def _row_average(pieces, width):
    # Moving average along each row, made with cumulative sums.
    total = np.cumsum(pieces, axis=1)
    total = np.concatenate((np.zeros((len(pieces), 1)), total), axis=1)
    return (total[:, width:] - total[:, :-width]) / width


def round_3(signal, fs):
    fs = float(fs)
    x = _prepare(signal, fs)

    freqs, psd = _median_psd(x, fs)
    slope, offset = _background(freqs, psd)
    excess = np.log10(psd) - (slope * np.log10(np.maximum(freqs, 0.5)) + offset)

    slowed = (freqs >= 5.5) & (freqs <= 8.5)
    normal = (freqs >= 9) & (freqs <= 12)
    if np.any(slowed) and np.any(normal):
        slowed_excess = np.mean(excess[slowed]) - np.mean(excess[normal])
    else:
        slowed_excess = 0.0
    alpha_split = math.log10(_band_power(freqs, psd, 8, 10)
                             / _band_power(freqs, psd, 10, 13))

    rates, heights = _slow_waves(x, fs)
    if len(rates) >= 4:
        strong = heights >= np.percentile(heights, 60)
        strong_rate = np.median(rates[strong])
        slow_share = np.mean(rates[strong] < 8.0)
    else:
        strong_rate, slow_share = 8.0, 0.5
    longest = _longest_regular_run(rates, heights)

    slow_env = np.abs(_analytic(x, fs, 4, 10))
    fast_env = np.abs(_analytic(x, fs, 20, 45))
    slow_fast = math.log10((np.median(slow_env) + 1e-3)
                           / (np.median(fast_env) + 1e-3))
    # The envelope is averaged over 0.2 s, so that only real bursts and not single waves count.
    width = max(1, int(round(0.2 * fs)))
    level = _row_average(fast_env[None, :], width)[0]
    burstiness = math.log10((np.percentile(level, 95) + 1e-3)
                            / (np.median(level) + 1e-3))

    return {
        "slowed_rhythm_excess": _finite(slowed_excess),  # Height in log units of 5.5-8.5 Hz above the background minus that of 9-12 Hz, which should be higher in Parkinson's disease because the main rhythm slides below the normal alpha range.
        "slow_fast_alpha_ratio": _finite(alpha_split),  # Log ratio of 8-10 Hz to 10-13 Hz power, which should rise in Parkinson's disease because early slowing moves power inside the alpha band before it reaches theta.
        "strong_wave_freq": _finite(strong_rate, 8.0),  # Median frequency in Hz of the largest single waves between 4 and 13 Hz, which should be lower in Parkinson's disease and follows short runs that a mean spectrum blurs.
        "strong_wave_slow_share": _finite(slow_share, 0.5),  # Share of the largest 4-13 Hz waves that are slower than 8 Hz, which should be higher in Parkinson's disease and separates occasional slow waves from a fully slowed rhythm.
        "longest_regular_run": _finite(longest),  # Largest number of neighbouring 4-13 Hz waves with similar length and sufficient height, which should be higher when slow rhythms come in long regular runs as in Parkinson's disease.
        "slow_fast_envelope_ratio": _finite(slow_fast),  # Log ratio of the typical size of 4-10 Hz activity to that of 20-45 Hz activity, which should be higher in Parkinson's disease with slowing and does not depend on the size of the signal.
        "fast_burstiness": _finite(burstiness),  # Log ratio of the high to the typical level of 20-45 Hz activity over 0.2 s, which tells muscle bursts from steady muscle tension or clean EEG and so helps to interpret the other features.
        "quiet_delta_alpha_ratio": _finite(_quiet_delta(x, fs)),  # Log ratio of 2-4 Hz to 8-13 Hz power in the 1 s pieces without large slow swings, which should rise with the slowing of Parkinson's disease without being driven by blinks.
    }
