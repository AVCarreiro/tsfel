import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _band_filter(x, fs, low, high, order=2):
    nyq = 0.5 * fs
    high = min(high, 0.95 * nyq)
    if low is None:
        sos = sps.butter(order, high / nyq, btype="low", output="sos")
    else:
        low = min(low, 0.5 * high)
        sos = sps.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    pad = min(int(fs), len(x) - 1)
    return sps.sosfiltfilt(sos, x, padlen=pad)


def _power(freqs, spec, low, high):
    mask = (freqs >= low) & (freqs < high)
    return float(np.sum(spec[mask])) if np.any(mask) else 0.0


def _log_ratio(a, b, eps=1e-12):
    return float(np.log((a + eps) / (b + eps)))


def round_1(signal, fs):
    names = ["slow_vs_fast_tremor", "tremor_pace", "tremor_peak_purity",
             "tremor_second_harmonic", "tremor_waxing_waning",
             "calm_vs_moving_tremor", "calm_tremor_size",
             "movement_abruptness"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    if len(x) < 2 * fs or np.ptp(x) < 1e-9:
        out = {name: 0.0 for name in names}
        out["calm_tremor_size"] = float(np.log(1e-6))
        return out
    x = x - np.median(x)

    # Slow voluntary movement and tremor are separated by their pace
    slow = _band_filter(x, fs, None, 3.0)
    tremor = _band_filter(x, fs, 3.5, 12.0)

    # Averaged spectrum with four-second pieces
    nper = min(len(x), int(4 * fs))
    nfft = max(nper, int(10 * fs))
    freqs, spec = sps.welch(x, fs, nperseg=nper, noverlap=nper // 2,
                            nfft=nfft, detrend="linear")

    # Strongest tremor rhythm; the weight f offsets the falling background
    mask = (freqs >= 3.5) & (freqs <= 12.0)
    band_f, band_p = freqs[mask], spec[mask]
    peak = float(band_f[int(np.argmax(band_p * band_f))])
    near_peak = _power(freqs, spec, peak - 0.6, peak + 0.6)
    near_double = _power(freqs, spec, 2 * peak - 0.6, 2 * peak + 0.6)
    whole_band = _power(freqs, spec, 2.9, 12.6)

    # Local strength of the tremor and of the voluntary movement
    half_sec = max(3, int(0.5 * fs))
    one_sec = max(3, int(fs))
    strength = np.sqrt(np.maximum(
        ndimage.uniform_filter1d(tremor ** 2, half_sec, mode="nearest"), 0.0))
    local_mean = ndimage.uniform_filter1d(slow, one_sec, mode="nearest")
    local_sq = ndimage.uniform_filter1d(slow ** 2, one_sec, mode="nearest")
    movement = np.maximum(local_sq - local_mean ** 2, 0.0)

    # Calmest and most active thirds of the same window
    ranked = np.argsort(movement)
    third = max(1, len(x) // 3)
    calm = float(np.sqrt(np.mean(strength[ranked[:third]] ** 2)))
    active = float(np.sqrt(np.mean(strength[ranked[-third:]] ** 2)))

    slow_change = np.abs(np.gradient(slow)) * fs
    slow_range = float(np.percentile(slow, 95) - np.percentile(slow, 5))

    out = {
        "slow_vs_fast_tremor": _log_ratio(_power(freqs, spec, 3.5, 6.5),
                                          _power(freqs, spec, 6.5, 12.0)),  # Log balance of 3.5-6.5 Hz against 6.5-12 Hz power, which should help because parkinsonian tremor is usually slower than essential or normal tremor.
        "tremor_pace": peak,  # Frequency in Hz of the strongest rhythm in the tremor range, which should help because the typical tremor pace differs between the disorders.
        "tremor_peak_purity": float(near_peak / (whole_band + 1e-12)),  # Share of tremor-range power close to the strongest rhythm, which should help because a real tremor forms a narrow peak while healthy movement is spread out.
        "tremor_second_harmonic": _log_ratio(near_double, near_peak),  # Log power at twice the tremor pace relative to the pace itself, which should help because the shape of the shaking cycle differs between parkinsonian and essential tremor.
        "tremor_waxing_waning": float(np.std(strength) / (np.mean(strength) + 1e-9)),  # Relative variation of tremor strength over the window, which should help because a sustained tremor is steadier than short bursts caused by voluntary movement.
        "calm_vs_moving_tremor": _log_ratio(calm, active, 1e-6),  # Log tremor strength in the calmest third relative to the most active third, which should help because parkinsonian tremor tends to appear at rest and essential tremor during action.
        "calm_tremor_size": float(np.log(calm + 1e-6)),  # Log size of the shaking during the calmest third of the window, which should help because healthy wrists are nearly still when they are not moving.
        "movement_abruptness": float(np.log1p(np.percentile(slow_change, 95) / (slow_range + 1e-6))),  # Fastest change of the slow movement relative to its range, which should help because slowed parkinsonian movements change less briskly for their size.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


def _tremor_peak(freqs, spec):
    # Same choice of the strongest tremor rhythm as in round 1
    mask = (freqs >= 3.5) & (freqs <= 12.0)
    if not np.any(mask):
        return 5.0
    return float(freqs[mask][int(np.argmax(spec[mask] * freqs[mask]))])


def _background_fit(freqs, spec, peak, top):
    # Straight line through the log-log spectrum, leaving out the tremor peaks
    keep = (freqs >= 1.5) & (freqs <= top)
    for centre in (0.5 * peak, peak, 2.0 * peak):
        keep &= np.abs(freqs - centre) > 0.6
    if np.sum(keep) < 5:
        return 0.0, np.zeros(len(freqs))
    floor = 1e-9 * float(np.max(spec)) + 1e-15
    log_f = np.log(np.maximum(freqs, 0.05))
    log_p = np.log(spec + floor)
    slope, offset = np.polyfit(log_f[keep], log_p[keep], 1)
    return float(slope), log_p - (slope * log_f + offset)


def _height_near(freqs, excess, centre, half_width=0.4):
    mask = np.abs(freqs - centre) <= half_width
    return float(np.max(excess[mask])) if np.any(mask) else 0.0


def _cycle_jitter(x, fs, peak):
    # Typical change of pace between neighbouring tremor cycles
    nyq = 0.5 * fs
    low = max(peak - 2.0, 1.5)
    high = min(peak + 2.0, 0.95 * nyq)
    if high <= low:
        return 0.0
    sos = sps.butter(2, [low / nyq, high / nyq], btype="band", output="sos")
    y = sps.sosfiltfilt(sos, x, padlen=min(int(fs), len(x) - 1))
    idx = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if len(idx) < 5:
        return 0.0
    times = (idx + y[idx] / (y[idx] - y[idx + 1])) / fs
    pace = 1.0 / np.maximum(np.diff(times), 1.0 / fs)
    return float(np.median(np.abs(np.diff(pace))) / (np.median(pace) + 1e-9))


def round_2(signal, fs):
    names = ["tremor_cycle_jitter", "tremor_peak_height", "half_pace_height",
             "background_slope", "tremor_vs_movement_size",
             "tremor_movement_coupling", "tremor_growth",
             "movement_hesitations"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    if len(x) < 2 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}
    x = x - np.median(x)

    slow = _band_filter(x, fs, None, 3.0)
    tremor = _band_filter(x, fs, 3.5, 12.0)

    nper = min(len(x), int(4 * fs))
    nfft = max(nper, int(10 * fs))
    freqs, spec = sps.welch(x, fs, nperseg=nper, noverlap=nper // 2,
                            nfft=nfft, detrend="linear")
    peak = _tremor_peak(freqs, spec)
    slope, excess = _background_fit(freqs, spec, peak, min(20.0, 0.45 * fs))

    # Local size of the shaking and of the voluntary movement
    one_sec = max(3, int(fs))
    shake = np.sqrt(np.maximum(
        ndimage.uniform_filter1d(tremor ** 2, one_sec, mode="nearest"), 0.0))
    local_mean = ndimage.uniform_filter1d(slow, one_sec, mode="nearest")
    local_sq = ndimage.uniform_filter1d(slow ** 2, one_sec, mode="nearest")
    move = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))

    # Do shaking and movement rise and fall together?
    log_shake = np.log(shake + 0.01 * np.mean(shake) + 1e-9)
    log_move = np.log(move + 0.01 * np.mean(move) + 1e-9)
    a = log_shake - np.mean(log_shake)
    b = log_move - np.mean(log_move)
    norm = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
    coupling = float(np.sum(a * b) / norm) if norm > 1e-9 else 0.0

    # Shaking at the end of the window against its start
    third = max(1, len(x) // 3)
    early = float(np.sqrt(np.mean(tremor[:third] ** 2)))
    late = float(np.sqrt(np.mean(tremor[-third:] ** 2)))

    # Separate pushes inside the slow movement
    slow_range = float(np.percentile(slow, 95) - np.percentile(slow, 5))
    if slow_range > 1e-9:
        pushes, _ = sps.find_peaks(slow, prominence=0.1 * slow_range)
        push_rate = len(pushes) * fs / len(x)
    else:
        push_rate = 0.0

    out = {
        "tremor_cycle_jitter": _cycle_jitter(x, fs, peak),  # Typical relative change of pace from one tremor cycle to the next, which should help because the steadiness of the rhythm is known to differ between parkinsonian and essential tremor and is poor without real tremor.
        "tremor_peak_height": _height_near(freqs, excess, peak),  # Log height of the tremor peak above the smooth background of the spectrum, which should help because healthy wrists have hardly any peak once the background is removed.
        "half_pace_height": _height_near(freqs, excess, 0.5 * peak),  # Log height above the background at half the tremor pace, which should help because the size of three axes can double the pace of a shake and this shows whether the true tremor is slower.
        "background_slope": slope,  # Steepness of the spectrum from 1.5 to 20 Hz without the tremor peaks, which should help because slowed and stiff parkinsonian movement may lose fast components compared with healthy movement.
        "tremor_vs_movement_size": _log_ratio(float(np.median(shake)), float(np.median(move)), 1e-6),  # Log size of the shaking relative to the voluntary movement at a typical moment, which should help because it shows how much tremor dominates regardless of how large the person moves.
        "tremor_movement_coupling": coupling,  # Correlation over time between the size of the shaking and of the voluntary movement, which should help because action tremor grows with movement while parkinsonian rest tremor often fades during it.
        "tremor_growth": _log_ratio(late, early, 1e-6),  # Log tremor size in the last third relative to the first third, which should help because parkinsonian tremor can re-emerge some seconds after a posture is taken while essential tremor starts at once.
        "movement_hesitations": float(push_rate),  # Number of separate pushes per second within the slow movement, which should help because parkinsonian movements are often broken into several small steps instead of one smooth stroke.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
