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


def _safe_corr(a, b):
    if len(a) < 5 or len(a) != len(b):
        return 0.0
    a = a - np.mean(a)
    b = b - np.mean(b)
    norm = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
    return float(np.sum(a * b) / norm) if norm > 1e-12 else 0.0


def _frame_rhythm(x, fs):
    # Strongest tremor pace and its share of the power in two-second pieces
    size = min(len(x), int(2 * fs))
    hop = max(1, int(0.5 * fs))
    starts = np.arange(0, len(x) - size + 1, hop)
    frames = np.stack([x[s:s + size] for s in starts])
    frames = sps.detrend(frames, axis=1) * np.hanning(size)
    nfft = max(size, int(10 * fs))
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    spec = np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2
    band = (freqs >= 3.5) & (freqs <= 12.0)
    wide = (freqs >= 2.75) & (freqs <= 12.75)
    if not np.any(band):
        return np.full(len(starts), 5.0), np.zeros(len(starts))
    pace = freqs[band][np.argmax(spec[:, band] * freqs[band], axis=1)]
    near = np.abs(freqs[None, :] - pace[:, None]) <= 0.75
    share = np.sum(spec * near, axis=1) / (np.sum(spec[:, wide], axis=1) + 1e-12)
    return pace, share


def _cycle_sizes_and_paces(x, fs, peak):
    # Size and pace of every single tremor cycle around the main rhythm
    y = _band_filter(x, fs, max(peak - 2.0, 1.5), peak + 2.0)
    idx = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if len(idx) < 7:
        return np.zeros(0), np.zeros(0)
    times = (idx + y[idx] / (y[idx] - y[idx + 1])) / fs
    paces = 1.0 / np.maximum(np.diff(times), 1.0 / fs)
    sizes = np.array([np.ptp(y[a:b + 1]) for a, b in zip(idx[:-1], idx[1:])])
    return sizes, paces


def _similarity_at(y, lag):
    # Best similarity of the signal with itself close to the given delay
    first = max(1, int(np.floor(0.92 * lag)))
    last = min(len(y) // 2, int(np.ceil(1.08 * lag)))
    values = [_safe_corr(y[:-k], y[k:]) for k in range(first, last + 1)]
    return float(max(values)) if values else 0.0


def round_3(signal, fs):
    names = ["rhythmic_time_share", "tremor_pace_wander",
             "every_second_cycle", "cycle_rise_fall_asymmetry",
             "cycle_size_pace_link", "calm_slow_vs_fast_tremor",
             "still_time_share", "movement_fading"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    if len(x) < 2 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}
    x = x - np.median(x)

    nper = min(len(x), int(4 * fs))
    nfft = max(nper, int(10 * fs))
    freqs, spec = sps.welch(x, fs, nperseg=nper, noverlap=nper // 2,
                            nfft=nfft, detrend="linear")
    peak = _tremor_peak(freqs, spec)

    # Rhythm followed through the window
    paces, shares = _frame_rhythm(x, fs)
    middle_pace = float(np.median(paces))
    wander = float(np.mean(np.abs(paces - middle_pace)) / (middle_pace + 1e-9))

    # Shape of the shake, with its half-pace part and its harmonics kept
    shape = _band_filter(x, fs, 1.7, 20.0)
    lag = fs / max(peak, 1.0)
    alternation = _similarity_at(shape, 2.0 * lag) - _similarity_at(shape, lag)
    change = np.diff(_band_filter(x, fs, 3.0, 20.0))
    change = change - np.mean(change)
    spread = float(np.sqrt(np.mean(change ** 2)))
    asymmetry = float(np.mean((change / spread) ** 3)) if spread > 1e-12 else 0.0

    sizes, cycle_paces = _cycle_sizes_and_paces(x, fs, peak)
    link = _safe_corr(np.log(sizes + 1e-9), np.log(cycle_paces + 1e-9))

    # Voluntary movement at each moment
    slow = _band_filter(x, fs, None, 3.0)
    one_sec = max(3, int(fs))
    local_mean = ndimage.uniform_filter1d(slow, one_sec, mode="nearest")
    local_sq = ndimage.uniform_filter1d(slow ** 2, one_sec, mode="nearest")
    move = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))
    strong_move = float(np.percentile(move, 95))
    still = float(np.mean(move < 0.2 * strong_move)) if strong_move > 1e-9 else 0.0

    # Tremor balance in the calmest third only
    calm = np.argsort(move)[:max(1, len(x) // 3)]
    slow_tremor = _band_filter(x, fs, 3.5, 6.5)
    fast_tremor = _band_filter(x, fs, 6.5, 12.0)
    calm_balance = _log_ratio(float(np.mean(slow_tremor[calm] ** 2)),
                              float(np.mean(fast_tremor[calm] ** 2)))

    # Do the successive pushes become smaller?
    fading = 0.0
    slow_range = float(np.percentile(slow, 95) - np.percentile(slow, 5))
    if slow_range > 1e-9:
        pushes, info = sps.find_peaks(slow, prominence=0.05 * slow_range)
        if len(pushes) >= 4:
            when = pushes / float(len(x))
            when = when - np.mean(when)
            height = np.log(info["prominences"] + 1e-9)
            fading = float(np.sum(when * (height - np.mean(height)))
                           / (np.sum(when ** 2) + 0.02))

    out = {
        "rhythmic_time_share": float(np.mean(shares > 0.5)),  # Share of two-second pieces in which one narrow rhythm holds most of the tremor-range power, which should help because true tremor persists while healthy wrists are rhythmic only by chance.
        "tremor_pace_wander": wander,  # Relative drift of the strongest tremor pace between pieces of the window, which should help because a parkinsonian or essential tremor keeps its pace while irregular shaking and healthy movement jump between paces.
        "every_second_cycle": float(alternation),  # Similarity of the shake after two cycles minus that after one cycle, which should help because it reveals alternating cycles where the size of three axes has doubled the pace of a slower parkinsonian tremor.
        "cycle_rise_fall_asymmetry": asymmetry,  # Skewness of the changes from sample to sample in the shaking, showing whether it rises faster than it falls, which should help because the shape of the shaking cycle differs between tremor disorders and jerky movements.
        "cycle_size_pace_link": link,  # Correlation between the size and the pace of single tremor cycles, which should help because the way pace shifts as the shaking grows may differ between the mechanisms of parkinsonian and other tremors.
        "calm_slow_vs_fast_tremor": calm_balance,  # Log balance of 3.5-6.5 Hz against 6.5-12 Hz shaking in the calmest third, which should help because slow shaking at rest points to Parkinson's disease while faster shaking suits essential or normal tremor.
        "still_time_share": still,  # Share of time in which the slow movement is below a fifth of its own strong level, which should help because people with Parkinson's disease may start late, pause longer or move less continuously.
        "movement_fading": fading,  # Trend of the log size of successive slow pushes over the window, negative when they shrink, which should help because repeated movements typically become smaller in Parkinson's disease.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
