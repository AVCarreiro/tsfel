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


# Second look at round 1:
# - The size of three axes is always positive, so a swing to and fro can show up at twice its
#   real pace. "tremor_pace" and "tremor_second_harmonic" are therefore ambiguous, and
#   a check at half the pace is missing.
# - "calm_vs_moving_tremor" always compares two thirds, even if the movement hardly changes.
#   A correlation over the whole window is a steadier version of this good idea.
# - Missing so far: how steady the pace is, how regular the calm shaking is, how tremor
#   develops over the window, faster jitter, and hesitations in the slow movement.


def _local_rms(x, size):
    size = max(3, int(size))
    mean_sq = ndimage.uniform_filter1d(x ** 2, size, mode="nearest")
    return np.sqrt(np.maximum(mean_sq, 0.0))


def _mean_density(freqs, spec, center, inner, outer):
    dist = np.abs(freqs - center)
    mask = (dist >= inner) & (dist < outer) & (freqs > 0.3)
    return float(np.mean(spec[mask])) if np.any(mask) else 0.0


def _rhythm_strength(piece, fs):
    piece = piece - np.mean(piece)
    n = len(piece)
    first = max(2, int(fs / 12.5))
    last = min(int(fs / 3.0), n // 2)
    if last - first < 3:
        return 0.0
    values = []
    for lag in range(first, last + 1):
        a, b = piece[:-lag], piece[lag:]
        scale = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
        values.append(float(np.sum(a * b) / scale) if scale > 1e-18 else 0.0)
    values = np.array(values)
    peaks, _ = sps.find_peaks(values)
    return float(max(0.0, np.max(values[peaks]))) if len(peaks) else 0.0


def _pace_wander(x, fs, peak):
    # Shift the tremor rhythm to 0 Hz and keep only what is close to it
    t = np.arange(len(x)) / fs
    real = _band_filter(x * np.cos(2 * np.pi * peak * t), fs, None, 1.5)
    imag = _band_filter(-x * np.sin(2 * np.pi * peak * t), fs, None, 1.5)
    z = real + 1j * imag
    step = z[1:] * np.conj(z[:-1])
    offset = np.angle(step) * fs / (2 * np.pi)
    weight = np.abs(step)
    edge = int(0.25 * fs)
    offset, weight = offset[edge:-edge], weight[edge:-edge]
    total = float(np.sum(weight))
    if total < 1e-18:
        return 0.0
    center = np.sum(weight * offset) / total
    return float(np.sqrt(np.sum(weight * (offset - center) ** 2) / total))


def round_2(signal, fs):
    names = ["tremor_pace_wander", "calm_rhythm_regularity", "half_pace_peak",
             "tremor_vs_fine_jitter", "tremor_led_time",
             "tremor_follows_movement", "tremor_late_vs_early",
             "movement_hesitations"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    if len(x) < 2 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}
    x = x - np.median(x)
    n = len(x)

    slow = _band_filter(x, fs, None, 3.0)
    tremor = _band_filter(x, fs, 3.5, 12.0)
    shaking = _band_filter(x, fs, 2.5, 25.0)

    # Strongest tremor rhythm, found in the same way as in round 1
    nper = min(n, int(4 * fs))
    freqs, spec = sps.welch(x, fs, nperseg=nper, noverlap=nper // 2,
                            nfft=max(nper, int(10 * fs)), detrend="linear")
    mask = (freqs >= 3.5) & (freqs <= 12.0)
    peak = float(freqs[mask][int(np.argmax(spec[mask] * freqs[mask]))])

    # Peak at half the pace, compared with the spectrum just beside it
    at_half = _mean_density(freqs, spec, 0.5 * peak, 0.0, 0.4)
    beside_half = _mean_density(freqs, spec, 0.5 * peak, 0.6, 1.2)

    # Local size of the tremor and of the slow movement
    one_sec = max(3, int(fs))
    tremor_size = _local_rms(tremor, one_sec)
    local_mean = ndimage.uniform_filter1d(slow, one_sec, mode="nearest")
    local_sq = ndimage.uniform_filter1d(slow ** 2, one_sec, mode="nearest")
    move_size = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))

    # Do tremor and slow movement grow and shrink together?
    log_tremor = np.log(tremor_size + 0.01 * np.mean(tremor_size) + 1e-9)
    log_move = np.log(move_size + 0.01 * np.mean(move_size) + 1e-9)
    log_tremor = log_tremor - np.mean(log_tremor)
    log_move = log_move - np.mean(log_move)
    scale = float(np.sqrt(np.sum(log_tremor ** 2) * np.sum(log_move ** 2)))
    together = float(np.sum(log_tremor * log_move) / scale) if scale > 1e-9 else 0.0

    # Calmest connected three seconds
    size = min(n, int(3 * fs))
    total = np.concatenate(([0.0], np.cumsum(move_size ** 2)))
    start = int(np.argmin(total[size:] - total[:-size]))
    calm_piece = shaking[start:start + size]

    # First and last third of the window
    third = max(1, n // 3)
    early = float(np.mean(tremor[:third] ** 2))
    late = float(np.mean(tremor[-third:] ** 2))

    # Separate speed-ups of the slow movement
    slow_range = float(np.percentile(slow, 95) - np.percentile(slow, 5))
    bumps, _ = sps.find_peaks(slow, prominence=0.1 * slow_range + 1e-9)

    out = {
        "tremor_pace_wander": _pace_wander(x, fs, peak),  # Spread in Hz of the moment-to-moment tremor pace around its average, which should help because a disease tremor keeps a steady pace while healthy shaking drifts.
        "calm_rhythm_regularity": _rhythm_strength(calm_piece, fs),  # How well the shaking repeats itself from cycle to cycle in the calmest three seconds, which should help because a regular rhythm at rest is typical of Parkinson's disease at any tremor size.
        "half_pace_peak": _log_ratio(at_half, beside_half),  # Log height of the spectrum at half the tremor pace against its neighbours, which should help because it reveals when the size of the axes has doubled the real tremor pace.
        "tremor_vs_fine_jitter": _log_ratio(_power(freqs, spec, 3.5, 12.0),
                                            _power(freqs, spec, 12.5, 25.0)),  # Log power of the tremor range against faster jitter at 12.5-25 Hz, which should help because real tremor rises far above the fine muscle and sensor jitter seen in healthy wrists.
        "tremor_led_time": float(np.mean(tremor_size > move_size)),  # Share of time in which the tremor is larger than the slow movement around it, which should help because lasting tremor dominates much of the window only in people with a tremor disorder.
        "tremor_follows_movement": together,  # Correlation between the local sizes of tremor and slow movement, which should help because action tremor grows with movement while parkinsonian rest tremor often fades with it.
        "tremor_late_vs_early": _log_ratio(late, early),  # Log tremor power in the last third against the first third, which should help because parkinsonian tremor often returns some seconds after the arm has settled while essential tremor starts at once.
        "movement_hesitations": float(len(bumps) * fs / n),  # Number of separate speed-ups of the slow movement per second, which should help because parkinsonian movements are often broken into small hesitant pieces instead of one smooth sweep.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}


# Second look at rounds 1 and 2:
# - "tremor_pace" can still sit at the doubled pace; "half_pace_peak" only warns about it.
#   Here the pace is searched with its double included, which gives a corrected pace.
# - "slow_vs_fast_tremor" mixes calm and moving parts, so voluntary movement leaks into it.
#   The same balance in the calmest seconds only should be cleaner.
# - "tremor_waxing_waning" and "tremor_late_vs_early" are weak when a single movement dominates.
#   Comparing each shaking cycle with the next one is less sensitive to that.
# - Missing so far: pace change between calm and movement, cycle shape, calm time and
#   fading of the movement itself.


def _corrected_pace(freqs, spec, low, high):
    # Height of the log spectrum above its smooth background
    log_spec = np.log(spec + 1e-6 * np.max(spec) + 1e-15)
    width = max(3, int(round(4.0 / max(freqs[1] - freqs[0], 1e-9))))
    height = log_spec - ndimage.median_filter(log_spec, size=width, mode="nearest")
    height = ndimage.uniform_filter1d(height, 3, mode="nearest")
    paces = freqs[(freqs >= low) & (freqs <= high)]
    if len(paces) == 0:
        return 0.0
    at_pace = np.interp(paces, freqs, height)
    at_double = np.maximum(np.interp(2.0 * paces, freqs, height), 0.0)
    return float(paces[int(np.argmax(at_pace + 0.6 * at_double))])


def _longest_steady_run(peaks, fs, tolerance):
    if len(peaks) < 3:
        return 0.0
    gaps = np.diff(peaks) / fs
    steady = np.abs(np.diff(np.log(gaps))) < np.log(1.0 + tolerance)
    best, current = 0.0, 0.0
    for i in range(len(steady)):
        if steady[i]:
            current = current + gaps[i + 1] if current > 0 else gaps[i] + gaps[i + 1]
            best = max(best, current)
        else:
            current = 0.0
    return float(best)


def _part_pace(x, dx, idx, fs):
    size = float(np.sum(x[idx] ** 2))
    if size < 1e-15:
        return 0.0
    return float(np.sqrt(np.sum(dx[idx] ** 2) / size) * fs / (2 * np.pi))


def round_3(signal, fs):
    names = ["corrected_tremor_pace", "calm_slow_vs_fast_tremor",
             "longest_steady_tremor", "cycle_size_change",
             "pace_calm_vs_moving", "shaking_cycle_shape",
             "calm_time_share", "movement_fading"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    if len(x) < 2 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}
    x = x - np.median(x)
    n = len(x)

    slow = _band_filter(x, fs, None, 3.0)
    tremor = _band_filter(x, fs, 3.5, 12.0)
    shaking = _band_filter(x, fs, 2.5, 25.0)

    nper = min(n, int(4 * fs))
    nfft = max(nper, int(10 * fs))
    freqs, spec = sps.welch(x, fs, nperseg=nper, noverlap=nper // 2,
                            nfft=nfft, detrend="linear")

    # Local size of the slow movement
    one_sec = max(3, int(fs))
    local_mean = ndimage.uniform_filter1d(slow, one_sec, mode="nearest")
    local_sq = ndimage.uniform_filter1d(slow ** 2, one_sec, mode="nearest")
    move_size = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))

    # Spectrum of the calmest connected three seconds
    size = min(n, int(3 * fs))
    total = np.concatenate(([0.0], np.cumsum(move_size ** 2)))
    start = int(np.argmin(total[size:] - total[:-size]))
    calm_f, calm_p = sps.periodogram(x[start:start + size], fs, window="hann",
                                     nfft=max(size, nfft), detrend="linear")

    # Single tremor cycles
    peaks, _ = sps.find_peaks(tremor, height=0.0)
    if len(peaks) >= 3:
        floor = 0.05 * float(np.sqrt(np.mean(tremor ** 2))) + 1e-9
        cycle_change = float(np.median(np.abs(np.diff(np.log(tremor[peaks] + floor)))))
    else:
        cycle_change = 0.0

    # Average tremor pace in the calmest and most active thirds
    third = max(1, n // 3)
    ranked = np.argsort(move_size)
    tremor_step = np.gradient(tremor)
    calm_pace = _part_pace(tremor, tremor_step, ranked[:third], fs)
    moving_pace = _part_pace(tremor, tremor_step, ranked[-third:], fs)

    # Height of the upward and depth of the downward side of the shaking
    up = max(float(np.percentile(shaking, 95)), 0.0)
    down = max(float(-np.percentile(shaking, 5)), 0.0)

    # Size of the slow movement early and late
    early = float(np.mean(move_size[:third] ** 2))
    late = float(np.mean(move_size[-third:] ** 2))

    out = {
        "corrected_tremor_pace": _corrected_pace(freqs, spec, 3.5, 8.0),  # Pace in Hz whose peak together with the peak at its double stands out most, which should help because it undoes the pace doubling of the axis size and shows the slower parkinsonian pace.
        "calm_slow_vs_fast_tremor": _log_ratio(_power(calm_f, calm_p, 3.5, 7.0),
                                               _power(calm_f, calm_p, 7.0, 12.0)),  # Log balance of 3.5-7 Hz against 7-12 Hz power in the calmest three seconds, which should help because slow shaking at rest points to Parkinson's disease while normal tremor is faster.
        "longest_steady_tremor": _longest_steady_run(peaks, fs, 0.2),  # Longest time in seconds in which each tremor cycle lasts nearly as long as the one before, which should help because disease tremor holds its rhythm for many cycles and healthy shaking does not.
        "cycle_size_change": cycle_change,  # Typical relative change in height from one tremor cycle to the next, which should help because true tremor cycles resemble their neighbours while random shaking jumps in size.
        "pace_calm_vs_moving": _log_ratio(calm_pace, moving_pace, 1e-3),  # Log tremor pace in the calmest third against the most active third, which should help because rest tremor and action tremor can run at different paces in Parkinson's disease.
        "shaking_cycle_shape": _log_ratio(up, down, 1e-6),  # Log size of the upward peaks of the shaking against its downward dips, which should help because lopsided cycles separate jerky or strong shaking from smooth small tremor.
        "calm_time_share": float(np.mean(move_size < 0.25 * np.percentile(move_size, 95))),  # Share of time in which the slow movement is below a quarter of its own strong level, which should help because slowed movements take longer and leave fewer clearly calm moments.
        "movement_fading": _log_ratio(late, early, 1e-9),  # Log size of the slow movement in the last third against the first third, which should help because parkinsonian movements tend to shrink during an exercise.
    }
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in out.items()}
