import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _clean(x):
    x = np.asarray(x, dtype=float).ravel()
    good = np.isfinite(x)
    if not good.any():
        return np.zeros(x.size)
    if not good.all():
        idx = np.arange(x.size)
        x = np.interp(idx, idx[good], x[good])
    return x - np.median(x)


def _filter(x, fs, low, high):
    nyq = 0.5 * fs
    high = min(high, 0.9 * nyq)
    if low is None:
        sos = sps.butter(4, high / nyq, btype="lowpass", output="sos")
    else:
        low = min(low, 0.5 * high)
        sos = sps.butter(2, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return sps.sosfiltfilt(sos, x)


def _rms(x):
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def _log_ratio(a, b, eps):
    return float(np.log((a + eps) / (b + eps)))


def _scaling(x, fs, t_low, t_high):
    # slope of log RMS displacement against log time lag
    top = min(t_high * fs, x.size / 3.0)
    lags = np.unique(np.round(np.geomspace(max(1.0, t_low * fs), max(2.0, top), 10)).astype(int))
    lags = lags[(lags >= 1) & (lags < x.size)]
    if lags.size < 3:
        return 0.0
    disp = np.array([_rms(x[k:] - x[:-k]) for k in lags])
    if np.max(disp) < 1e-6:
        return 0.0
    return float(np.polyfit(np.log(lags / fs), np.log(disp + 1e-6), 1)[0])


def _swing_sizes(x, min_size):
    # distance travelled between successive turning points, ignoring tiny wiggles
    if min_size <= 0:
        return np.zeros(0)
    peaks, _ = sps.find_peaks(x, prominence=min_size)
    troughs, _ = sps.find_peaks(-x, prominence=min_size)
    turns = np.sort(np.concatenate([peaks, troughs]))
    if turns.size < 2:
        return np.zeros(0)
    return np.abs(np.diff(x[turns]))


def round_1(signal, fs):
    names = ["log_sway_speed", "short_term_scaling", "long_term_scaling",
             "fast_correction_ratio", "tremor_ratio", "log_swing_size",
             "speed_burstiness", "late_to_early_speed"]
    fs = float(fs)
    x = _clean(signal)
    if x.size < 4 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}

    smooth = _filter(x, fs, None, 8.0)
    speed = np.gradient(smooth) * fs
    eps_cm = 1e-4
    eps_speed = 1e-3

    slow = _rms(_filter(x, fs, 0.1, 0.5))
    middle = _rms(_filter(x, fs, 0.5, 2.0))
    fast = _rms(_filter(x, fs, 1.0, 3.0))
    tremor = _rms(_filter(x, fs, 3.5, 8.0))

    sway = _filter(x, fs, None, 3.0)
    swings = _swing_sizes(sway, 0.1 * float(np.std(sway)))
    swing = float(np.median(swings)) if swings.size else 0.0

    block = max(1, int(round(fs)))
    count = speed.size // block
    parts = speed[:count * block].reshape(count, block)
    local = np.sqrt(np.mean(parts ** 2, axis=1))
    active, calm = np.percentile(local, [90, 10])

    third = max(1, count // 3)
    early = float(np.median(local[:third]))
    late = float(np.median(local[-third:]))

    out = {
        "log_sway_speed": float(np.log(_rms(speed) + eps_speed)),  # Log of the typical speed of the centre of pressure in cm/s after noise removal, which rises with age because balance needs more corrective effort.
        "short_term_scaling": _scaling(smooth, fs, 0.1, 0.7),  # How steeply displacement grows with time over 0.1 to 0.7 s, which shows how persistently the body drifts before a correction and changes with age-related stiffening and slower feedback.
        "long_term_scaling": _scaling(smooth, fs, 2.0, 10.0),  # How steeply displacement grows with time over 2 to 10 s, where low values mean sway is tightly held near one point and high values mean the slow wandering often seen in younger adults.
        "fast_correction_ratio": _log_ratio(fast, slow, eps_cm),  # Log size of 1 to 3 Hz corrections relative to slow 0.1 to 0.5 Hz drift, which should be larger in older adults who make more quick ankle and hip corrections.
        "tremor_ratio": _log_ratio(tremor, middle, eps_cm),  # Log size of 3.5 to 8 Hz trembling relative to ordinary 0.5 to 2 Hz sway, which reflects muscle co-contraction and tremor that can increase with age.
        "log_swing_size": float(np.log(swing + eps_cm)),  # Log of the usual distance in cm between successive sway turning points, which shows how far the body moves before it is corrected and tends to grow when age dulls sensation.
        "speed_burstiness": _log_ratio(float(active), float(calm), eps_speed),  # Log ratio of sway speed in the most active seconds to that in the calmest seconds, which separates steady control from the occasional bursts of correction that may differ with age.
        "late_to_early_speed": _log_ratio(late, early, eps_speed),  # Log ratio of sway speed in the last third to that in the first third, which shows whether a person settles or tires during the stand and may differ in older adults.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}


def _speed_memory(v, fs, max_lag_s):
    # delay at which sway velocity stops resembling itself, and how strongly it then reverses
    v = v - np.mean(v)
    power = float(np.mean(v * v))
    top = int(min(max_lag_s * fs, v.size // 3))
    if power < 1e-10 or top < 3:
        return 0.0, 0.0
    corr = np.array([np.mean(v[k:] * v[:-k]) for k in range(1, top + 1)]) / power
    corr = np.concatenate([[1.0], corr])
    below = np.flatnonzero(corr <= 0)
    if below.size:
        k = int(below[0])
        step = corr[k - 1] - corr[k]
        delay = (k - 1 + corr[k - 1] / max(step, 1e-9)) / fs
    else:
        delay = top / fs
    return float(delay), float(max(0.0, -np.min(corr)))


def _return_pull(x, fs, centre_s, ahead_s):
    # fraction of the present offset from the local centre that is undone a moment later
    centre = ndimage.uniform_filter1d(x, max(3, int(round(centre_s * fs))), mode="nearest")
    offset = x - centre
    k = max(1, int(round(ahead_s * fs)))
    if k >= x.size - 2:
        return 0.0
    now = offset[:-k] - np.mean(offset[:-k])
    move = x[k:] - x[:-k]
    power = float(np.mean(now * now))
    if power < 1e-10:
        return 0.0
    return float(-np.mean(now * (move - np.mean(move))) / power)


def _turning_points(x, min_size):
    peaks, _ = sps.find_peaks(x, prominence=min_size)
    troughs, _ = sps.find_peaks(-x, prominence=min_size)
    return np.sort(np.concatenate([peaks, troughs])).astype(int)


def _second_levels(v, fs):
    # RMS of each successive second
    block = max(1, int(round(fs)))
    count = v.size // block
    if count < 1:
        return np.array([_rms(v)])
    parts = v[:count * block].reshape(count, block)
    return np.sqrt(np.mean(parts ** 2, axis=1))


def round_2(signal, fs):
    names = ["log_calm_speed", "log_calm_tremor_speed", "log_correction_delay",
             "velocity_rebound", "return_pull", "swing_speed_for_size",
             "swing_size_spread", "small_correction_rate"]
    fs = float(fs)
    x = _clean(signal)
    if x.size < 4 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}

    eps_speed = 1e-3
    smooth = _filter(x, fs, None, 8.0)
    speed = np.gradient(smooth) * fs
    tremor_speed = np.gradient(_filter(x, fs, 4.0, 10.0)) * fs
    calm = float(np.percentile(_second_levels(speed, fs), 15))
    calm_tremor = float(np.percentile(_second_levels(tremor_speed, fs), 25))

    sway = _filter(x, fs, None, 5.0)
    sway_speed = np.gradient(sway) * fs
    delay, rebound = _speed_memory(sway_speed, fs, 2.0)
    pull = _return_pull(sway, fs, 8.0, 1.0)

    # individual swings between turning points, with a small size limit relative to the sway
    turns = _turning_points(sway, max(1e-6, 0.1 * float(np.std(sway))))
    pace, spread = 0.0, 0.0
    if turns.size >= 2:
        size = np.abs(np.diff(sway[turns]))
        duration = np.maximum(np.diff(turns) / fs, 1.0 / fs)
        pace = float(np.median(np.log((size / duration + eps_speed) / np.sqrt(size + 1e-3))))
        if turns.size >= 5:
            low, high = np.percentile(np.log(size + 1e-3), [25, 75])
            spread = float(high - low)

    # reversals larger than a fixed 0.02 cm, so that sensor noise is not counted
    rate = _turning_points(sway, 0.02).size * fs / x.size

    out = {
        "log_calm_speed": float(np.log(calm + eps_speed)),  # Log of the sway speed in cm/s during the calmest seconds, which gives the person's baseline effort without the bursts caused by foam or closed eyes and should be higher in older adults.
        "log_calm_tremor_speed": float(np.log(calm_tremor + eps_speed)),  # Log of the 4 to 10 Hz trembling speed in cm/s during the quieter seconds, which shows constant muscle co-contraction that tends to be stronger in older adults.
        "log_correction_delay": float(np.log(delay + 0.02)),  # Log of the time in seconds until the sway velocity no longer resembles itself, which shows how long a movement continues before it is corrected and depends on age-related stiffness and feedback delay.
        "velocity_rebound": rebound,  # Strength of the velocity reversal that follows a movement on a 0 to 1 scale, which shows whether corrections overshoot and oscillate, as they may in older adults, or die out smoothly.
        "return_pull": pull,  # Fraction of the offset from the local 8 s centre that is undone within 1 s, which shows how tightly the body is held in place whatever the sway size and should differ between stiff older and relaxed younger control.
        "swing_speed_for_size": pace,  # Typical log speed of a single swing after allowing for its size, which separates older adults with hurried corrections from younger adults who merely sway far on foam.
        "swing_size_spread": spread,  # Interquartile range of log swing size, which shows whether small quick corrections are mixed with large drifts or all swings are alike, a sign of how regular the control is at each age.
        "small_correction_rate": float(rate),  # Number of direction changes per second larger than a fixed 0.02 cm, which counts real corrections and should be higher in older adults who correct their balance more often.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}


def _velocity_echo(v, fs, trough_s, echo_s):
    # delay of the strongest velocity reversal, and how strongly the movement then comes back
    v = v - np.mean(v)
    power = float(np.mean(v * v))
    top = int(min((trough_s + echo_s) * fs, v.size // 3))
    first = int(min(trough_s * fs, top - 1))
    if power < 1e-10 or first < 3:
        return 0.0, 0.0
    corr = np.array([np.mean(v[k:] * v[:-k]) for k in range(1, top + 1)]) / power
    k = int(np.argmin(corr[:first]))
    after = corr[k + 1:k + 1 + max(1, int(echo_s * fs))]
    echo = float(max(0.0, np.max(after))) if after.size else 0.0
    return float((k + 1) / fs), echo


def _level_link(a, b):
    # correlation of two series of levels on a log scale
    n = min(a.size, b.size)
    if n < 5:
        return 0.0
    p = np.log(a[:n] + 1e-3)
    q = np.log(b[:n] + 1e-3)
    p = p - np.mean(p)
    q = q - np.mean(q)
    scale = float(np.sqrt(np.sum(p * p) * np.sum(q * q)))
    if scale < 1e-9:
        return 0.0
    return float(np.sum(p * q) / scale)


def _narrowness(v, fs):
    # 1 when the movement has a single rhythm, near 0 when many rhythms are mixed
    acc = np.gradient(v) * fs
    jerk = np.gradient(acc) * fs
    bottom = _rms(v) * _rms(jerk)
    if bottom < 1e-9:
        return 0.0
    return float(min(1.0, _rms(acc) ** 2 / bottom))


def _pushes_per_swing(sway, v, slow):
    # log number of separate speed bursts for each slow body swing
    pace = np.abs(v)
    level = _rms(v)
    if level < 1e-6:
        return 0.0
    bursts, _ = sps.find_peaks(pace, prominence=0.2 * level)
    swings = _turning_points(slow, max(1e-6, 0.1 * float(np.std(sway))))
    return float(np.log((bursts.size + 1.0) / (swings.size + 1.0)))


def round_3(signal, fs):
    names = ["log_calm_correction_speed", "tremor_speed_for_size", "rebound_time",
             "velocity_echo", "scaling_bend", "tremor_follows_sway",
             "pushes_per_swing", "rhythm_purity"]
    fs = float(fs)
    x = _clean(signal)
    if x.size < 4 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}

    eps_speed = 1e-3
    sway = _filter(x, fs, None, 5.0)
    slow = _filter(x, fs, None, 1.0)
    sway_speed = np.gradient(sway) * fs
    slow_speed = np.gradient(slow) * fs
    correction_speed = np.gradient(_filter(x, fs, 1.5, 4.0)) * fs
    tremor_speed = np.gradient(_filter(x, fs, 4.0, 10.0)) * fs

    calm_correction = float(np.percentile(_second_levels(correction_speed, fs), 25))
    calm_tremor = float(np.percentile(_second_levels(tremor_speed, fs), 25))
    size = _rms(_filter(x, fs, 0.2, 2.0))
    tremor_for_size = np.log(calm_tremor + eps_speed) - 0.5 * np.log(size + 1e-3)

    delay, echo = _velocity_echo(sway_speed, fs, 1.5, 1.5)
    bend = _scaling(sway, fs, 0.1, 0.5) - _scaling(sway, fs, 1.0, 4.0)

    # passing half the sampling rate gives the level of each half second
    link = _level_link(_second_levels(tremor_speed, 0.5 * fs),
                       _second_levels(slow_speed, 0.5 * fs))

    out = {
        "log_calm_correction_speed": float(np.log(calm_correction + eps_speed)),  # Log speed in cm/s of the 1.5 to 4 Hz corrections during the quieter seconds, which shows how much quick balance work a person needs even when steady and should be higher in older adults.
        "tremor_speed_for_size": float(tremor_for_size),  # Log of the quiet 4 to 10 Hz trembling speed after allowing for the size of the sway, which should separate older adults with stiff muscles from younger adults who merely sway far on foam or with closed eyes.
        "rebound_time": delay,  # Time in seconds from a movement to its strongest reversal, which reflects the natural rhythm of the feedback loop and should change with age-related stiffness and slower reactions.
        "velocity_echo": echo,  # Strength from 0 to 1 with which a movement returns in the same direction after its reversal, which shows a ringing, poorly damped control loop that may be more common in older adults.
        "scaling_bend": float(bend),  # Drop in the growth of displacement from short lags of 0.1 to 0.5 s to longer lags of 1 to 4 s, which shows how sharply free drifting gives way to correction and does not depend on sway size.
        "tremor_follows_sway": link,  # Correlation between trembling and slow sway speed over half-second pieces, which shows whether muscles tense only when the body moves, as expected in younger adults, or stay tense all the time.
        "pushes_per_swing": _pushes_per_swing(sway, sway_speed, slow),  # Log number of separate speed bursts for each slow swing of the body, which should be higher in older adults whose swings are broken up by many small corrections.
        "rhythm_purity": _narrowness(sway_speed, fs),  # Value from 0 to 1 that is high when the movement has a single rhythm and low when slow drift is mixed with quick corrections, which describes the style of control whatever the sway size.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}
