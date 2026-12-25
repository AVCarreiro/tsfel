import numpy as np
from scipy import signal as sps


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


def _turning_points(x, min_size):
    # sample numbers of the sway reversals, ignoring tiny wiggles
    if min_size <= 0:
        return np.zeros(0, dtype=int)
    peaks, _ = sps.find_peaks(x, prominence=min_size)
    troughs, _ = sps.find_peaks(-x, prominence=min_size)
    return np.sort(np.concatenate([peaks, troughs])).astype(int)


def _crossover_time(x, fs, t_low, t_high):
    # first time lag at which displacement grows more slowly than a random walk
    lags = np.unique(np.round(np.geomspace(max(1.0, t_low * fs), t_high * fs, 24)).astype(int))
    lags = lags[(lags >= 1) & (lags < x.size // 2)]
    if lags.size < 4:
        return t_high
    log_t = np.log(lags / fs)
    log_d = np.log(np.array([_rms(x[k:] - x[:-k]) for k in lags]) + 1e-6)
    slopes = np.diff(log_d) / np.diff(log_t)
    mids = 0.5 * (log_t[1:] + log_t[:-1])
    below = np.flatnonzero(slopes < 0.5)
    if below.size == 0:
        return float(np.exp(mids[-1]))
    i = int(below[0])
    if i == 0:
        return float(np.exp(mids[0]))
    part = (slopes[i - 1] - 0.5) / max(slopes[i - 1] - slopes[i], 1e-9)
    return float(np.exp(mids[i - 1] + part * (mids[i] - mids[i - 1])))


def _pull_back(x, fs, past_s, ahead_s):
    # share of the present deviation from the recent centre that is undone soon after
    past = max(2, int(round(past_s * fs)))
    ahead = max(1, int(round(ahead_s * fs)))
    if x.size < past + ahead + 10:
        return 0.0
    total = np.concatenate([[0.0], np.cumsum(x)])
    now = np.arange(past - 1, x.size - ahead)
    centre = (total[now + 1] - total[now + 1 - past]) / past
    dev = x[now] - centre
    move = x[now + ahead] - x[now]
    dev = dev - np.mean(dev)
    move = move - np.mean(move)
    return float(-np.sum(dev * move) / (np.sum(dev * dev) + 1e-9))


def _rebound(v, fs, t_low, t_high):
    # most negative similarity between velocity now and velocity a little later
    v = v - np.mean(v)
    power = np.mean(v * v)
    if power < 1e-12:
        return 0.0
    first = max(1, int(round(t_low * fs)))
    last = min(int(round(t_high * fs)), v.size // 3)
    if last <= first:
        return 0.0
    values = [np.mean(v[k:] * v[:-k]) for k in range(first, last + 1)]
    return float(-min(values) / power)


def round_2(signal, fs):
    names = ["log_calm_speed", "log_trembling_size", "log_correction_rate",
             "log_crossover_time", "pull_back_strength", "velocity_rebound",
             "log_swing_duration", "wander_to_local_sway"]
    fs = float(fs)
    x = _clean(signal)
    if x.size < 10 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}

    eps_cm = 1e-4
    eps_speed = 1e-3
    smooth = _filter(x, fs, None, 5.0)
    speed = np.gradient(smooth) * fs
    accel = np.gradient(speed) * fs
    edge = int(round(0.5 * fs))
    inner = slice(edge, x.size - edge)

    block = max(1, int(round(fs)))
    count = speed.size // block
    local = np.sqrt(np.mean(speed[:count * block].reshape(count, block) ** 2, axis=1))
    calm = float(np.percentile(local, 25))

    # quick movement around the slowly moving reference point, robust to single bursts
    trembling = _filter(x, fs, 0.5, 5.0)[inner]
    trembling_size = 1.4826 * float(np.median(np.abs(trembling - np.median(trembling))))

    rate = _log_ratio(_rms(accel[inner]), _rms(speed[inner]), eps_speed)

    sway = _filter(x, fs, None, 3.0)
    sway_speed = np.gradient(sway) * fs

    # the size limit comes from the quick sway, so slow drift does not hide reversals
    turns = _turning_points(sway, 0.5 * trembling_size)
    gaps = np.diff(turns) / fs
    duration = float(np.median(gaps)) if gaps.size else x.size / fs

    # movement of the 3 s centres compared with sway inside each 3 s piece
    piece = max(2, int(round(3.0 * fs)))
    pieces = x.size // piece
    grid = smooth[:pieces * piece].reshape(pieces, piece)
    centre_steps = np.abs(np.diff(np.mean(grid, axis=1)))
    wander = float(np.median(centre_steps)) if centre_steps.size else 0.0
    inside = float(np.median(np.std(grid, axis=1)))

    out = {
        "log_calm_speed": float(np.log(calm + eps_speed)),  # Log of sway speed in cm/s during the calmer seconds, which shows the baseline effort of standing without occasional bursts and should be higher in older adults.
        "log_trembling_size": float(np.log(trembling_size + eps_cm)),  # Log of the typical size in cm of 0.5 to 5 Hz sway around the slow drift, which should grow with age as balance control becomes noisier.
        "log_correction_rate": rate,  # Log ratio of acceleration to speed below 5 Hz, which shows how abruptly sway is corrected whatever its size and should rise with stiffer, more frequent corrections in older adults.
        "log_crossover_time": float(np.log(_crossover_time(smooth, fs, 0.1, 6.0) + 1e-3)),  # Log of the time in seconds after which drifting gives way to being pulled back, which reflects the delay of balance feedback that changes with age.
        "pull_back_strength": _pull_back(sway, fs, 4.0, 1.0),  # Share of the deviation from the recent centre that is undone one second later, which separates tightly held sway from the loose wandering more common in younger adults.
        "velocity_rebound": _rebound(sway_speed, fs, 0.2, 2.0),  # Strength with which a movement is followed by one in the opposite direction within 2 s, which shows how oscillating or overcorrected the control is and may rise with age.
        "log_swing_duration": float(np.log(duration + 1e-3)),  # Log of the usual time in seconds between sway reversals of meaningful size, which should be shorter in older adults who correct their balance more often.
        "wander_to_local_sway": _log_ratio(wander, inside, eps_cm),  # Log ratio of the shift between neighbouring 3 s centres to the sway inside them, which should be higher in younger adults who let the body drift slowly.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}
