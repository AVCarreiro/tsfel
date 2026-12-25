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


def _dwell_time(x, fs, radius, horizon_s):
    # mean time before the signal first leaves a small zone around its present place
    horizon = min(int(round(horizon_s * fs)), x.size // 3)
    step = max(1, int(round(0.1 * fs)))
    starts = np.arange(0, x.size - horizon, step)
    if horizon < 2 or starts.size == 0:
        return float(horizon_s)
    ahead = x[starts[:, None] + np.arange(1, horizon + 1)[None, :]]
    left = np.abs(ahead - x[starts][:, None]) > radius
    first = np.where(left.any(axis=1), np.argmax(left, axis=1) + 1, horizon)
    return float(np.mean(first) / fs)


def _block_rms(x, size):
    count = x.size // size
    if count < 1:
        return np.array([_rms(x)])
    return np.sqrt(np.mean(x[:count * size].reshape(count, size) ** 2, axis=1))


def _safe_corr(a, b):
    a = a - np.mean(a)
    b = b - np.mean(b)
    power = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / power) if power > 1e-9 else 0.0


def round_3(signal, fs):
    names = ["log_calm_fast_size", "log_dwell_time", "scaling_bend",
             "log_swing_quickness", "swing_size_spread", "outer_to_inner_speed",
             "return_to_leave_speed", "fast_follows_slow"]
    fs = float(fs)
    x = _clean(signal)
    if x.size < 10 * fs or np.ptp(x) < 1e-9:
        return {name: 0.0 for name in names}

    eps_cm = 1e-4
    eps_speed = 1e-3
    edge = int(round(0.5 * fs))
    inner = slice(edge, x.size - edge)

    smooth = _filter(x, fs, None, 5.0)[inner]
    fast = _filter(x, fs, 2.0, 6.0)[inner]

    # quick sway in the calmer seconds, so single bursts do not decide the value
    second = max(2, int(round(fs)))
    calm_fast = float(np.percentile(_block_rms(fast, second), 25))

    bend = _scaling(smooth, fs, 0.1, 0.5) - _scaling(smooth, fs, 1.0, 5.0)

    # each swing between two reversals: its size and its highest speed
    sway = _filter(x, fs, None, 3.0)[inner]
    sway_speed = np.gradient(sway) * fs
    quick = _filter(x, fs, 0.5, 5.0)[inner]
    quick_size = 1.4826 * float(np.median(np.abs(quick - np.median(quick))))
    turns = _turning_points(sway, 0.5 * quick_size)
    quickness, spread = 0.0, 0.0
    if turns.size >= 4:
        sizes = np.abs(np.diff(sway[turns]))
        tops = np.maximum.reduceat(np.abs(sway_speed), turns)[:-1]
        quickness = float(np.median(tops / (sizes + eps_cm)))
        q75, q25 = np.percentile(np.log(sizes + eps_cm), [75, 25])
        spread = float(q75 - q25)

    # speed as a function of the place relative to the slowly moving centre
    dev = _filter(x, fs, 0.2, 3.0)[inner]
    dev = dev - np.median(dev)
    dev_speed = np.gradient(dev) * fs
    distance = np.abs(dev)
    middle, far = np.percentile(distance, [50, 75])
    outer_speed = _rms(dev_speed[distance >= far])
    inner_speed = _rms(dev_speed[distance <= middle])

    away = distance >= middle
    direction = dev * dev_speed
    leaving = np.abs(dev_speed[away & (direction > 0)])
    returning = np.abs(dev_speed[away & (direction < 0)])
    leave = float(np.mean(leaving)) if leaving.size else 0.0
    back = float(np.mean(returning)) if returning.size else 0.0

    # does the quick activity rise and fall together with the slow sway?
    slow_speed = np.gradient(_filter(x, fs, 0.2, 1.5)[inner]) * fs
    tremble = _filter(x, fs, 3.0, 8.0)[inner]
    coupling = _safe_corr(np.log(_block_rms(tremble, second) + eps_cm),
                          np.log(_block_rms(slow_speed, second) + eps_speed))

    out = {
        "log_calm_fast_size": float(np.log(calm_fast + eps_cm)),  # Log of the size in cm of 2 to 6 Hz sway in the calmer seconds, which shows the constant background of muscle activity and should be higher in older adults who stiffen their legs.
        "log_dwell_time": float(np.log(_dwell_time(smooth, fs, 0.2, 5.0) + 1e-2)),  # Log of the mean time in seconds that the body stays within 2 mm of its present place, which should be shorter in older adults whose balance is less steady.
        "scaling_bend": float(bend),  # Drop in the growth of displacement from short lags of 0.1 to 0.5 s to longer lags of 1 to 5 s, which shows how strongly drifting changes into being held back and may differ with age.
        "log_swing_quickness": float(np.log(quickness + 1e-2)),  # Log of the usual peak speed of a swing divided by its size, which shows how sharply the body is moved whatever the sway size and should rise with the stiffer control of older adults.
        "swing_size_spread": spread,  # Spread of the log sizes of single swings, which shows whether corrections are regular or mix tiny and large ones and may change as control becomes less consistent with age.
        "outer_to_inner_speed": _log_ratio(outer_speed, inner_speed, eps_speed),  # Log ratio of sway speed far from the moving centre to that near it, which shows whether reversals are gentle or abrupt and may be higher when older adults correct hastily.
        "return_to_leave_speed": _log_ratio(back, leave, eps_speed),  # Log ratio of speed when returning to the centre to speed when leaving it, which is above zero when slow drifts are caught by quick corrections and may differ with age.
        "fast_follows_slow": coupling,  # Correlation over seconds between 3 to 8 Hz trembling and slow sway speed, which should be lower when older adults keep their muscles tense all the time instead of only when they sway.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}
