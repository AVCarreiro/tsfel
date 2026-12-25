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
