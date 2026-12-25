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
