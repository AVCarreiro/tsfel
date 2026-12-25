import numpy as np
from scipy import signal as sps


def _clean(signal):
    x = np.asarray(signal, dtype=float).ravel()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        x = np.zeros(1)
    return x - np.median(x)


def _bandpass(x, fs, low, high):
    high = min(high, 0.47 * fs)
    if x.size < 64 or high <= low:
        return x - np.mean(x)
    sos = sps.butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x, padlen=min(x.size - 1, 60))


def _band_power(freqs, power, low, high):
    chosen = (freqs >= low) & (freqs < high)
    return float(np.sum(power[chosen]))


def _log_ratio(a, b, floor):
    return float(np.log((a + floor) / (b + floor)))


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else 0.0


def round_1(signal, fs):
    raw = _clean(signal)
    x = _bandpass(raw, fs, 20.0, 450.0)
    n = x.size
    rms = float(np.sqrt(np.mean(x ** 2)))
    active = n >= 64 and rms > 1e-9

    high_low = 0.0
    mid_low = 0.0
    polarity = 0.0
    width_ms = 0.0
    spike_rate = 0.0
    burst = 0.0
    slope_balance = 0.0
    level = float(np.log(1e-9))

    if active:
        # Shares of the muscle band
        freqs, power = sps.welch(x, fs=fs, nperseg=min(256, n))
        floor = 1e-6 * float(np.sum(power)) + 1e-30
        low_power = _band_power(freqs, power, 20.0, 60.0)
        mid_power = _band_power(freqs, power, 60.0, 150.0)
        high_power = _band_power(freqs, power, 150.0, 450.0)
        high_low = _log_ratio(high_power, low_power, floor)
        mid_low = _log_ratio(mid_power, low_power, floor)

        # Large deflections against the usual activity of the same window
        size = np.abs(x)
        usual = float(np.median(size)) / 0.6745 + 1e-3 * rms
        gap = max(1, int(round(0.008 * fs)))
        peaks, _ = sps.find_peaks(size, height=2.5 * usual, distance=gap)
        spike_rate = peaks.size * fs / n
        if peaks.size > 0:
            widths = sps.peak_widths(size, peaks, rel_height=0.5)[0]
            width_ms = 1000.0 * float(np.median(widths)) / fs

        # Depth of the downward tail against the height of the upward tail
        count = max(1, n // 50)
        ordered = np.sort(x)
        down = max(0.0, -float(np.mean(ordered[:count])))
        up = max(0.0, float(np.mean(ordered[-count:])))
        polarity = _log_ratio(down, up, 1e-3 * rms)

        # Steepest falls against steepest rises
        steps = np.sort(np.diff(x))
        count = max(1, steps.size // 50)
        fall = max(0.0, -float(np.mean(steps[:count])))
        rise = max(0.0, float(np.mean(steps[-count:])))
        slope_balance = _log_ratio(fall, rise, 1e-3 * rms)

        # Envelope over 50 ms, without the filter edges
        length = max(1, int(round(0.05 * fs)))
        envelope = np.sqrt(np.convolve(x ** 2, np.ones(length) / length, mode="valid"))
        middle = float(np.median(envelope))
        burst = _log_ratio(float(np.percentile(envelope, 95)), middle, 1e-3 * rms)
        level = float(np.log(middle + 1e-9))

    return {
        "emg_high_low_log_ratio": _finite(high_low),  # Log ratio of 150-450 Hz to 20-60 Hz power, which should be higher for wrist down because its activity looks faster and sharper.
        "emg_mid_low_log_ratio": _finite(mid_low),  # Log ratio of 60-150 Hz to 20-60 Hz power, which helps because each gesture uses muscles at a different depth and distance from the electrode.
        "emg_spike_polarity": _finite(polarity),  # Log ratio of the deepest downward to the highest upward deflections, which should separate gestures with mostly downward spikes such as wrist up.
        "emg_spike_width_ms": _finite(width_ms),  # Typical width in milliseconds of the large deflections at half height, which tells near and fast muscle units from deep and slow ones.
        "emg_spike_rate": _finite(spike_rate),  # Number per second of deflections far above the usual activity of the window, which tells sparse firing of large units from dense steady activity.
        "emg_burst_log_ratio": _finite(burst),  # Log ratio of the strong parts of the 50 ms envelope to its median, which shows if the held gesture is steady or comes in bursts.
        "emg_slope_balance": _finite(slope_balance),  # Log ratio of the steepest falls to the steepest rises, which describes the shape of the muscle unit potentials without depending on amplitude.
        "emg_typical_level_log": _finite(level),  # Log of the median 20-450 Hz envelope without offset and bursts, which lets the model compare the four electrodes to see which muscles hold the gesture.
    }


def _frame_powers(x, fs):
    # Power spectra of short half-overlapping frames of about 64 ms
    size = min(max(16, int(round(0.0625 * fs))), x.size)
    hop = max(1, size // 2)
    starts = np.arange(0, x.size - size + 1, hop)
    frames = x[starts[:, None] + np.arange(size)[None, :]]
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * np.hanning(size)[None, :], axis=1)) ** 2
    return np.fft.rfftfreq(size, 1.0 / fs), power


def _lobe_balance(x, fs, usual):
    # Average shape around the large downward deflections
    half = max(2, int(round(0.012 * fs)))
    gap = max(1, int(round(0.010 * fs)))
    peaks, _ = sps.find_peaks(-x, height=2.5 * usual, distance=gap)
    peaks = peaks[(peaks >= half) & (peaks < x.size - half)]
    if peaks.size == 0:
        return 0.0
    pieces = x[peaks[:, None] + np.arange(-half, half + 1)[None, :]]
    depth = -pieces[:, half]
    shape = np.mean(pieces / (depth[:, None] + 1e-30), axis=0)
    before = max(0.0, float(np.max(shape[:half])))
    after = max(0.0, float(np.max(shape[half + 1:])))
    return _log_ratio(after, before, 0.05)


def round_2(signal, fs):
    raw = _clean(signal)
    x = _bandpass(raw, fs, 20.0, 450.0)
    n = x.size
    rms = float(np.sqrt(np.mean(x ** 2)))
    active = n >= 256 and rms > 1e-9

    fast_level = float(np.log(1e-9))
    top_split = 0.0
    bottom_split = 0.0
    quiet_ratio = 0.0
    strong_quiet = 0.0
    turn_rate = 0.0
    lobes = 0.0
    firing = 0.0

    if active:
        # Level of the fast activity alone
        fast = _bandpass(raw, fs, 150.0, 450.0)
        length = max(1, int(round(0.05 * fs)))
        smooth = np.convolve(fast ** 2, np.ones(length) / length, mode="valid")
        fast_level = float(np.log(np.sqrt(max(0.0, float(np.median(smooth)))) + 1e-9))

        # Finer splits at both ends of the muscle band
        freqs, power = sps.welch(x, fs=fs, nperseg=min(256, n))
        floor = 1e-6 * float(np.sum(power)) + 1e-30
        top_split = _log_ratio(
            _band_power(freqs, power, 250.0, 450.0),
            _band_power(freqs, power, 100.0, 250.0),
            floor,
        )
        bottom_split = _log_ratio(
            _band_power(freqs, power, 60.0, 100.0),
            _band_power(freqs, power, 100.0, 150.0),
            floor,
        )

        # Spectrum of the quiet frames against that of the strong frames
        frame_freqs, frames = _frame_powers(x, fs)
        totals = np.sum(frames, axis=1)
        order = np.argsort(totals)
        quiet_count = max(1, order.size // 2)
        strong_count = max(1, order.size // 5)
        quiet = np.mean(frames[order[:quiet_count]], axis=0)
        strong = np.mean(frames[order[-strong_count:]], axis=0)
        quiet_ratio = _log_ratio(
            _band_power(frame_freqs, quiet, 120.0, 450.0),
            _band_power(frame_freqs, quiet, 20.0, 80.0),
            1e-4 * float(np.sum(quiet)) + 1e-30,
        )
        strong_ratio = _log_ratio(
            _band_power(frame_freqs, strong, 120.0, 450.0),
            _band_power(frame_freqs, strong, 20.0, 80.0),
            1e-4 * float(np.sum(strong)) + 1e-30,
        )
        strong_quiet = strong_ratio - quiet_ratio

        # Clear turns of the trace, with a limit that follows the window
        usual = float(np.median(np.abs(x))) / 0.6745 + 1e-3 * rms
        tops, _ = sps.find_peaks(x, prominence=usual)
        bottoms, _ = sps.find_peaks(-x, prominence=usual)
        turn_rate = (tops.size + bottoms.size) * fs / n

        lobes = _lobe_balance(x, fs, usual)

        # Rhythm of the rectified signal, clipped so that one spike cannot rule
        rectified = np.minimum(np.abs(x), 4.0 * usual)
        rectified = rectified - np.mean(rectified)
        slow_freqs, slow_power = sps.welch(rectified, fs=fs, nperseg=min(1024, n))
        slow_floor = 1e-6 * float(np.sum(slow_power)) + 1e-30
        firing = _log_ratio(
            _band_power(slow_freqs, slow_power, 6.0, 16.0),
            _band_power(slow_freqs, slow_power, 16.0, 40.0),
            slow_floor,
        )

    return {
        "emg_fast_level_log": _finite(fast_level),  # Log of the median 150-450 Hz envelope, which reflects muscle close to the electrode with less crosstalk, so comparing the four electrodes locates the active muscle better.
        "emg_top_band_log_ratio": _finite(top_split),  # Log ratio of 250-450 Hz to 100-250 Hz power, which should separate the very sharp activity of wrist down from moderately fast activity.
        "emg_lower_mid_log_ratio": _finite(bottom_split),  # Log ratio of 60-100 Hz to 100-150 Hz power, which refines the wide middle band where the smoother finger gestures may differ from each other.
        "emg_quiet_high_low_log_ratio": _finite(quiet_ratio),  # Log ratio of 120-450 Hz to 20-80 Hz power in the quieter half of the short frames, which describes the steady muscle activity without the rare large spikes.
        "emg_strong_quiet_spectrum_shift": _finite(strong_quiet),  # Change of the fast-to-slow log ratio from quiet to strong frames, which tells if the large units are sharper or slower than the background of the same window.
        "emg_turn_rate": _finite(turn_rate),  # Number per second of clear turns larger than the usual activity, which rises with dense and fast firing and does not depend on electrode gain.
        "emg_spike_lobe_balance": _finite(lobes),  # Log ratio of the upward lobe after to the one before the average large downward spike, which depends on where the active muscle lies relative to the electrode.
        "emg_firing_rhythm_log_ratio": _finite(firing),  # Log ratio of 6-16 Hz to 16-40 Hz power in the rectified signal, which tells slow grouped firing from faster firing during the held gesture.
    }


def _envelope_rms(x, fs, seconds):
    # Moving root mean square, without the edges
    length = min(max(1, int(round(seconds * fs))), x.size)
    smooth = np.convolve(x ** 2, np.ones(length) / length, mode="valid")
    return np.sqrt(np.maximum(smooth, 0.0))


def _tip_sharpness(x, fs, usual):
    # Typical share of the height that is lost 3 ms away from upward peaks
    step = max(1, int(round(0.003 * fs)))
    gap = max(1, int(round(0.006 * fs)))
    peaks, _ = sps.find_peaks(x, height=1.2 * usual, distance=gap)
    peaks = peaks[(peaks >= step) & (peaks < x.size - step)]
    if peaks.size < 3:
        return None
    sides = 0.5 * (x[peaks - step] + x[peaks + step])
    drop = (x[peaks] - sides) / (x[peaks] + 1e-30)
    return max(0.0, float(np.median(drop)))


def _lobe_size(x, fs, usual):
    # Mean height of both upward lobes against the depth of the downward spike
    half = max(2, int(round(0.012 * fs)))
    gap = max(1, int(round(0.010 * fs)))
    peaks, _ = sps.find_peaks(-x, height=2.0 * usual, distance=gap)
    peaks = peaks[(peaks >= half) & (peaks < x.size - half)]
    if peaks.size == 0:
        return 0.0
    pieces = x[peaks[:, None] + np.arange(-half, half + 1)[None, :]]
    depth = -pieces[:, half]
    shape = np.median(pieces / (depth[:, None] + 1e-30), axis=0)
    before = max(0.0, float(np.max(shape[:half])))
    after = max(0.0, float(np.max(shape[half + 1:])))
    return 0.5 * (before + after)


def round_3(signal, fs):
    raw = _clean(signal)
    x = _bandpass(raw, fs, 20.0, 450.0)
    n = x.size
    rms = float(np.sqrt(np.mean(x ** 2)))
    active = n >= 256 and rms > 1e-9

    slow_level = float(np.log(1e-9))
    mid_level = float(np.log(1e-9))
    low_split = 0.0
    tip_balance = 0.0
    fast_peaks = 0.0
    coupling = 0.0
    lobe_size = 0.0
    gap_depth = 0.0

    if active:
        slow = _bandpass(raw, fs, 20.0, 60.0)
        middle = _bandpass(raw, fs, 60.0, 150.0)
        fast = _bandpass(raw, fs, 150.0, 450.0)

        # Levels of the slow and middle bands, to go with the fast level of round 2
        slow_env = _envelope_rms(slow, fs, 0.05)
        mid_env = _envelope_rms(middle, fs, 0.05)
        fast_env = _envelope_rms(fast, fs, 0.05)
        slow_level = float(np.log(float(np.median(slow_env)) + 1e-9))
        mid_level = float(np.log(float(np.median(mid_env)) + 1e-9))

        # Split inside the slowest band, which the earlier rounds kept whole
        freqs, power = sps.welch(x, fs=fs, nperseg=min(512, n))
        floor = 1e-6 * float(np.sum(power)) + 1e-30
        low_split = _log_ratio(
            _band_power(freqs, power, 20.0, 36.0),
            _band_power(freqs, power, 36.0, 60.0),
            floor,
        )

        # Pointed bottoms against rounded tops
        usual = float(np.median(np.abs(x))) / 0.6745 + 1e-3 * rms
        bottoms = _tip_sharpness(-x, fs, usual)
        tops = _tip_sharpness(x, fs, usual)
        if bottoms is not None and tops is not None:
            tip_balance = _log_ratio(bottoms, tops, 0.03)

        # Short fast potentials against the usual fast activity
        short_env = _envelope_rms(fast, fs, 0.008)
        fast_peaks = _log_ratio(
            float(np.percentile(short_env, 98)),
            float(np.median(short_env)),
            1e-3 * rms,
        )

        # Do slow and fast activity grow together
        a = np.log(slow_env + 1e-3 * rms)
        b = np.log(fast_env + 1e-3 * rms)
        a = a - np.mean(a)
        b = b - np.mean(b)
        scale = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
        if scale > 1e-9:
            coupling = float(np.sum(a * b)) / scale

        lobe_size = _lobe_size(x, fs, usual)

        # Quiet gaps between the potentials
        gap_env = _envelope_rms(x, fs, 0.02)
        gap_depth = _log_ratio(
            float(np.median(gap_env)),
            float(np.percentile(gap_env, 10)),
            1e-3 * rms,
        )

    return {
        "emg_slow_level_log": _finite(slow_level),  # Log of the median 20-60 Hz envelope, which reflects deep and distant muscles, so comparing it over the electrodes adds to the fast level that reflects near muscles.
        "emg_mid_level_log": _finite(mid_level),  # Log of the median 60-150 Hz envelope, which holds much of the muscle power and lets the model compare the activity of the four electrodes without slow movement or fast noise.
        "emg_lowest_band_log_ratio": _finite(low_split),  # Log ratio of 20-36 Hz to 36-60 Hz power, which may separate the smooth, slowly waving finger gestures that look alike in the wider bands.
        "emg_tip_sharpness_balance": _finite(tip_balance),  # Log ratio of the sharpness of downward to upward peaks, which should be high when pointed downward spikes alternate with rounded tops as in wrist up and lower in wrist down.
        "emg_fast_spikiness_log_ratio": _finite(fast_peaks),  # Log ratio of the strongest to the usual 8 ms envelope above 150 Hz, which should rise when single sharp muscle unit potentials stand out as in wrist down.
        "emg_slow_fast_coupling": _finite(coupling),  # Correlation of the log envelopes below 60 Hz and above 150 Hz, which tells if one muscle makes both kinds of activity or if separate near and deep muscles do.
        "emg_spike_lobe_size": _finite(lobe_size),  # Mean height of the upward lobes around a typical downward spike as a share of its depth, which tells one-sided spikes from spikes with several phases and depends on the muscle position.
        "emg_quiet_gap_depth": _finite(gap_depth),  # Log ratio of the median to the lowest tenth of the 20 ms envelope, which is large when few units fire with quiet gaps and small when dense firing fills the window.
    }
