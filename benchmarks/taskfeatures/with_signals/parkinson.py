import math
import numpy as np
from scipy import signal as sps


def _band(x, fs, lo, hi):
    hi = min(hi, 0.45 * fs)
    if lo >= hi:
        return np.zeros_like(x)
    sos = sps.butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def _smooth(x, width):
    width = max(1, min(int(width), x.size))
    kernel = np.ones(width)
    return np.convolve(x, kernel, mode="same") / np.convolve(np.ones(x.size), kernel, mode="same")


def _log_ratio(a, b, eps):
    return float(np.clip(math.log10((a + eps) / (b + eps)), -6.0, 6.0))


def _clean(value):
    value = float(value)
    return value if math.isfinite(value) else 0.0


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    out = {
        "calm_tremor_level": -6.0,
        "calm_vs_moving_tremor": 0.0,
        "calm_slow_vs_fast_tremor": 0.0,
        "tremor_peak_hz": 0.0,
        "tremor_peak_sharpness": 0.0,
        "tremor_cycle_variation": 1.0,
        "movement_roughness": 0.0,
        "movement_decrement": 0.0,
    }
    n = x.size
    if n >= 100 and float(np.ptp(x)) > 1e-9:
        eps = 1e-12
        tremor = _band(x, fs, 3.5, 14.0)
        slow_tremor = _band(x, fs, 3.5, 7.0)
        fast_tremor = _band(x, fs, 7.0, 14.0)

        # Calm and moving parts are chosen from the smoothed size of the signal.
        level = _smooth(np.abs(x), 0.5 * fs)
        calm = level <= np.percentile(level, 40)
        moving = level >= np.percentile(level, 70)

        calm_power = float(np.mean(tremor[calm] ** 2))
        moving_power = float(np.mean(tremor[moving] ** 2))
        out["calm_tremor_level"] = max(-6.0, 0.5 * math.log10(calm_power + eps))
        out["calm_vs_moving_tremor"] = _log_ratio(calm_power, moving_power, eps)
        out["calm_slow_vs_fast_tremor"] = _log_ratio(
            float(np.mean(slow_tremor[calm] ** 2)), float(np.mean(fast_tremor[calm] ** 2)), eps)

        # Local normalisation keeps one large movement from hiding the tremor.
        envelope = np.sqrt(_smooth(tremor ** 2, 1.0 * fs))
        steady = tremor / (envelope + 0.05 * float(np.max(envelope)) + 1e-9)
        nper = min(n, int(round(3.0 * fs)))
        freqs, power = sps.welch(steady, fs=fs, nperseg=nper, noverlap=nper // 2,
                                 nfft=max(1024, nper))
        inside = (freqs >= 3.5) & (freqs <= 14.0)
        if np.any(inside):
            f_in, p_in = freqs[inside], power[inside]
            total = float(np.sum(p_in))
            if total > 1e-15:
                peak = float(f_in[int(np.argmax(p_in))])
                out["tremor_peak_hz"] = peak
                out["tremor_peak_sharpness"] = float(np.sum(p_in[np.abs(f_in - peak) <= 0.6])) / total
                narrow = _band(steady, fs, max(2.5, peak - 2.0), peak + 2.0)
                up = np.flatnonzero((narrow[:-1] < 0) & (narrow[1:] >= 0))
                if up.size >= 5:
                    step = narrow[up + 1] - narrow[up]
                    times = up - narrow[up] / np.maximum(step, 1e-15)
                    periods = np.diff(times)
                    middle = float(np.median(periods))
                    spread = float(np.median(np.abs(periods - middle)))
                    out["tremor_cycle_variation"] = min(1.0, spread / max(middle, 1e-9))

        # Voluntary movement is the slow part of the signal.
        slow = _band(x, fs, 0.25, 3.0)
        out["movement_roughness"] = _log_ratio(
            moving_power, float(np.mean(slow[moving] ** 2)), eps)

        third = n // 3
        first = float(np.percentile(x[:third], 90) - np.percentile(x[:third], 10))
        last = float(np.percentile(x[-third:], 90) - np.percentile(x[-third:], 10))
        out["movement_decrement"] = _log_ratio(last, first, 1e-4)

    return {
        "calm_tremor_level": _clean(out["calm_tremor_level"]),  # Log size of the 3.5-14 Hz shaking in the calmest parts, which should be raised by the rest tremor of Parkinson's disease.
        "calm_vs_moving_tremor": _clean(out["calm_vs_moving_tremor"]),  # Log ratio of shaking in calm parts to shaking in moving parts, because Parkinson's tremor appears at rest while essential tremor appears in action.
        "calm_slow_vs_fast_tremor": _clean(out["calm_slow_vs_fast_tremor"]),  # Log ratio of 3.5-7 Hz to 7-14 Hz shaking in calm parts, because Parkinson's rest tremor is slower than most essential and normal tremor.
        "tremor_peak_hz": _clean(out["tremor_peak_hz"]),  # Main shaking frequency after evening out its size over time, because the typical tremor pace (or its double in a magnitude signal) differs between disorders.
        "tremor_peak_sharpness": _clean(out["tremor_peak_sharpness"]),  # Share of the shaking power within 0.6 Hz of its peak, because a disease tremor is a narrow rhythm while healthy shaking and noise are spread out.
        "tremor_cycle_variation": _clean(out["tremor_cycle_variation"]),  # Typical relative change in the length of shaking cycles, because the stability of the rhythm helps to separate Parkinson's tremor from essential tremor and noise.
        "movement_roughness": _clean(out["movement_roughness"]),  # Log ratio of 3.5-14 Hz to slow movement power in the moving parts, because action tremor and hesitant movement make a stretch less smooth.
        "movement_decrement": _clean(out["movement_decrement"]),  # Log ratio of the movement range in the last third to that in the first third, because movements shrink with repetition in Parkinson's disease.
    }


def _lowpass_r2(x, fs, cut):
    sos = sps.butter(2, min(cut, 0.45 * fs), btype="lowpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def _calmest_start(level, width):
    # Start of the stretch of the given width with the lowest mean level.
    total = np.concatenate(([0.0], np.cumsum(level)))
    means = total[width:] - total[:-width]
    return int(np.argmin(means))


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    out = {
        "quietest_second_level": -6.0,
        "calm_peak_hz": 0.0,
        "calm_half_peak_ratio": 0.0,
        "calm_noise_vs_tremor": 0.0,
        "tremor_waxing": 0.0,
        "tremor_return": 0.0,
        "movement_hesitations": 0.0,
        "stop_sharpness": 0.0,
    }
    n = x.size
    if n >= 100 and float(np.ptp(x)) > 1e-9:
        eps = 1e-12
        level = _smooth(np.abs(x), 0.5 * fs)
        tremor = _band(x, fs, 3.5, 14.0)
        noise = _band(x, fs, 15.0, 35.0)

        # Quietest second, measured without the offset and slow drift.
        second = max(2, min(n, int(round(fs))))
        fast = x - _smooth(x, 0.5 * fs)
        total = np.concatenate(([0.0], np.cumsum(fast ** 2)))
        quiet_power = max(0.0, float(np.min(total[second:] - total[:-second])) / second)
        out["quietest_second_level"] = max(-6.0, 0.5 * math.log10(quiet_power + eps))

        # Spectrum of the calmest continuous three seconds.
        width = max(2, min(n, int(round(3.0 * fs))))
        start = _calmest_start(level, width)
        stop = start + width
        wide = _band(x, fs, 1.2, 16.0)[start:stop]
        wide = (wide - np.mean(wide)) * np.hanning(width)
        nfft = max(2048, width)
        power = np.abs(np.fft.rfft(wide, nfft)) ** 2
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        inside = np.flatnonzero((freqs >= 3.5) & (freqs <= 14.0))
        if inside.size and float(np.max(power[inside])) > 1e-15:
            peak = float(freqs[inside[int(np.argmax(power[inside]))]])
            at_peak = float(np.sum(power[np.abs(freqs - peak) <= 0.4]))
            at_half = float(np.sum(power[np.abs(freqs - 0.5 * peak) <= 0.4]))
            out["calm_peak_hz"] = peak
            out["calm_half_peak_ratio"] = _log_ratio(at_half, at_peak, 1e-3 * at_peak + eps)
        out["calm_noise_vs_tremor"] = _log_ratio(
            float(np.mean(noise[start:stop] ** 2)), float(np.mean(tremor[start:stop] ** 2)), eps)

        # Swelling and fading of the tremor within the same calm stretch.
        envelope = np.sqrt(_smooth(tremor ** 2, 0.4 * fs))
        calm_env = envelope[start:stop]
        out["tremor_waxing"] = _log_ratio(
            float(np.percentile(calm_env, 90)), float(np.percentile(calm_env, 10)), 1e-6)

        # Tremor soon after the last clear movement against tremor later on.
        low = float(np.percentile(level, 10))
        high = float(np.max(level))
        active = level >= low + 0.25 * (high - low)
        if high > 3.0 * low + 1e-6:
            begin = int(np.flatnonzero(active)[-1]) + int(round(0.5 * fs))
            middle = begin + second
            if n - middle >= second:
                early = float(np.mean(tremor[begin:middle] ** 2))
                late = float(np.mean(tremor[middle:] ** 2))
                out["tremor_return"] = _log_ratio(late, early, 1e-10)

        # Extra speed peaks while the arm is moving.
        smooth = _lowpass_r2(x, fs, 5.0)
        size = float(np.percentile(smooth, 98) - np.percentile(smooth, 2))
        if size > 1e-9:
            peaks, _ = sps.find_peaks(smooth, prominence=0.05 * size)
            seconds = float(np.sum(active)) / fs
            out["movement_hesitations"] = float(np.sum(active[peaks])) / max(seconds, 0.5)

            # Most abrupt change over 30 ms compared with the movement size.
            lag = max(1, int(round(0.03 * fs)))
            clean = _lowpass_r2(x, fs, 20.0)
            jump = np.abs(clean[lag:] - clean[:-lag])
            out["stop_sharpness"] = _log_ratio(float(np.percentile(jump, 99.5)), size, 1e-6)

    return {
        "quietest_second_level": _clean(out["quietest_second_level"]),  # Log size of the fast shaking in the quietest second, because a constant tremor never lets the wrist become fully still.
        "calm_peak_hz": _clean(out["calm_peak_hz"]),  # Main shaking frequency in the calmest three seconds, because rest tremor in Parkinson's disease has a typical pace that movement elsewhere in the window can hide.
        "calm_half_peak_ratio": _clean(out["calm_half_peak_ratio"]),  # Log ratio of power at half the main frequency to power at that frequency, because the size of three axes can double the tremor pace and this helps to reveal the true one.
        "calm_noise_vs_tremor": _clean(out["calm_noise_vs_tremor"]),  # Log ratio of 15-35 Hz to 3.5-14 Hz power in the calmest three seconds, because a wrist without tremor leaves mostly sensor noise and fine muscle activity.
        "tremor_waxing": _clean(out["tremor_waxing"]),  # Log ratio of strong to weak moments of the shaking in the calmest three seconds, because tremors differ in how much they swell and fade.
        "tremor_return": _clean(out["tremor_return"]),  # Log ratio of late to early shaking after the last clear movement, because Parkinson's tremor often returns after a pause while other shaking fades once the arm settles.
        "movement_hesitations": _clean(out["movement_hesitations"]),  # Number of distinct peaks per second while the arm moves, because slow and hesitant movement in Parkinson's disease is broken into small pieces.
        "stop_sharpness": _clean(out["stop_sharpness"]),  # Log ratio of the most abrupt 30 ms change to the movement size, because healthy people start and stop briskly while slowed movement has softer edges.
    }


def _find_strokes_r3(slow, fs, size):
    # Clear single movements in the slow part of the signal.
    gap = max(1, int(round(0.25 * fs)))
    peaks, _ = sps.find_peaks(slow, prominence=0.25 * size, distance=gap)
    return peaks


def _settling_time_r3(relative, fs):
    # Typical time from half height down to near rest, for falls that really reach rest.
    high = relative >= 0.5
    falls = np.flatnonzero(high[:-1] & ~high[1:]) + 1
    rises = np.flatnonzero(~high[:-1] & high[1:]) + 1
    rest = np.flatnonzero(relative <= 0.1)
    times = []
    for fall in falls:
        r = int(np.searchsorted(rest, fall))
        u = int(np.searchsorted(rises, fall))
        if r >= rest.size:
            continue
        if u < rises.size and rises[u] < rest[r]:
            continue
        times.append((rest[r] - fall) / fs)
    return float(np.median(times)) if times else 0.0


def _rhythm_memory_r3(steady, fs):
    # Highest similarity of the rhythm with itself about one second later.
    n = steady.size
    y = steady - np.mean(steady)
    energy = float(np.mean(y ** 2))
    first = int(round(0.8 * fs))
    last = min(int(round(1.2 * fs)), n // 2)
    if energy < 1e-12 or last <= first:
        return 0.0
    best = 0.0
    for lag in range(first, last + 1):
        best = max(best, float(np.mean(y[lag:] * y[:-lag])) / energy)
    return min(best, 1.0)


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)
    out = {
        "stroke_rate_hz": 0.0,
        "stroke_timing_variation": 1.0,
        "stroke_size_variation": 1.0,
        "stroke_size_trend": 0.0,
        "pause_share": 0.0,
        "settling_seconds": 0.0,
        "tremor_follows_movement": 0.0,
        "tremor_rhythm_memory": 0.0,
    }
    n = x.size
    if n >= 100 and float(np.ptp(x)) > 1e-9:
        slow = _lowpass_r2(x, fs, 3.0)
        low = float(np.percentile(slow, 5))
        top = float(np.percentile(slow, 98))
        size = top - low
        shaking = float(np.std(x - slow))

        if top > 1e-9:
            out["pause_share"] = float(np.mean(slow <= 0.1 * top))

        # Strokes only make sense when slow movement stands out from the shaking.
        if size > 1e-9 and size > 2.0 * shaking:
            out["settling_seconds"] = _settling_time_r3((slow - low) / size, fs)
            peaks = _find_strokes_r3(slow, fs, size)
            if peaks.size >= 3:
                gaps = np.diff(peaks) / fs
                middle = max(float(np.median(gaps)), 1e-6)
                out["stroke_rate_hz"] = 1.0 / middle
                out["stroke_timing_variation"] = min(
                    1.0, float(np.mean(np.abs(gaps - middle))) / middle)
                heights = np.log(np.maximum(slow[peaks] - low, 0.0) + 0.05 * size)
                out["stroke_size_variation"] = min(
                    1.0, float(np.mean(np.abs(np.diff(heights)))))
                if peaks.size >= 4:
                    t = peaks / fs
                    t = t - np.mean(t)
                    slope = float(np.sum(t * heights)) / max(float(np.sum(t ** 2)), 1e-9)
                    out["stroke_size_trend"] = float(np.clip(slope, -1.0, 1.0))

        # Size of the shaking followed against the size of the movement.
        tremor = _band(x, fs, 3.5, 14.0)
        envelope = np.sqrt(np.maximum(_smooth(tremor ** 2, 0.4 * fs), 0.0))
        moving = np.maximum(_smooth(np.abs(slow), 0.4 * fs), 0.0)
        a = np.log(envelope + 0.01 * float(np.max(envelope)) + 1e-9)
        b = np.log(moving + 0.01 * float(np.max(moving)) + 1e-9)
        a = a - np.mean(a)
        b = b - np.mean(b)
        scale = math.sqrt(float(np.sum(a ** 2)) * float(np.sum(b ** 2)))
        if scale > 1e-9:
            out["tremor_follows_movement"] = float(np.clip(float(np.sum(a * b)) / scale, -1.0, 1.0))

        # Evening out the size first keeps one burst from ruling the result.
        wide = np.sqrt(np.maximum(_smooth(tremor ** 2, 1.0 * fs), 0.0))
        steady = tremor / (wide + 0.05 * float(np.max(wide)) + 1e-9)
        out["tremor_rhythm_memory"] = _rhythm_memory_r3(steady, fs)

    return {
        "stroke_rate_hz": _clean(out["stroke_rate_hz"]),  # Number of clear arm strokes per second, or zero without repeated strokes, because repeated movements tend to be slower in Parkinson's disease.
        "stroke_timing_variation": _clean(out["stroke_timing_variation"]),  # Average relative deviation of the time between strokes from its median, because healthy people usually keep a steadier pace than people with a movement disorder.
        "stroke_size_variation": _clean(out["stroke_size_variation"]),  # Average relative change in height from one stroke to the next, because impaired control of movement size makes neighbouring strokes uneven.
        "stroke_size_trend": _clean(out["stroke_size_trend"]),  # Slope of the log stroke height over time, because strokes that shrink one after another are a typical sign of Parkinson's disease.
        "pause_share": _clean(out["pause_share"]),  # Share of time in which the slow signal is below a tenth of its high level, because hesitation and arrests between movements add still time.
        "settling_seconds": _clean(out["settling_seconds"]),  # Typical time a movement takes to fall from half its height to near rest, because slowed movement ends gradually while healthy people stop quickly.
        "tremor_follows_movement": _clean(out["tremor_follows_movement"]),  # Correlation over time between the size of the shaking and the size of the movement, because essential tremor grows with action while Parkinson's tremor is often strongest at rest.
        "tremor_rhythm_memory": _clean(out["tremor_rhythm_memory"]),  # Highest similarity of the shaking with itself about one second later, because a true disease tremor keeps its rhythm for many cycles while noise and normal shaking lose it.
    }
