"""24 values for each task of PLAN_FEEDBACK.md that Claude wrote once, before seeing any score, label or plot. See once.py for the form."""

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
from tools import (
    TINY,
    band,
    correlation,
    cut_beats,
    entropy,
    envelope,
    heart_beats,
    longest,
    order_entropy,
    peak_frequency,
    power,
    runs,
    share,
    sharpness,
    similarity,
    smooth,
    spectrum,
    variation,
)


def slope(values):
    """The change over all values of a straight line through them."""
    return np.polyfit(np.linspace(0, 1, len(values)), values, 1)[0] if len(values) > 2 else 0.0


def pulses(x, fs):
    """Start of every heartbeat in an ECG, blood pressure or pulse wave: the steepest moments of the beats."""
    steep = np.gradient(band(x, fs, 0.7, min(20, 0.45 * fs)))
    if skew(steep) < 0:
        steep = -steep
    peaks, _ = find_peaks(steep, distance=max(1, int(0.4 * fs)), height=0.35 * np.quantile(steep, 0.99))
    return peaks if len(peaks) > 3 else np.arange(int(0.2 * fs), len(x) - 1, int(0.9 * fs))


def average_beat(x, fs, starts, before=0.25, after=0.6):
    cut = cut_beats(x, starts, int(before * fs), int(after * fs))
    return np.median(cut, axis=0), cut


def age(x, fs):
    clean = band(x, fs, 0.3, 40)
    starts = pulses(x, fs)
    gaps = np.diff(starts) / fs
    gaps = gaps[np.abs(gaps - np.median(gaps)) < 0.3 * np.median(gaps)]
    gaps = gaps if len(gaps) > 3 else np.array([0.9, 0.9, 0.9, 0.9])
    steps = np.diff(gaps)
    even = np.interp(np.arange(0, gaps.sum(), 0.25), np.cumsum(gaps), gaps)
    f, d = spectrum(even, 4, 32)
    beat, _ = average_beat(clean, fs, starts)
    zero, size = int(0.25 * fs), np.ptp(beat) + TINY
    top = zero + beat[zero : zero + int(0.3 * fs)].argmax()
    fall = beat[top : top + int(0.4 * fs)]
    bends = np.gradient(np.gradient(smooth(beat, 3)))
    levels = np.array([np.ptp(x[a:b]) for a, b in zip(starts[:-1], starts[1:], strict=True)])
    fb, db = spectrum(clean, fs, 5)
    return {
        "beat_steps": np.log(
            np.sqrt(np.mean(steps**2)) + 1e-3
        ),  # How much the time between beats changes from one beat to the next, which falls with age.
        "gap_spread": np.log(np.std(gaps) + 1e-3),  # How much the time between beats varies.
        "breathing": np.log(power(f, d, 0.15, 0.4)),  # How strongly breathing changes the heart rate.
        "rate": 60 / np.median(gaps),  # The heart rate.
        "slow_or_breathing": np.log(
            power(f, d, 0.04, 0.15) / power(f, d, 0.15, 0.4)
        ),  # Whether slow waves or breathing change the heart rate more.
        "wave_height": np.log(size),  # The height of a beat, which grows with stiff arteries in blood pressure.
        "second_wave": np.max(np.diff(fall))
        / size,  # Whether the wave rises again after its top, as in young arteries.
        "time_to_top": (top - zero) / fs,  # How long the wave takes to its top.
        "top_width": np.mean(beat > beat.min() + 0.75 * size),  # How long the wave stays near its top.
        "half_width": np.mean(beat > beat.min() + 0.5 * size),  # How long the wave stays above half its height.
        "level": np.median(x),  # The usual level of the signal.
        "lowest": np.quantile(x, 0.02),  # The lowest level.
        "highest": np.quantile(x, 0.98),  # The highest level.
        "steepest": np.gradient(beat).max() * fs / size,  # How quickly the wave rises for its height.
        "bend_ratio": bends[zero - int(0.05 * fs) : top + 1].min()
        / (
            bends[zero - int(0.05 * fs) : top + 1].max() + TINY
        ),  # How the rise bends over at the top compared with its start.
        "after_top": fall[int(0.2 * fs)] / size,  # How high the wave still is a fifth of a second after its top.
        "big_steps": np.mean(np.abs(steps) > 0.05),  # How often the time between beats changes by more than 50 ms.
        "wave_changes": variation(levels),  # How much the height of the beats varies.
        "overtones": np.log(share(fb, db, 5, 15, 0.5, 5)),  # How sharp the shape of the beats is.
        "fast_share": np.log(share(fb, db, 15, 40, 0.5, 15)),  # How much very fast detail there is.
        "drift": np.log(np.std(smooth(x, 2 * fs)) + TINY),  # How much the level drifts.
        "wave_lean": skew(clean),  # Whether the signal has short tops or short dips.
        "gap_order": order_entropy(gaps, 1) if len(gaps) > 5 else 0.0,  # How unpredictable the times between beats are.
        "before_beat": np.ptp(beat[: zero - int(0.05 * fs)])
        / size,  # The height of the wave before the beat, compared with the beat.
    }


def birth(x, fs):
    usual = np.median(x)
    base = smooth(np.clip(x, usual - 15, usual + 15), 180 * fs)
    away = smooth(x, 2 * fs) - base
    drops, rises = runs(away < -15), runs(away > 15)
    long_drops = [(a, b) for a, b in zip(*drops, strict=True) if b - a > 15 * fs]
    long_rises = [(a, b) for a, b in zip(*rises, strict=True) if b - a > 15 * fs]
    minute = 60 * fs
    minutes = x[: len(x) // minute * minute].reshape(-1, minute)
    ranges = np.quantile(minutes, 0.95, axis=1) - np.quantile(minutes, 0.05, axis=1)
    epochs = x[: len(x) // 15 * 15].reshape(-1, 15).mean(axis=1)  # 3.75 seconds
    jumps = np.abs(np.diff(epochs))
    depth = [-away[a:b].min() for a, b in long_drops] or [0.0]
    recovery = [(b - a - away[a:b].argmin()) / fs for a, b in long_drops] or [0.0]
    f, d = spectrum(x, fs, 128)
    third = len(x) // 3
    peaks = find_peaks(smooth(x, 10 * fs), prominence=10, distance=60 * fs)[0]
    return {
        "drop_area": np.log1p(
            np.maximum(0, -away).sum() / fs / 60
        ),  # The total size of the drops below the usual level.
        "drop_count": len(long_drops),  # The number of drops of at least 15 seconds.
        "deepest_drop": max(depth),  # The depth of the deepest drop.
        "short_changes": np.median(jumps),  # How much the level changes from one moment to the next.
        "usual_range": np.median(ranges),  # The usual range within a minute, which is small in a tired child.
        "usual_level": usual,  # The usual level.
        "rise_count": len(long_rises),  # The number of rises of at least 15 seconds, a sign of a healthy child.
        "low_time": np.mean(x < 100),  # The share of time below 100 beats a minute.
        "longest_drop": max([b - a for a, b in long_drops] or [0]) / fs,  # How long the longest drop lasts.
        "slowest_recovery": max(recovery),  # The longest time to recover from the bottom of a drop.
        "late_drops": np.log1p(
            np.maximum(0, -away[-third:]).sum() / fs / 60
        ),  # The size of the drops in the last third.
        "trend": slope(minutes.mean(axis=1)),  # Whether the level goes up or down over the window.
        "high_time": np.mean(x > 160),  # The share of time above 160 beats a minute.
        "flat_time": np.mean(ranges < 5),  # The share of minutes with almost no change.
        "range_change": np.log(
            (ranges[-6:].mean() + 1) / (ranges[:6].mean() + 1)
        ),  # Whether the range within a minute grows or shrinks.
        "slow_share": np.log(share(f, d, 0.01, 0.03, 0.01, 1)),  # How much of the change is very slow.
        "middle_share": np.log(share(f, d, 0.03, 0.15, 0.01, 1)),  # How much of the change takes 7 to 30 seconds.
        "fast_share": np.log(share(f, d, 0.15, 0.5, 0.01, 1)),  # How much of the change is fast.
        "steepest_fall": np.quantile(np.diff(smooth(x, 5 * fs)), 0.005) * fs,  # How quickly the level falls at worst.
        "spread": np.std(x),  # How much the level varies.
        "order_mix": order_entropy(epochs, 1),  # How unpredictable the changes are.
        "peak_count": len(peaks),  # The number of separate peaks, such as contractions.
        "peak_rhythm": variation(np.diff(peaks)) if len(peaks) > 2 else 1.0,  # How irregularly the peaks come.
        "lean": skew(x),  # Whether the signal has deep drops or high peaks.
    }


def brugada(x, fs):
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    gaps = np.diff(beats) / fs if len(beats) > 2 else np.array([0.9, 0.9])
    zero, after = int(0.3 * fs), int(0.5 * fs)
    beat = np.median(cut_beats(x, beats, zero, after), axis=0)
    beat = beat - np.median(beat[zero - int(0.12 * fs) : zero - int(0.06 * fs)])
    size = np.ptp(beat[zero - int(0.08 * fs) : zero + int(0.12 * fs)]) + TINY
    at = lambda seconds: beat[zero + int(round(seconds * fs))]  # noqa: E731
    qrs = beat[zero - int(0.08 * fs) : zero + int(0.12 * fs)]
    low = zero - int(0.04 * fs) + beat[zero - int(0.04 * fs) : zero + int(0.08 * fs)].argmin()  # bottom of the S wave
    second = low + beat[low : low + int(0.1 * fs)].argmax()  # the hump after it
    st = beat[second : second + int(0.12 * fs)]
    t_wave = beat[zero + int(0.18 * fs) :]
    big = np.abs(qrs) > 0.15 * np.abs(qrs).max()
    return {
        "hump": beat[second],  # The height of the hump right after the main spike, which is high in Brugada syndrome.
        "level_80": at(0.08),  # The level 80 ms after the beat.
        "coved_fall": beat[second]
        - beat[min(len(beat) - 1, second + int(0.08 * fs))],  # How far the signal falls in the 80 ms after the hump.
        "t_lowest": t_wave.min(),  # Whether the wave after the beat goes below the baseline.
        "second_r": (beat[second] - beat[low])
        / size,  # How high the signal climbs back after the dip of the main spike.
        "st_slope": slope(st),  # Whether the signal after the hump falls or rises.
        "level_120": at(0.12),  # The level 120 ms after the beat.
        "qrs_width": np.sum(big) / fs,  # How long the main spike lasts.
        "hump_time": (second - zero) / fs,  # When the hump comes.
        "hump_to_t": beat[second]
        - t_wave[np.abs(t_wave).argmax()],  # The difference between the hump and the wave after it.
        "level_160": at(0.16),  # The level 160 ms after the beat.
        "level_40": at(0.04),  # The level 40 ms after the beat.
        "t_height": t_wave[
            np.abs(t_wave).argmax()
        ],  # The height of the wave after the beat, negative if it points down.
        "t_highest": t_wave.max(),  # The highest point of the wave after the beat.
        "st_bend": st[len(st) // 2] - (st[0] + st[-1]) / 2,  # Whether the signal after the hump bulges up or sags.
        "r_height": beat[zero - int(0.08 * fs) : low + 1].max(),  # The height of the first upward spike.
        "s_depth": beat[low],  # The depth of the dip.
        "hump_width": np.mean(beat[low : low + int(0.2 * fs)] > 0.5 * beat[second]),  # How wide the hump is.
        "size": size,  # The size of the main spike.
        "area_after": beat[
            zero + int(0.06 * fs) : zero + int(0.2 * fs)
        ].mean(),  # The average level after the main spike.
        "rate": 60 / np.median(gaps),  # The heart rate.
        "pr_time": (zero - np.abs(beat[: zero - int(0.08 * fs)]).argmax())
        / fs,  # The time from the wave before the beat to the beat.
        "qt_time": (0.18 + np.abs(t_wave).argmax() / fs)
        / np.sqrt(np.median(gaps)),  # The time to the wave after the beat, corrected for heart rate.
        "splinters": np.abs(np.diff(qrs, 2)).sum() / size,  # How jagged the main spike is.
    }


def balance(x, fs):
    sway = x - x.mean()
    slow, fast = band(sway, fs, 0, 0.3), band(sway, fs, 0.6, 5)
    speed = np.diff(smooth(sway, 0.1 * fs)) * fs
    f, d = spectrum(sway, fs, 15)
    inside = (f >= 0.1) & (f <= 5)
    cumulative = np.cumsum(d[inside]) / (d[inside].sum() + TINY)
    spread = lambda lag: np.log(np.mean((sway[lag:] - sway[:-lag]) ** 2) + TINY)  # noqa: E731
    lags = {seconds: spread(int(seconds * fs)) for seconds in (0.1, 0.2, 0.5, 1, 2, 5)}
    half = len(x) // 2
    turns = np.mean(np.diff(np.sign(speed)) != 0) * fs
    parts = sway[: len(sway) // 6 * 6].reshape(6, -1)
    return {
        "speed": np.log(np.abs(speed).mean() + TINY),  # How fast the body sways, which grows with age.
        "size": np.log(sway.std() + TINY),  # How far the body sways.
        "fast_size": np.log(fast.std() + TINY),  # How strong the fast corrections are.
        "slow_size": np.log(slow.std() + TINY),  # How strong the slow drift is.
        "middle_pitch": f[inside][
            np.searchsorted(cumulative, 0.5)
        ],  # The speed that splits the sway into two equal halves.
        "short_growth": lags[0.5] - lags[0.1],  # How quickly the sway spreads over short times.
        "long_growth": lags[5]
        - lags[1],  # How quickly it spreads over long times, which shows how well it is held back.
        "speed_to_size": np.log(
            (np.abs(speed).mean() + TINY) / (sway.std() + TINY)
        ),  # How fast the sway is for its size.
        "range": np.log(np.ptp(sway) + TINY),  # The distance between the two extremes.
        "pitch_95": f[inside][
            min(inside.sum() - 1, np.searchsorted(cumulative, 0.95))
        ],  # The speed below which 95% of the sway lies.
        "share_1_to_2": np.log(share(f, d, 1, 2, 0.1, 5)),  # How much of the sway happens one or two times a second.
        "share_2_to_5": np.log(share(f, d, 2, 5, 0.1, 5)),  # How much of the sway is faster than that.
        "share_05": np.log(share(f, d, 0.3, 1, 0.1, 5)),  # How much of the sway takes one to three seconds.
        "turns": turns,  # How often the sway changes direction.
        "fastest": np.log(np.quantile(np.abs(speed), 0.98) + TINY),  # The highest speed.
        "speed_peaks": kurtosis(speed),  # Whether there are rare, abrupt corrections.
        "after_1s": lags[1],  # How far the body moves in one second.
        "after_02s": lags[0.2],  # How far the body moves in a fifth of a second.
        "calming": np.log(
            (np.abs(speed[half:]).mean() + TINY) / (np.abs(speed[:half]).mean() + TINY)
        ),  # Whether the sway gets faster or slower.
        "restless_parts": variation(parts.std(axis=1)),  # How much the size of the sway changes between parts.
        "wander": np.log(np.std(parts.mean(axis=1)) + TINY),  # How much the average position moves.
        "smoothness": np.log(
            (np.abs(np.diff(speed)).mean() * fs + TINY) / (np.abs(speed).mean() + TINY)
        ),  # How jerky the sway is for its speed.
        "crossings": np.mean(np.diff(np.sign(sway)) != 0) * fs,  # How often the body passes its average position.
        "order_mix": order_entropy(sway, max(1, int(0.2 * fs))),  # How unpredictable the sway is.
    }


def retina(x, fs):
    # The usual answer of the retina: a small dip after 35 ms (N35), a peak after 50 ms (P50) and a deep dip after 95 ms (N95)
    x = smooth(x, 5)
    x = x - x[: int(0.01 * fs)].mean()
    at = lambda seconds: int(seconds * fs)  # noqa: E731
    n35 = at(0.018) + x[at(0.018) : at(0.042)].argmin()
    p50 = at(0.04) + x[at(0.04) : at(0.07)].argmax()
    n95 = at(0.075) + x[at(0.075) : at(0.135)].argmin()
    peak, dip = x[p50] - x[n35], x[p50] - x[n95]
    rough = np.diff(x, 2)
    f, d = spectrum(x, fs, 0.15)
    half = x > x[n35] + 0.5 * peak
    return {
        "p50_height": peak,  # The height of the main peak, which is low when the retina is ill.
        "n95_depth": dip,  # The depth of the late dip below the peak.
        "p50_time": p50 / fs,  # When the main peak comes.
        "n95_to_p50": dip
        / (abs(peak) + 0.3),  # The late dip compared with the peak, which is small when the nerve is ill.
        "n95_time": n95 / fs,  # When the late dip comes.
        "size": np.log(np.ptp(x) + 0.1),  # The size of the whole answer.
        "n35_depth": x[n35],  # The depth of the first small dip.
        "n35_time": n35 / fs,  # When the first small dip comes.
        "rise": np.diff(x[n35 : p50 + 1]).max() * fs
        if p50 > n35 + 1
        else 0.0,  # How quickly the signal rises to the peak.
        "fall": -np.diff(x[p50 : n95 + 1]).min() * fs,  # How quickly it falls after the peak.
        "p50_width": half[at(0.03) : at(0.09)].mean(),  # How wide the peak is.
        "end_level": x[at(0.14) :].mean(),  # The level at the end.
        "recovery": x[at(0.14) :].mean() - x[n95],  # How far the signal recovers after the late dip.
        "roughness": np.log(np.abs(rough).mean() / (np.ptp(x) + 0.1) + TINY),  # How noisy the signal is for its size.
        "peak_area": np.maximum(0, x[at(0.035) : at(0.075)]).mean(),  # The area of the main peak.
        "dip_area": np.minimum(0, x[at(0.07) : at(0.14)]).mean(),  # The area of the late dip.
        "peak_to_dip_time": (n95 - p50) / fs,  # The time from the peak to the late dip.
        "low_share": share(f, d, 0, 15, 0, 200),  # How much of the signal is slow.
        "high_share": np.log(share(f, d, 30, 100, 0, 200)),  # How much of the signal is fast.
        "bumps": len(find_peaks(x, prominence=0.1 * (np.ptp(x) + TINY))[0]),  # The number of separate peaks.
        "biggest_time": x.argmax() / fs,  # When the highest value comes.
        "lowest_time": x.argmin() / fs,  # When the lowest value comes.
        "normal_shape": correlation(
            x, np.interp(np.arange(len(x)) / fs, [0, 0.02, 0.028, 0.05, 0.095, 0.15], [0, 0, -0.15, 1, -0.7, -0.2])
        ),  # How much the signal looks like the usual answer.
        "level": x.mean(),  # The average level.
    }


def survival(x, fs):
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    gaps = np.diff(beats) / fs if len(beats) > 3 else np.array([0.85, 0.85, 0.85])
    zero, after = int(0.3 * fs), int(0.5 * fs)
    cut = cut_beats(x, beats, zero, after)
    beat = np.median(cut, axis=0)
    beat = beat - np.median(beat[zero - int(0.12 * fs) : zero - int(0.07 * fs)])
    qrs = beat[zero - int(0.1 * fs) : zero + int(0.14 * fs)]
    size = np.ptp(qrs) + TINY
    speed = np.abs(np.gradient(qrs))
    wide = np.flatnonzero(speed >= 0.12 * speed.max())
    t_wave, p_wave = beat[zero + int(0.16 * fs) :], beat[: zero - int(0.1 * fs)]
    t = t_wave[np.abs(t_wave).argmax()]
    st = beat[zero + int(0.12 * fs) : zero + int(0.18 * fs)]
    shapes = np.array([correlation(c, beat) for c in cut])
    t_parts = np.array([np.ptp(c[zero + int(0.16 * fs) :]) for c in cut])
    p_top = np.abs(p_wave - np.median(p_wave)).argmax()
    return {
        "qrs_width": (wide[-1] - wide[0]) / fs,  # How long the main spike lasts, which grows in a weak heart.
        "rate": 60 / np.median(gaps),  # The heart rate.
        "qrs_size": size,  # The size of the main spike.
        "qt_time": (0.16 + np.abs(t_wave).argmax() / fs)
        / np.sqrt(np.median(gaps)),  # The time to the wave after the beat, corrected for heart rate.
        "t_height": t,  # The height of the wave after the beat, negative if it points down.
        "gap_steps": np.log(
            np.sqrt(np.mean(np.diff(gaps) ** 2)) + 1e-3
        ),  # How much the time between beats changes, which falls in a weak heart.
        "odd_beats": np.mean(shapes < 0.8),  # The share of beats with an unusual shape.
        "splinters": np.sum(
            np.diff(np.sign(np.diff(smooth(qrs, 3)))) != 0
        ),  # How often the main spike changes direction, a sign of scars.
        "t_to_qrs": t / size,  # The height of the wave after the beat, compared with the beat.
        "qrs_t_agree": np.sign(qrs.sum())
        * t_wave.sum()
        / (np.abs(t_wave).sum() + TINY),  # Whether the wave after the beat points the same way as the beat.
        "st_level": st.mean(),  # The level between the beat and the wave after it.
        "gap_spread": np.log(np.std(gaps) + 1e-3),  # How much the time between beats varies.
        "p_height": np.ptp(p_wave),  # The height of the wave before the beat, which is missing in atrial fibrillation.
        "p_repeats": np.mean(
            [correlation(c[: len(p_wave)], p_wave) for c in cut]
        ),  # How alike the stretch before each beat is.
        "pr_time": (zero - p_top) / fs,  # The time from the wave before the beat to the beat.
        "t_changes": variation(t_parts),  # How much the wave after the beat varies in height.
        "t_width": np.mean(np.abs(t_wave) > 0.5 * abs(t)),  # How long the wave after the beat lasts.
        "q_depth": min(0, beat[zero - int(0.08 * fs) : zero].min())
        / size,  # The depth of the dip before the main spike, a sign of an old infarction.
        "r_share": max(0, qrs.max()) / size,  # How much of the main spike points up.
        "steepest": speed.max() * fs / size,  # How quickly the main spike rises or falls.
        "early_beats": np.mean(gaps < 0.8 * np.median(gaps)),  # The share of beats that come too early.
        "late_noise": np.log(
            np.std(np.diff(beat[zero + int(0.08 * fs) : zero + int(0.16 * fs)], 2)) + TINY
        ),  # How much fine detail there is at the end of the main spike.
        "beat_repeats": shapes.mean(),  # How alike the beats are.
        "qrs_area": qrs.sum() / fs,  # Whether the main spike is mostly above or below the baseline.
    }


def tremor(x, fs):
    x = band(x, fs, 0.5, 45)
    f, d = spectrum(x, fs, 2)
    s = lambda low, high: np.log(share(f, d, low, high, 1, 45))  # noqa: E731
    line = (f >= 2) & (f <= 40) & ~((f >= 6) & (f <= 14))
    steep, offset = np.polyfit(np.log(f[line]), np.log(d[line] + TINY), 1)

    def above(low, high):
        part = (f >= low) & (f <= high)
        return (np.log(d[part] + TINY) - steep * np.log(f[part]) - offset).max()

    beta = envelope(x, fs, 13, 30)
    bursts = beta > 1.5 * np.median(beta)
    start, end = runs(bursts)
    wave = band(x, fs, 13, 30)
    inside = (f >= 1) & (f <= 30)
    limited = band(x, fs, 1, 30)
    sharp = np.abs(np.diff(limited, 2))
    tops, bottoms = find_peaks(limited)[0], find_peaks(-limited)[0]
    around = lambda places: sharp[np.clip(places - 1, 0, len(sharp) - 1)].mean() if len(places) else TINY  # noqa: E731
    return {
        "theta_share": s(4, 8),  # How strong the slow waves are, which grow in Parkinson's disease.
        "beta_share": s(13, 30),  # How strong the fast waves are.
        "main_rhythm": peak_frequency(
            f, d * f, 5, 13
        ),  # The speed of the resting rhythm, which is slower in Parkinson's disease.
        "slowing": np.log(power(f, d, 1, 8) / power(f, d, 8, 30)),  # Whether slow or fast waves dominate.
        "background_slope": steep,  # How quickly the background gets weaker for faster waves.
        "beta_above": above(13, 30),  # How far the fast waves stand out from the background.
        "theta_to_alpha": np.log(
            power(f, d, 4, 8) / power(f, d, 8, 13)
        ),  # Whether slow or normal resting waves are stronger.
        "beta_burst_length": np.mean(end - start) / fs if len(start) else 0.0,  # How long bursts of fast waves last.
        "alpha_share": s(8, 13),  # How strong the normal resting rhythm is.
        "delta_share": s(1, 4),  # How strong the very slow waves are.
        "gamma_share": s(30, 45),  # How strong the fastest waves are.
        "low_or_high_beta": np.log(
            power(f, d, 13, 20) / power(f, d, 20, 30)
        ),  # Whether the fast waves are in their slow or their fast range.
        "alpha_above": above(7, 13),  # How far the resting rhythm stands out from the background.
        "tremor_share": s(3.5, 6.5),  # How strong waves at the speed of the tremor are.
        "burst_time": bursts.mean(),  # The share of time with bursts of fast waves.
        "beta_waxing": variation(beta),  # How much the fast waves come and go.
        "sharpness_lean": np.log(
            (around(tops) + TINY) / (around(bottoms) + TINY)
        ),  # Whether tops or bottoms of the waves are sharper.
        "median_pitch": f[inside][
            np.searchsorted(np.cumsum(d[inside]), 0.5 * d[inside].sum())
        ],  # The speed that splits the waves into two equal halves.
        "beta_pitch": peak_frequency(f, d * f, 13, 30),  # The speed of the strongest fast wave.
        "size": np.log(x.std() + TINY),  # How large the signal is.
        "spread": entropy(d[inside]),  # How evenly slow and fast waves are mixed.
        "order_mix": order_entropy(x, max(1, fs // 40)),  # How unpredictable the ups and downs are.
        "beta_repeats": similarity(wave, fs / 30, fs / 13)[0],  # How regular the fast waves are.
        "bursts": kurtosis(x),  # Whether there are rare, very large waves.
    }


def gesture(x, fs):
    x = band(x, fs, 20, 450)
    f, d = spectrum(x, fs, 0.25)
    size = np.abs(x)
    level = smooth(size, 0.1 * fs)
    limit = 0.2 * x.std()
    a, b, c = x[:-2], x[1:-1], x[2:]
    dx, ddx = np.diff(x), np.diff(x, 2)
    mobility = dx.std() / (x.std() + TINY)
    r = np.array([np.mean(x[k:] * x[: len(x) - k]) for k in range(5)])
    ar = np.linalg.solve(r[np.abs(np.subtract.outer(range(4), range(4)))] + 1e-6 * (r[0] + TINY) * np.eye(4), r[1:])
    cumulative = np.cumsum(d) / (d.sum() + TINY)
    quarter = len(x) // 4
    return {
        "log_size": np.log(x.std() + TINY),  # How hard the muscle works.
        "average_size": np.log(size.mean() + TINY),  # The average strength of the signal.
        "length": np.log(np.abs(dx).sum() + TINY),  # The length of the line that the signal draws.
        "crossings": np.mean((x[1:] * x[:-1] < 0) & (np.abs(dx) > limit)) * fs,  # How often the signal crosses zero.
        "turns": np.mean((b - a) * (b - c) > limit**2) * fs,  # How often the signal changes direction.
        "median_pitch": f[np.searchsorted(cumulative, 0.5)],  # The pitch that splits the signal into two equal halves.
        "mean_pitch": (f * d).sum() / (d.sum() + TINY),  # The average pitch.
        "quiet_level": np.log(np.quantile(level, 0.1) + TINY),  # How strong the signal is at its calmest.
        "ar_1": ar[0],  # How the signal follows from the sample before it.
        "ar_2": ar[1],  # How it follows from the sample two steps before.
        "ar_3": ar[2],  # How it follows from the sample three steps before.
        "ar_4": ar[3],  # How it follows from the sample four steps before.
        "mobility": mobility,  # The average speed of the signal.
        "complexity": (ddx.std() / (dx.std() + TINY)) / (mobility + TINY),  # How far the signal is from one pure wave.
        "steadiness": variation(level),  # How steady the force is.
        "low_power": np.log(power(f, d, 20, 60)),  # How strong the low pitches are.
        "middle_power": np.log(power(f, d, 60, 150)),  # How strong the middle pitches are.
        "high_power": np.log(power(f, d, 150, 400)),  # How strong the high pitches are.
        "low_or_high": np.log(power(f, d, 20, 80) / power(f, d, 120, 400)),  # Whether low or high pitches dominate.
        "peak_size": np.log(np.quantile(size, 0.99) + TINY),  # How strong the strongest moments are.
        "peakedness": kurtosis(x),  # Whether the signal comes in separate spikes.
        "trend": np.log(
            (level[-quarter:].mean() + TINY) / (level[:quarter].mean() + TINY)
        ),  # Whether the force grows or fades.
        "strong_time": np.mean(level > 0.5 * level.max()),  # The share of time with strong force.
        "log_detector": np.log(
            size + TINY
        ).mean(),  # The usual strength, in which weak moments count as much as strong ones.
    }


def pulse(x, fs):
    clean = band(x, fs, 0.6, 5)
    f, d = spectrum(x, fs, 10)
    repeats, period = similarity(clean, 0.33 * fs, 1.5 * fs)
    rate = fs / period
    peaks = find_peaks(clean, distance=max(1, int(0.6 * period)), prominence=0.3 * clean.std() + TINY)[0]
    gaps = np.diff(peaks) if len(peaks) > 3 else np.array([1, 5, 1, 9])
    heights = clean[peaks] if len(peaks) > 3 else np.array([1.0, 9.0, 1.0])
    count = len(x) // period
    cycles = cut_beats(clean, peaks, period // 2, period // 2)
    beat = cycles.mean(axis=0)
    parts = [similarity(p, 0.8 * period, 1.2 * period)[0] for p in np.array_split(clean, 3)]
    near = sum(power(f, d, k * rate - 0.15, k * rate + 0.15) for k in (1, 2, 3))
    return {
        "repeats": repeats,  # How well the signal repeats from beat to beat.
        "match": np.mean([correlation(c, beat) for c in cycles]),  # How alike the beats are.
        "pulse_share": near / power(f, d, 0.3, 14),  # How much of the signal is the pulse and its overtones.
        "gap_variation": variation(gaps),  # How much the time between peaks varies.
        "lean": skew(clean),  # Whether the tops are shorter than the valleys, as in a clean pulse.
        "worst_part": min(parts),  # How well the worst third repeats.
        "noise": np.log(share(f, d, 5, 14, 0.6, 5)),  # How much fast noise there is.
        "drift": np.log(share(f, d, 0, 0.5, 0.6, 5)),  # How much slow drift there is.
        "height_variation": variation(heights),  # How much the height of the peaks varies.
        "peakedness": kurtosis(clean),  # Whether there are rare, very large waves.
        "spread": entropy(d[(f >= 0.5) & (f <= 8)]),  # How evenly the speeds are mixed.
        "rate": 60 * rate,  # The heart rate.
        "sharpness": sharpness(f, d, 0.6, 4),  # How far one speed stands out.
        "peak_count": len(peaks) / max(1, count),  # Whether the number of peaks fits the rhythm.
        "size": np.log(clean.std() + TINY),  # How large the pulse is.
        "size_to_level": np.log(
            clean.std() / (abs(np.median(x)) + TINY) + TINY
        ),  # How large the pulse is compared with the level of the signal.
        "flat_time": np.mean(
            np.abs(np.diff(x)) < 1e-3 * (np.ptp(x) + TINY)
        ),  # The share of time in which the signal stands still.
        "largest_jump": np.abs(np.diff(x)).max()
        / (np.ptp(clean) + TINY),  # The largest jump between two samples, compared with the pulse.
        "size_changes": variation(
            [p.std() for p in np.array_split(clean, 5)]
        ),  # How much the size of the pulse changes.
        "second_overtone": np.log(
            power(f, d, 2 * rate - 0.15, 2 * rate + 0.15) / power(f, d, rate - 0.15, rate + 0.15)
        ),  # How strong the first overtone of the pulse is.
        "crossings": np.mean(np.diff(np.sign(clean)) != 0)
        * fs
        / rate,  # How often the signal crosses its middle in a beat.
        "order_mix": order_entropy(x, 1),  # How unpredictable the ups and downs are.
        "rise_share": np.mean(
            np.diff(clean) > 0
        ),  # The share of time in which the signal rises, which is short in a clean pulse.
        "level": np.median(x),  # The usual level.
    }


def stress(x, fs):
    f, d = spectrum(x, fs, 15)
    move = band(x, fs, 0.5, 8)
    level = smooth(x, 5 * fs)
    parts = move[: len(move) // 12 * 12].reshape(12, -1).std(axis=1)
    rate = peak_frequency(f, d, 0.8, 3.5)
    peaks = find_peaks(band(x, fs, 0.7, 4), distance=int(0.3 * fs))[0]
    gaps = np.diff(peaks) / fs if len(peaks) > 3 else np.array([1.0, 1.0, 1.0])
    slow = band(x, fs, 0.05, 0.5)
    bumps = find_peaks(slow, prominence=0.02)[0]
    return {
        "movement": np.log(move.std() + TINY),  # How much the signal moves.
        "level": np.median(x),  # The usual level.
        "trend": slope(level),  # Whether the level goes up or down.
        "main_pitch": rate,  # The speed of the strongest rhythm, such as the pulse or the pedals.
        "burstiness": variation(parts),  # Whether the movement is steady or comes in bursts.
        "rhythm": sharpness(f, d, 0.7, 4),  # How far one speed stands out.
        "bumps": len(bumps),  # The number of slow bumps, such as those of sweating.
        "vibration": np.log(power(f, d, 5, 15)),  # How strong fast vibration is.
        "calmest": np.log(parts.min() + TINY),  # How much the signal moves in its calmest part.
        "wildest": np.log(parts.max() + TINY),  # How much it moves in its wildest part.
        "range": np.log(np.ptp(level) + TINY),  # How far the level moves.
        "gap_variation": variation(gaps),  # How irregular the peaks are.
        "peak_rate": 60 / np.median(gaps),  # How many peaks there are in a minute.
        "low_share": np.log(share(f, d, 0.05, 0.5, 0.05, 15)),  # How much of the signal is slow.
        "pulse_share": np.log(share(f, d, 0.8, 3.5, 0.05, 15)),  # How much of the signal has the speed of a pulse.
        "fast_share": np.log(share(f, d, 3.5, 15, 0.05, 15)),  # How much of the signal is fast.
        "repeats": similarity(move, 0.3 * fs, 1.5 * fs)[0],  # How regularly the signal repeats.
        "peakedness": kurtosis(x),  # Whether there are rare, very large values.
        "lean": skew(x),  # Whether there are high peaks or deep dips.
        "highest": np.quantile(x, 0.98),  # The highest level.
        "lowest": np.quantile(x, 0.02),  # The lowest level.
        "roughness": np.log(np.abs(np.diff(x, 2)).mean() + TINY),  # How uneven the signal is from sample to sample.
        "still_time": np.mean(
            np.abs(np.diff(x)) < 0.05 * x.std() + TINY
        ),  # The share of time in which nothing changes.
        "longest_calm": longest(smooth(np.abs(move), fs) < 0.5 * np.abs(move).mean())
        / len(x),  # The longest calm stretch.
    }


FEATURES = {f.__name__: f for f in (age, birth, brugada, balance, retina, survival, tremor, gesture, pulse, stress)}
