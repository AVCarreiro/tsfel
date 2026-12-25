"""24 values for each task of PLAN_FEEDBACK.md that Claude wrote with feedback from cross-validation on the training people.

As in feedback.py: the first eight of each task are those of `once_new.py`, and two rounds of eight followed, each after seeing the results so far.
"""

import numpy as np
import once_new
from once_new import average_beat, pulses, slope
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
    order_entropy,
    peak_frequency,
    power,
    runs,
    share,
    similarity,
    smooth,
    spectrum,
    variation,
)


def brugada_2(x, fs):
    # Round 2: most Brugada patients are missed. The end of the main spike and the level after it matter most, so these follow it closely
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    zero, after = int(0.3 * fs), int(0.5 * fs)
    cut = cut_beats(x, beats, zero, after)
    cut = cut - np.median(cut[:, zero - int(0.12 * fs) : zero - int(0.06 * fs)], axis=1, keepdims=True)
    beat = np.median(cut, axis=0)
    at = lambda seconds: zero + int(round(seconds * fs))  # noqa: E731
    size = np.ptp(beat[at(-0.08) : at(0.12)]) + TINY
    late = beat[at(0.04) : at(0.16)]
    hump = late.argmax()
    fall = late[hump:]
    below = np.flatnonzero(fall < late[hump] - 0.1)
    limb = np.diff(beat[at(0.02) : at(0.14)])
    return {
        "late_size": late.max() / size,  # The highest level 40 to 160 ms after the beat, compared with the beat.
        "fall_time": (below[0] if len(below) else len(fall))
        / fs,  # How long the signal takes to fall by 0.1 mV after the hump, which is long in Brugada syndrome.
        "end_slope": slope(beat[at(0.08) : at(0.16)]),  # Whether the signal falls or rises 80 to 160 ms after the beat.
        "high_minus_later": beat[at(0.08)] - beat[at(0.2)],  # How much higher the signal is at 80 ms than at 200 ms.
        "late_area": np.maximum(0, late).sum() / fs,  # The area above the baseline after the main spike.
        "steepest_climb": limb.max() * fs,  # How quickly the signal climbs back after the dip.
        "highest_beat": np.quantile(
            cut[:, at(0.06) : at(0.12)].mean(axis=1), 0.9
        ),  # The level after the main spike in the most abnormal beats.
        "dip_then_hump": late.max() - beat[at(-0.02) : at(0.06)].min(),  # The distance from the dip to the hump.
    }


def retina_2(x, fs):
    # Round 2: normal eyes are mostly taken for ill ones. The late dip and the times matter a little, so these compare parts of the curve
    raw = x - x[: int(0.01 * fs)].mean()
    x = smooth(raw, 9)
    at = lambda seconds: int(seconds * fs)  # noqa: E731
    p50 = at(0.04) + x[at(0.04) : at(0.07)].argmax()
    n95 = at(0.075) + x[at(0.075) : at(0.135)].argmin()
    size = np.ptp(x) + 0.1
    usual = np.interp(np.arange(len(x)) / fs, [0, 0.02, 0.028, 0.05, 0.095, 0.15], [0, 0, -0.15, 1, -0.7, -0.2])
    fit = (x * usual).sum() / (usual**2).sum()
    return {
        "fit": fit,  # How strongly the usual answer of the retina is present.
        "misfit": np.log(
            np.std(x - fit * usual) / (abs(fit) + 0.1) + TINY
        ),  # How much of the signal the usual answer does not explain.
        "noise": np.log(np.std(raw - x) + 1e-3),  # How much fast noise there is.
        "signal_to_noise": np.log((x[p50] - x[n95] + 0.1) / (np.std(raw - x) + 0.01))
        if x[p50] > x[n95]
        else -3.0,  # The size of the answer compared with the noise.
        "zero_time": (p50 + np.argmax(x[p50 : n95 + 1] < 0))
        / fs,  # When the signal falls back through zero after the peak.
        "early_drift": x[at(0.02)] / size,  # How far the signal has moved before the answer starts.
        "dip_width": np.mean(x[at(0.07) :] < 0.5 * x[n95]),  # How long the late dip stays below half its depth.
        "late_slope": slope(x[at(0.12) :]) / size,  # Whether the signal climbs back or keeps falling at the end.
    }


def gesture_2(x, fs):
    # Round 2: the pinches and opening and closing the hand are mixed up. Only strength and pitch are used, so these describe the pitch mix without strength
    x = band(x, fs, 20, 450)
    f, d = spectrum(x, fs, 0.25)
    level = smooth(np.abs(x), 0.05 * fs)
    part = lambda low, high: np.log(share(f, d, low, high, 20, 450))  # noqa: E731
    fl, dl = spectrum(level, fs, 1)
    cumulative = np.cumsum(d) / (d.sum() + TINY)
    return {
        "share_20": part(20, 45),  # How much of the signal has a pitch of 20 to 45.
        "share_45": part(45, 80),  # The same for 45 to 80.
        "share_80": part(80, 130),  # The same for 80 to 130.
        "share_130": part(130, 200),  # The same for 130 to 200.
        "share_200": part(200, 450),  # The same for 200 to 450.
        "pitch_width": f[np.searchsorted(cumulative, 0.9)]
        - f[np.searchsorted(cumulative, 0.1)],  # How wide the range of pitches is.
        "tremble": np.log(share(fl, dl, 6, 15, 1, 40)),  # How much the force trembles.
        "bursts": np.log(
            np.quantile(level, 0.95) / (np.median(level) + TINY)
        ),  # How far short bursts of force stand out.
    }


def stress_2(x, fs):
    # Round 2: cycling and sprints are mixed up. Sprints alternate hard work and rest, so these look for the change between the two
    move = band(x, fs, 0.5, 8)
    size = smooth(np.abs(move), 3 * fs)
    f, d = spectrum(move, fs, 10)
    halves = np.array_split(x, 2)
    pieces = np.array_split(move, 6)
    pitches = [peak_frequency(*spectrum(p, fs, 10), 0.8, 4) for p in pieces]
    pedal = peak_frequency(f, d, 0.8, 3)
    level = smooth(x, 3 * fs)
    return {
        "hard_or_rest": np.log(
            (np.quantile(size, 0.9) + TINY) / (np.quantile(size, 0.1) + TINY)
        ),  # How different the hardest and the calmest moments are.
        "biggest_change": np.abs(size[8 * fs :] - size[: -8 * fs]).max()
        / (size.mean() + TINY),  # The largest change in movement within eight seconds.
        "hard_time": np.mean(size > 0.6 * size.max()),  # The share of time near the hardest work.
        "pitch_changes": np.std(pitches),  # How much the speed of the rhythm changes.
        "highest_pitch": max(pitches),  # The fastest rhythm in any ten seconds.
        "overtone": np.log(
            power(f, d, 2 * pedal - 0.15, 2 * pedal + 0.15) / power(f, d, pedal - 0.15, pedal + 0.15)
        ),  # How strong the first overtone of the rhythm is.
        "half_change": halves[1].mean()
        - halves[0].mean(),  # How much the level changes from the first to the second half.
        "level_speed": np.log(
            np.abs(level[5 * fs :] - level[: -5 * fs]).max() + TINY
        ),  # The largest change of the level within five seconds.
    }


def balance_2(x, fs):
    # Round 2: nearly solved. Speed and size matter most, so these measure the size of the sway at each speed
    sway = x - x.mean()
    f, d = spectrum(sway, fs, 10)
    size = lambda low, high: np.log(power(f, d, low, high))  # noqa: E731
    speed = np.diff(smooth(sway, 0.1 * fs)) * fs
    parts = sway[: len(sway) // 6 * 6].reshape(6, -1)
    return {
        "size_01": size(0.1, 0.35),  # How large the sway of three to ten seconds is.
        "size_035": size(0.35, 0.8),  # The same for one to three seconds.
        "size_08": size(0.8, 1.5),  # The same for about one second.
        "size_15": size(1.5, 3),  # The same for a third to two thirds of a second.
        "size_3": size(3, 8),  # The same for faster trembling.
        "calmest_part": np.log(parts.std(axis=1).min() + TINY),  # The size of the sway in the calmest five seconds.
        "usual_speed": np.log(np.median(np.abs(speed)) + TINY),  # The usual speed, without the fastest moments.
        "place": np.median(x),  # Where the body leans on average.
    }


def birth_2(x, fs):
    # Round 2: every low value is missed and nothing stands out. Drops, rises and short changes help a little, so these combine them
    usual = np.quantile(x, 0.6)
    calm = smooth(x, 4 * fs)
    away = calm - usual
    start, end = runs(away < -10)
    drops = [(a, b) for a, b in zip(start, end, strict=True) if b - a > 10 * fs]
    speed = np.diff(calm) * fs
    fast = x - smooth(x, 10 * fs)
    quiet = np.abs(away) < 10
    third = np.array_split(calm, 3)
    pause = np.diff([a for a, _ in drops]) / fs if len(drops) > 1 else np.array([1200.0])
    return {
        "drop_size": np.median([-away[a:b].min() * (b - a) / fs for a, b in drops])
        if drops
        else 0.0,  # The usual size of a drop, depth times length.
        "time_between_drops": np.log(np.median(pause)),  # The usual time from one drop to the next.
        "quiet_changes": np.log(np.std(fast[quiet]) + 0.01)
        if quiet.any()
        else 0.0,  # How much the heart rate changes from moment to moment outside the drops.
        "drop_changes": np.log(np.std(fast[~quiet]) + 0.01)
        if (~quiet).any()
        else 0.0,  # The same within the drops and rises.
        "fall_or_climb": np.log(
            (np.quantile(speed, 0.99) + 0.01) / (-np.quantile(speed, 0.01) + 0.01)
        ),  # Whether it climbs faster than it falls.
        "level_change": np.quantile(third[2], 0.6)
        - np.quantile(third[0], 0.6),  # How the usual level changes from the first to the last third.
        "below_usual": np.mean(away < -15),  # The share of time well below the usual level.
        "above_usual": np.mean(away > 10),  # The share of time above the usual level.
    }


def pulse_2(x, fs):
    # Round 2: usable windows are often rejected. How alike the beats are matters most, so these ask whether the pulse can still be read
    clean = band(x, fs, 0.7, 4)
    clean = clean / (envelope(x, fs, 0.7, 4) + 0.3 * clean.std() + TINY)  # so that one large wave does not decide
    repeats, period = similarity(clean, 0.33 * fs, 1.5 * fs)
    twice, _ = similarity(clean, 1.8 * period, 2.2 * period)
    parts = [similarity(p, 0.33 * fs, 1.3 * fs) for p in np.array_split(clean, 3)]
    f, d = spectrum(clean, fs, 10)
    rate, main = fs / period, peak_frequency(f, d, 0.7, 3.5)
    peaks = find_peaks(clean, distance=max(1, int(0.6 * period)))[0]
    gaps = np.diff(peaks) / period if len(peaks) > 3 else np.array([0.5, 1.5, 0.5])
    cycles = cut_beats(clean, peaks, period // 2, period // 2)
    beat = np.median(cycles, axis=0)
    return {
        "even_repeats": repeats,  # How well the rhythm repeats when all waves are made equally large.
        "two_beats": twice,  # How well it repeats after two beats.
        "best_part": max(v for v, _ in parts),  # How well the best third repeats.
        "same_rate": np.std([fs / p for _, p in parts]),  # Whether the three thirds agree on the heart rate.
        "two_ways": abs(rate - main),  # Whether two ways to measure the heart rate agree.
        "usual_match": np.median(
            [correlation(c, beat) for c in cycles]
        ),  # How alike the beats usually are, without the worst ones.
        "good_gaps": np.mean(np.abs(gaps - 1) < 0.15),  # The share of beats that come on time.
        "one_rhythm": power(f, d, main - 0.2, main + 0.2)
        / power(f, d, 0.7, 4),  # How much of the signal belongs to one heart rate.
    }


def age_2(x, fs):
    # Round 2: the middle group is mixed up with both others. Heart rate changes and the shape of the wave both help, so these refine both
    clean = band(x, fs, 0.3, 20)
    starts = pulses(x, fs)
    gaps = np.diff(starts) / fs
    good = np.abs(gaps - np.median(gaps)) < 0.25 * np.median(gaps)
    gaps = gaps[good] if good.sum() > 5 else np.full(6, 0.9)
    trend = np.interp(np.arange(len(gaps)), np.arange(0, len(gaps), 3), gaps[::3])
    beat, _ = average_beat(clean, fs, starts, 0.2, 0.65)
    zero = int(0.2 * fs)
    beat = (beat - beat.min()) / (np.ptp(beat) + TINY)
    bend = np.gradient(np.gradient(smooth(beat, 3)))
    first = zero - int(0.06 * fs) + bend[zero - int(0.06 * fs) : zero + int(0.05 * fs)].argmax()
    a = bend[first] + TINY
    b_at = first + bend[first : first + int(0.12 * fs)].argmin()
    top = zero + beat[zero : zero + int(0.3 * fs)].argmax()
    late = beat[top + int(0.08 * fs) : top + int(0.35 * fs)]
    steps = np.abs(np.diff(gaps))
    return {
        "usual_step": np.log(
            np.median(steps) / np.median(gaps) + 1e-3
        ),  # The usual change from one beat to the next, compared with the time between beats.
        "largest_steps": np.log(
            np.quantile(steps, 0.9) / np.median(gaps) + 1e-3
        ),  # The largest changes from one beat to the next.
        "breath_part": np.log(np.std(gaps - trend) + 1e-3),  # The changes in heart rate that last only a few beats.
        "first_dip": bend[b_at] / a,  # How sharply the rise is slowed down, which weakens with stiff arteries.
        "later_bends": (
            bend[b_at : b_at + int(0.12 * fs)].max() - bend[b_at + int(0.05 * fs) : b_at + int(0.2 * fs)].min()
        )
        / a,  # How strong the later bends of the wave are, which come from its echo.
        "notch": late.max() - late.min() if len(late) else 0.0,  # How deep the fall after the top is.
        "fall_area": beat[top : top + int(0.4 * fs)].mean(),  # How long the wave stays high after its top.
        "shoulder": beat[zero + int(0.1 * fs)]
        - beat[zero + int(0.2 * fs)],  # Whether the wave is higher early or late in the beat.
    }


def tremor_2(x, fs):
    # Round 2: many controls are taken for patients. Slow waves and the speed of the resting rhythm matter most, so these measure slowing more finely
    x = band(x, fs, 0.5, 45)
    f, d = spectrum(x, fs, 4)
    part = lambda low, high: np.log(share(f, d, low, high, 2, 30))  # noqa: E731
    middle = (f >= 4) & (f <= 14)
    slow = (f >= 1) & (f <= 7)
    theta, alpha = envelope(x, fs, 4, 7.5), envelope(x, fs, 7.5, 13)
    return {
        "low_theta": part(4, 5.5),  # How strong waves of 4 to 5.5 a second are.
        "high_theta": part(5.5, 7.5),  # The same for 5.5 to 7.5 a second.
        "low_alpha": part(7.5, 9.5),  # The same for 7.5 to 9.5 a second.
        "high_alpha": part(9.5, 12.5),  # The same for 9.5 to 12.5 a second.
        "rhythm_centre": (f * d)[middle].sum() / d[middle].sum(),  # The average speed of the resting waves.
        "slow_slope": np.polyfit(np.log(f[slow]), np.log(d[slow] + TINY), 1)[
            0
        ],  # How quickly the slowest waves lose strength with speed.
        "slow_time": np.mean(theta > alpha),  # The share of time in which slow waves are stronger than normal ones.
        "theta_bursts": np.log(
            np.quantile(theta, 0.95) / (np.median(theta) + TINY)
        ),  # How far bursts of slow waves stand out.
    }


def survival_2(x, fs):
    # Round 2: scores are near chance. Width, rate, the later wave and heart rate changes are used, so these measure them in other ways
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    gaps = np.diff(beats) / fs if len(beats) > 3 else np.array([0.85, 0.85, 0.85])
    zero = int(0.3 * fs)
    cut = cut_beats(x, beats, zero, int(0.5 * fs))
    beat = np.median(cut, axis=0)
    beat = beat - np.median(beat[zero - int(0.12 * fs) : zero - int(0.07 * fs)])
    qrs, t_wave = np.abs(beat[zero - int(0.1 * fs) : zero + int(0.14 * fs)]), beat[zero + int(0.16 * fs) :]
    top = np.abs(t_wave).argmax()
    end = top + np.argmax(np.abs(np.append(t_wave[top:], 0)) < 0.3 * abs(t_wave[top]))
    gap_shape = np.sort(gaps)
    f, d = spectrum(x, fs, 4)
    return {
        "qrs_mean_width": qrs.sum()
        / (qrs.max() + TINY)
        / fs,  # The width of the main spike as its area divided by its height.
        "t_end": (0.16 + end / fs)
        / np.sqrt(np.median(gaps)),  # When the wave after the beat ends, corrected for heart rate.
        "t_fall": (end - top) / fs,  # How long that wave takes to fall, a sign of uneven recovery of the heart.
        "gap_range": np.log(
            (gap_shape[int(0.8 * len(gaps))] - gap_shape[int(0.2 * len(gaps))]) / np.median(gaps) + 1e-3
        ),  # The usual spread of the time between beats, without rare beats.
        "steps_usual": np.log(
            np.median(np.abs(np.diff(gaps))) + 1e-3
        ),  # The usual change from beat to beat, without rare beats.
        "beat_noise": np.log(
            np.median((cut - np.median(cut, axis=0)).std(axis=1)) / (qrs.max() + TINY) + 1e-3
        ),  # How much each beat differs from the usual one.
        "fast_share": np.log(share(f, d, 15, 40, 0.5, 40)),  # How much of the signal is fast.
        "t_area": t_wave.sum() / fs,  # The area of the wave after the beat.
    }


def brugada_3(x, fs):
    # Round 3: the slope at the end of the beat and the level at 80 against 200 ms gained most, but most patients are still missed. These refine that part
    x = band(x, fs, 0.5, 40)
    cut = cut_beats(x, heart_beats(x, fs), int(0.3 * fs), int(0.5 * fs))
    zero = int(0.3 * fs)
    cut = cut - np.median(cut[:, zero - int(0.12 * fs) : zero - int(0.06 * fs)], axis=1, keepdims=True)
    at = lambda seconds: zero + int(round(seconds * fs))  # noqa: E731
    beat = np.median(cut, axis=0)
    size = np.ptp(beat[at(-0.08) : at(0.12)]) + TINY
    falls = cut[:, at(0.08)] - cut[:, at(0.2)]
    st = beat[at(0.06) : at(0.2)]
    line = np.linspace(st[0], st[-1], len(st))
    t_wave = beat[at(0.2) : at(0.45)]
    return {
        "fall_to_size": (beat[at(0.08)] - beat[at(0.2)]) / size,  # The fall from 80 to 200 ms, compared with the beat.
        "largest_fall": np.quantile(falls, 0.9),  # The same fall in the most abnormal beats, in mV.
        "early_fall": beat[at(0.06)] - beat[at(0.12)],  # The fall from 60 to 120 ms.
        "late_fall": beat[at(0.12)] - beat[at(0.2)],  # The fall from 120 to 200 ms.
        "arch": (st - line).mean() / size,  # Whether the signal bulges up or sags between 60 and 200 ms.
        "ratio_40": beat[at(0.08)]
        / (abs(beat[at(0.12)]) + 0.05),  # The level at 80 ms against that 40 ms later, a rule used by doctors.
        "t_side": t_wave[np.abs(t_wave).argmax()]
        * np.sign(beat[at(0.08)]),  # Whether the later wave points away from the level after the beat.
        "steepest_fall": np.diff(beat[at(0.04) : at(0.2)]).min()
        * fs,  # How quickly the signal falls after the main spike.
    }


def retina_3(x, fs):
    # Round 3: size against noise and the fit helped a little. These describe the noise by speed and the peak in more detail
    raw = x - x[: int(0.01 * fs)].mean()
    x = smooth(raw, 9)
    at = lambda seconds: int(seconds * fs)  # noqa: E731
    p50 = at(0.04) + x[at(0.04) : at(0.07)].argmax()
    n95 = at(0.075) + x[at(0.075) : at(0.135)].argmin()
    f, d = spectrum(raw, fs, len(raw) / fs)
    part = lambda low, high: np.log(power(f, d, low, high))  # noqa: E731
    half = x[at(0.03) : at(0.09)] > 0.5 * x[p50]
    return {
        "slow_power": part(5, 20),  # The strength of slow waves, which carry the late dip.
        "peak_power": part(20, 45),  # The strength of the waves that form the peak.
        "fast_power": part(60, 200),  # The strength of fast noise.
        "peak_width": half.sum() / fs,  # How long the peak lasts.
        "peak_to_dip_time": (n95 - p50) / fs,  # The time from the peak to the late dip.
        "rise": (x[p50] - x[at(0.03)]) / ((p50 - at(0.03)) / fs) / 100,  # How quickly the peak rises.
        "peak_sum": np.maximum(0, x[at(0.035) : at(0.075)]).sum() / fs * 1000,  # The area of the peak.
        "dip_sum": np.minimum(0, x[at(0.075) : at(0.14)]).sum() / fs * 1000,  # The area of the late dip.
    }


def gesture_3(x, fs):
    # Round 3: the shares of pitch help. Hand close and the pinches are still mixed up, so these refine pitch and how the force builds up
    x = band(x, fs, 20, 450)
    f, d = spectrum(x, fs, 0.25)
    logs = np.log(d[(f >= 24) & (f <= 400)] + TINY)
    level = np.log(smooth(np.abs(x), 0.1 * fs) + TINY)
    first, middle, last = (part.mean() for part in np.array_split(level, 3))
    size = np.log(np.std(np.diff(x)) + TINY)
    part = lambda low, high: np.log(power(f, d, low, high))  # noqa: E731
    return {
        "change_size": size,  # The size of fast changes, on a log scale.
        "power_100": part(80, 160),  # The strength of pitches of 80 to 160.
        "power_40": part(20, 60),  # The strength of pitches of 20 to 60.
        "power_300": part(200, 400),  # The strength of pitches of 200 to 400.
        "early_to_middle": first - middle,  # Whether the force is lower at the start than in the middle.
        "late_to_middle": last - middle,  # Whether it falls at the end.
        "force_spread": level.std(),  # How much the force varies.
        "flatness": logs.mean() - np.log(np.exp(logs).mean()),  # Whether all pitches are equally strong.
    }


def stress_3(x, fs):
    # Round 3: the fastest rhythm separates sprints. These follow the rhythm in short pieces and look for the pedal speed of hard sprints
    move = band(x, fs, 0.5, 8)
    pieces = np.array_split(move, 12)
    spectra = [spectrum(p, fs, 5) for p in pieces]
    pitches = np.array([peak_frequency(f, d, 0.8, 4) for f, d in spectra])
    sizes = np.array([p.std() for p in pieces]) + TINY
    f, d = spectrum(move, fs, 10)
    fast = np.array([share(*s, 1.7, 3, 0.8, 4) for s in spectra])
    steady = [similarity(p, 0.3 * fs, 1.3 * fs)[0] for p in pieces]
    return {
        "hardest_pitch": pitches[sizes.argmax()],  # The rhythm in the five seconds with most movement.
        "calmest_pitch": np.quantile(pitches, 0.1),  # The slowest rhythm in any five seconds.
        "fast_time": np.mean(pitches > 1.6),  # The share of time with a fast rhythm.
        "most_fast": fast.max(),  # The strongest fast rhythm in any five seconds.
        "fast_share": np.log(share(f, d, 1.6, 3, 0.8, 4)),  # How much of the movement is fast pedalling.
        "steady_pedal": np.median(steady),  # How evenly the movement repeats within five seconds.
        "size_pitch_together": correlation(
            np.log(sizes), pitches
        ),  # Whether the rhythm speeds up when the movement grows.
        "largest_piece": np.log(sizes.max()),  # The movement in the most active five seconds.
    }


def birth_3(x, fs):
    # Round 3: scores stay near chance. Low values may only show at the end or at finer time scales, so these look there
    calm = smooth(x, 4 * fs)
    minutes = calm[: len(calm) // int(60 * fs) * int(60 * fs)].reshape(-1, int(60 * fs))
    usual = np.quantile(calm, 0.6)
    short = np.diff(calm[:: int(4 * fs)])
    f, d = spectrum(calm - calm.mean(), fs, 256)
    last = calm[-int(300 * fs) :]
    half = len(calm) // 2
    return {
        "minute_range": np.median(np.ptp(minutes, axis=1)),  # The usual range within a minute.
        "calm_minutes": np.mean(np.ptp(minutes, axis=1) < 5),  # The share of minutes almost without change.
        "short_steps": np.log(np.median(np.abs(short)) + 0.01),  # The usual change within four seconds.
        "last_minutes": np.median(last) - usual,  # How the last five minutes compare with the usual level.
        "late_drops": np.minimum(0, calm[half:] - usual).mean()
        - np.minimum(0, calm[:half] - usual).mean(),  # Whether the drops grow in the second half.
        "slow_waves": np.log(
            share(f, d, 0.004, 0.03, 0.004, 0.12)
        ),  # How much of the change is slower than half a minute.
        "lean": skew(calm),  # Whether it moves further below the usual level than above it.
        "order": order_entropy(calm, int(4 * fs)),  # How irregular the changes are.
    }


def balance_3(x, fs):
    # Round 3: round two did not help, so these are simple and robust: how far and how quickly the body moves in both directions
    sway = smooth(x - x.mean(), 0.1 * fs)
    speed = np.diff(sway) * fs
    seconds = [1, 4]
    moved = [np.sqrt(np.mean((sway[int(s * fs) :] - sway[: -int(s * fs)]) ** 2)) for s in seconds]
    size = np.quantile(np.abs(sway), [0.5, 0.95])
    return {
        "moved_1": np.log(moved[0] + TINY),  # How far the body moves within a second.
        "moved_4": np.log(moved[1] + TINY),  # How far it moves within four seconds.
        "growth": np.log(moved[1] / (moved[0] + TINY) + TINY),  # How much further it moves in four seconds than in one.
        "fast_moments": np.log(np.quantile(np.abs(speed), 0.95) + TINY),  # The speed in the fastest moments.
        "far_moments": np.log(size[1] / (size[0] + TINY) + TINY),  # How far the largest sway goes beyond the usual one.
        "turns": np.mean(np.diff(np.sign(speed)) != 0) * fs,  # How often the body changes direction in a second.
        "acceleration": np.log(np.std(np.diff(speed)) * fs + TINY),  # How abruptly the movement changes.
        "speed_peaks": np.log(kurtosis(speed) + 4),  # Whether the speed has rare peaks.
    }


def pulse_3(x, fs):
    # Round 3: evenly repeating beats gained most. These repeat that idea with other limits and in shorter pieces
    clean = band(x, fs, 0.7, 6)
    slow = band(x, fs, 0.7, 2.5)
    even = lambda v: v / (smooth(np.abs(v), 1.5 * fs) + 0.2 * v.std() + TINY)  # noqa: E731
    clean, slow = even(clean), even(slow)
    step = int(2.5 * fs)
    pieces = [similarity(slow[a : a + 2 * step], 0.4 * fs, 1.4 * fs) for a in range(0, len(x) - 2 * step + 1, step)]
    values = np.array([v for v, _ in pieces])
    periods = np.array([p for _, p in pieces])
    repeats, period = similarity(clean, 0.4 * fs, 1.4 * fs)
    thrice, _ = similarity(clean, 2.8 * period, 3.2 * period)
    f, d = spectrum(clean, fs, 5)
    tops = find_peaks(slow, prominence=0.5)[0]
    signs = np.diff(np.flatnonzero(np.diff(np.sign(slow)) > 0)) / fs
    return {
        "usual_piece": np.median(values),  # How well the rhythm repeats in the usual five seconds.
        "worst_piece": values.min(),  # The same in the worst five seconds.
        "period_spread": np.ptp(periods)
        / np.median(periods),  # How much the time between beats differs from piece to piece.
        "finer_repeats": repeats,  # How well it repeats when the shape of each beat counts too.
        "three_beats": thrice,  # How well it repeats after three beats.
        "rhythm_entropy": entropy(d[(f >= 0.7) & (f <= 6)]),  # How spread out the pitches are.
        "gap_changes": variation(signs) if len(signs) > 3 else 1.0,  # How much the time from wave to wave varies.
        "missing_beats": len(tops) * period / len(x),  # Whether there are as many waves as the rhythm predicts.
    }


def age_3(x, fs):
    # Round 3: the fall after the top and the usual beat-to-beat change gained most. These describe the late part of the wave and slower changes
    clean = band(x, fs, 0.3, 20)
    starts = pulses(x, fs)
    gaps = np.diff(starts) / fs
    good = np.abs(gaps - np.median(gaps)) < 0.25 * np.median(gaps)
    gaps = gaps[good] if good.sum() > 5 else np.full(6, 0.9)
    beat, _ = average_beat(clean, fs, starts, 0.2, 0.65)
    zero = int(0.2 * fs)
    beat = (beat - beat.min()) / (np.ptp(beat) + TINY)
    at = lambda seconds: beat[zero + int(seconds * fs)]  # noqa: E731
    speed = np.gradient(smooth(beat, 3)) * fs
    top = zero + beat[zero : zero + int(0.3 * fs)].argmax()
    fall = speed[top : top + int(0.3 * fs)]
    steps = np.diff(gaps)
    return {
        "level_300": at(0.3),  # The height of the wave 300 ms after its start.
        "level_400": at(0.4),  # The height 400 ms after its start.
        "steepest_rise": speed[zero - int(0.05 * fs) : top + 1].max(),  # How quickly the wave rises.
        "steepest_fall": fall.min(),  # How quickly it falls after its top.
        "second_rise": speed[
            top + int(0.08 * fs) : top + int(0.3 * fs)
        ].max(),  # Whether the wave rises again, as in young arteries.
        "top_width": np.mean(beat[zero:] > 0.8),  # How long the wave stays near its top.
        "steps_to_spread": np.log(
            (np.median(np.abs(steps)) + 1e-3) / (np.std(gaps) + 1e-3)
        ),  # How much of the change happens from beat to beat.
        "large_changes": np.mean(
            np.abs(steps) > 0.05
        ),  # The share of beats that change by more than 50 ms, a common measure of a young heart.
    }


def tremor_3(x, fs):
    # Round 3: waves of 5.5 to 7.5 a second and the slope of the slowest waves gained most, but many controls are still missed. These refine both
    x = band(x, fs, 0.5, 45)
    f, d = spectrum(x, fs, 4)
    logs = np.log(d + TINY)
    away = ((f >= 2) & (f <= 4)) | ((f >= 14) & (f <= 30))
    line = np.polyfit(np.log(f[away]), logs[away], 1)
    bumps = lambda low, high: (logs - np.polyval(line, np.log(np.maximum(f, 0.1))))[(f >= low) & (f <= high)]  # noqa: E731
    theta, alpha = bumps(4, 7.5), bumps(7.5, 13)
    pitches = [peak_frequency(*spectrum(p, fs, 2), 4, 13) for p in np.array_split(x, 5)]
    part = lambda low, high: power(f, d, low, high)  # noqa: E731
    middle = (f >= 4) & (f <= 13)
    return {
        "theta_bump": theta.mean(),  # How far slow waves stand out from the background.
        "alpha_bump": alpha.max(),  # How far the normal resting rhythm stands out.
        "bump_difference": theta.max() - alpha.max(),  # Which of the two stands out more.
        "delta_to_theta": np.log(part(1, 4) / part(4, 7.5)),  # The slowest waves compared with slow ones.
        "theta_to_beta": np.log(part(4, 7.5) / part(13, 30)),  # Slow waves compared with fast ones.
        "pitch_of_pieces": np.median(pitches),  # The usual speed of the resting rhythm in two-second pieces.
        "pitch_changes": np.std(pitches),  # How much that speed changes.
        "rhythm_spread": entropy(d[middle]),  # How spread out the speeds of the resting waves are.
    }


def survival_3(x, fs):
    # Round 3: only the width of the main spike clearly helps. These refine it and add the wave before the beat, whose changes show a strained atrium
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    zero = int(0.3 * fs)
    cut = cut_beats(x, beats, zero, int(0.5 * fs))
    beat = np.median(cut, axis=0)
    beat = beat - np.median(beat[zero - int(0.12 * fs) : zero - int(0.07 * fs)])
    qrs = beat[zero - int(0.1 * fs) : zero + int(0.14 * fs)]
    height = np.abs(qrs)
    peak = height.argmax()
    before = beat[zero - int(0.25 * fs) : zero - int(0.08 * fs)]
    t_wave = beat[zero + int(0.16 * fs) :]
    centre = np.arange(len(qrs)) - (np.arange(len(qrs)) * height).sum() / (height.sum() + TINY)
    return {
        "qrs_spread": np.sqrt((centre**2 * height).sum() / (height.sum() + TINY))
        / fs,  # How far the main spike spreads in time.
        "after_peak": height[peak:].sum()
        / (height.sum() + TINY),  # How much of the main spike follows its highest point.
        "width_half": np.mean(height > 0.5 * height.max()),  # How long the main spike stays above half its height.
        "width_low": np.mean(height > 0.15 * height.max()),  # The same for 15% of its height.
        "p_dip": before.min(),  # The dip in the wave before the beat, deep when the left atrium is strained.
        "p_area": np.abs(before - np.median(before)).sum() / fs,  # The size of the wave before the beat.
        "t_flat": np.log(
            np.ptp(t_wave) / (np.ptp(qrs) + TINY) + 1e-3
        ),  # How flat the wave after the beat is compared with the beat.
        "beat_sizes": variation(
            np.ptp(cut[:, zero - int(0.1 * fs) : zero + int(0.14 * fs)], axis=1)
        ),  # How much the beats differ in size.
    }


def together(task, *rounds):
    def features(x, fs):
        parts = [list(once_new.FEATURES[task](x, fs).items())[:8], *(part(x, fs).items() for part in rounds)]
        return {f"{n}:{name}": value for n, part in enumerate(parts, 1) for name, value in part}

    return features


FEATURES = {
    "age": together("age", age_2, age_3),
    "birth": together("birth", birth_2, birth_3),
    "brugada": together("brugada", brugada_2, brugada_3),
    "balance": together("balance", balance_2, balance_3),
    "retina": together("retina", retina_2, retina_3),
    "survival": together("survival", survival_2, survival_3),
    "tremor": together("tremor", tremor_2, tremor_3),
    "gesture": together("gesture", gesture_2, gesture_3),
    "pulse": together("pulse", pulse_2, pulse_3),
    "stress": together("stress", stress_2, stress_3),
}
