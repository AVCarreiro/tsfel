"""24 values per task that Claude wrote with feedback from cross-validation on the training people.

The first eight of each task are those of `once.py`. The next eight were written after seeing the results of the first eight, and the
last eight after seeing the results of the sixteen. As in `once.py`, the comment after each value is the sentence that explains it.
"""

import numpy as np
import once
from scipy.signal import find_peaks
from scipy.stats import kurtosis
from tools import (
    TINY,
    band,
    correlation,
    cut_beats,
    entropy,
    envelope,
    heart_beats,
    longest,
    peak_frequency,
    power,
    runs,
    share,
    sharpness,
    similarity,
    smooth,
    spectrum,
    variation,
)  # fmt: skip


def rhythm_2(x, fs):
    # Round 2: fibrillation and flutter are the only classes that are mixed up
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    gaps = np.diff(beats) / fs if len(beats) > 3 else np.array([1.0, 1.0, 1.0])
    before, after = int(0.1 * fs), int(0.4 * fs)
    cut = cut_beats(x, beats, before, after)
    beat = np.median(cut, axis=0) * np.hanning(before + after) ** 0.25
    rest = x.copy()
    for b in beats:
        if b >= before and b + after <= len(x):
            rest[b - before : b + after] -= beat
    limit = 3 * np.median(np.abs(rest)) + TINY
    rest = band(np.clip(rest, -limit, limit), fs, 3, 30)  # the waves of the atria, with little left of the beats
    f, d = spectrum(rest, fs, 6)
    main = peak_frequency(f, d, 3.5, 9)
    comb = sum(power(f, d, k * main - 0.35, k * main + 0.35) for k in (1, 2, 3))
    grids = [np.mean(np.abs(gaps / p - np.round(gaps / p))) for p in np.arange(0.17, 0.27, 0.004)]
    counts = np.sort(np.bincount((gaps / 0.04).astype(int)))[::-1]
    steady = np.abs(np.diff(gaps)) < 0.03
    parts = [similarity(p, 0.16 * fs, 0.28 * fs) for p in np.array_split(rest, 4)]
    return {
        "atrial_comb": comb / power(f, d, 3, 30),  # How much of the waves between beats is one pitch and its overtones.
        "atrial_repeats": similarity(rest, 0.16 * fs, 0.28 * fs)[
            0
        ],  # How well the waves repeat once the beats are taken away.
        "atrial_repeats_worst": min(v for v, _ in parts),  # The same in the least regular quarter.
        "atrial_pitch_spread": np.std([fs / delay for _, delay in parts]),  # How much the speed of these waves changes.
        "atrial_size": np.log(rest.std() + TINY),  # How large these waves are.
        "best_grid": min(grids),  # How well the times between beats fit whole numbers of one wave of any flutter speed.
        "common_gaps": counts[:2].sum()
        / len(gaps),  # The share of times between beats that have one of the two usual lengths.
        "steady_run": longest(steady) / len(gaps),  # The longest run of beats with equal spacing.
    }


def heart_2(x, fs):
    # Round 2: infarction is mixed up with normal and with ST/T change, and the shape of the main spike matters most
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    zero, after = int(0.3 * fs), int(0.45 * fs)
    beat = np.median(cut_beats(x, beats, zero, after), axis=0)
    beat = beat - np.median(beat[zero - int(0.1 * fs) : zero - int(0.05 * fs)])
    qrs, t_wave = beat[zero - int(0.06 * fs) : zero + int(0.09 * fs)], beat[zero + int(0.16 * fs) :]
    size = np.ptp(qrs) + TINY
    st = beat[zero + int(0.08 * fs) : zero + int(0.2 * fs)]
    return {
        "r_share": max(0, qrs.max()) / size,  # How much of the main spike points up.
        "early_force": beat[zero - int(0.05 * fs) : zero].sum()
        / fs,  # Whether the first part of the main spike points up or down.
        "late_force": beat[zero + int(0.03 * fs) : zero + int(0.08 * fs)].sum()
        / fs,  # Whether the last part of the main spike points up or down.
        "t_lowest": t_wave.min(),  # The lowest point of the wave after the beat.
        "t_highest": t_wave.max(),  # The highest point of the wave after the beat.
        "st_bend": st[len(st) // 2] - (st[0] + st[-1]) / 2,  # Whether the signal after the beat bulges up or sags.
        "half_width": np.mean(np.abs(qrs) > 0.5 * np.abs(qrs).max()),  # How wide the main spike is at half its height.
        "splinters": np.abs(np.diff(qrs, 2)).sum() / size,  # How jagged the main spike is.
    }


def murmur_2(x, fs):
    # Round 2: the first pause of the heartbeat separates best, but most murmurs are still missed, so these look for faint ones
    x = band(x, fs, 25, 450)
    level = smooth(envelope(x, fs, 25, 150), 0.03 * fs)
    _, cycle = similarity(level, 0.35 * fs, 1.2 * fs)
    number = max(1, len(level) // cycle)
    fold = lambda v: np.median(v[: number * cycle].reshape(number, cycle), axis=0)  # noqa: E731
    low_cycle = fold(level)
    start = low_cycle.argmax()
    low_cycle = np.roll(low_cycle, -start)
    a, b = int(0.2 * cycle), int(0.8 * cycle)
    second, margin = a + low_cycle[a:b].argmax(), int(0.08 * cycle)
    parts = [
        slice(margin, max(margin + 3, second - margin)),
        slice(second + margin, max(second + margin + 3, cycle - margin)),
    ]
    systole, diastole = parts[::-1] if second > cycle / 2 else parts
    levels = {}
    for low, high in ((60, 120), (120, 200), (200, 300), (300, 440)):
        folded = np.log(np.roll(fold(smooth(envelope(x, fs, low, high), 0.02 * fs)), -start) + TINY)
        levels[low] = np.median(folded[systole]), np.median(folded[diastole]), folded[systole].min(), folded.max()
    return {
        "systole_60": levels[60][0]
        - levels[60][1],  # How much louder pitches of 60 to 120 are in the first pause than in the second.
        "systole_120": levels[120][0] - levels[120][1],  # The same for pitches of 120 to 200.
        "systole_200": levels[200][0] - levels[200][1],  # The same for pitches of 200 to 300.
        "systole_300": levels[300][0] - levels[300][1],  # The same for pitches of 300 to 440.
        "faintest_systole": levels[120][2]
        - levels[120][1],  # Whether even the quietest moment of the first pause is louder than the second.
        "systole_to_sound": levels[120][0]
        - levels[120][3],  # How loud the first pause is compared with the heart sounds.
        "systole_pitch": levels[200][0] - levels[60][0],  # Whether the sound in the first pause is high or low.
        "diastole_to_sound": levels[120][1]
        - levels[120][3],  # How loud the second pause is compared with the heart sounds.
    }


def voice_2(x, fs):
    # Round 2: no value separates the voices yet, so these look at other properties of the voice
    x = x - x.mean()
    _, period = similarity(band(x, fs, 60, 900), fs / 400, fs / 70)
    f0 = fs / period
    f, d = spectrum(x, fs, 0.128)
    loud = envelope(x, fs, 60, 1000)
    lf, ld = spectrum(loud, fs, 0.5)
    count = len(x) // period
    cycles = x[: count * period].reshape(count, period)
    tops = np.ptp(cycles, axis=1)
    mean = np.mean([np.roll(c, -c.argmax()) for c in cycles], axis=0)
    twice, _ = similarity(x, 1.8 * period, 2.2 * period)
    single, _ = similarity(x, 0.9 * period, 1.1 * period)
    noise = band(x, fs, 1500, 3500)
    pulses = smooth(np.abs(noise), period // 6)
    return {
        "tremble": np.log(share(lf, ld, 3, 15, 1, 100)),  # How much the loudness trembles 3 to 15 times a second.
        "double_cycle": twice - single,  # Whether the voice repeats better every second vibration.
        "low_body": np.log(
            power(f, d, 60, 500) / power(f, d, 500, 1000)
        ),  # How strong the lowest part of the voice is.
        "third_tone": np.log(
            power(f, d, f0 - 12, f0 + 12) / power(f, d, 3 * f0 - 12, 3 * f0 + 12)
        ),  # The main tone compared with its second overtone.
        "open_share": np.mean(mean > 0.3 * mean.max()),  # The share of a vibration in which the wave is high.
        "noise_pulses": variation(pulses),  # Whether the hiss comes in time with the vibrations.
        "alternation": np.corrcoef(tops[1:], tops[:-1])[0, 1]
        if count > 4 and tops.std() > 0
        else 0.0,  # Whether strong and weak vibrations take turns.
        "resonance_height": np.log(sharpness(f, d, 1000, 3500)),  # How far the higher resonances stand out.
    }


def gait_2(x, fs):
    # Round 2: the share of time on the ground matters most, and many controls are taken for patients
    full = np.quantile(x, 0.95) + TINY
    down = smooth(x, 3) > 0.08 * full
    start, end = runs(down)
    whole = (start > 0) & (end < len(x)) & (end - start > 0.25 * fs)
    start, end = start[whole], end[whole]
    if len(start) < 3:
        start, end = np.array([0, 100, 200, 300]), np.array([60, 160, 260, 360])
    strides, stances = np.diff(start) / fs, (end - start) / fs
    steps = (
        np.array([np.interp(np.linspace(a, b - 1, 100), np.arange(len(x)), x) for a, b in zip(start, end, strict=True)])
        / full
    )
    step = steps.mean(axis=0)
    parts = stances[:-1] / strides
    return {
        "extra_stance": np.median(
            stances[:-1] - (strides - stances[:-1])
        ),  # How much longer the foot is on the ground than in the air.
        "stance_share_spread": np.std(parts),  # How much the share of time on the ground varies.
        "plateau": np.mean(step > 0.8 * step.max()),  # The share of a step with nearly the full load.
        "landing_speed": np.median([np.diff(x[a : a + int(0.15 * fs)]).max() for a in start])
        / full
        * fs,  # How fast the load rises in real time.
        "leaving_speed": np.median([-np.diff(x[max(0, b - int(0.15 * fs)) : b]).min() for b in end])
        / full
        * fs,  # How fast the load falls in real time.
        "first_peak_time": step[:50].argmax() / 100,  # When in the step the landing peak comes.
        "shape_spread": steps.std(axis=0).mean(),  # How much the shape of the step varies.
        "worst_step": min(correlation(s, step) for s in steps),  # How different the most unusual step is.
    }


def dementia_2(x, fs):
    # Round 2: the speed of the resting rhythm matters most, above all at the back of the head, and frontotemporal is mixed with Alzheimer's
    x = band(x, fs, 0.5, 45)
    f, d = spectrum(x, fs, 4)
    rhythm_band = (f >= 4) & (f <= 13)
    low = (f >= 1) & (f <= 7)
    alpha = envelope(x, fs, 8, 13)
    faster, slower = envelope(x, fs, 9, 13), envelope(x, fs, 4, 8.5)
    return {
        "rhythm_centre": (f * d)[rhythm_band].sum() / d[rhythm_band].sum(),  # The average speed of the resting waves.
        "fast_half": np.log(
            power(f, d, 9, 12) / power(f, d, 6, 9)
        ),  # Whether the resting rhythm is faster or slower than 9 waves a second.
        "slow_background": np.polyfit(np.log(f[low]), np.log(d[low] + TINY), 1)[
            0
        ],  # How quickly the slowest waves lose strength with speed.
        "rhythm_sharpness": sharpness(f, d, 4, 13),  # How much one speed of the resting waves stands out.
        "alpha_time": np.mean(
            faster > slower
        ),  # The share of time in which the normal rhythm is stronger than the slow waves.
        "alpha_best": np.log(
            np.quantile(alpha, 0.95) / (x.std() + TINY)
        ),  # How strong the normal rhythm is at its best.
        "bursts": kurtosis(x),  # Whether there are rare, very large waves.
        "beta_to_theta": np.log(power(f, d, 13, 25) / power(f, d, 4, 8)),  # Whether fast or slow waves are stronger.
    }


def parkinson_2(x, fs):
    # Round 2: nearly everyone is taken for a patient, and only the shaking values are used, so these describe shaking and stops more finely
    move = band(x, fs, 0.3, 25)
    f, d = spectrum(band(x, fs, 0.3, 40), fs, 5)
    shake = band(x, fs, 3, 12)
    size = smooth(np.abs(shake), 0.5 * fs)
    calm = size <= np.quantile(size, 0.3)
    pace = np.diff(np.flatnonzero(np.diff(np.sign(shake)) > 0)) / fs
    slow = smooth(np.abs(band(x, fs, 0.3, 3)), 0.2 * fs)
    active = slow > 0.4 * np.quantile(slow, 0.95)
    start, end = runs(active)
    return {
        "rest_or_other_tremor": np.log(
            power(f, d, 3.5, 6) / power(f, d, 6, 12)
        ),  # Whether the shaking has the slow pace of Parkinson's or a faster one.
        "pace_spread": variation(pace),  # How much the pace of the shaking varies.
        "pace": np.median(pace) if len(pace) else 0.0,  # The usual time between two shakes.
        "calm_shake": np.log(
            np.abs(shake[calm]).mean() + TINY
        ),  # How strong the shaking is in the calmest third of the time.
        "shake_repeats": similarity(shake, fs / 12, fs / 3)[0],  # How regular the shaking is.
        "move_length": np.median(end - start) / fs if len(start) else 0.0,  # How long one movement usually lasts.
        "shake_in_movement": np.log(
            (size[active].mean() + TINY) / (size[~active].mean() + TINY)
        ),  # Whether the shaking is stronger during movement than at rest.
        "extremes": kurtosis(move),  # Whether there are rare, abrupt movements.
    }


def sleep_2(x, fs):
    # Round 2: N1 is mixed up with REM, wake and N2, so these look at the finer mix of waves and at eye movements
    wide = band(x, fs, 0.2, 45)
    f, d = spectrum(wide, fs, 5)
    alpha, theta = envelope(x, fs, 8, 12), envelope(x, fs, 4, 7.5)
    ratio = smooth(alpha, 2 * fs) / (smooth(theta, 2 * fs) + TINY)
    eyes = band(x, fs, 0.2, 5)
    step = int(0.2 * fs)
    speed = np.abs(eyes[step:] - eyes[:-step])
    drift = band(x, fs, 0.15, 0.7)
    vertex = band(x, fs, 2, 8)
    background = (f >= 2) & (f <= 40)
    return {
        "alpha_drop": np.quantile(ratio, 0.9)
        - np.quantile(ratio, 0.1),  # Whether the rhythm of wakefulness disappears within the window.
        "alpha_pitch": peak_frequency(
            f, d * f, 7, 12
        ),  # The speed of the resting rhythm, which is slower while dreaming.
        "jumpiness": np.log(
            np.quantile(speed, 0.99) / (np.median(speed) + TINY)
        ),  # How far the fastest shifts stand out from the usual ones.
        "drift_size": np.log(drift.std() + TINY),  # How large the slow rolling drifts are.
        "sharp_waves": np.log(
            np.abs(vertex).max() / (vertex.std() + TINY)
        ),  # How far the sharpest wave stands out, as at the start of sleep.
        "low_or_high_theta": np.log(
            power(f, d, 3, 5.5) / power(f, d, 5.5, 8)
        ),  # Whether the waves of light sleep are slow or fast.
        "background_slope": np.polyfit(np.log(f[background]), np.log(d[background] + TINY), 1)[
            0
        ],  # How quickly the background gets weaker for faster waves.
        "sigma_to_neighbours": np.log(
            power(f, d, 12, 15) / (power(f, d, 9, 12) + power(f, d, 15, 18))
        ),  # How far the spindle rhythm stands out from the speeds around it.
    }


def voice_3(x, fs):
    # Round 3: still nothing separates the voices. Only the balance of the higher pitches is used, so these describe it more finely
    x = x - x.mean()
    f, d = spectrum(x, fs, 0.064)
    db = np.log(d + TINY)
    upper = (f >= 1800) & (f <= 3800)
    _, period = similarity(band(x, fs, 60, 900), fs / 400, fs / 70)
    size = smooth(np.abs(x), 2 * period)
    high = smooth(np.abs(band(x, fs, 2000, 3800)), 2 * period)
    return {
        "loudness": np.log(x.std() + TINY),  # How loud the voice is.
        "singer_band": np.log(
            power(f, d, 2300, 3300) / power(f, d, 1200, 2300)
        ),  # How strong the ringing part of the voice is.
        "vowel_band": np.log(
            power(f, d, 700, 1300) / power(f, d, 60, 700)
        ),  # How strong the resonances of the vowel are.
        "upper_peak": f[upper][d[upper].argmax()],  # The pitch of the strongest higher resonance.
        "upper_slope": np.polyfit(f[f >= 300] / 1000, db[f >= 300], 1)[
            0
        ],  # How quickly the voice gets weaker towards high pitches.
        "roughness": np.abs(np.diff(db, 2)).mean(),  # How bumpy the mix of pitches is.
        "high_wobble": variation(high[period:-period]),  # How much the strength of the high pitches varies.
        "together": correlation(size, high),  # Whether the high pitches get stronger when the voice gets louder.
    }


def gait_3(x, fs):
    # Round 3: when the peaks come and how the load leaves the foot were useful, so these describe the second half of the step
    full = np.quantile(x, 0.95) + TINY
    down = smooth(x, 3) > 0.08 * full
    start, end = runs(down)
    whole = (start > 0) & (end < len(x)) & (end - start > 0.25 * fs)
    start, end = start[whole], end[whole]
    if len(start) < 3:
        start, end = np.array([0, 100, 200, 300]), np.array([60, 160, 260, 360])
    steps = (
        np.array([np.interp(np.linspace(a, b - 1, 100), np.arange(len(x)), x) for a, b in zip(start, end, strict=True)])
        / full
    )
    step = steps.mean(axis=0)
    strides, stances = np.diff(start) / fs, (end - start) / fs
    firsts = steps[:, 5:50].argmax(axis=1)
    return {
        "second_peak_time": 0.5 + step[50:].argmax() / 100,  # When in the step the push-off peak comes.
        "dip_time": 0.25 + step[25:75].argmin() / 100,  # When in the step the load is lowest between the peaks.
        "middle_slope": step[65:75].mean()
        - step[25:35].mean(),  # Whether the load rises or falls through the middle of the step.
        "last_part": step[85:].mean(),  # How much load is left at the end of the step.
        "first_part": step[:12].mean(),  # How much load there is at the start of the step.
        "first_peak_spread": np.std(firsts) / 100,  # How much the moment of landing varies.
        "highest_stance_share": np.max(stances[:-1] / strides),  # The largest share of a stride spent on the ground.
        "tremble_standing": np.log(
            np.abs(np.diff(steps[:, 20:80], 2, axis=1)).mean() + TINY
        ),  # How unsteady the load is in the middle of the step.
    }


def dementia_3(x, fs):
    # Round 3: frontotemporal dementia is still taken for Alzheimer's. In it the resting rhythm is said to be better kept
    x = band(x, fs, 0.5, 45)
    f, d = spectrum(x, fs, 4)
    line = ((f >= 2) & (f <= 4)) | ((f >= 14) & (f <= 35))
    slope, offset = np.polyfit(np.log(f[line]), np.log(d[line] + TINY), 1)
    above = lambda low, high: (
        np.log(d[(f >= low) & (f < high)] + TINY) - slope * np.log(f[(f >= low) & (f < high)]) - offset
    ).mean()  # noqa: E731
    alpha, theta = smooth(envelope(x, fs, 8, 13), fs), smooth(envelope(x, fs, 4, 8), fs)
    return {
        "theta_above": above(4, 7),  # How far the slow waves stand out from the background.
        "slow_alpha_above": above(7, 9),  # How far a slowed resting rhythm stands out from the background.
        "alpha_above": above(9, 12),  # How far the normal resting rhythm stands out from the background.
        "beta_above": above(12, 14.5),  # How far the waves just above the resting rhythm stand out.
        "delta_to_theta": np.log(
            power(f, d, 1, 3) / power(f, d, 4, 7)
        ),  # Whether very slow or slow waves are stronger.
        "together": correlation(alpha, theta),  # Whether the normal and the slow waves rise and fall together.
        "rhythm_width": np.sqrt(
            np.average((f[(f >= 4) & (f <= 13)] - 8.5) ** 2, weights=d[(f >= 4) & (f <= 13)])
        ),  # How widely the resting waves are spread around their middle.
        "changes_in_slowing": np.std(
            np.log(theta + TINY) - np.log(alpha + TINY)
        ),  # How much the balance of slow and normal waves changes.
    }


def murmur_3(x, fs):
    # Round 3: how much louder the first pause is than the second is the best clue, so these measure it beat by beat and part by part
    x = band(x, fs, 25, 450)
    level = smooth(envelope(x, fs, 25, 150), 0.03 * fs)
    _, cycle = similarity(level, 0.35 * fs, 1.2 * fs)
    number = max(1, len(level) // cycle)
    beats = lambda v: np.roll(v, -start)[: number * cycle].reshape(number, cycle)  # noqa: E731
    start = 0
    start = np.median(beats(level), axis=0).argmax()
    fold = np.median(beats(level), axis=0)
    a, b = int(0.2 * cycle), int(0.8 * cycle)
    second, margin = a + fold[a:b].argmax(), int(0.08 * cycle)
    parts = [
        slice(margin, max(margin + 3, second - margin)),
        slice(second + margin, max(second + margin + 3, cycle - margin)),
    ]
    systole, diastole = parts[::-1] if second > cycle / 2 else parts
    wide = np.log(beats(smooth(envelope(x, fs, 80, 250), 0.02 * fs)) + TINY)
    average = np.median(wide, axis=0)
    rest = np.median(average[diastole])
    thirds = np.array_split(average[systole], 3)
    each = np.median(wide[:, systole], axis=1) - np.median(wide[:, diastole], axis=1)
    return {
        "early_murmur": thirds[0].mean()
        - rest,  # How much louder the start of the first pause is than the second pause.
        "middle_murmur": thirds[1].mean() - rest,  # The same for its middle.
        "late_murmur": thirds[2].mean() - rest,  # The same for its end.
        "beats_with_murmur": np.mean(
            each > 0.4
        ),  # The share of heartbeats in which the first pause is clearly louder than the second.
        "weakest_beat": each.min(),  # The difference between the pauses in the heartbeat in which it is smallest.
        "loudest_moment": average[systole].max() - rest,  # How loud the loudest moment of the first pause is.
        "second_sound": np.log(
            fold[second] / (fold[diastole].min() + TINY) + TINY
        ),  # How clearly the second heart sound stands out, so that the pauses can be told apart.
        "unevenness": average[systole].std(),  # How much the loudness changes within the first pause.
    }


def rhythm_3(x, fs):
    # Round 3: how steady the beats are helps a little to tell fibrillation from flutter, so these look closer at it
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    gaps = np.diff(beats) / fs if len(beats) > 3 else np.array([1.0, 1.0, 1.0])
    steps, usual = np.abs(np.diff(gaps)), np.median(gaps)
    quiet = np.ones(len(x), bool)
    for b in beats:
        quiet[max(0, b - int(0.06 * fs)) : b + int(0.3 * fs)] = False
    pauses = [x[a:b] - x[a:b].mean() for a, b in zip(*runs(quiet), strict=True) if b - a > 0.12 * fs]
    rest = np.concatenate(pauses) if pauses else x - x.mean()
    slow = band(x, fs, 3, 9)
    f, d = spectrum(slow, fs, 10)
    main = peak_frequency(f, d, 3.8, 6.2)
    outside = gaps[np.abs(gaps - usual) > 0.06]
    return {
        "usual_step": np.median(steps)
        / usual,  # How much the time between beats usually changes from one beat to the next.
        "gap_mix": entropy(
            np.histogram(gaps / usual, 12, (0.4, 1.6))[0]
        ),  # How many different times between beats there are.
        "near_usual": np.mean(np.abs(gaps - usual) < 0.04),  # The share of beats that come at the usual time.
        "second_gap": np.median(outside) / usual
        if len(outside)
        else 1.0,  # How long the unusual times between beats are, compared with the usual one.
        "gap_range": np.quantile(gaps, 0.8)
        - np.quantile(gaps, 0.2),  # The spread of the times between beats, without the extremes.
        "pause_waves": np.log(
            rest.std() / (np.ptp(x) + TINY) + TINY
        ),  # How large the waves in the pauses are, compared with the beats.
        "pause_edges": np.abs(np.diff(rest)).mean()
        / (rest.std() + TINY),  # Whether the waves in the pauses are smooth, as in flutter, or ragged.
        "flutter_line": power(f, d, main - 0.15, main + 0.15)
        / power(f, d, 3, 9),  # How exactly the waves keep one speed in the range of flutter.
    }


def heart_3(x, fs):
    # Round 3: infarction and ST/T change are still mixed up with normal, and times have not been used yet
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    gaps = np.diff(beats) / fs if len(beats) > 2 else np.array([1.0, 1.0])
    zero, after = int(0.3 * fs), int(0.45 * fs)
    cut = cut_beats(x, beats, zero, after)
    beat = np.median(cut, axis=0)
    beat = beat - np.median(beat[zero - int(0.1 * fs) : zero - int(0.05 * fs)])
    qrs, t_wave, p_wave = (
        beat[zero - int(0.08 * fs) : zero + int(0.1 * fs)],
        beat[zero + int(0.14 * fs) :],
        beat[: zero - int(0.08 * fs)],
    )
    t_top, p_top = np.abs(t_wave).argmax(), np.abs(p_wave - np.median(p_wave)).argmax()
    climb = t_wave[max(0, t_top - int(0.1 * fs)) : t_top + 1]
    return {
        "rate": 60 / np.median(gaps),  # The heart rate.
        "gap_variation": variation(gaps),  # How much the time between beats varies.
        "pr_time": (zero - p_top) / fs,  # The time from the wave before the beat to the beat.
        "p_height": np.ptp(p_wave),  # The height of the wave before the beat.
        "t_time": (0.14 + t_top / fs)
        / np.sqrt(np.median(gaps)),  # The time from the beat to the wave after it, corrected for heart rate.
        "qrs_t_agree": np.sign(qrs.sum())
        * t_wave.sum()
        / (np.abs(t_wave).sum() + TINY),  # Whether the wave after the beat points the same way as the beat.
        "t_flatness": np.ptp(t_wave)
        / (np.ptp(qrs) + TINY),  # How flat the signal after the beat is, compared with the beat.
        "t_climb": np.ptp(climb)
        / (np.abs(climb).sum() + TINY),  # How sharply the wave after the beat rises to its top.
    }


def parkinson_3(x, fs):
    # Round 3: the shaking values are all used a little and nothing stands out, so these describe how the movement is carried out
    move = band(x, fs, 0.3, 25)
    f, d = spectrum(move, fs, 5)
    slow = band(x, fs, 0, 5)
    size = smooth(np.abs(move), 0.3 * fs)
    top = size.argmax()
    rises = np.diff(slow) * fs
    tops = find_peaks(slow, prominence=0.5 * slow.std() + TINY)[0]
    line = (f >= 1) & (f <= 20)
    return {
        "range": np.log(
            np.quantile(x, 0.98) - np.quantile(x, 0.02) + TINY
        ),  # How large the movement is from its lowest to its highest value.
        "speeding_up": np.log(np.quantile(rises, 0.98) + TINY),  # How quickly the movement speeds up at most.
        "up_or_down": np.log(
            (np.quantile(rises, 0.98) + TINY) / (-np.quantile(rises, 0.02) + TINY)
        ),  # Whether speeding up or slowing down is more abrupt.
        "peak_decay": np.polyfit(np.arange(len(tops)), slow[tops], 1)[0] / (slow.std() + TINY)
        if len(tops) > 2
        else 0.0,  # Whether repeated movements get smaller.
        "peak_variation": variation(slow[tops])
        if len(tops) > 2
        else 0.0,  # How much repeated movements differ in size.
        "top_time": top / len(x),  # When the movement is largest.
        "background_slope": np.polyfit(np.log(f[line]), np.log(d[line] + TINY), 1)[
            0
        ],  # How quickly the movement gets weaker for faster shaking.
        "settling": np.log((size[-fs:].mean() + TINY) / (size.max() + TINY)),  # How calm the arm is at the end.
    }


def sleep_3(x, fs):
    # Round 3: light sleep, dreaming and wakefulness are still mixed up, while the background slope and the eye movements help
    wide = band(x, fs, 0.2, 45)
    f, d = spectrum(wide, fs, 5)
    low, high = (f >= 1) & (f <= 10), (f >= 15) & (f <= 40)
    eyes = band(x, fs, 0.3, 4)
    step = int(0.15 * fs)
    speed = np.abs(eyes[step:] - eyes[:-step])
    fast = smooth(np.abs(band(x, fs, 20, 45)), fs)
    jumps = speed > 4 * np.median(speed)
    mixed = smooth(np.abs(band(x, fs, 2, 7)), fs)
    seconds = wide[: len(wide) // fs * fs].reshape(-1, fs)
    return {
        "low_slope": np.polyfit(np.log(f[low]), np.log(d[low] + TINY), 1)[
            0
        ],  # How quickly the slow waves get weaker with speed.
        "high_slope": np.polyfit(np.log(f[high]), np.log(d[high] + TINY), 1)[
            0
        ],  # How quickly the fast waves get weaker with speed, which is flat when muscles are tense.
        "jump_share": np.mean(jumps),  # The share of time with abrupt shifts.
        "jump_groups": len(
            runs(smooth(jumps.astype(float), fs) > 0.1)[0]
        ),  # How many separate bouts of abrupt shifts there are.
        "tension_changes": variation(fast),  # How much the fast activity changes within the window.
        "calmest_tension": np.log(np.quantile(fast, 0.1) + TINY),  # How strong the fast activity is at its calmest.
        "theta_waxing": variation(mixed),  # How much the waves of light sleep come and go.
        "usual_range": np.log(
            np.median(np.ptp(seconds, axis=1)) + TINY
        ),  # The usual distance between the highest and lowest value within a second.
    }


def together(task, second, third):
    def features(x, fs):
        first = list(once.FEATURES[task](x, fs).items())[:8]
        return {
            f"{n}:{name}": value
            for n, part in enumerate((first, second(x, fs).items(), third(x, fs).items()), 1)
            for name, value in part
        }

    return features


FEATURES = {
    "rhythm": together("rhythm", rhythm_2, rhythm_3),
    "heart": together("heart", heart_2, heart_3),
    "murmur": together("murmur", murmur_2, murmur_3),
    "parkinson": together("parkinson", parkinson_2, parkinson_3),
    "voice": together("voice", voice_2, voice_3),
    "gait": together("gait", gait_2, gait_3),
    "dementia": together("dementia", dementia_2, dementia_3),
    "sleep": together("sleep", sleep_2, sleep_3),
}
