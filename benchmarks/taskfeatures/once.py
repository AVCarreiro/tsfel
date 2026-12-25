"""24 values per task that Claude wrote once, from the description of the task, before seeing any score, label or plot.

Each function takes one channel and its sampling frequency. The comment after each value is the sentence that explains it. The
first eight of each task are the ones that Claude trusted most.
"""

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
)  # fmt: skip


def rhythm(x, fs):
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    gaps = np.diff(beats) / fs if len(beats) > 3 else np.array([1.0, 1.0, 1.0])
    before, after = int(0.28 * fs), int(0.4 * fs)
    cut = cut_beats(x, beats, before, after)
    beat = np.median(cut, axis=0)
    height = np.ptp(beat) + TINY
    p_part, steps = beat[: int(0.2 * fs)], np.diff(gaps)
    # What is left between the beats once the usual beat is taken away
    rest, quiet = x.copy(), np.ones(len(x), bool)
    for b in beats:
        if b >= before and b + after <= len(x):
            rest[b - before : b + after] -= beat
        quiet[max(0, b - int(0.06 * fs)) : b + int(0.08 * fs)] = False
    rest = np.where(quiet, rest, 0)
    f, d = spectrum(rest, fs, 4)
    f_all, d_all = spectrum(np.where(quiet, x, np.median(x)), fs, 4)
    flutter, _ = similarity(rest, 0.16 * fs, 0.26 * fs)
    shapes = [correlation(c, beat) for c in cut]
    p_similar = [correlation(c[: len(p_part)], p_part) for c in cut]
    unit = gaps / 0.2
    return {
        "rate": 60 / np.median(gaps),  # The heart rate.
        "gap_variation": variation(gaps),  # How much the time between beats varies.
        "gap_steps": np.sqrt(np.mean(steps**2))
        / gaps.mean(),  # How much the time between beats changes from one beat to the next.
        "p_repeats": np.mean(p_similar),  # How alike the stretch just before each beat is, which needs a steady P wave.
        "p_height": np.ptp(p_part) / height,  # The height of the wave before the average beat, compared with the beat.
        "flutter_power": share(
            f_all, d_all, 4, 6.5, 1, 30
        ),  # How much of the signal between beats waves 4 to 6.5 times a second.
        "atrial_sharpness": sharpness(f, d, 3, 10),  # How much one pitch dominates the fast waves between beats.
        "atrial_pitch": peak_frequency(f, d, 3, 10),  # How fast the waves between the beats are.
        "big_gap_steps": np.mean(np.abs(steps) > 0.05),  # How often the time between beats changes by more than 50 ms.
        "gap_turns": np.mean(steps[1:] * steps[:-1] < 0)
        if len(steps) > 1
        else 0.0,  # How often a longer gap follows a shorter one or the reverse.
        "beat_repeats": np.mean(shapes),  # How alike the beats are.
        "rest_size": rest.std() / height,  # How much moves between beats that the usual beat does not explain.
        "beat_width": np.mean(
            np.abs(beat[before - int(0.1 * fs) : before + int(0.1 * fs)]) > 0.3 * np.abs(beat).max()
        ),  # The width of the main spike.
        "t_height": np.ptp(beat[before + int(0.12 * fs) :])
        / height,  # The height of the wave after the beat, compared with the beat.
        "waves_per_beat": len(find_peaks(smooth(x, 0.03 * fs), prominence=0.05 * height)[0])
        / max(1, len(beats)),  # Number of bumps per beat.
        "flutter_repeats": flutter,  # How well the signal between beats repeats after about a fifth of a second.
        "near_150": abs(60 / np.median(gaps) - 150),  # How far the heart rate is from 150, the usual rate in flutter.
        "shortest_gap": gaps.min(),  # The shortest time between beats.
        "longest_gap": gaps.max(),  # The longest time between beats.
        "gap_grid": np.mean(
            np.abs(unit - np.round(unit))
        ),  # How far the times between beats are from whole multiples of a flutter wave.
        "p_time": (len(p_part) - np.abs(p_part - np.median(p_part)).argmax())
        / fs,  # How long before the beat the P wave comes.
        "crossings": np.mean(np.diff(np.sign(rest[quiet])) != 0) * fs,  # How often the rest between beats crosses zero.
        "atrial_mix": entropy(d[(f >= 1) & (f <= 15)]),  # How evenly the pitches between beats are spread.
        "gap_ratio": gaps.max() / gaps.min(),  # The longest time between beats divided by the shortest.
    }


def heart(x, fs):
    x = band(x, fs, 0.5, 40)
    beats = heart_beats(x, fs)
    gaps = np.diff(beats) / fs if len(beats) > 2 else np.array([1.0, 1.0])
    zero, after = int(0.3 * fs), int(0.45 * fs)
    beat = np.median(cut_beats(x, beats, zero, after), axis=0)
    beat = beat - np.median(beat[zero - int(0.1 * fs) : zero - int(0.05 * fs)])  # level between P wave and beat
    at = lambda seconds: zero + int(round(seconds * fs))  # noqa: E731
    qrs = beat[at(-0.08) : at(0.1)]
    big = np.abs(qrs) > 0.15 * np.abs(qrs).max()
    first, last = at(-0.08) + big.argmax(), at(-0.08) + len(big) - 1 - big[::-1].argmax()
    top = at(-0.08) + qrs.argmax()
    r, s, q = beat[top], min(0, beat[top : at(0.1)].min()), min(0, beat[at(-0.08) : top + 1].min())
    st, t_wave, p_wave = beat[at(0.1) : at(0.16)], beat[at(0.16) :], beat[: at(-0.08)]
    t_top = np.abs(t_wave).argmax()
    t, size = t_wave[t_top], np.ptp(qrs) + TINY
    q_part = beat[at(-0.08) : top + 1]
    late = beat[at(0.03) : at(0.1)]
    p_top = np.abs(p_wave - np.median(p_wave)).argmax()
    return {
        "st_level": st.mean(),  # The level just after the beat, compared with just before it.
        "t_height": t,  # The height of the wave after the beat, negative if it points down.
        "qrs_width": (last - first) / fs,  # How long the main spike lasts.
        "r_height": r,  # The height of the main upward spike.
        "s_depth": s,  # The depth of the dip after the main spike.
        "q_depth": q / size,  # The depth of the dip before the main spike, compared with the spike.
        "t_to_r": t / size,  # The height of the wave after the beat, compared with the beat.
        "qrs_area": qrs.sum() / fs,  # Whether the main spike is mostly above or below the baseline.
        "q_width": np.sum(q_part < 0.2 * q) / fs if q < -0.02 else 0.0,  # How long the dip before the main spike lasts.
        "j_level": beat[at(0.08)],  # The level where the main spike ends.
        "st_slope": np.polyfit(np.arange(len(st)) / fs, st, 1)[
            0
        ],  # Whether the signal climbs or falls just after the beat.
        "t_symmetry": skew(
            np.repeat(np.arange(len(t_wave)), 1 + (20 * np.abs(t_wave) / (np.abs(t_wave).max() + TINY)).astype(int))
        ),  # Whether the wave after the beat leans early or late.
        "t_width": np.mean(
            np.abs(t_wave) > 0.5 * abs(t)
        ),  # How long the wave after the beat stays above half its height.
        "qt_time": (0.16 + t_top / fs)
        / np.sqrt(np.median(gaps)),  # The time from the beat to the wave after it, corrected for heart rate.
        "rate": 60 / np.median(gaps),  # The heart rate.
        "gap_variation": variation(gaps),  # How much the time between beats varies.
        "p_height": np.ptp(p_wave),  # The height of the wave before the beat.
        "p_width": np.mean(
            np.abs(p_wave - np.median(p_wave)) > 0.5 * np.abs(p_wave - np.median(p_wave)).max()
        ),  # How long the wave before the beat lasts.
        "pr_time": (zero - p_top) / fs,  # The time from the wave before the beat to the beat.
        "notches": np.sum(np.diff(np.sign(np.diff(qrs))) != 0),  # How often the main spike changes direction.
        "second_r": max(0, late.max()) / size,  # The height of a second upward spike late in the beat.
        "rise_time": (top - first) / fs,  # The time from the start of the main spike to its top.
        "qrs_size": np.abs(qrs).sum() / fs,  # The total size of the main spike.
        "qrs_t_agree": np.sign(qrs.sum())
        * t_wave.sum()
        / (np.abs(t_wave).sum() + TINY),  # Whether the wave after the beat points the same way as the beat.
    }


def murmur(x, fs):
    x = band(x, fs, 25, 450)
    f, d = spectrum(x, fs, 0.25)
    level = smooth(envelope(x, fs, 25, 150), 0.03 * fs)
    high = smooth(envelope(x, fs, 150, 400), 0.03 * fs)
    repeats, cycle = similarity(level, 0.35 * fs, 1.2 * fs)
    # The average heart cycle, from its loudest moment, and the second sound in it
    number = max(1, len(level) // cycle)
    fold = lambda v: np.median(v[: number * cycle].reshape(number, cycle), axis=0)  # noqa: E731
    low_cycle, high_cycle = fold(level), fold(high)
    start = low_cycle.argmax()
    low_cycle, high_cycle = np.roll(low_cycle, -start), np.roll(high_cycle, -start)
    a, b = int(0.2 * cycle), int(0.8 * cycle)
    second = a + low_cycle[a:b].argmax()
    margin = int(0.06 * cycle)
    parts = [
        slice(margin, max(margin + 3, second - margin)),
        slice(second + margin, max(second + margin + 3, cycle - margin)),
    ]
    if second > cycle / 2:  # the shorter part is the systole
        parts = parts[::-1]
    systole, diastole = parts
    s_high, d_high = high_cycle[systole], high_cycle[diastole]
    thirds = np.array_split(s_high, 3)
    sounds = high_cycle.max() + TINY
    db = np.log(high + TINY)
    return {
        "high_share": share(f, d, 150, 400, 25, 450),  # How much of the sound is high-pitched.
        "silence": np.quantile(high, 0.2)
        / (np.quantile(high, 0.95) + TINY),  # How quiet the quiet moments are, compared with the loud ones.
        "systole_high": np.median(s_high)
        / sounds,  # How loud the high pitches are between the first and the second heart sound.
        "diastole_high": np.median(d_high) / sounds,  # The same between the second heart sound and the next beat.
        "systole_low": np.median(low_cycle[systole])
        / (low_cycle.max() + TINY),  # How loud the low pitches are between the first and second sound.
        "peakedness": kurtosis(high),  # Whether the sound comes in short bursts or goes on.
        "systole_minus_diastole": (np.median(s_high) - np.median(d_high))
        / sounds,  # How much louder the first pause is than the second.
        "cycle_repeats": repeats,  # How well the loudness repeats from beat to beat.
        "loud_time": np.mean(
            high > 0.25 * np.quantile(high, 0.98)
        ),  # The share of time in which the high pitches are loud.
        "level_range": np.quantile(db, 0.9)
        - np.quantile(db, 0.1),  # The distance between loud and quiet moments on a log scale.
        "mean_pitch": (f * d).sum() / (d.sum() + TINY),  # The average pitch.
        "flatness": np.exp(np.log(d[(f >= 100) & (f <= 400)] + TINY).mean())
        / (d[(f >= 100) & (f <= 400)].mean() + TINY),  # Whether the high pitches are noise or tones.
        "middle_share": share(f, d, 60, 150, 25, 450),  # How much of the sound is middle-pitched.
        "top_share": share(f, d, 300, 450, 25, 450),  # How much of the sound is very high-pitched.
        "pitch_95": f[np.searchsorted(np.cumsum(d), 0.95 * d.sum())],  # The pitch below which 95% of the sound lies.
        "systole_middle": thirds[1].mean() / sounds,  # How loud the middle of the first pause is.
        "late_systole": np.log(
            (thirds[2].mean() + TINY) / (thirds[0].mean() + TINY)
        ),  # Whether the first pause gets louder or quieter.
        "diamond": np.log(
            (thirds[1].mean() + TINY) / (thirds[0].mean() / 2 + thirds[2].mean() / 2 + TINY)
        ),  # Whether the first pause is loudest in its middle.
        "high_repeats": similarity(high, 0.9 * cycle, 1.1 * cycle)[
            0
        ],  # How well the loudness of high pitches repeats from beat to beat.
        "rate": 60 * fs / cycle,  # The heart rate.
        "systole_length": (systole.stop - systole.start)
        / cycle,  # The length of the first pause, as a share of the cycle.
        "tone": sharpness(f, d, 100, 400),  # How much one high pitch stands out.
        "level_mix": entropy(np.histogram(db, 20)[0]),  # How evenly the loudness levels are used.
        "loudness": np.log(x.std() + TINY),  # How loud the recording is.
    }


def parkinson(x, fs):
    move = band(x, fs, 0.3, 25)
    f, d = spectrum(band(x, fs, 0.3, 40), fs, 4)
    tremor = envelope(x, fs, 3.5, 7.5)
    size = smooth(np.abs(move), 0.25 * fs)
    still = size < 0.3 * np.quantile(size, 0.95)
    half = len(x) // 2
    slow = band(x, fs, 0.3, 5)
    peak = peak_frequency(f, d, 3, 12)
    onset = np.flatnonzero(size > 0.4 * size.max())
    bumps = find_peaks(slow, prominence=0.3 * slow.std())[0]
    quiet_tremor = tremor[still].mean() if still.any() else tremor.min()
    normal = d[(f >= 0.5) & (f <= 20)]
    return {
        "tremor_share": share(
            f, d, 3.5, 7.5, 0.3, 25
        ),  # How much of the movement shakes 3.5 to 7.5 times a second, as in Parkinson's tremor.
        "shake_pitch": peak,  # How fast the strongest shaking is.
        "shake_sharpness": sharpness(f, d, 3, 12),  # How much one shaking speed stands out.
        "tremor_size": np.log(power(f, d, 3.5, 7.5)),  # How strong the shaking at the speed of Parkinson's tremor is.
        "movement_size": np.log(move.std() + TINY),  # How large the movement is.
        "fast_share": share(
            f, d, 8, 12, 0.3, 25
        ),  # How much of the movement shakes 8 to 12 times a second, as in other tremors.
        "quiet_tremor": np.log(quiet_tremor + TINY),  # How strong the shaking is while the arm is nearly still.
        "jerk": np.log(np.gradient(move).std() + TINY),  # How abrupt the movement is.
        "slow_share": share(f, d, 0.3, 3, 0.3, 25),  # How much of the movement is slow.
        "tremor_steadiness": variation(tremor),  # Whether the shaking is steady or comes and goes.
        "double_pitch": np.log(
            power(f, d, 2 * peak - 0.5, 2 * peak + 0.5) / power(f, d, peak - 0.5, peak + 0.5)
        ),  # How strong the shaking at twice the main speed is.
        "still_time": still.mean(),  # The share of time with almost no movement.
        "longest_still": longest(still) / len(x),  # The longest stretch with almost no movement.
        "onset": (onset[0] if len(onset) else len(x)) / len(x),  # When the movement starts.
        "bursts": len(runs(~still)[0]),  # The number of separate movements.
        "peak_size": np.log(
            np.abs(move).max() / (np.median(np.abs(move)) + TINY)
        ),  # How far the largest movement stands out.
        "repeats": similarity(slow, 0.3 * fs, 3 * fs)[0],  # How regularly the movement repeats.
        "fading": np.log(
            (move[half:].std() + TINY) / (move[:half].std() + TINY)
        ),  # Whether the movement gets smaller over time.
        "hesitations": len(bumps) / (len(x) / fs),  # How often the speed goes up and down.
        "level": np.median(x),  # The usual level of the signal.
        "vibration_share": share(f, d, 12, 25, 0.3, 25),  # How much of the movement is very fast.
        "fast_size": np.log(power(f, d, 8, 12)),  # How strong the shaking at 8 to 12 times a second is.
        "smoothness": np.log(
            np.mean(np.gradient(slow) ** 2) / (np.mean(slow**2) + TINY) + TINY
        ),  # How smooth the slow movement is for its size.
        "speed_mix": entropy(normal),  # How evenly the movement is spread over slow and fast.
    }


def voice(x, fs):
    x = x - x.mean()
    repeats, period = similarity(band(x, fs, 60, 900), fs / 400, fs / 70)
    f0 = fs / period
    # One peak per period
    soft = band(x, fs, 60, min(3 * f0, 900))
    peaks = find_peaks(soft, distance=max(1, int(0.7 * period)))[0]
    peaks = peaks if len(peaks) > 6 else np.arange(0, len(x) - period, period)
    exact = []
    for p in peaks[(peaks > 0) & (peaks < len(x) - 1)]:  # the top of a parabola through three samples
        a, b, c = soft[p - 1 : p + 2]
        exact.append(p + 0.5 * (a - c) / (a - 2 * b + c - TINY))
    times = np.diff(exact) / fs
    heights = np.array([np.ptp(x[max(0, p - period // 2) : p + period // 2 + 1]) for p in peaks])
    near = lambda v, k: np.abs(v - smooth(v, k)).mean() / (np.abs(v).mean() + TINY)  # noqa: E731
    f, d = spectrum(x, fs, 0.128)
    windowed = np.log(np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 + TINY)
    cepstrum = np.abs(np.fft.irfft(windowed))
    low, high = int(fs / 400), int(fs / 70)
    trend = np.polyval(np.polyfit(np.arange(low, high), cepstrum[low:high], 1), np.arange(low, high))
    frames = [similarity(part, 0.8 * period, 1.25 * period) for part in np.array_split(x, 8)]
    near_f0 = lambda k: power(f, d, k * f0 - 12, k * f0 + 12)  # noqa: E731
    cycles = cut_beats(x, peaks, period // 2, period // 2)
    alike = [correlation(a, b) for a, b in zip(cycles[:-1], cycles[1:], strict=True)] or [0.0]
    # Resonances of the vocal tract from linear prediction
    emphasised = np.append(x[0], x[1:] - 0.95 * x[:-1]) * np.hamming(len(x))
    r = np.correlate(emphasised, emphasised, "full")[len(x) - 1 : len(x) + 10]
    a = np.linalg.solve(r[np.abs(np.subtract.outer(range(10), range(10)))] + 1e-6 * (r[0] + TINY) * np.eye(10), r[1:11])
    roots = np.roots(np.append(1, -a))
    tones = np.sort(np.angle(roots[np.imag(roots) > 0.01]) * fs / (2 * np.pi))
    tones = np.append(tones[tones > 150], [0, 0])
    residual = emphasised - np.convolve(emphasised, np.append(0, a))[: len(x)]
    clear = min(max(repeats, 1e-3), 0.9999)
    return {
        "harmonics_to_noise": 10 * np.log10(clear / (1 - clear)),  # How much of the voice is tone rather than noise.
        "jitter": np.abs(np.diff(times)).mean()
        / times.mean(),  # How much the length of a vibration differs from the next.
        "shimmer": np.abs(np.diff(heights)).mean()
        / (heights.mean() + TINY),  # How much the strength of a vibration differs from the next.
        "cepstral_peak": (cepstrum[low:high] - trend).max(),  # How clearly one pitch and its overtones stand out.
        "pitch": f0,  # The pitch of the voice.
        "pitch_spread": np.std([fs / delay for _, delay in frames]),  # How much the pitch wanders.
        "tilt": np.log(power(f, d, 1000, 4000) / power(f, d, 60, 1000)),  # How strong the high part of the voice is.
        "breath": np.log(share(f, d, 2500, 4000, 60, 4000)),  # How much hiss there is.
        "jitter_3": near(times, 3),  # How much a vibration differs in length from its neighbours.
        "shimmer_5": near(heights, 5),  # How much a vibration differs in strength from the five around it.
        "first_overtone": np.log(
            near_f0(1) / near_f0(2)
        ),  # How strong the main tone is compared with its first overtone.
        "subharmonics": np.log(
            (near_f0(0.5) + near_f0(1.5)) / near_f0(1)
        ),  # How strong the tones between the overtones are.
        "worst_moment": min(value for value, _ in frames),  # How regular the voice is at its least regular moment.
        "unsteady_share": np.mean([value < 0.8 for value, _ in frames]),  # How often the voice is irregular.
        "loudness_wobble": variation(smooth(np.abs(x), 2 * period)[period:-period]),  # How much the loudness wobbles.
        "flatness": np.log(np.exp(np.log(d + TINY).mean()) / (d.mean() + TINY)),  # Whether the sound is noise or tones.
        "resonance_1": tones[0],  # The lowest resonance of the mouth and throat.
        "resonance_2": tones[1],  # The second resonance of the mouth and throat.
        "closure": np.log(kurtosis(residual) + 3),  # How abruptly the vocal folds close.
        "cycle_match": np.mean(alike),  # How alike neighbouring vibrations are in shape.
        "worst_match": np.min(alike),  # How alike the two least similar neighbours are.
        "loudness_change": np.log(
            (x[len(x) // 2 :].std() + TINY) / (x[: len(x) // 2].std() + TINY)
        ),  # Whether the voice gets louder or quieter.
        "mean_pitch": (f * d).sum() / (d.sum() + TINY),  # The average pitch of the whole sound.
        "lean": skew(x),  # Whether the wave points up or down.
    }


def gait(x, fs):
    full = np.quantile(x, 0.95) + TINY
    down = smooth(x, 3) > 0.08 * full
    start, end = runs(down)
    whole = (start > 0) & (end < len(x)) & (end - start > 0.25 * fs)
    start, end = start[whole], end[whole]
    if len(start) < 3:
        start, end = np.array([0, 100, 200, 300]), np.array([60, 160, 260, 360])
    strides, stances = np.diff(start) / fs, (end - start) / fs
    swings = (start[1:] - end[:-1]) / fs
    steps = (
        np.array([np.interp(np.linspace(a, b - 1, 100), np.arange(len(x)), x) for a, b in zip(start, end, strict=True)])
        / full
    )
    step = steps.mean(axis=0)
    heel, dip, toe = step[5:45].max(), step[25:75].min(), step[55:95].max()
    f, d = spectrum(x, fs, 5)
    drift = np.polyfit(np.arange(len(strides)), strides, 1)[0]
    centred = strides - strides.mean()
    return {
        "stride_time": np.median(strides),  # How long a stride takes.
        "stride_variation": variation(strides),  # How much the length of a stride varies.
        "stance_share": np.median(stances)
        / np.median(strides),  # The share of a stride in which the foot is on the ground.
        "swing_variation": variation(swings),  # How much the time in the air varies.
        "heel_peak": heel,  # How hard the foot lands.
        "toe_peak": toe,  # How hard the foot pushes off.
        "dip": dip / (heel + toe + TINY),  # How far the load drops between landing and pushing off.
        "loading": np.diff(step[:20]).max(),  # How quickly the load rises at landing.
        "stance_variation": variation(stances),  # How much the time on the ground varies.
        "load_variation": variation(steps.max(axis=1)),  # How much the highest load varies from step to step.
        "step_repeats": np.mean([correlation(s, step) for s in steps]),  # How alike the steps are.
        "rhythm_share": sharpness(f, d, 0.5, 3),  # How strongly one walking rhythm stands out.
        "freeze": np.log(share(f, d, 3, 8, 0.5, 3)),  # How much trembling there is compared with walking.
        "swing_time": np.median(swings),  # How long the foot is in the air.
        "peak_time": step.argmax() / 100,  # When during a step the load is highest.
        "unloading": -np.diff(step[80:]).min(),  # How quickly the load drops at push-off.
        "heel_or_toe": np.log((heel + TINY) / (toe + TINY)),  # Whether landing or pushing off is harder.
        "two_peaks": np.mean(
            [len(find_peaks(smooth(s, 7), prominence=0.05)[0]) >= 2 for s in steps]
        ),  # How often a step has separate peaks for landing and pushing off.
        "stride_drift": drift,  # Whether strides get longer or shorter over time.
        "longest_stride": strides.max() / np.median(strides),  # How far the longest stride stands out.
        "load": full,  # How heavy the load on the foot is.
        "step_roughness": np.abs(np.diff(steps, 2, axis=1)).mean(),  # How uneven the load is within a step.
        "stride_memory": (centred[1:] * centred[:-1]).sum()
        / ((centred**2).sum() + TINY),  # Whether a long stride is followed by another long one.
        "effort": step.mean(),  # The average load during a step.
    }


def dementia(x, fs):
    x = band(x, fs, 0.5, 45)
    f, d = spectrum(x, fs, 2)
    s = lambda low, high: share(f, d, low, high, 1, 30)  # noqa: E731
    line = (f >= 2) & (f <= 40) & ~((f >= 6) & (f <= 14))
    slope, offset = np.polyfit(np.log(f[line]), np.log(d[line] + TINY), 1)
    hump = (f >= 6) & (f <= 13)
    above = np.log(d[hump] + TINY) - slope * np.log(f[hump]) - offset
    inside = (f >= 1) & (f <= 30)
    alpha, theta = envelope(x, fs, 8, 13), envelope(x, fs, 4, 8)
    slow, everything = band(x, fs, 1, 8), band(x, fs, 1, 30)
    seconds = [
        np.var(slow[i : i + fs]) / (np.var(everything[i : i + fs]) + TINY) for i in range(0, len(x) - fs + 1, fs // 2)
    ]
    dx, ddx = np.diff(x), np.diff(x, 2)
    mobility = dx.std() / (x.std() + TINY)
    bits = "".join("1" if v else "0" for v in x > np.median(x))
    words, word = set(), ""  # Lempel-Ziv
    for bit in bits:
        word += bit
        if word not in words:
            words.add(word)
            word = ""
    return {
        "theta_to_alpha": np.log(
            power(f, d, 4, 8) / power(f, d, 8, 13)
        ),  # Whether slow or normal resting waves are stronger.
        "main_rhythm": peak_frequency(
            f, d * f, 4, 13
        ),  # The speed of the main resting rhythm, which slows down in dementia.
        "alpha_share": s(8, 13),  # How strong the normal resting rhythm is.
        "theta_share": s(4, 8),  # How strong the slow waves are.
        "delta_share": s(1, 4),  # How strong the very slow waves are.
        "beta_share": s(13, 30),  # How strong the fast waves are.
        "slowing": np.log(power(f, d, 1, 8) / power(f, d, 8, 30)),  # Whether slow or fast waves dominate.
        "median_pitch": f[inside][
            np.searchsorted(np.cumsum(d[inside]), 0.5 * d[inside].sum())
        ],  # The speed that splits the waves into two equal halves.
        "rhythm_height": above.max(),  # How far the resting rhythm stands out from the background.
        "background_slope": slope,  # How quickly the background gets weaker for faster waves.
        "low_or_high_alpha": np.log(
            power(f, d, 7.5, 10) / power(f, d, 10, 13)
        ),  # Whether the resting rhythm is in its slow or its fast range.
        "gamma": np.log(share(f, d, 30, 45, 1, 45)),  # How strong the fastest waves are.
        "novelty": len(words) * np.log2(len(x)) / len(x),  # How many different patterns the signal has.
        "order_mix": order_entropy(x, max(1, fs // 40)),  # How unpredictable the ups and downs are.
        "alpha_waxing": variation(alpha),  # How much the resting rhythm comes and goes.
        "theta_waxing": variation(theta),  # How much the slow waves come and go.
        "mobility": mobility,  # The average speed of the signal.
        "complexity": (ddx.std() / (dx.std() + TINY)) / (mobility + TINY),  # How far the signal is from one pure wave.
        "low_or_high_theta": np.log(
            power(f, d, 4, 6) / power(f, d, 6, 8)
        ),  # Whether the slow waves are in their slow or their fast range.
        "size": np.log(x.std() + TINY),  # How large the signal is.
        "low_or_high_beta": np.log(
            power(f, d, 13, 20) / power(f, d, 20, 30)
        ),  # Whether the fast waves are in their slow or their fast range.
        "spread": entropy(d[inside]),  # How evenly slow and fast waves are mixed.
        "longest_alpha": longest(alpha > 1.5 * np.median(alpha))
        / fs,  # The longest stretch with a strong resting rhythm.
        "slowest_second": max(seconds),  # How slow the slowest second is.
    }


def sleep(x, fs):
    x = band(x, fs, 0.2, 45)
    f, d = spectrum(x, fs, 5)
    s = lambda low, high: share(f, d, low, high, 0.5, 30)  # noqa: E731
    slow = band(x, fs, 0.5, 2)
    delta, sigma, alpha = (
        envelope(x, fs, 0.5, 4),
        smooth(envelope(x, fs, 11.5, 15.5), 0.2 * fs),
        envelope(x, fs, 8, 11.5),
    )
    around = smooth(envelope(x, fs, 4, 30), 2 * fs)
    start, end = runs(sigma > 2 * np.median(sigma))
    spindles = ((end - start) > 0.5 * fs) & ((end - start) < 2.5 * fs)
    eyes = band(x, fs, 0.3, 8)
    speed = np.abs(eyes[int(0.1 * fs) :] - eyes[: -int(0.1 * fs)])
    fast = envelope(x, fs, 16, 35)
    parts = x[: len(x) // 10 * 10].reshape(10, -1)
    delta_parts = [np.mean(p**2) for p in band(x, fs, 0.5, 4)[: len(x) // 10 * 10].reshape(10, -1)]
    return {
        "slow_or_fast": np.log(power(f, d, 0.5, 4) / power(f, d, 16, 30)),  # Whether very slow or fast waves dominate.
        "delta_share": s(0.5, 4),  # How strong the very slow waves of deep sleep are.
        "alpha_share": s(8, 11.5),  # How strong the rhythm of relaxed wakefulness is.
        "sigma_share": s(11.5, 15.5),  # How strong the rhythm of sleep spindles is.
        "slow_wave_time": np.mean(
            envelope(x, fs, 0.5, 2) > 37.5
        ),  # The share of time with large slow waves, which defines deep sleep.
        "spindles": spindles.sum(),  # The number of sleep spindles, which mark light sleep.
        "eye_jumps": len(
            find_peaks(speed, height=40, distance=int(0.3 * fs))[0]
        ),  # The number of abrupt, large shifts, as in rapid eye movements.
        "beta_share": np.log(s(16, 30)),  # How strong the fast waves are.
        "theta_share": s(4, 8),  # How strong the waves of light sleep and dreaming are.
        "largest_wave": np.log(
            max(np.ptp(slow[i : i + fs]) for i in range(0, len(x) - fs, fs // 2)) + TINY
        ),  # The largest single slow wave.
        "eye_drift": np.log(share(f, d, 0.2, 0.6, 0.2, 30)),  # How much slow drift there is, as in rolling eyes.
        "size": np.log(x.std() + TINY),  # How large the signal is.
        "alpha_time": np.mean(
            alpha > 0.8 * around
        ),  # The share of time in which the rhythm of relaxed wakefulness is strong.
        "theta_to_alpha": np.log(
            power(f, d, 4, 8) / power(f, d, 8, 11.5)
        ),  # Whether the waves of sleep or of relaxed wakefulness are stronger.
        "muscle": np.log(power(f, d, 30, 45)),  # How strong the muscle noise is.
        "sawtooth": s(2, 5),  # How strong the sawtooth waves of dreaming are.
        "deepest_part": np.log(max(delta_parts) + TINY),  # How strong the slow waves are in the deepest three seconds.
        "size_changes": variation(parts.std(axis=1)),  # How much the size of the signal changes.
        "crossings": np.mean(np.diff(np.sign(x)) != 0) * fs,  # How often the signal crosses zero.
        "strongest_spindle": np.log(
            sigma.max() / (np.median(sigma) + TINY)
        ),  # How far the strongest spindle stands out.
        "pitch_95": f[np.searchsorted(np.cumsum(d), 0.95 * d.sum())],  # The speed below which 95% of the signal lies.
        "order_mix": order_entropy(x, 3),  # How unpredictable the ups and downs are.
        "lean": skew(slow),  # Whether the large slow waves point up or down.
        "arousal": np.log(
            smooth(fast, 3 * fs).max() / (np.median(fast) + TINY)
        ),  # How far a burst of fast waves stands out.
    }


FEATURES = {f.__name__: f for f in (rhythm, heart, murmur, parkinson, voice, gait, dementia, sleep)}
