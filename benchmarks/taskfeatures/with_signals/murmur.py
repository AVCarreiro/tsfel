import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _log_envelope(x, fs, low, high, step):
    # Smoothed amplitude of one band, in natural log units, about 200 values per second
    top = 0.45 * fs
    high = min(high, top)
    low = min(low, 0.5 * high)
    sos = sps.butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    y = sps.sosfiltfilt(sos, x)
    width = max(3, int(round(0.025 * fs)))
    power = ndimage.uniform_filter1d(y * y, width, mode="nearest")
    env = np.sqrt(np.maximum(power, 0.0))[::step]
    return np.log(env + 0.01 * np.median(env) + 1e-7)


def _standardise(v, rate):
    # Remove slow changes of loudness, then scale
    v = v - ndimage.uniform_filter1d(v, max(3, int(rate)), mode="nearest")
    s = np.std(v)
    return v / s if s > 1e-9 else np.zeros_like(v)


def _heart_period(v, rate):
    # Lag of the best repetition between 0.35 and 1.1 s, and its strength
    n = len(v)
    lo = max(8, int(0.35 * rate))
    hi = min(int(1.1 * rate), n // 2)
    if hi <= lo + 2:
        return max(8, min(lo, n // 2)), 0.0
    energy = float(np.dot(v, v)) / n
    if energy < 1e-9:
        return lo, 0.0
    full = np.correlate(v, v, mode="full")[n - 1:]
    ac = full[:hi + 1] / (n - np.arange(hi + 1)) / energy
    best = lo + int(np.argmax(ac[lo:hi + 1]))
    half = best // 2
    if half >= lo + 2:
        a = half - 2
        near = a + int(np.argmax(ac[a:half + 3]))
        if ac[near] > 0.85 * ac[best]:
            best = near
    return best, float(ac[best])


def _cycles(v, period):
    # One row per heart cycle; each row is relative to its own middle level
    count = len(v) // period
    rows = v[:count * period].reshape(count, period)
    return rows - np.median(rows, axis=1, keepdims=True)


def _agreement(rows):
    # Usual correlation of each cycle with the typical shape of the others
    out = []
    for i in range(len(rows)):
        others = np.delete(rows, i, axis=0)
        if len(others) == 0:
            continue
        a = rows[i] - np.mean(rows[i])
        b = np.median(others, axis=0)
        b = b - np.mean(b)
        d = np.sqrt(np.dot(a, a) * np.dot(b, b))
        out.append(float(np.dot(a, b) / d) if d > 1e-9 else 0.0)
    return float(np.median(out)) if out else 0.0


def round_1(signal, fs):
    names = ["cycle_murmur_swing", "cycle_murmur_duty", "cycle_murmur_agreement",
             "gap_contrast_mid", "gap_contrast_high", "loud_gap_vs_sounds",
             "gap_murmur_vs_low_beat", "calm_second_fill"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < fs or np.std(x) < 1e-9:
        return {k: 0.0 for k in names}
    x = x - np.median(x)
    step = max(1, int(round(fs / 200.0)))
    rate = fs / step

    low = _log_envelope(x, fs, 25.0, 90.0, step)
    mid = _log_envelope(x, fs, 110.0, 400.0, step)
    high = _log_envelope(x, fs, 200.0, 450.0, step)

    period, _ = _heart_period(_standardise(low, rate) + _standardise(mid, rate), rate)

    low_t = np.median(_cycles(low, period), axis=0)
    mid_rows = _cycles(mid, period)
    mid_t = np.median(mid_rows, axis=0)
    high_t = np.median(_cycles(high, period), axis=0)

    # Start the typical cycle at its strongest low-frequency heart sound
    shift = -int(np.argmax(low_t))
    low_t, mid_t, high_t = (np.roll(t, shift) for t in (low_t, mid_t, high_t))

    # The other heart sound is the strongest low-frequency point far from the first
    a, b = int(0.25 * period), int(0.75 * period) + 1
    second = a + int(np.argmax(low_t[a:b]))
    guard = max(1, int(0.08 * period))
    gap_1 = slice(guard, max(guard + 1, second - guard))
    gap_2 = slice(second + guard, max(second + guard + 1, period - guard))

    m1, m2 = float(np.median(mid_t[gap_1])), float(np.median(mid_t[gap_2]))
    h1, h2 = float(np.median(high_t[gap_1])), float(np.median(high_t[gap_2]))
    loud = max(m1, m2)
    sounds = 0.5 * (np.max(mid_t[:guard + 1])
                    + np.max(mid_t[max(0, second - guard):second + guard + 1]))

    floor, peak = np.percentile(mid_t, [10, 95])
    swing = float(peak - floor)
    duty = float(np.mean(mid_t > floor + 0.5 * swing)) if swing > 1e-9 else 0.0

    # Same loud gap, compared with the low-frequency beat, on the absolute log scale
    offset = float(np.median(mid) - np.median(low))
    murmur_vs_low = loud + offset - float(np.max(low_t))

    # Quietest second in the murmur band, to avoid crying, speech and rubbing
    w = min(len(mid), max(8, int(rate)))
    sums = np.cumsum(np.concatenate(([0.0], mid)))
    start = int(np.argmin(sums[w:] - sums[:-w]))
    calm = mid[start:start + w]
    calm_fill = float(np.median(calm) - np.percentile(calm, 95))

    features = {
        "cycle_murmur_swing": swing,  # How much the 110-400 Hz loudness rises and falls within the typical heartbeat; a murmur is tied to the heartbeat, while room noise averages out.
        "cycle_murmur_duty": duty,  # Share of the typical heartbeat in which the 110-400 Hz sound stays above half of its log range; murmurs last long, while normal heart sounds are short.
        "cycle_murmur_agreement": _agreement(mid_rows),  # Usual correlation of each heartbeat's 110-400 Hz loudness shape with the other beats; a murmur repeats every beat, while crying and breathing do not.
        "gap_contrast_mid": abs(m1 - m2),  # Log ratio of the 110-400 Hz loudness between the two gaps separating the heart sounds; a murmur usually fills only systole or only diastole.
        "gap_contrast_high": abs(h1 - h2),  # The same comparison of the two gaps at 200-450 Hz; harsh murmurs still show there, while the tails of normal heart sounds have faded.
        "loud_gap_vs_sounds": float(loud - sounds),  # Log ratio of the louder gap to the heart sounds themselves at 110-400 Hz; it nears or passes zero when a murmur is as loud as the heart sounds.
        "gap_murmur_vs_low_beat": murmur_vs_low,  # Log ratio of the louder gap at 110-400 Hz to the peak of the 25-90 Hz heart sound; it measures murmur strength without depending on the device's gain.
        "calm_second_fill": calm_fill,  # Log ratio of the middle to the peak 110-400 Hz loudness in the quietest second; it is very negative for clean silent gaps and closer to zero when a murmur fills them.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}


def _track_beats(low_s, period):
    # Follow the strongest low-frequency heart sound from beat to beat, allowing the rate to drift
    template = np.median(_cycles(low_s, period), axis=0)
    first = int(np.argmax(template))
    rolled = np.roll(template, -first)
    a, b = int(0.25 * period), int(0.75 * period) + 1
    second = (a + int(np.argmax(rolled[a:b]))) / float(period)
    reach = max(1, int(0.1 * period))
    marks = [first]
    while marks[-1] + period < len(low_s):
        start = marks[-1] + period - reach
        part = low_s[start:marks[-1] + period + reach + 1]
        marks.append(start + int(np.argmax(part)))
    return marks, second


def _beat_gaps(marks, second):
    # For each beat: (systole start, end, diastole start, end); systole is the shorter gap
    gaps = []
    for b, e in zip(marks[:-1], marks[1:]):
        length = e - b
        s = b + int(round(second * length))
        guard = max(1, int(round(0.1 * length)))
        g1 = (b + guard, max(b + guard + 1, s - guard))
        g2 = (s + guard, max(s + guard + 1, e - guard))
        gaps.append(g1 + g2 if second <= 0.5 else g2 + g1)
    return gaps


def _tonality(seg, fs):
    # Best similarity of a short piece with itself 3 to 10 ms later: near 1 for a voice, lower for noise
    best = 0.0
    for lag in range(max(1, int(0.003 * fs)), int(0.010 * fs) + 1):
        if len(seg) < 2 * lag + 8:
            break
        a, b = seg[:-lag], seg[lag:]
        d = np.sqrt(np.dot(a, a) * np.dot(b, b))
        if d > 1e-12:
            best = max(best, float(np.dot(a, b) / d))
    return best


def _bump_width(v, rate):
    # Usual duration in seconds of the clear bumps of a log envelope
    wlen = max(5, int(1.0 * rate))
    peaks, _ = sps.find_peaks(v, prominence=0.7, wlen=wlen)
    if len(peaks) == 0:
        return 0.0
    widths = sps.peak_widths(v, peaks, rel_height=0.5, wlen=wlen)[0]
    return float(np.median(widths) / rate)


def _trailing(a, b, rate):
    # How much better b matches a when b comes 80 to 200 ms later than when both come together
    n = len(a)
    together = float(np.dot(a, b)) / n
    later = [float(np.dot(a[:-k], b[k:])) / (n - k)
             for k in range(max(1, int(0.08 * rate)), int(0.2 * rate) + 1)]
    return max(later) - together if later else 0.0


def round_2(signal, fs):
    names = ["systole_vs_diastole", "gap_difference_consistency", "calmest_beat_murmur",
             "loud_gap_colour", "loud_gap_tonality", "loud_gap_middle_vs_edges",
             "murmur_band_bump_width", "murmur_band_trails_beat"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < fs or np.std(x) < 1e-9:
        return {k: 0.0 for k in names}
    x = x - np.median(x)
    step = max(1, int(round(fs / 200.0)))
    rate = fs / step

    low = _log_envelope(x, fs, 25.0, 90.0, step)
    body = _log_envelope(x, fs, 60.0, 150.0, step)
    mid = _log_envelope(x, fs, 110.0, 400.0, step)
    high = _log_envelope(x, fs, 200.0, 450.0, step)
    low_s, mid_s = _standardise(low, rate), _standardise(mid, rate)

    period, _ = _heart_period(low_s + mid_s, rate)
    marks, second = _track_beats(low_s, period)
    gaps = _beat_gaps(marks, second)

    signed = consistency = calm_murmur = colour = tone = middle = 0.0
    if gaps:
        sys_level = np.array([np.median(mid[g[0]:g[1]]) for g in gaps])
        dia_level = np.array([np.median(mid[g[2]:g[3]]) for g in gaps])
        diff = sys_level - dia_level
        signed = float(np.median(diff))
        consistency = float(abs(np.mean(diff)) / (np.std(diff) + 0.2))

        # The gap that is usually louder is the one where a murmur would be
        loud = [(g[0], g[1]) if signed >= 0 else (g[2], g[3]) for g in gaps]

        # The beat with the least sound in the murmur band is the least disturbed one
        calm = int(np.argmin([np.mean(mid[b:e]) for b, e in zip(marks[:-1], marks[1:])]))
        beat_peak = float(np.max(low[marks[calm]:marks[calm + 1] + 1]))
        calm_murmur = float(max(sys_level[calm], dia_level[calm])) - beat_peak

        colour = float(np.median([np.median(high[a:b] - body[a:b]) for a, b in loud]))

        sos = sps.butter(3, [min(110.0, 0.2 * fs), min(450.0, 0.45 * fs)],
                         btype="bandpass", fs=fs, output="sos")
        y = sps.sosfiltfilt(sos, x)
        tone = float(np.median([_tonality(y[a * step:b * step], fs) for a, b in loud]))

        shapes = []
        for a, b in loud:
            third = (b - a) // 3
            if third >= 1:
                edges = 0.5 * (np.mean(mid[a:a + third]) + np.mean(mid[b - third:b]))
                shapes.append(float(np.mean(mid[a + third:b - third]) - edges))
        middle = float(np.median(shapes)) if shapes else 0.0

    features = {
        "systole_vs_diastole": signed,  # Usual log ratio of the 110-400 Hz loudness in the shorter gap (systole) to the longer gap (diastole) of the same beat; most murmurs in children are systolic, so it is clearly positive for them.
        "gap_difference_consistency": consistency,  # Average difference between the two gaps divided by its variation over the beats; a murmur makes the same gap louder in every beat, while noise falls in either gap.
        "calmest_beat_murmur": calm_murmur,  # Log ratio of the louder gap at 110-400 Hz to the 25-90 Hz heart sound in the calmest beat only; a murmur is still there when crying and rubbing pause.
        "loud_gap_colour": colour,  # Log ratio of 200-450 Hz to 60-150 Hz loudness inside the usually louder gap; murmurs from turbulent flow are higher in pitch than the tails of heart sounds and body rumble.
        "loud_gap_tonality": tone,  # Usual similarity of the sound in the louder gap with itself 3 to 10 ms later; crying and voice are tonal and score high, while most murmurs are noise-like.
        "loud_gap_middle_vs_edges": middle,  # Log ratio of the 110-400 Hz loudness in the middle of the louder gap to its edges; it is higher for a murmur that swells or stays level, and negative when only the tails of the heart sounds are present.
        "murmur_band_bump_width": _bump_width(mid, rate),  # Usual duration in seconds of the loudness bumps at 110-400 Hz; heart sounds and clicks are short, a murmur joins them into long bumps, and no heart period is needed.
        "murmur_band_trails_beat": _trailing(low_s, mid_s, rate),  # How much better the 110-400 Hz loudness matches the low-frequency beat 80 to 200 ms later than at the same moment; a murmur follows a heart sound, while normal sounds are loud in both bands together.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}


def _clear_period(low, body, rate):
    # Heart period from the two low bands, with limited influence of single loud events
    v = np.clip(_standardise(low, rate), -2.0, 2.0) + np.clip(_standardise(body, rate), -2.0, 2.0)
    v = v - np.mean(v)
    return _heart_period(v, rate)


def _gap_levels(env, gaps):
    # Usual log loudness in the first and second gap of every beat
    first = np.array([np.median(env[g[0]:g[1]]) for g in gaps])
    other = np.array([np.median(env[g[2]:g[3]]) for g in gaps])
    return first, other


def _alternation(low_s, env, rate):
    # Do the intervals between successive heart sounds alternate between loud and quiet?
    peaks, _ = sps.find_peaks(low_s, prominence=0.7, distance=max(1, int(0.14 * rate)))
    levels = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        quarter = (b - a) // 4
        levels.append(float(np.median(env[a + quarter:max(a + quarter + 1, b - quarter)])))
    if len(levels) < 4:
        return 0.0
    g = np.array(levels)
    # Each interval against the mean of its two neighbours, which cancels slow trends
    c = g[1:-1] - 0.5 * (g[:-2] + g[2:])
    p = float(np.median(-c[:-1] * c[1:]))
    return float(np.sign(p) * np.sqrt(abs(p)))


def _evenness(seg):
    # Usual size of the samples relative to the largest ones, about 0.34 for steady noise
    size = np.abs(seg)
    if len(size) < 8:
        return 0.0
    top = float(np.percentile(size, 95))
    return float(np.median(size)) / top if top > 1e-9 else 0.0


def round_3(signal, fs):
    names = ["weak_beat_gap_excess", "neighbour_gap_alternation", "soft_band_gap_contrast",
             "excess_colour", "loud_gap_early_vs_late", "loud_gap_evenness",
             "slow_loudness_share", "low_beat_clarity"]
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < fs or np.std(x) < 1e-9:
        return {k: 0.0 for k in names}
    x = x - np.median(x)
    step = max(1, int(round(fs / 200.0)))
    rate = fs / step

    low = _log_envelope(x, fs, 25.0, 90.0, step)
    body = _log_envelope(x, fs, 60.0, 180.0, step)
    mid = _log_envelope(x, fs, 110.0, 400.0, step)
    high = _log_envelope(x, fs, 200.0, 450.0, step)
    low_s = _standardise(low, rate)

    period, clarity = _clear_period(low, body, rate)
    marks, second = _track_beats(low_s, period)
    gaps = _beat_gaps(marks, second)

    weak = soft = colour = early = even = 0.0
    if gaps:
        m1, m2 = _gap_levels(mid, gaps)
        b1, b2 = _gap_levels(body, gaps)
        h1, h2 = _gap_levels(high, gaps)

        # Orientation: the gap that is usually louder is where a murmur would be
        side = 1.0 if np.median(m1 - m2) >= 0 else -1.0
        weak = float(np.percentile(side * (m1 - m2), 25))
        soft = float(np.median(side * (b1 - b2)))
        colour = float(np.median(side * ((h1 - b1) - (h2 - b2))))

        sos = sps.butter(3, [min(110.0, 0.2 * fs), min(450.0, 0.45 * fs)],
                         btype="bandpass", fs=fs, output="sos")
        y = sps.sosfiltfilt(sos, x)
        slopes, evens = [], []
        for g in gaps:
            a, b = (g[0], g[1]) if side > 0 else (g[2], g[3])
            half = (b - a) // 2
            if half >= 1:
                slopes.append(float(np.mean(mid[a:a + half]) - np.mean(mid[b - half:b])))
            evens.append(_evenness(y[a * step:b * step]))
        early = float(np.median(slopes)) if slopes else 0.0
        even = float(np.median(evens))

    # Part of the loudness changes that is slower than about one second
    slow = ndimage.uniform_filter1d(mid, max(3, int(rate)), mode="nearest")
    slow_sd, fast_sd = float(np.std(slow)), float(np.std(mid - slow))
    total = slow_sd + fast_sd
    slow_share = slow_sd / total if total > 1e-9 else 0.0

    features = {
        "weak_beat_gap_excess": weak,  # Lower quartile over the beats of the log ratio of the usually louder gap to the other gap at 110-400 Hz; a murmur keeps it positive even in its weakest beats, while passing noise does not.
        "neighbour_gap_alternation": _alternation(low_s, mid, rate),  # How strongly the 110-400 Hz loudness alternates between successive intervals of the heart sounds; a systolic or diastolic murmur fills every second interval, and no heart period is needed.
        "soft_band_gap_contrast": soft,  # Log ratio of the usually louder gap to the other gap at 60-180 Hz; soft, low-pitched murmurs in children show here although they are weak in the higher bands.
        "excess_colour": colour,  # How much more the louder gap leans to 200-450 Hz over 60-180 Hz than the quieter gap of the same beat; this keeps the pitch of the murmur and cancels steady room noise and the device's response.
        "loud_gap_early_vs_late": early,  # Log ratio of the 110-400 Hz loudness in the first half of the louder gap to its second half; fading tails of heart sounds score high, while murmurs that last through the gap or grow score near or below zero.
        "loud_gap_evenness": even,  # Usual sample size divided by the largest sizes at 110-450 Hz inside the louder gap; a murmur is continuous noise and scores high, while clicks and rubs are a few spikes and score low.
        "slow_loudness_share": slow_share,  # Share of the 110-400 Hz loudness changes that is slower than about one second; breathing, crying and handling change slowly, while a murmur comes and goes with each beat.
        "low_beat_clarity": float(clarity),  # Strength of the repetition of the low-frequency heart sounds at the heart period; it tells the model how far the beat-based murmur features can be trusted in this window.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in features.items()}
