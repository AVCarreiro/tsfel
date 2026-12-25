import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else 0.0


def _spectrogram(x, fs):
    # power per frame and frequency, 64 ms windows every 10 ms
    size = max(16, int(round(0.064 * fs)))
    hop = max(1, int(round(0.010 * fs)))
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    starts = np.arange(0, len(x) - size + 1, hop)
    frames = x[starts[:, None] + np.arange(size)[None, :]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2
    freqs = np.fft.rfftfreq(size, 1.0 / fs)
    return power, freqs, hop / float(fs)


def _band_db(power, freqs, low, high):
    keep = (freqs >= low) & (freqs <= high)
    if not np.any(keep):
        keep = np.ones(len(freqs), dtype=bool)
    total = power[:, keep].sum(axis=1)
    floor = 1e-8 * total.max() + 1e-12
    return 10.0 * np.log10(total + floor)


def _heart_sounds(low_db, step):
    # S1 and S2 are the prominent bumps of the low-frequency envelope
    env = ndimage.gaussian_filter1d(low_db, 0.015 / step)
    gap = max(1, int(round(0.13 / step)))
    peaks = np.array([], dtype=int)
    for prominence in (5.0, 3.0, 1.5):
        peaks, _ = sps.find_peaks(env, distance=gap, prominence=prominence,
                                  height=np.median(env))
        if len(peaks) >= 5:
            break
    if len(peaks) < 3:
        # no visible beats: use a regular grid so the features stay defined
        peaks = np.arange(0, len(env), max(2, int(round(0.3 / step))))
    return peaks


def _gaps(peaks, step, n):
    # middle part of each interval between neighbouring heart sounds
    gaps = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        if (b - a) * step > 1.0:
            continue
        start = int(round(a + 0.30 * (b - a)))
        stop = int(round(a + 0.75 * (b - a))) + 1
        stop = min(stop, n)
        if stop > start:
            gaps.append((start, stop, a, b))
    if not gaps:
        gaps.append((0, n, 0, n - 1))
    return gaps


def _cycle_lag(low_db, step):
    # heart cycle length in frames, from the self-similarity of the envelope
    x = low_db - low_db.mean()
    first = int(round(0.35 / step))
    last = min(int(round(1.2 / step)), len(x) // 2)
    if last <= first:
        return max(1, first)
    scores = []
    for lag in range(first, last + 1):
        a, b = x[:-lag], x[lag:]
        scores.append(np.sum(a * b) / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-9))
    return first + int(np.argmax(scores))


def _masked_repeat(x, mask, lag):
    # correlation with the next beat, using only frames between heart sounds
    if lag >= len(x):
        return 0.0
    keep = mask[:-lag] & mask[lag:]
    if keep.sum() < 10:
        return 0.0
    a = x[:-lag][keep]
    b = x[lag:][keep]
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / denom) if denom > 1e-6 else 0.0


def _centroid(spectrum, freqs):
    return float(np.sum(spectrum * freqs) / (np.sum(spectrum) + 1e-12))


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) == 0:
        x = np.zeros(64)
    x = x - np.median(x)
    scale = np.std(x)
    x = x / scale if scale > 1e-12 else np.zeros(len(x))

    power, freqs, step = _spectrogram(x, fs)
    n = len(power)
    low_db = _band_db(power, freqs, 30.0, 110.0)
    high_db = _band_db(power, freqs, 130.0, 400.0)

    peaks = _heart_sounds(low_db, step)
    gaps = _gaps(peaks, step, n)

    levels, drops, tilts, parity = [], [], [], []
    mask = np.zeros(n, dtype=bool)
    order = {int(p): i for i, p in enumerate(peaks)}
    for start, stop, a, b in gaps:
        level = np.median(high_db[start:stop])
        near_a = high_db[max(0, a - 3):a + 4].max()
        near_b = high_db[max(0, b - 3):b + 4].max()
        levels.append(level)
        drops.append(level - 0.5 * (near_a + near_b))
        tilts.append(level - np.median(low_db[start:stop]))
        parity.append(order.get(int(a), 0) % 2)
        mask[start:stop] = True
    levels = np.array(levels)
    parity = np.array(parity)

    # systole and diastole alternate, so split the gaps into even and odd
    residual = levels - np.median(levels)
    alternation = 0.0
    loud = np.ones(len(levels), dtype=bool)
    if np.any(parity == 0) and np.any(parity == 1):
        even = np.median(levels[parity == 0])
        odd = np.median(levels[parity == 1])
        alternation = abs(even - odd)
        residual = np.where(parity == 0, levels - even, levels - odd)
        loud = parity == (0 if even >= odd else 1)

    # mean spectrum of the louder kind of gap, and of the heart sounds
    loud_frames = np.concatenate([np.arange(g[0], g[1])
                                  for g, k in zip(gaps, loud) if k])
    band = (freqs >= 60.0) & (freqs <= 450.0)
    if not np.any(band):
        band = np.ones(len(freqs), dtype=bool)
    gap_spec = np.median(power[loud_frames][:, band], axis=0)
    sound_spec = np.median(power[peaks][:, band], axis=0)
    band_freqs = freqs[band]
    centroid_ratio = 0.0
    if gap_spec.sum() > 1e-12 and sound_spec.sum() > 1e-12:
        centroid_ratio = np.log((_centroid(gap_spec, band_freqs) + 1.0)
                                / (_centroid(sound_spec, band_freqs) + 1.0))

    repeat = _masked_repeat(ndimage.gaussian_filter1d(high_db, 1.5), mask,
                            _cycle_lag(low_db, step))
    over_floor = np.median(levels[loud]) - np.percentile(high_db, 5)
    peak_share = gap_spec.max() / (gap_spec.sum() + 1e-12)

    return {
        "gap_vs_sound_high_db": _finite(np.median(drops)),  # Level at 130-400 Hz midway between heart sounds relative to the neighbouring sounds, which is higher when a murmur fills the normally silent gap.
        "gap_high_low_tilt_db": _finite(np.median(tilts)),  # Energy at 130-400 Hz relative to 30-110 Hz inside the gaps, because murmurs are higher pitched than leftover heart sound and rumble.
        "gap_alternation_db": _finite(alternation),  # Difference in murmur-band level between alternate gaps, which grows when only systole or only diastole contains a murmur while steady noise fills both.
        "gap_beat_repeat": _finite(repeat),  # Correlation of the murmur-band envelope between the gaps of one beat and the next, because a murmur returns every cycle while crying and room noise do not.
        "gap_level_spread_db": _finite(np.sqrt(np.mean(residual ** 2))),  # Variation of the level among gaps of the same kind, which is small for a steady murmur and large for sporadic noise.
        "loud_gap_over_floor_db": _finite(over_floor),  # Level of the louder kind of gap above the quietest moments of the window, which shows sound added on top of the background noise.
        "gap_sound_centroid_ratio": _finite(centroid_ratio),  # Log ratio of the average frequency in the louder gaps to that in the heart sounds, because turbulent flow sounds higher pitched than valve closure.
        "gap_peak_share": _finite(peak_share),  # Share of the louder gaps' spectrum held by its strongest frequency, which separates musical or narrow murmurs from broad background hiss.
    }


# Second look at round 1:
# - Likely to work: level of the murmur band between heart sounds, and comparing the two kinds of gap.
# - Weak: 64 ms frames smear heart sounds into the short gaps of a child, one missed or extra peak
#   swaps the even/odd gaps, and nothing says which gap is systole.
# - Missing: beats aligned one by one, systole against diastole, the shape of the sound inside a gap,
#   the cleanest beats, and how clearly the heart can be heard at all.


def _fine_env_db(x, fs, low, high, hop):
    # band power in dB with about 10 ms smoothing, sampled every hop samples
    top = min(high, 0.45 * fs)
    bottom = low if low < 0.9 * top else 0.5 * top
    sos = sps.butter(3, [bottom, top], btype="bandpass", fs=fs, output="sos")
    y = sps.sosfiltfilt(sos, x)
    power = ndimage.gaussian_filter1d(y * y, max(1.0, 0.010 * fs))[::hop]
    return 10.0 * np.log10(np.maximum(power, 0.0) + 1e-8 * np.max(power) + 1e-12)


def _cycle_and_score(env, step):
    # shortest clear repetition of the envelope, so that two beats are not taken as one
    x = env - env.mean()
    first = max(2, int(round(0.35 / step)))
    last = min(int(round(1.2 / step)), len(x) // 2)
    if last <= first + 2 or np.sum(x * x) < 1e-6:
        return max(2, min(first, len(x) // 2)), 0.0
    scores = np.zeros(last - first + 1)
    for i in range(len(scores)):
        a, b = x[:-(first + i)], x[first + i:]
        scores[i] = np.sum(a * b) / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-9)
    best = int(np.argmax(scores))
    peaks, _ = sps.find_peaks(scores)
    good = peaks[scores[peaks] >= 0.85 * scores[best]] if scores[best] > 0 else []
    if len(good) > 0:
        best = int(good[0])
    return first + best, float(scores[best])


def _track_beats(env, lag):
    # follow the loudest heart sound from beat to beat, allowing the rhythm to vary
    n = len(env)
    start = int(np.argmax([env[o::lag].mean() for o in range(lag)]))
    half = max(1, int(round(0.15 * lag)))
    beats = [start]
    while beats[-1] + lag < n:
        centre = beats[-1] + lag
        a = max(beats[-1] + 2, centre - half)
        b = min(n, centre + half + 1)
        if b <= a:
            break
        beats.append(a + int(np.argmax(env[a:b])))
    if len(beats) < 2:
        beats = [0, n - 1]
    return beats


def _beat_matrix(env, beats, bins):
    # one row per beat, stretched to the same number of phases
    phase = np.arange(bins) / float(bins)
    grid = np.arange(len(env))
    return np.array([np.interp(a + phase * (b - a), grid, env)
                     for a, b in zip(beats[:-1], beats[1:])])


def _inside(a, b, low, high):
    # phase bins lying between two fractions of the interval from a to b
    start = int(round(a + low * (b - a)))
    return np.arange(start, max(start + 1, int(round(a + high * (b - a)))))


def round_2(signal, fs):
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    shortest = max(256, int(fs))
    if len(x) < shortest:
        x = np.pad(x, (0, shortest - len(x)))
    x = x - np.median(x)
    scale = np.std(x)
    x = x / scale if scale > 1e-12 else np.zeros(len(x))

    hop = max(1, int(round(0.005 * fs)))
    step = hop / fs
    low_db = ndimage.gaussian_filter1d(_fine_env_db(x, fs, 30.0, 110.0, hop), 4.0)
    murmur_db = _fine_env_db(x, fs, 120.0, 400.0, hop)
    mid_db = _fine_env_db(x, fs, 100.0, 200.0, hop)
    high_db = _fine_env_db(x, fs, 200.0, 400.0, hop)

    lag, strength = _cycle_and_score(low_db, step)
    beats = _track_beats(low_db, lag)
    bins = 60
    low_rows = _beat_matrix(low_db, beats, bins)
    rows = _beat_matrix(murmur_db, beats, bins)
    tilt_rows = _beat_matrix(high_db - mid_db, beats, bins)
    profile = np.median(rows, axis=0)

    # the other heart sound is the main low-frequency bump away from the anchor sound
    low_profile = np.median(low_rows, axis=0)
    first, last = int(0.25 * bins), int(0.75 * bins)
    part = low_profile[first:last]
    bumps, _ = sps.find_peaks(part)
    if len(bumps) > 0:
        second = first + int(bumps[np.argmax(part[bumps])])
    else:
        second = bins // 2

    # systole is normally the shorter interval between the two sounds
    if second <= bins // 2:
        systole, diastole = (0, second), (second, bins)
    else:
        systole, diastole = (second, bins), (0, second)
    sys_bins = _inside(systole[0], systole[1], 0.30, 0.75)
    dia_bins = _inside(diastole[0], diastole[1], 0.30, 0.75)
    sys_levels = np.median(rows[:, sys_bins], axis=1)
    dia_levels = np.median(rows[:, dia_bins], axis=1)
    sys_minus_dia = sys_levels - dia_levels

    # the louder interval may hold the murmur, the quieter one serves as background
    if np.median(sys_minus_dia) >= 0:
        loud, loud_bins, quiet_bins = systole, sys_bins, dia_bins
        loud_levels, difference = sys_levels, sys_minus_dia
    else:
        loud, loud_bins, quiet_bins = diastole, dia_bins, sys_bins
        loud_levels, difference = dia_levels, -sys_minus_dia

    # loudest murmur-band moment near either heart sound, for every beat
    around = np.concatenate([np.arange(-4, 5), np.arange(second - 4, second + 5)]) % bins
    sound_levels = rows[:, around].max(axis=1)
    clean_beat = np.percentile(loud_levels - sound_levels, 25)

    floor = np.percentile(profile, 5)
    top = profile[around].max()
    fill = np.mean(profile[loud_bins] - floor) / max(top - floor, 3.0)

    centre = np.mean(profile[_inside(loud[0], loud[1], 0.40, 0.65)])
    early = np.mean(profile[_inside(loud[0], loud[1], 0.12, 0.28)])
    late = np.mean(profile[_inside(loud[0], loud[1], 0.75, 0.90)])
    bulge = centre - 0.5 * (early + late)

    usual = np.median(difference)
    spread = np.median(np.abs(difference - usual))
    contrast = usual / (spread + 2.0)

    tilt_excess = np.median(np.median(tilt_rows[:, loud_bins], axis=1)
                            - np.median(tilt_rows[:, quiet_bins], axis=1))
    inner = rows[:, loud_bins]
    crest = np.median(inner.max(axis=1) - np.median(inner, axis=1))

    return {
        "sys_minus_dia_db": _finite(np.median(sys_minus_dia)),  # Murmur-band level in the shorter interval (systole) minus that in the longer one (diastole), which rises because most murmurs in children are systolic while noise fills both.
        "clean_beat_gap_vs_sound_db": _finite(clean_beat),  # Level of the louder gap relative to the heart sounds in the cleaner beats, which stays high with a murmur but falls low when only some beats were noisy.
        "loud_gap_fill": _finite(fill),  # Position of the louder gap between the quietest phase of the average beat and its heart sounds, which approaches one when a murmur bridges the silence.
        "loud_gap_bulge_db": _finite(bulge),  # Level in the middle of the louder gap minus its edges, because a murmur is flat or diamond shaped while an empty gap sags between the two sounds.
        "gap_contrast_steadiness": _finite(contrast),  # Difference between the louder and quieter gap divided by its variation over beats, which is large only when the extra sound returns in every beat.
        "loud_gap_tilt_excess_db": _finite(tilt_excess),  # Balance of 200-400 Hz to 100-200 Hz in the louder gap minus the same in the quieter gap, which shows the pitch of the added sound with the background and device cancelled.
        "loud_gap_crest_db": _finite(crest),  # Peak above the usual level inside the louder gap, which is small for a steady blowing murmur and large for clicks, rubbing or a badly placed heart sound.
        "beat_clarity": _finite(strength),  # Self-similarity of the low-frequency envelope one heart cycle later, which tells the model whether the beats are clear enough to trust the gap features.
    }


# Critical look at rounds 1 and 2:
# - Likely to work: the murmur band between heart sounds, compared with the other gap of the same beat.
# - Weak: one fixed band (120-400 Hz) dilutes narrow or low-pitched murmurs, medians over 4-7 beats still
#   follow crying, and in fast hearts "systole is shorter" is unreliable, so signed features can flip.
# - Added here: the excess in many narrow bands, the quietest beat of each gap (noise only adds energy),
#   the ringing of musical murmurs, the fading after each heart sound, the timing inside the gap,
#   a measure that needs no beat detection, and a check of how noisy the reference gap is.


def _gap_frames(beats, fraction, n, low, high):
    # frames inside the two intervals of every beat: anchor to second sound, second sound to next anchor
    kinds = ([], [])
    for a, b in zip(beats[:-1], beats[1:]):
        middle = a + fraction * (b - a)
        kinds[0].append(np.clip(_inside(a, middle, low, high), 0, n - 1))
        kinds[1].append(np.clip(_inside(middle, b, low, high), 0, n - 1))
    return kinds


def _narrow_bands_db(x, fs, hop, n):
    # level in 25 Hz wide bands for short frames (48 ms) centred on the envelope samples
    size = max(16, int(round(0.048 * fs)))
    padded = np.pad(x, (size // 2, size))
    index = np.arange(n)[:, None] * hop + np.arange(size)[None, :]
    frames = padded[np.minimum(index, len(padded) - 1)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    nfft = max(128, 2 * size)
    power = np.abs(np.fft.rfft(frames * np.hanning(size), n=nfft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    edges = np.arange(80.0, 455.0, 25.0)
    bands = np.zeros((n, len(edges) - 1))
    for i in range(len(edges) - 1):
        keep = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(keep):
            bands[:, i] = power[:, keep].mean(axis=1)
    return 10.0 * np.log10(bands + 1e-8 * bands.max() + 1e-12)


def _ringing(segment, fs):
    # strongest similarity of a short piece with itself one vibration (5 to 14 ms) later
    first = max(1, int(round(0.005 * fs)))
    last = min(int(round(0.014 * fs)), len(segment) // 2)
    best = 0.0
    for lag in range(first, last + 1):
        a, b = segment[:-lag], segment[lag:]
        energy = np.sqrt(np.sum(a * a) * np.sum(b * b))
        if energy > 1e-9:
            best = max(best, float(np.sum(a * b) / energy))
    return best


def _fading(env, times, step):
    # drop of the envelope from the peak of a heart sound to 60-90 ms after it
    n = len(env)
    near = max(1, int(round(0.03 / step)))
    start = max(1, int(round(0.06 / step)))
    stop = max(start + 1, int(round(0.09 / step)) + 1)
    drops = []
    for t in times:
        a = max(0, t - near)
        b = min(n, t + near + 1)
        if b <= a:
            continue
        peak = a + int(np.argmax(env[a:b]))
        if peak + stop <= n:
            drops.append(env[peak] - np.mean(env[peak + start:peak + stop]))
    return float(np.median(drops)) if drops else 0.0


def round_3(signal, fs):
    fs = float(fs)
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    shortest = max(256, int(fs))
    if len(x) < shortest:
        x = np.pad(x, (0, shortest - len(x)))
    x = x - np.median(x)
    scale = np.std(x)
    x = x / scale if scale > 1e-12 else np.zeros(len(x))

    # beats and the second heart sound, found as in round 2
    hop = max(1, int(round(0.005 * fs)))
    step = hop / fs
    low_db = ndimage.gaussian_filter1d(_fine_env_db(x, fs, 30.0, 110.0, hop), 4.0)
    murmur_db = _fine_env_db(x, fs, 120.0, 400.0, hop)
    n = len(murmur_db)
    lag, _ = _cycle_and_score(low_db, step)
    beats = _track_beats(low_db, lag)
    bins = 60
    low_profile = np.median(_beat_matrix(low_db, beats, bins), axis=0)
    first, last = int(0.25 * bins), int(0.75 * bins)
    part = low_profile[first:last]
    bumps, _ = sps.find_peaks(part)
    second = first + int(bumps[np.argmax(part[bumps])]) if len(bumps) > 0 else bins // 2
    fraction = second / float(bins)

    # spectrum of every gap in narrow bands, one row per beat
    bands_db = _narrow_bands_db(x, fs, hop, n)
    gaps = _gap_frames(beats, fraction, n, 0.30, 0.75)
    spectra = [np.array([np.median(bands_db[g], axis=0) for g in kind]) for kind in gaps]
    levels = [np.array([np.median(murmur_db[g]) for g in kind]) for kind in gaps]

    # the louder gap may hold the murmur, the quieter gap of the same beat is its background
    loud = 0 if np.median(levels[0] - levels[1]) >= 0 else 1
    quiet = 1 - loud
    excess = np.median(spectra[loud] - spectra[quiet], axis=0)
    smooth_excess = ndimage.uniform_filter1d(excess, 3, mode="nearest")

    # noise only adds energy, so the quietest beat is nearest to the true level of each gap
    persistent = np.min(levels[loud]) - np.min(levels[quiet])
    quiet_range = np.max(levels[quiet]) - np.min(levels[quiet])

    # ringing of the waveform inside the louder gaps
    top = min(300.0, 0.45 * fs)
    sos = sps.butter(2, [min(70.0, 0.5 * top), top], btype="bandpass", fs=fs, output="sos")
    y = sps.sosfiltfilt(sos, x)
    shortest_piece = int(round(0.06 * fs))
    ringing = []
    for g in gaps[loud]:
        start = int(g[0]) * hop
        stop = max((int(g[-1]) + 1) * hop, start + shortest_piece)
        ringing.append(_ringing(y[start:min(stop, len(y))], fs))

    # early against late part of the louder gap
    early = _gap_frames(beats, fraction, n, 0.20, 0.42)[loud]
    late = _gap_frames(beats, fraction, n, 0.58, 0.80)[loud]
    slope = np.median([np.mean(murmur_db[e]) - np.mean(murmur_db[l])
                       for e, l in zip(early, late)])

    # fading after both heart sounds
    times = [int(b) for b in beats]
    times += [int(round(a + fraction * (b - a))) for a, b in zip(beats[:-1], beats[1:])]
    fading = _fading(murmur_db, times, step)

    # share of time close to silence, without using the beats at all
    floor, ceiling = np.percentile(murmur_db, [5, 95])
    silent = np.mean(murmur_db <= floor + 0.35 * (ceiling - floor))

    return {
        "best_band_excess_db": _finite(np.max(smooth_excess)),  # Largest excess of the louder gap over the quieter gap in any narrow band from 80 to 455 Hz, which finds low-pitched or narrow murmurs that one wide band dilutes.
        "excess_band_share": _finite(np.mean(excess > 3.0)),  # Share of the narrow bands in which the louder gap exceeds the quieter one by over 3 dB, because turbulent flow raises many neighbouring bands while leftover heart sound raises only the lowest.
        "quietest_beat_excess_db": _finite(persistent),  # Level of the louder gap in its quietest beat minus that of the quieter gap in its quietest beat, which stays high for a murmur because it is never absent while crying and rubbing come and go.
        "loud_gap_ringing": _finite(np.median(ringing)),  # Similarity of the sound in the louder gap with itself one vibration later, which is high for the musical, humming murmurs common in children and low for hiss.
        "loud_gap_early_late_db": _finite(slope),  # Level early in the louder gap minus the level late in it, which separates murmurs that fade or grow from a steady background.
        "sound_fading_db": _finite(fading),  # Typical drop in the murmur band from a heart sound to 60-90 ms after it, which is large when silence follows and small when a murmur continues the sound.
        "near_silent_time_share": _finite(silent),  # Share of the window in which the murmur band stays near its quietest level, which shrinks when murmurs fill the pauses and does not depend on finding the beats correctly.
        "quiet_gap_range_db": _finite(quiet_range),  # Difference between the noisiest and calmest beat in the quieter gap, which reveals passing room noise or crying and tells the model how far to trust the gap comparisons.
    }
