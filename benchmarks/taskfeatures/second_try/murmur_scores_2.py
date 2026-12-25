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


def _beat_frames(low_db, lag):
    # frame indices of each beat (beats x phases), following small rate changes
    n = len(low_db)
    slack = max(1, int(round(0.08 * lag)))
    phases = np.arange(lag)
    starts = [0]
    template = low_db[np.clip(phases, 0, n - 1)].astype(float)
    while True:
        centre = starts[-1] + lag
        best, best_score = None, -np.inf
        ref = template - template.mean()
        for s in range(centre - slack, centre + slack + 1):
            if s + lag > n:
                break
            seg = low_db[s:s + lag]
            seg = seg - seg.mean()
            score = np.sum(seg * ref) / (np.sqrt(np.sum(seg ** 2) * np.sum(ref ** 2)) + 1e-9)
            score -= 0.01 * abs(s - centre) / slack
            if score > best_score:
                best, best_score = s, score
        if best is None:
            break
        k = len(starts)
        template = (template * k + low_db[best:best + lag]) / (k + 1.0)
        starts.append(best)
    index = np.array(starts)[:, None] + phases[None, :]
    return np.clip(index, 0, n - 1)


def _two_sounds(profile, step):
    # phases of the two main heart sounds in the average beat
    lag = len(profile)
    smooth = ndimage.gaussian_filter1d(profile, 1.5, mode="wrap")
    gap = max(2, int(round(0.12 / step)))
    peaks, info = sps.find_peaks(np.tile(smooth, 3), distance=gap, prominence=1.0)
    keep = (peaks >= lag) & (peaks < 2 * lag)
    order = np.argsort(-info["prominences"][keep])
    peaks = peaks[keep][order] - lag
    first = int(peaks[0]) if len(peaks) else int(np.argmax(smooth))
    second = None
    for p in peaks[1:]:
        d = (int(p) - first) % lag
        if min(d, lag - d) >= gap:
            second = int(p)
            break
    if second is None:
        second = (first + int(round(0.4 * lag))) % lag
    return first, second


def _arc(start, length, low, high, lag):
    # phases between two fractions of the interval that begins at a sound
    a = int(np.ceil(low * length))
    b = max(a + 1, int(np.floor(high * length)) + 1)
    return (start + np.arange(a, b)) % lag


def _pattern_repeat(stack):
    # mean correlation between the rows of all pairs of beats
    if len(stack) < 2:
        return 0.0
    norm = np.sqrt(np.sum(stack ** 2, axis=1))
    good = norm > 1e-6
    if good.sum() < 2:
        return 0.0
    unit = stack[good] / norm[good][:, None]
    corr = unit @ unit.T
    return float(np.mean(corr[np.triu_indices(len(unit), 1)]))


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) == 0:
        x = np.zeros(64)
    x = x - np.median(x)
    scale = np.std(x)
    x = x / scale if scale > 1e-12 else np.zeros(len(x))

    power, freqs, step = _spectrogram(x, fs)
    low_db = _band_db(power, freqs, 30.0, 110.0)
    high_db = _band_db(power, freqs, 130.0, 400.0)

    # cut the window into beats and find the two sounds in the average beat
    lag = max(20, int(_cycle_lag(low_db, step)))
    index = _beat_frames(low_db, lag)
    first, second = _two_sounds(np.median(low_db[index], axis=0), step)
    forward = (second - first) % lag
    if forward <= lag - forward:
        sys_start, sys_len, dia_start = first, forward, second
    else:
        sys_start, sys_len, dia_start = second, lag - forward, first
    dia_len = lag - sys_len

    systole = _arc(sys_start, sys_len, 0.30, 0.75, lag)
    diastole = _arc(dia_start, dia_len, 0.35, 0.80, lag)

    # one systole-diastole contrast per beat
    beats = high_db[index]
    sys_level = np.median(beats[:, systole], axis=1)
    dia_level = np.median(beats[:, diastole], axis=1)
    contrast = sys_level - dia_level
    signed = np.median(contrast)
    consistency = abs(np.mean(contrast)) / (np.std(contrast) + 1.0)

    if signed >= 0:
        loud, quiet = systole, diastole
        wide = _arc(sys_start, sys_len, 0.20, 0.85, lag)
        quiet_level = dia_level
    else:
        loud, quiet = diastole, systole
        wide = _arc(dia_start, dia_len, 0.20, 0.85, lag)
        quiet_level = sys_level

    # the beats with the least background noise
    calm = np.argsort(quiet_level)[:max(1, (len(quiet_level) + 1) // 2)]
    calm_contrast = abs(np.mean(contrast[calm]))

    # average beat in the murmur band: how well the louder interval is filled
    profile = np.median(beats, axis=0)
    fill = np.percentile(profile[wide], 20) - np.median(profile[quiet])
    third = max(1, len(wide) // 3)
    ends = 0.5 * (np.mean(profile[wide[:third]]) + np.mean(profile[wide[-third:]]))
    middle_part = profile[wide[third:-third]] if len(wide) > 2 * third else profile[wide]
    bulge = np.mean(middle_part) - ends

    # the same contrast in a low and in a high part of the murmur range
    excess = []
    for low, high in ((70.0, 150.0), (220.0, 450.0)):
        part = np.median(_band_db(power, freqs, low, high)[index], axis=0)
        excess.append(np.median(part[loud]) - np.median(part[quiet]))

    # time-frequency pattern of the two intervals, compared between beats
    both = np.concatenate([systole, diastole])
    patterns = []
    for low, high in ((100.0, 160.0), (160.0, 230.0), (230.0, 320.0), (320.0, 450.0)):
        part = _band_db(power, freqs, low, high)[index][:, both]
        patterns.append(part - part.mean(axis=1, keepdims=True))
    repeat = _pattern_repeat(np.concatenate(patterns, axis=1))

    return {
        "systole_over_diastole_db": _finite(signed),  # Typical level at 130-400 Hz in the shorter interval between heart sounds minus that in the longer one, because most murmurs in children are systolic.
        "contrast_consistency": _finite(consistency),  # Difference between the two intervals divided by its variation from beat to beat, which is high for a murmur in every beat and low for chance noise.
        "calm_beats_contrast_db": _finite(calm_contrast),  # Difference between the two intervals in only the beats with the quietest background, which can reveal a soft murmur that crying hides elsewhere.
        "loud_interval_fill_db": _finite(fill),  # Level of the weakest parts of the louder interval above the quieter interval in the average beat, which is high only when sound fills the interval instead of a brief click.
        "loud_interval_bulge_db": _finite(bulge),  # Level in the middle of the louder interval minus that at its ends, because murmurs stay strong or swell there while normal heart sounds just fade away.
        "low_murmur_excess_db": _finite(excess[0]),  # Louder minus quieter interval at 70-150 Hz, which catches soft low-pitched murmurs that the main murmur band misses.
        "high_murmur_excess_db": _finite(excess[1]),  # Louder minus quieter interval at 220-450 Hz, which shows harsh high-pitched turbulence that leftover heart sound does not reach.
        "interval_pattern_repeat": _finite(repeat),  # Average correlation between beats of the time and pitch pattern between the heart sounds, because a murmur repeats its pattern while room noise does not.
    }
