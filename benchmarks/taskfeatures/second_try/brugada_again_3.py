import numpy as np
from scipy import signal as sps


def _clean(x):
    x = np.asarray(x, dtype=float).ravel()
    good = np.isfinite(x)
    if x.size == 0 or not good.any():
        return np.zeros(max(x.size, 1))
    if not good.all():
        idx = np.arange(x.size)
        x = np.interp(idx, idx[good], x[good])
    return x - np.median(x)


def _find_beats(x, fs):
    # QRS complexes are found by slope energy, so polarity does not matter
    high = min(25.0, 0.45 * fs)
    sos = sps.butter(2, [5.0, high], btype="bandpass", fs=fs, output="sos")
    band = sps.sosfiltfilt(sos, x)
    width = max(3, int(round(0.09 * fs)))
    energy = np.convolve(np.gradient(band) ** 2, np.ones(width) / width, mode="same")
    step = max(1, int(round(2.0 * fs)))
    tops = [np.max(energy[i:i + step]) for i in range(0, energy.size, step)]
    level = float(np.median(tops))
    if level <= 1e-14:
        return band, np.array([], dtype=int)
    peaks, _ = sps.find_peaks(energy, height=0.25 * level,
                              distance=max(1, int(round(0.35 * fs))))
    return band, peaks


def _median_beat(x, fs):
    # Returns the median beat and the index of its QRS centre, or None
    band, peaks = _find_beats(x, fs)
    pre = int(round(0.36 * fs))
    post = int(round(0.60 * fs))
    shift = max(1, int(round(0.05 * fs)))
    half = max(2, int(round(0.08 * fs)))
    peaks = peaks[(peaks >= pre + shift) & (peaks + post + shift < x.size)]
    if peaks.size == 0:
        return None
    for _ in range(2):
        template = np.median([band[p - half:p + half + 1] for p in peaks], axis=0)
        moved = []
        for p in peaks:
            scores = [np.dot(template, band[p + s - half:p + s + half + 1])
                      for s in range(-shift, shift + 1)]
            q = p + int(np.argmax(scores)) - shift
            if q >= pre + shift and q + post + shift < x.size:
                moved.append(q)
        if not moved:
            break
        peaks = np.array(moved, dtype=int)
    a = max(1, int(round(0.12 * fs)))
    b = max(0, int(round(0.05 * fs)))
    beats = []
    for p in peaks:
        beat = x[p - pre:p + post + 1]
        beats.append(beat - np.median(beat[pre - a:pre - b + 1]))
    return np.median(beats, axis=0), pre


def _qrs_onset(beat, centre, fs):
    slope = np.abs(np.gradient(beat))
    lo = max(0, centre - int(round(0.09 * fs)))
    hi = min(beat.size, centre + int(round(0.09 * fs)) + 1)
    limit = 0.15 * np.max(slope[lo:hi])
    above = np.flatnonzero(slope[lo:centre + 1] > limit)
    return lo + int(above[0]) if above.size else lo


def _part(t, beat, start, stop):
    # Beat resampled every 5 ms between two times counted from QRS onset
    grid = np.arange(start, stop + 0.0025, 0.005)
    return grid, np.interp(grid, t, beat)


def _p_to_qrs(t, beat):
    # Time from the P wave peak to QRS onset, after removing a straight line
    grid, y = _part(t, beat, -0.25, -0.03)
    line = np.linspace(np.mean(y[:3]), np.mean(y[-3:]), y.size)
    k = int(np.argmax(np.abs(y - line)))
    return float(-1000.0 * grid[k])


def _safe(v, limit):
    v = float(v)
    return float(np.clip(v, -limit, limit)) if np.isfinite(v) else 0.0


def round_1(signal, fs):
    fs = float(fs)
    x = _clean(signal)
    late_mv = fall = bulge = twave = hump = depth = late_part = p_time = 0.0

    found = None
    if x.size >= int(2 * fs) and np.ptp(x) > 1e-6:
        found = _median_beat(x, fs)

    if found is not None:
        beat, centre = found
        onset = _qrs_onset(beat, centre, fs)
        t = (np.arange(beat.size) - onset) / fs
        beat = beat - np.mean(_part(t, beat, -0.03, -0.01)[1])

        qrs = _part(t, beat, 0.0, 0.12)[1]
        size = float(np.ptp(qrs))
        if size > 1e-6:
            late = _part(t, beat, 0.08, 0.14)[1]
            late_mv = float(np.max(late))

            j_level = np.mean(_part(t, beat, 0.09, 0.12)[1])
            st_level = np.mean(_part(t, beat, 0.17, 0.20)[1])
            fall = (j_level - st_level) / size

            left = np.mean(_part(t, beat, 0.09, 0.11)[1])
            middle = np.mean(_part(t, beat, 0.15, 0.17)[1])
            right = np.mean(_part(t, beat, 0.21, 0.23)[1])
            bulge = (middle - 0.5 * (left + right)) / size

            t_seg = _part(t, beat, 0.22, 0.45)[1]
            twave = t_seg[int(np.argmax(np.abs(t_seg)))] / size

            grid, y = _part(t, beat, 0.0, 0.24)
            zone = np.flatnonzero((grid >= 0.0599) & (grid <= 0.1401))
            k = int(zone[np.argmax(y[zone])])
            rise = y[k] - np.min(y[:k + 1])
            drop = y[k] - np.min(y[k:min(y.size, k + 17)])
            hump = min(rise, drop) / size

            depth = -np.min(qrs) / size

            early_path = np.sum(np.abs(np.diff(_part(t, beat, 0.0, 0.08)[1])))
            late_path = np.sum(np.abs(np.diff(_part(t, beat, 0.08, 0.15)[1])))
            late_part = late_path / (early_path + late_path + 1e-9)

            p_time = _p_to_qrs(t, beat)

    return {
        "late_peak_mv": _safe(late_mv, 5.0),  # Highest level in mV 80 to 140 ms after QRS onset, which is raised by the high J point take-off of Brugada syndrome.
        "st_fall_rel": _safe(fall, 5.0),  # Drop from the J point to the ST segment 80 ms later relative to QRS size, which is positive in a coved Brugada pattern and usually negative in a normal rising ST segment.
        "st_bulge_rel": _safe(bulge, 5.0),  # Height of the middle ST segment above a straight line between its ends relative to QRS size, which separates a domed ST segment from a hollow or saddleback one.
        "t_signed_rel": _safe(twave, 10.0),  # Largest T wave deflection with its sign relative to QRS size, because a coved Brugada pattern ends in a negative T wave in the right chest leads.
        "late_hump_rel": _safe(hump, 5.0),  # Size of a separate late positive hump that both rises and falls again relative to QRS size, which captures the r prime wave of Brugada syndrome.
        "s_depth_rel": _safe(depth, 5.0),  # Share of the QRS size that lies below the level before the QRS, which shrinks when a late positive wave replaces the normal deep S wave in V1 to V3.
        "late_qrs_activity": _safe(late_part, 1.0),  # Share of the waveform movement that comes 80 to 150 ms after QRS onset, which grows with the delayed right ventricular conduction seen in Brugada syndrome.
        "p_to_qrs_ms": _safe(p_time, 400.0),  # Time in ms from the P wave peak to QRS onset, which can be longer because the sodium channel defect in Brugada syndrome slows conduction.
    }


# Second look at round 1:
# - The coved pattern (high J point, falling ST, negative T) is the strongest idea,
#   but it was mostly measured at fixed times; here the late wave is followed from its own peak.
# - Dividing by QRS size hides the absolute ST elevation, so one level in mV is added.
# - The P wave time is weak in V1 to V3, so it is not developed further.
# - Missing were the QRS end, the S wave upstroke, r prime against r, and T wave timing.


def _late_fall_ms(grid, y, size):
    # Time from the late peak to half of the following fall, 0 without a clear fall
    zone = np.flatnonzero((grid >= 0.0599) & (grid <= 0.1401))
    k = int(zone[np.argmax(y[zone])])
    after = y[k:min(y.size, k + 33)]
    low = float(np.min(after))
    drop = float(after[0]) - low
    if drop < max(0.03, 0.04 * size):
        return 0.0
    below = np.flatnonzero(after <= low + 0.5 * drop)
    return 5.0 * float(below[0]) if below.size else 0.0


def _s_upstroke_ms(grid, y):
    # Time from the deepest QRS point to 80 percent of the recovery after it
    k = int(np.argmin(y[grid <= 0.1201]))
    after = y[k:min(y.size, k + 25)]
    gain = float(np.max(after) - after[0])
    if gain < 0.02:
        return 0.0
    above = np.flatnonzero(after >= after[0] + 0.8 * gain)
    return 5.0 * float(above[0]) if above.size else 0.0


def _qrs_end_ms(grid, y):
    # Last time with a fast change, judged against the steepest QRS slope
    slope = np.abs(np.gradient(y))
    top = float(np.max(slope[grid <= 0.1001]))
    if top <= 1e-9:
        return 0.0
    fast = np.flatnonzero((slope > 0.15 * top) & (grid <= 0.2001))
    return 1000.0 * float(grid[fast[-1]]) if fast.size else 0.0


def _t_peak_time(t, beat):
    # Time of the largest bend away from a straight line under the T wave
    grid, y = _part(t, beat, 0.18, 0.50)
    line = np.linspace(np.mean(y[:3]), np.mean(y[-3:]), y.size)
    return float(grid[int(np.argmax(np.abs(y - line)))])


def round_2(signal, fs):
    fs = float(fs)
    x = _clean(signal)
    st_mv = j_t = r_balance = fall_ms = 0.0
    end_ms = upstroke = t_time = late_area = 0.0

    found = None
    if x.size >= int(2 * fs) and np.ptp(x) > 1e-6:
        found = _median_beat(x, fs)

    if found is not None:
        beat, centre = found
        onset = _qrs_onset(beat, centre, fs)
        t = (np.arange(beat.size) - onset) / fs
        beat = beat - np.mean(_part(t, beat, -0.03, -0.01)[1])
        grid, y = _part(t, beat, 0.0, 0.32)
        size = float(np.ptp(y[grid <= 0.1201]))

        if size > 1e-6:
            st_mv = np.median(_part(t, beat, 0.14, 0.18)[1])

            late = float(np.max(_part(t, beat, 0.08, 0.14)[1]))
            t_seg = _part(t, beat, 0.24, 0.45)[1]
            t_top = float(t_seg[int(np.argmax(np.abs(t_seg)))])
            j_t = (late - t_top) / (abs(late) + abs(t_top) + 0.05)

            first_r = max(0.0, float(np.max(y[grid <= 0.0601])))
            second_r = max(0.0, late)
            r_balance = (second_r - first_r) / (second_r + first_r + 0.05)

            fall_ms = _late_fall_ms(grid, y, size)
            end_ms = _qrs_end_ms(grid, y)
            upstroke = _s_upstroke_ms(grid, y)

            area_zone = (grid >= 0.0799) & (grid <= 0.2001)
            whole = float(np.sum(np.abs(y[grid <= 0.2001])))
            late_area = float(np.sum(y[area_zone])) / (whole + 1e-6)

            peaks = _find_beats(x, fs)[1]
            rr = float(np.median(np.diff(peaks))) / fs if peaks.size > 1 else 1.0
            rr = min(max(rr, 0.35), 2.0)
            t_time = 1000.0 * _t_peak_time(t, beat) / np.sqrt(rr)

    return {
        "st_level_mv": _safe(st_mv, 5.0),  # Level in mV of the early ST segment 140 to 180 ms after QRS onset, because Brugada syndrome is defined by absolute ST elevation in the right chest leads.
        "j_minus_t_balance": _safe(j_t, 2.0),  # Late QRS peak minus the signed T wave relative to the sum of their sizes, which is high when a raised J point is followed by a negative T wave as in a coved pattern.
        "r_prime_vs_r": _safe(r_balance, 1.0),  # Balance between the late positive wave and the first r wave, which turns positive when a Brugada r prime wave is larger than the normal small r wave.
        "late_fall_ms": _safe(fall_ms, 400.0),  # Time in ms from the late peak to half of its following fall, which is long in the slow descent of Brugada syndrome, short in a narrow harmless r prime wave, and zero without a clear fall.
        "qrs_end_ms": _safe(end_ms, 400.0),  # Time in ms from QRS onset to the last fast change of the waveform, which grows when conduction in the right ventricle is slow as in Brugada syndrome.
        "s_upstroke_ms": _safe(upstroke, 400.0),  # Time in ms from the deepest QRS point to 80 percent of the recovery after it, which is prolonged when the last part of the right ventricle is activated late.
        "late_area_balance": _safe(late_area, 1.0),  # Signed area 80 to 200 ms after QRS onset as a share of all area up to 200 ms, which rises with a broad raised J point and ST segment and does not depend on one exact time point.
        "t_peak_rate_corrected": _safe(t_time, 1500.0),  # Time in ms from QRS onset to the T wave peak corrected for heart rate, which can shift because Brugada syndrome changes repolarisation in the right ventricle.
    }


# Second look at rounds 1 and 2:
# - Strongest idea: the coved course (high J point, falling ST, negative T). It was cut into single
#   numbers, so here the whole course is compared with a coved and a normal shape.
# - The fall after the late peak was only relative or a time; the diagnosis uses mV, so it is added in mV.
# - The bulge was measured at fixed times; here the straight line starts at the late peak itself.
# - Weak: P wave time, and QRS end or upstroke times, which are coarse at 100 Hz. They are not refined.
# - Missing: the saddleback pattern, T wave end, QRS notching, and changes of the J point between beats.


def _rr_seconds(peaks, fs):
    # Median beat distance, limited to a plausible range
    rr = float(np.median(np.diff(peaks))) / fs if peaks.size > 1 else 1.0
    return min(max(rr, 0.35), 2.0)


def _corr(a, b):
    a = a - np.mean(a)
    b = b - np.mean(b)
    scale = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b)) / scale if scale > 1e-9 else 0.0


def _coved_match(t, beat, rr):
    # Correlation with a coved course minus correlation with a normal V1 to V3 course
    knots = np.array([0.08, 0.10, 0.16, 0.22, 0.30, 0.36, 0.42])
    coved = np.array([1.00, 0.95, 0.50, 0.10, -0.35, -0.25, 0.00])
    normal = np.array([-0.60, -0.10, 0.10, 0.35, 1.00, 0.50, 0.00])
    grid = np.arange(0.08, 0.4225, 0.005)
    stretch = min(max(np.sqrt(rr), 0.7), 1.25)
    times = np.where(grid > 0.10, 0.10 + (grid - 0.10) * stretch, grid)
    y = np.interp(times, t, beat)
    return 0.5 * (_corr(y, np.interp(grid, knots, coved))
                  - _corr(y, np.interp(grid, knots, normal)))


def _t_peak_to_end_ms(t, beat, rr):
    # Tangent method on the T wave after removing a straight line under it
    stop = min(max(0.62 * rr, 0.42), 0.56)
    grid, y = _part(t, beat, 0.20, stop)
    bend = y - np.linspace(np.mean(y[:3]), np.mean(y[-3:]), y.size)
    k = int(np.argmax(np.abs(bend)))
    if abs(bend[k]) < 0.02:
        return 0.0
    after = bend[k:] * np.sign(bend[k])
    if after.size < 4:
        return 0.0
    slope = np.gradient(after)
    j = int(np.argmin(slope))
    if slope[j] >= -1e-6:
        return 0.0
    end = j + max(0.0, float(after[j])) / -float(slope[j])
    return 5.0 * min(end, 50.0)


def _j_variation(x, peaks, beat, centre, onset, fs):
    # Spread of the J point level between beats minus the spread before the P wave
    half = max(2, int(round(0.08 * fs)))
    shift = max(1, int(round(0.08 * fs)))
    template = np.gradient(beat)[centre - half:centre + half + 1]
    slope = np.gradient(x)
    back = centre - onset
    j_levels = []
    rest_levels = []
    for p in peaks:
        if p - shift - half < 0 or p + shift + half + 1 > x.size:
            continue
        scores = [np.dot(template, slope[p + s - half:p + s + half + 1])
                  for s in range(-shift, shift + 1)]
        start = p + int(np.argmax(scores)) - shift - back
        if start - int(round(0.31 * fs)) < 0 or start + int(round(0.14 * fs)) >= x.size:
            continue
        times = start + fs * np.array([-0.30, -0.28, -0.26, -0.03, -0.02, -0.01, 0.09, 0.10, 0.11])
        v = np.interp(times, np.arange(x.size), x)
        zero = np.mean(v[3:6])
        rest_levels.append(np.mean(v[:3]) - zero)
        j_levels.append(np.mean(v[6:]) - zero)
    if len(j_levels) < 4:
        return 0.0
    j_levels = np.array(j_levels)
    rest_levels = np.array(rest_levels)
    j_spread = np.median(np.abs(j_levels - np.median(j_levels)))
    rest_spread = np.median(np.abs(rest_levels - np.median(rest_levels)))
    return float(j_spread - rest_spread)


def round_3(signal, fs):
    fs = float(fs)
    x = _clean(signal)
    match = fall_mv = chord = saddle = 0.0
    trend = t_end = notching = j_var = 0.0

    found = None
    if x.size >= int(2 * fs) and np.ptp(x) > 1e-6:
        found = _median_beat(x, fs)

    if found is not None:
        beat, centre = found
        onset = _qrs_onset(beat, centre, fs)
        t = (np.arange(beat.size) - onset) / fs
        beat = beat - np.mean(_part(t, beat, -0.03, -0.01)[1])
        grid, y = _part(t, beat, 0.0, 0.45)
        qrs = y[grid <= 0.1201]
        size = float(np.ptp(qrs))

        if size > 1e-6:
            peaks = _find_beats(x, fs)[1]
            rr = _rr_seconds(peaks, fs)

            match = _coved_match(t, beat, rr)

            zone = np.flatnonzero((grid >= 0.0699) & (grid <= 0.1401))
            k = int(zone[np.argmax(y[zone])])
            fall_mv = y[k] - np.mean(y[k + 15:k + 18])

            piece = y[k:k + 25]
            chord = np.mean(piece - np.linspace(piece[0], piece[-1], piece.size)) / size

            t_zone = np.flatnonzero((grid >= 0.2399) & (grid <= 0.4201))
            m = int(t_zone[np.argmax(y[t_zone])])
            saddle = min(y[k], y[m]) - np.min(y[k:m + 1])

            st_grid, st = _part(t, beat, 0.10, 0.26)
            centred = st_grid - np.mean(st_grid)
            trend = 0.1 * np.sum(centred * st) / np.sum(centred ** 2)

            t_end = _t_peak_to_end_ms(t, beat, rr)
            notching = np.sum(np.abs(np.diff(qrs))) / (2.0 * size)
            j_var = _j_variation(x, peaks, beat, centre, onset, fs) / size

    return {
        "coved_match": _safe(match, 1.0),  # Similarity of the whole ST-T course to a coved shape minus its similarity to a normal rising one, which should be high in Brugada syndrome and is less sensitive to noise than single points.
        "fall_after_peak_mv": _safe(fall_mv, 5.0),  # Drop in mV from the late QRS peak to the level 80 ms later, which is positive in the downsloping Brugada ST segment and negative when the ST segment rises normally.
        "st_dome_from_peak": _safe(chord, 5.0),  # Mean height of the 120 ms after the late peak above its own straight line relative to QRS size, which is positive for a domed Brugada ST segment and negative after a narrow r prime wave.
        "saddle_depth_mv": _safe(saddle, 5.0),  # Depth in mV of the dip between the late QRS peak and the T wave measured from the lower of the two, which is large in the saddleback form of the Brugada pattern.
        "st_trend_mv_100ms": _safe(trend, 5.0),  # Fitted ST segment slope in mV per 100 ms from 100 to 260 ms after QRS onset, which is negative in a coved pattern and usually positive in healthy right chest leads.
        "t_peak_to_end_ms": _safe(t_end, 400.0),  # Time in ms from the T wave peak to its end by the tangent method, which can be longer in Brugada syndrome because repolarisation is more uneven.
        "qrs_notching": _safe(notching, 10.0),  # Total up and down movement in the QRS relative to twice its size, which rises with extra notches caused by the broken conduction seen in some people with Brugada syndrome.
        "j_beat_variation": _safe(j_var, 5.0),  # Beat to beat spread of the J point level beyond the spread before the P wave relative to QRS size, which may rise because the Brugada ST elevation is unstable.
    }
