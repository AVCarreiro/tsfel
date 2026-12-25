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


def _width_around(y, k, share):
    # Number of grid steps around k where y stays above a share of its peak
    limit = share * y[k]
    left = k
    while left > 0 and y[left - 1] > limit:
        left -= 1
    right = k
    while right < y.size - 1 and y[right + 1] > limit:
        right += 1
    return right - left + 1


def _p_width_ms(t, beat):
    # Width of the P wave at half height, after removing a straight line
    y = _part(t, beat, -0.25, -0.03)[1]
    line = np.linspace(np.mean(y[:3]), np.mean(y[-3:]), y.size)
    bump = np.abs(y - line)
    k = int(np.argmax(bump))
    if bump[k] <= 1e-9:
        return 0.0
    return 5.0 * _width_around(bump, k, 0.5)


def _t_tail_ms(t, beat, size):
    # Time from the T wave extreme until 30 percent of its height is left
    y = np.abs(_part(t, beat, 0.22, 0.55)[1])
    k = int(np.argmax(y[:47]))
    if y[k] <= 0.02 * size:
        return 0.0
    below = np.flatnonzero(y[k:] <= 0.3 * y[k])
    steps = int(below[0]) if below.size else y.size - 1 - k
    return 5.0 * steps


def round_2(signal, fs):
    fs = float(fs)
    x = _clean(signal)
    late_area = peak_ms = fall_ms = slope_ratio = 0.0
    qrs_ms = descent = p_width = t_tail = 0.0

    found = None
    if x.size >= int(2 * fs) and np.ptp(x) > 1e-6:
        found = _median_beat(x, fs)

    if found is not None:
        beat, centre = found
        onset = _qrs_onset(beat, centre, fs)
        t = (np.arange(beat.size) - onset) / fs
        beat = beat - np.mean(_part(t, beat, -0.03, -0.01)[1])
        size = float(np.ptp(_part(t, beat, 0.0, 0.12)[1]))

        if size > 1e-6:
            grid, y = _part(t, beat, 0.0, 0.30)
            slope = np.gradient(y)

            in_late = (grid >= 0.0799) & (grid <= 0.2001)
            in_all = grid <= 0.2001
            late_area = np.sum(y[in_late]) / (np.sum(np.abs(y[in_all])) + 1e-9)

            zone = np.flatnonzero((grid >= 0.0599) & (grid <= 0.1401))
            k = int(zone[np.argmax(y[zone])])
            peak_ms = 1000.0 * grid[k]

            after = y[k:min(y.size, k + 33)]
            drop = after[0] - np.min(after)
            if drop > 0.03 * size:
                half = np.flatnonzero(after <= after[0] - 0.5 * drop)
                fall_ms = 5.0 * float(half[0])

            steepest_early = np.max(np.abs(slope[grid <= 0.0801]))
            steepest_fall = max(0.0, -np.min(slope[k:min(y.size, k + 25)]))
            slope_ratio = steepest_fall / (steepest_early + 1e-9)

            strong = np.abs(slope[in_all])
            active = np.flatnonzero(strong > 0.10 * np.max(strong))
            if active.size:
                qrs_ms = 1000.0 * grid[int(active[-1])]

            part = (grid >= 0.0999) & (grid <= 0.3001)
            u = grid[part] - np.mean(grid[part])
            v = y[part] - np.mean(y[part])
            spread = np.sqrt(np.sum(u ** 2) * np.sum(v ** 2))
            if spread > 1e-9:
                descent = -np.sum(u * v) / spread

            p_width = _p_width_ms(t, beat)
            t_tail = _t_tail_ms(t, beat, size)

    return {
        "late_area_share": _safe(late_area, 1.0),  # Signed area from 80 to 200 ms after QRS onset as a share of the whole area up to 200 ms, which is large and positive when the J point and ST segment stay raised as in Brugada syndrome.
        "late_peak_ms": _safe(peak_ms, 200.0),  # Time in ms from QRS onset to the highest point between 60 and 140 ms, which tells a delayed Brugada r prime wave from an early one of a harmless incomplete right bundle branch block.
        "late_fall_ms": _safe(fall_ms, 200.0),  # Time in ms that the late peak needs to lose half of its following drop, which is long for the slow sloping descent of Brugada syndrome and short for a normal narrow r prime wave.
        "late_fall_steepness": _safe(slope_ratio, 10.0),  # Steepest fall after the late peak relative to the steepest slope in the first 80 ms, which separates a sharp ordinary r prime from the blunt descent of a Brugada pattern.
        "qrs_end_ms": _safe(qrs_ms, 250.0),  # Time in ms from QRS onset to the last steep movement within 200 ms, which grows when conduction in the right ventricle is slow as in Brugada syndrome.
        "st_t_descent": _safe(descent, 1.0),  # How closely the signal from 100 to 300 ms follows a falling straight line, which is near 1 when a coved ST segment runs down into a negative T wave and near -1 when a normal ST segment rises into the T wave.
        "p_width_ms": _safe(p_width, 250.0),  # Width of the P wave in ms at half height, which can be longer because the sodium channel defect of Brugada syndrome also slows conduction in the atria.
        "t_tail_ms": _safe(t_tail, 400.0),  # Time in ms from the T wave extreme until 30 percent of its height is left, which can be longer in Brugada syndrome because recovery differs across the right ventricular wall.
    }


def _st_dome(t, beat):
    # Signed share of the ST-T shape explained by an arch (positive is domed)
    grid, y = _part(t, beat, 0.10, 0.26)
    u = np.linspace(-1.0, 1.0, grid.size)
    arch = u ** 2 - np.mean(u ** 2)
    v = y - np.mean(y)
    spread = np.sqrt(np.sum(arch ** 2) * np.sum(v ** 2))
    if spread <= 1e-9:
        return 0.0
    return -np.sum(arch * v) / spread


def _t_peak_ms(t, beat):
    # Time of the T wave extreme, measured from a line between the T wave ends
    grid, y = _part(t, beat, 0.20, 0.50)
    line = np.linspace(np.mean(y[:3]), np.mean(y[-3:]), y.size)
    return 1000.0 * grid[int(np.argmax(np.abs(y - line)))]


def _count_turns(y, step):
    # Changes of direction, ignoring movements smaller than step
    turns = 0
    way = 0
    high = low = y[0]
    for v in y:
        high = max(high, v)
        low = min(low, v)
        if way >= 0 and high - v > step:
            turns += int(way > 0)
            way = -1
            low = v
        elif way <= 0 and v - low > step:
            turns += int(way < 0)
            way = 1
            high = v
    return turns


def _fall_spread(x, peaks, beat, centre, t, size, fs):
    # Beat to beat spread of the drop from the J point to the ST segment
    half = max(2, int(round(0.08 * fs)))
    reach = max(1, int(round(0.10 * fs)))
    template = np.diff(beat[centre - half:centre + half + 1])
    falls = []
    for p in peaks:
        if p - reach - centre < 0 or p + reach + beat.size - centre > x.size:
            continue
        scores = [np.dot(template, np.diff(x[p + s - half:p + s + half + 1]))
                  for s in range(-reach, reach + 1)]
        q = p + int(np.argmax(scores)) - reach
        one = x[q - centre:q - centre + beat.size]
        falls.append(np.mean(_part(t, one, 0.09, 0.12)[1])
                     - np.mean(_part(t, one, 0.17, 0.20)[1]))
    if len(falls) < 3:
        return 0.0
    q25, q75 = np.percentile(falls, [25, 75])
    return (q75 - q25) / size


def round_3(signal, fs):
    fs = float(fs)
    x = _clean(signal)
    st_to_t = dome = after_mv = against = 0.0
    t_peak = turns = spread = rr = 0.0

    found = None
    if x.size >= int(2 * fs) and np.ptp(x) > 1e-6:
        found = _median_beat(x, fs)

    if found is not None:
        peaks = _find_beats(x, fs)[1]
        if peaks.size >= 2:
            rr = 1000.0 * np.median(np.diff(peaks)) / fs

        beat, centre = found
        onset = _qrs_onset(beat, centre, fs)
        t = (np.arange(beat.size) - onset) / fs
        beat = beat - np.mean(_part(t, beat, -0.03, -0.01)[1])
        size = float(np.ptp(_part(t, beat, 0.0, 0.12)[1]))

        if size > 1e-6:
            st_level = np.mean(_part(t, beat, 0.15, 0.17)[1])
            t_level = np.mean(_part(t, beat, 0.27, 0.30)[1])
            st_to_t = (t_level - st_level) / size

            dome = _st_dome(t, beat)

            grid, y = _part(t, beat, 0.0, 0.24)
            zone = np.flatnonzero((grid >= 0.0599) & (grid <= 0.1401))
            k = int(zone[np.argmax(y[zone])])
            after_mv = y[min(k + 8, y.size - 1)]

            t_seg = _part(t, beat, 0.22, 0.45)[1]
            t_top = t_seg[int(np.argmax(np.abs(t_seg)))]
            total = abs(y[k]) + abs(t_top)
            if total > 0.02 * size:
                against = (y[k] - t_top) / total

            t_peak = _t_peak_ms(t, beat)
            turns = _count_turns(_part(t, beat, -0.02, 0.15)[1], 0.05 * size)
            spread = _fall_spread(x, peaks, beat, centre, t, size, fs)

    return {
        "st_to_t_change_rel": _safe(st_to_t, 10.0),  # Change in level from the ST segment at 160 ms to the T wave at about 285 ms relative to QRS size, which is negative when a coved Brugada ST segment sinks into the T wave and positive in a normal upright T wave.
        "st_dome_shape": _safe(dome, 1.0),  # How closely the signal from 100 to 260 ms follows an arch regardless of its height, which is positive for a domed coved ST segment and negative for a hollow normal or saddleback one.
        "level_40ms_after_peak_mv": _safe(after_mv, 5.0),  # Level in mV 40 ms after the late peak, which stays high in Brugada syndrome because the ST segment falls slowly but is already near zero after a harmless r prime wave.
        "late_peak_against_t": _safe(against, 2.0),  # Balance between the signed late peak and the signed T wave, which is near 1 when a raised J point is followed by a negative T wave as in type 1 Brugada syndrome.
        "t_peak_ms": _safe(t_peak, 600.0),  # Time in ms from QRS onset to the T wave extreme, which can shift in Brugada syndrome because recovery of the right ventricular outflow tract is changed.
        "qrs_turns": _safe(turns, 30.0),  # Number of clear changes of direction from just before the QRS to 150 ms after its onset, which grows with the extra late waves and broken up conduction of Brugada syndrome.
        "st_fall_beat_spread": _safe(spread, 5.0),  # Spread between beats of the drop from J point to ST segment relative to QRS size, which can be larger in Brugada syndrome because its ST elevation is known to fluctuate.
        "rr_median_ms": _safe(rr, 5000.0),  # Median time in ms between beats, which gives the model the heart rate needed to judge the wave times and reflects the slow resting rhythm that brings out the Brugada pattern.
    }
