import numpy as np
from scipy import signal as sps
from scipy import ndimage, interpolate
from scipy import ndimage


_FS = 500.0   # working rate, so that QRS limits are finer than 10 ms
_PRE = 180    # samples kept before the QRS centre (360 ms)
_POST = 290   # samples kept after the QRS centre (580 ms)
_LAG = 20     # largest shift when aligning beats (40 ms)


def _find_beats(x):
    # Slope energy finds the QRS whatever its polarity is.
    sos = sps.butter(2, [5.0, 25.0], btype="bandpass", fs=_FS, output="sos")
    slope = np.gradient(sps.sosfiltfilt(sos, x))
    energy = ndimage.uniform_filter1d(slope ** 2, 50)
    step = int(2 * _FS)
    tops = [np.max(energy[i:i + step])
            for i in range(0, max(1, len(energy) - step // 2), step)]
    level = float(np.median(tops))
    if not np.isfinite(level) or level <= 1e-14:
        return np.array([], dtype=int)
    peaks, _ = sps.find_peaks(energy, height=0.25 * level,
                              distance=int(0.3 * _FS))
    return peaks


def _median_beat(x, peaks):
    # Remove drift through the level just before each QRS.
    knots = [p for p in peaks if p >= 55]
    if len(knots) == 0:
        return None
    levels = [np.median(x[p - 55:p - 35]) for p in knots]
    y = x - np.interp(np.arange(len(x)), knots, levels)

    good = [p for p in peaks
            if p - _PRE - _LAG >= 0 and p + _POST + _LAG < len(y)]
    if len(good) == 0:
        return None
    first = np.median([y[p - _PRE:p + _POST] for p in good], axis=0)

    # Align every beat to the first median beat, then take the median again.
    core = first[_PRE - 50:_PRE + 50]
    core = core - np.mean(core)
    beats = []
    for p in good:
        part = y[p - 50 - _LAG:p + 50 + _LAG]
        q = p + int(np.argmax(np.correlate(part, core, mode="valid"))) - _LAG
        beats.append(y[q - _PRE:q + _POST])
    return np.median(beats, axis=0)


def _qrs_limits(beat):
    # Walk away from the QRS centre until the slope stays small for 24 ms.
    steep = ndimage.uniform_filter1d(np.abs(np.gradient(beat)), 5)
    top = np.max(steep[_PRE - 40:_PRE + 40])
    limit = 0.12 * top + min(np.percentile(steep, 20), 0.1 * top)
    quiet = steep < limit
    run = 12
    on = _PRE - 70
    for i in range(_PRE - 5, _PRE - 70, -1):
        if np.all(quiet[i - run:i]):
            on = i
            break
    off = _PRE + 80
    for i in range(_PRE + 5, _PRE + 80):
        if np.all(quiet[i:i + run]):
            off = i
            break
    return on, off


def round_1(signal, fs):
    width = 100.0
    voltage = 0.0
    balance = 0.0
    initial = 0.0
    terminal = 0.0
    st_level = 0.0
    t_ratio = 0.0
    p_time = 120.0

    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    beat = None
    rr = _FS
    if len(x) >= 2 * fs and np.std(x) > 1e-6:
        x = x - np.median(x)
        t_old = np.arange(len(x)) / float(fs)
        t_new = np.arange(int(t_old[-1] * _FS) + 1) / _FS
        fine = interpolate.CubicSpline(t_old, x)(t_new)
        peaks = _find_beats(fine)
        if len(peaks) > 0:
            beat = _median_beat(fine, peaks)
        if len(peaks) > 1:
            rr = float(np.median(np.diff(peaks)))

    if beat is not None:
        on, off = _qrs_limits(beat)
        beat = beat - np.median(beat[on - 12:on])
        qrs = beat[on:off + 1]
        r_wave = max(float(np.max(qrs)), 0.0)
        s_wave = max(float(-np.min(qrs)), 0.0)
        size = r_wave + s_wave

        if size > 0.03:
            width = (off - on) * 1000.0 / _FS
            voltage = size
            balance = (r_wave - s_wave) / size
            part = min(20, len(qrs))
            initial = float(np.mean(qrs[:part])) / size
            terminal = float(np.mean(qrs[-part:])) / size
            st_level = float(np.mean(beat[off + 20:off + 41]))

            smooth = ndimage.gaussian_filter1d(beat, 5)

            # T wave: largest deflection after the ST segment, with its sign.
            t_start = off + 40
            t_stop = min(_PRE + int(0.65 * rr), len(beat))
            if t_stop - t_start >= 20:
                t_part = smooth[t_start:t_stop]
                t_ratio = float(t_part[np.argmax(np.abs(t_part))]) / size

            # P wave: largest bump over a straight line before the QRS.
            p_start = max(on - 130, _PRE - int(0.45 * rr), 0)
            p_stop = on - 15
            if p_stop - p_start >= 30:
                p_part = smooth[p_start:p_stop]
                line = np.linspace(p_part[0], p_part[-1], len(p_part))
                bump = np.abs(p_part - line)
                k = int(np.argmax(bump))
                if bump[k] > 0.02:
                    p_time = (on - (p_start + k)) * 1000.0 / _FS

    out = {
        "qrs_width_ms": float(width),  # Duration of the QRS in the median beat, which is long when a bundle branch block slows conduction.
        "qrs_voltage_mv": float(voltage),  # Height of the QRS from its lowest to its highest point in mV, which grows with the thick muscle of hypertrophy.
        "r_s_balance": float(balance),  # R minus S over their sum, which shows the electrical axis and the lost R waves of infarction or the deep S in V2 of hypertrophy.
        "initial_qrs_force": float(initial),  # Mean of the first 40 ms of the QRS relative to its size, which turns negative with the Q waves of an old infarction.
        "terminal_qrs_force": float(terminal),  # Mean of the last 40 ms of the QRS relative to its size, which shows the late R in V2 and late S in I and V5 of right bundle branch block.
        "st_level_mv": float(st_level),  # Level 40 to 80 ms after the QRS against the level before it in mV, which is raised in acute infarction and lowered in ischaemia or strain.
        "t_to_qrs_ratio": float(t_ratio),  # Signed T wave height relative to the QRS size, which becomes flat or negative with T wave change, ischaemia and strain.
        "p_peak_to_qrs_ms": float(p_time),  # Time from the P wave peak to the QRS start, which is long when conduction from atria to ventricles is delayed.
    }
    return {k: (v if np.isfinite(v) else 0.0) for k, v in out.items()}


def _prepare_beat(signal, fs):
    # Same path as round 1: finer time grid, beats, median beat, QRS limits.
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or np.std(x) <= 1e-6:
        return None, 0, 0, np.array([], dtype=int)
    x = x - np.median(x)
    t_old = np.arange(len(x)) / float(fs)
    t_new = np.arange(int(t_old[-1] * _FS) + 1) / _FS
    fine = interpolate.CubicSpline(t_old, x)(t_new)
    peaks = _find_beats(fine)
    if len(peaks) == 0:
        return None, 0, 0, peaks
    beat = _median_beat(fine, peaks)
    if beat is None:
        return None, 0, 0, peaks
    on, off = _qrs_limits(beat)
    beat = beat - np.median(beat[on - 12:on])
    return beat, on, off, peaks


def _last_r_time(qrs, size):
    # Time of the last clear R peak, so that a late second R counts.
    top = float(np.max(qrs))
    if top < 0.1 * size:
        return 0.0
    tops, _ = sps.find_peaks(qrs, height=0.4 * top, prominence=0.05 * size)
    k = int(tops[-1]) if len(tops) > 0 else int(np.argmax(qrs))
    return k * 1000.0 / _FS


def _q_area(qrs, size):
    # Negative area before the first clear positive wave.
    above = np.flatnonzero(qrs > 0.1 * size)
    stop = int(above[0]) if len(above) > 0 else len(qrs)
    if stop == 0:
        return 0.0
    return float(np.sum(np.maximum(-qrs[:stop], 0.0))) / size * 1000.0 / _FS


def _t_end(smooth, t_start, t_stop):
    # Tangent at the steepest return after the T peak, extended to zero.
    part = smooth[t_start:t_stop]
    k = int(np.argmax(np.abs(part)))
    if abs(part[k]) < 0.04:
        return None
    tail = part[k:k + 80] * np.sign(part[k])
    if len(tail) < 10:
        return None
    slope = np.gradient(tail)
    j = int(np.argmin(slope))
    if slope[j] > -1e-5:
        return None
    end = t_start + k + j + max(float(tail[j]), 0.0) / -float(slope[j])
    return min(end, float(t_stop))


def _p_area(smooth, on, rr):
    # Signed area of the largest bump over a line below the P wave.
    start = max(on - 150, _PRE - int(0.42 * rr), 0)
    stop = on - 12
    if stop - start < 40:
        return 0.0
    part = smooth[start:stop]
    line = np.linspace(np.median(part[:8]), np.median(part[-8:]), len(part))
    bump = part - line
    k = int(np.argmax(np.abs(bump)))
    near = bump[max(k - 30, 0):k + 31]
    return float(np.sum(near)) * 1000.0 / _FS


def round_2(signal, fs):
    r_time = 40.0
    q_area = 0.0
    notching = 1.0
    st_slope = 0.0
    t_balance = 0.0
    qtc = 400.0
    p_area = 0.0
    irregular = 0.0

    beat, on, off, peaks = _prepare_beat(signal, fs)

    rr = _FS
    if len(peaks) > 1:
        gaps = np.diff(peaks).astype(float)
        rr = float(np.median(gaps))
        if len(gaps) > 2:
            irregular = float(np.mean(np.abs(np.diff(gaps)))) / max(rr, 1.0)

    if beat is not None:
        light = ndimage.gaussian_filter1d(beat, 2)
        smooth = ndimage.gaussian_filter1d(beat, 5)
        qrs = light[on:off + 1]
        size = max(float(np.max(qrs)), 0.0) + max(float(-np.min(qrs)), 0.0)

        if size > 0.03:
            r_time = _last_r_time(qrs, size)
            q_area = _q_area(qrs, size)
            notching = float(np.sum(np.abs(np.diff(qrs)))) / (2.0 * size)

            early = float(np.mean(beat[off + 5:off + 15]))
            late = float(np.mean(beat[off + 35:off + 45]))
            st_slope = (late - early) / size

            t_start = off + 40
            t_stop = min(_PRE + int(0.65 * rr), len(beat))
            if t_stop - t_start >= 20:
                t_part = smooth[t_start:t_stop]
                up = max(float(np.max(t_part)), 0.0)
                down = max(float(-np.min(t_part)), 0.0)
                # The constant keeps a flat T wave near zero.
                t_balance = (up - down) / (up + down + 0.05)

                end = _t_end(smooth, t_start, t_stop)
                if end is not None:
                    qt = (end - on) * 1000.0 / _FS
                    qtc = qt / max(rr / _FS, 0.2) ** (1.0 / 3.0)

            p_area = _p_area(smooth, on, rr)

    out = {
        "last_r_peak_time_ms": float(r_time),  # Time from the QRS start to its last clear R peak, which is late in V2 in right bundle branch block and late in V5 in left bundle branch block or hypertrophy.
        "q_wave_area_ms": float(q_area),  # Negative area before the first R wave relative to the QRS size, which is large only for the deep and wide Q waves of infarction and not for a small normal q.
        "qrs_notching": float(notching),  # Total up and down travel of the QRS over twice its size, which is near 1 for a clean complex and higher for the notched one of a bundle branch block or scar.
        "st_slope_ratio": float(st_slope),  # Rise of the signal from 20 to 80 ms after the QRS relative to the QRS size, which separates a normal upsloping ST segment from the flat or falling one of ischaemia and strain.
        "t_up_down_balance": float(t_balance),  # Upward minus downward T wave part over their sum, which is near 1 for a normal T wave, near 0 for a flat or two-sided one and negative for an inverted one.
        "qt_corrected_ms": float(qtc),  # Time from the QRS start to the T wave end corrected for heart rate, which becomes long with ischaemia, drug effects and wide QRS complexes.
        "p_wave_area_mv_ms": float(p_area),  # Signed area of the P wave in mV times ms, which grows when the atria are strained by hypertrophy and is close to zero when P waves are missing.
        "rr_irregularity": float(irregular),  # Mean change between neighbouring beat intervals relative to the usual interval, which is high with early beats or atrial fibrillation that often accompany heart disease.
    }
    return {k: (v if np.isfinite(v) else 0.0) for k, v in out.items()}


def _t_peak(smooth, off, rr):
    # Index of the largest deflection after the ST segment, or None.
    start = off + 40
    stop = min(_PRE + int(0.65 * rr), len(smooth))
    if stop - start < 20:
        return None
    return start + int(np.argmax(np.abs(smooth[start:stop])))


def _st_dome(smooth, off, peak, size):
    # Mean height above a straight line from the early ST segment to the T peak.
    start = off + 10
    if peak - start < 25:
        return 0.0
    part = smooth[start:peak + 1]
    line = np.linspace(part[0], part[-1], len(part))
    return float(np.mean(part - line)) / size


def _p_width(smooth, on, rr):
    # Width at half height of the largest bump before the QRS, 0 if none.
    start = max(on - 150, _PRE - int(0.42 * rr), 0)
    stop = on - 12
    if stop - start < 40:
        return 0.0
    part = smooth[start:stop]
    line = np.linspace(np.median(part[:8]), np.median(part[-8:]), len(part))
    bump = part - line
    k = int(np.argmax(np.abs(bump)))
    height = abs(float(bump[k]))
    if height < 0.025:
        return 0.0
    wave = bump * np.sign(bump[k])
    left = k
    while left > 0 and wave[left - 1] > 0.5 * height:
        left -= 1
    right = k
    while right < len(wave) - 1 and wave[right + 1] > 0.5 * height:
        right += 1
    return (right - left + 1) * 1000.0 / _FS


def round_3(signal, fs):
    qrs_area = 0.0
    early_r = 0.0
    late_force = 0.0
    t_height = 0.0
    agreement = 0.0
    st_dome = 0.0
    p_width = 0.0
    rate = 75.0

    beat, on, off, peaks = _prepare_beat(signal, fs)

    rr = _FS
    if len(peaks) > 1:
        rr = max(float(np.median(np.diff(peaks))), 1.0)
        rate = 60.0 * _FS / rr

    if beat is not None:
        light = ndimage.gaussian_filter1d(beat, 2)
        smooth = ndimage.gaussian_filter1d(beat, 5)
        qrs = light[on:off + 1]
        size = max(float(np.max(qrs)), 0.0) + max(float(-np.min(qrs)), 0.0)

        if size > 0.03:
            total = float(np.sum(np.abs(qrs)))
            qrs_area = total * 1000.0 / _FS
            early_r = max(float(np.max(light[on:on + 26])), 0.0)

            # Fixed times after the QRS start do not depend on its detected end.
            late_force = float(np.mean(light[on + 42:on + 66])) / size

            peak = _t_peak(smooth, off, rr)
            if peak is not None:
                t_height = float(smooth[peak])
                net = float(np.sum(qrs)) / max(total, 1e-9)
                # The constant keeps a flat T wave near zero.
                agreement = net * t_height / (abs(t_height) + 0.1)
                st_dome = _st_dome(smooth, off, peak, size)

            p_width = _p_width(smooth, on, rr)

    out = {
        "qrs_abs_area_mv_ms": float(qrs_area),  # Area between the QRS and the zero level in mV times ms, which joins voltage and duration and so grows with the muscle mass of hypertrophy more surely than height alone.
        "early_r_height_mv": float(early_r),  # Highest positive level in the first 50 ms of the QRS in mV, which is lost in V2 or V5 after an anterior infarction but often kept when hypertrophy only deepens the S wave.
        "late_qrs_force": float(late_force),  # Mean level 84 to 130 ms after the QRS start relative to the QRS size, which is near zero once a normal QRS has ended and clearly signed while a bundle branch block is still activating the heart.
        "t_height_mv": float(t_height),  # Signed T wave height in mV, which shows a flat or inverted T wave directly even when a tall or small QRS distorts the ratio to its size.
        "qrs_t_agreement": float(agreement),  # Net QRS direction times T wave direction, which is positive when both point the same way and negative in the opposed T waves of strain and left bundle branch block.
        "st_dome_ratio": float(st_dome),  # Mean height of the ST segment above a straight line to the T peak relative to the QRS size, which is positive for the domed shape of infarction and negative for the normal hollow shape.
        "p_half_width_ms": float(p_width),  # Width of the P wave at half its height, or zero without a P wave, which grows when an enlarged atrium accompanies hypertrophy or conduction between the atria is slow.
        "heart_rate_bpm": float(rate),  # Heart rate from the usual beat interval, which is often raised in acute disease and also helps the model to judge the PR interval, ST slope and T wave.
    }
    return {k: (v if np.isfinite(v) else 0.0) for k, v in out.items()}
