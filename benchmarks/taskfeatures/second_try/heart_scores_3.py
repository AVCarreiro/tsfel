import numpy as np
from scipy import signal as sps
from scipy import ndimage, interpolate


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


def _t_end(smooth, k, sign, stop):
    # Tangent method: extend the steepest part after the T peak to the zero line.
    last = min(stop + 20, len(smooth) - 1)
    if last - k < 5:
        return float(k)
    fall = sign * np.gradient(smooth)[k:last]
    m = int(np.argmin(fall))
    height = sign * smooth[k + m]
    if fall[m] >= -1e-9 or height <= 0:
        return float(k + m)
    return float(min(k + m + height / (-fall[m]), last))


def round_2(signal, fs):
    q_time = 0.0
    r_time = 40.0
    notching = 0.0
    st_slope = 0.0
    t_biphase = 0.0
    qt_corr = 410.0
    p_area = 0.0
    rr_jitter = 0.0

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
            gaps = np.diff(peaks)
            rr = float(np.median(gaps))
            if len(gaps) > 1:
                # Each jump is capped, so one missed beat cannot dominate.
                jumps = np.abs(np.diff(gaps)) / max(rr, 1.0)
                rr_jitter = float(np.mean(np.minimum(jumps, 0.5)))

    if beat is not None:
        on, off = _qrs_limits(beat)
        beat = beat - np.median(beat[on - 12:on])
        qrs = beat[on:off + 1]
        r_wave = max(float(np.max(qrs)), 0.0)
        s_wave = max(float(-np.min(qrs)), 0.0)
        size = r_wave + s_wave

        if size > 0.03:
            ms = 1000.0 / _FS

            # Negative time before the first real upward wave.
            up = np.flatnonzero(qrs > 0.1 * size)
            first_up = int(up[0]) if len(up) > 0 else len(qrs)
            q_time = float(np.sum(qrs[:first_up] < -0.03 * size)) * ms

            # Time of the R peak, or of the S peak when there is no R wave.
            if r_wave > 0.1 * size:
                r_time = float(np.argmax(qrs)) * ms
            else:
                r_time = float(np.argmin(qrs)) * ms

            # A smooth QRS travels twice its height, and notches add to this.
            path = float(np.sum(np.abs(np.diff(qrs))))
            notching = path / (2.0 * size) - 1.0

            st_early = float(np.mean(beat[off + 5:off + 13]))
            st_late = float(np.mean(beat[off + 41:off + 49]))
            st_slope = (st_late - st_early) / size

            smooth = ndimage.gaussian_filter1d(beat, 5)

            t_start = off + 40
            t_stop = min(_PRE + int(0.65 * rr), len(beat))
            if t_stop - t_start >= 20:
                t_part = smooth[t_start:t_stop]
                high = max(float(np.max(t_part)), 0.0)
                low = max(float(-np.min(t_part)), 0.0)
                order = 1.0 if np.argmax(t_part) < np.argmin(t_part) else -1.0
                t_biphase = order * min(high, low) / max(high, low, 0.05)

                # The T peak is taken over a line, so an ST shift is not chosen.
                line = np.linspace(t_part[0], t_part[-1], len(t_part))
                bump = t_part - line
                k = int(np.argmax(np.abs(bump)))
                if abs(bump[k]) > 0.03:
                    sign = 1.0 if bump[k] > 0 else -1.0
                    end = _t_end(smooth, t_start + k, sign, t_stop)
                    beat_s = max(rr / _FS, 0.3)
                    qt_corr = (end - on) * ms / beat_s ** (1.0 / 3.0)

            p_start = max(on - 130, _PRE - int(0.45 * rr), 0)
            p_stop = on - 15
            if p_stop - p_start >= 30:
                p_part = smooth[p_start:p_stop]
                line = np.linspace(np.median(p_part[:8]),
                                   np.median(p_part[-8:]), len(p_part))
                p_area = float(np.sum(p_part - line)) * ms

    out = {
        "q_wave_ms": float(q_time),  # Time the QRS stays negative before its first upward wave, which is long in the Q and QS waves of infarction but not in pure ST or T wave change.
        "r_peak_time_ms": float(r_time),  # Time from the QRS start to the R peak, which is late in V5 with hypertrophy or left bundle branch block and late in V2 with right bundle branch block.
        "qrs_notching": float(notching),  # Extra up and down travel inside the QRS relative to its size, which shows the split QRS of a conduction block or an infarct scar even when the width is nearly normal.
        "st_slope_ratio": float(st_slope),  # Rise of the ST segment from 10 to 90 ms after the QRS relative to the QRS size, which is upward in normal beats and flat or downward in ischaemia and strain.
        "t_biphase": float(t_biphase),  # Size of the smaller T wave half against the larger one, positive when the upward half comes first, which shows two-sided T waves that a single T height misses.
        "qt_corrected_ms": float(qt_corr),  # Time from the QRS start to the T wave end corrected for heart rate, which is longer in ischaemia and many ST or T wave changes than in normal hearts.
        "p_area_mv_ms": float(p_area),  # Signed area of the P wave over a straight line in mV times ms, which grows with the enlarged atria that often come with hypertrophy and vanishes without P waves.
        "rr_irregularity": float(rr_jitter),  # Mean change between neighbouring beat intervals relative to the usual interval, which is high in atrial fibrillation and early beats that are more common in diseased hearts.
    }
    return {k: (v if np.isfinite(v) else 0.0) for k, v in out.items()}


def _get_beat(signal, fs):
    # Median beat at the working rate and the usual beat interval in samples.
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < 2 * fs or np.std(x) <= 1e-6:
        return None, _FS
    x = x - np.median(x)
    t_old = np.arange(len(x)) / float(fs)
    t_new = np.arange(int(t_old[-1] * _FS) + 1) / _FS
    fine = interpolate.CubicSpline(t_old, x)(t_new)
    peaks = _find_beats(fine)
    if len(peaks) == 0:
        return None, _FS
    rr = float(np.median(np.diff(peaks))) if len(peaks) > 1 else _FS
    return _median_beat(fine, peaks), rr


def _last_wave(qrs, size):
    # Signed length in samples of the last wave inside the QRS.
    # The line to the QRS end keeps an ST shift from counting as a wave.
    flat = qrs - np.linspace(0.0, qrs[-1], len(qrs))
    strong = np.flatnonzero(np.abs(flat) > 0.06 * size)
    if len(strong) == 0:
        return 0.0
    last = int(strong[-1])
    sign = 1.0 if flat[last] > 0 else -1.0
    first = last
    while first > 0 and sign * flat[first - 1] > 0:
        first -= 1
    return sign * float(last - first + 1)


def _half_widths(wave, k):
    # Samples from the peak at k to half of its height, on both sides.
    half = 0.5 * wave[k]
    left = k
    while left > 0 and wave[left] > half:
        left -= 1
    right = k
    while right < len(wave) - 1 and wave[right] > half:
        right += 1
    return float(k - left), float(right - k)


def round_3(signal, fs):
    q_depth = 0.0
    last_wave = 0.0
    sharpness = 0.0
    st_curve = 0.0
    st_share = 0.0
    t_symmetry = 0.0
    t_area = 0.0
    concordance = 0.0

    beat, rr = _get_beat(signal, fs)

    if beat is not None:
        on, off = _qrs_limits(beat)
        beat = beat - np.median(beat[on - 12:on])
        qrs = beat[on:off + 1]
        size = max(float(np.max(qrs)), 0.0) + max(float(-np.min(qrs)), 0.0)

        if size > 0.03:
            ms = 1000.0 / _FS

            # Deepest point before the first real upward wave.
            up = np.flatnonzero(qrs > 0.1 * size)
            first_up = int(up[0]) if len(up) > 0 else len(qrs)
            if first_up > 0:
                q_depth = max(float(-np.min(qrs[:first_up])), 0.0) / size

            last_wave = _last_wave(qrs, size) * ms
            sharpness = float(np.max(np.abs(np.gradient(qrs)))) / size / ms

            # Middle of the ST segment against the chord between its ends.
            early = float(np.mean(beat[off + 5:off + 13]))
            middle = float(np.mean(beat[off + 30:off + 38]))
            late = float(np.mean(beat[off + 55:off + 63]))
            st_curve = (middle - 0.5 * (early + late)) / size

            smooth = ndimage.gaussian_filter1d(beat, 5)
            t_start = off + 40
            t_stop = min(_PRE + int(0.65 * rr), len(beat))
            if t_stop - t_start >= 20:
                t_part = smooth[t_start:t_stop]
                line = np.linspace(t_part[0], t_part[-1], len(t_part))
                bump = t_part - line
                k = int(np.argmax(np.abs(bump)))
                end = t_stop
                if abs(bump[k]) > 0.03:
                    sign = 1.0 if bump[k] > 0 else -1.0
                    rise, fall = _half_widths(sign * bump, k)
                    t_symmetry = (rise - fall) / max(rise + fall, 1.0)
                    end = int(_t_end(smooth, t_start + k, sign, t_stop))
                end = max(end, t_start + 1)

                t_top = float(np.max(np.abs(t_part)))
                st_level = float(np.mean(beat[off + 5:off + 21]))
                st_share = st_level / (abs(st_level) + t_top + 0.03)

                t_area = float(np.sum(smooth[off + 20:end])) * ms
                net = float(np.sum(qrs)) * ms
                total = max(float(np.sum(np.abs(qrs))) * ms, 1e-6)
                concordance = (net / total) * (t_area / total)
                concordance = min(max(concordance, -5.0), 5.0)

    out = {
        "q_depth_ratio": float(q_depth),  # Depth of the first downward wave relative to the QRS size, which separates the deep Q or QS wave of infarction from the small normal q wave and from pure ST or T wave change.
        "last_qrs_wave_ms": float(last_wave),  # Length of the last wave of the QRS with its sign, which is long and negative for the wide S in I and V5 and long and positive for the late R in V2 of right bundle branch block.
        "qrs_sharpness": float(sharpness),  # Steepest slope of the QRS relative to its size, which is low when the impulse spreads slowly through muscle in a conduction block or a scar.
        "st_curvature": float(st_curve),  # Height of the middle of the ST segment over the chord between its ends relative to the QRS size, which is positive for the domed ST of infarction and negative for the normal hollow ST.
        "st_share_of_t": float(st_share),  # Early ST level compared with the T wave height, which is large when the ST shift is out of proportion to the T wave as in infarction or ischaemia and small in normal beats.
        "t_symmetry": float(t_symmetry),  # Rising half minus falling half of the T wave over their sum, which is positive for the normal slow rise and near zero for the symmetric T wave of ischaemia.
        "t_area_mv_ms": float(t_area),  # Signed area from the ST segment to the T wave end in mV times ms, which is small or negative with ST or T wave change even when a low QRS voltage hides this in ratios.
        "t_qrs_concordance": float(concordance),  # Product of the net QRS direction and the relative T area, which is negative when the T wave opposes the QRS as in bundle branch block and strain and positive in most normal beats.
    }
    return {k: (v if np.isfinite(v) else 0.0) for k, v in out.items()}
