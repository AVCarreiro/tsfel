import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _find_beats(x, fs):
    # QRS energy envelope, with a threshold that one huge odd beat cannot raise
    sos = sps.butter(2, [5.0, min(30.0, 0.4 * fs)], btype="bandpass", fs=fs, output="sos")
    band = sps.sosfiltfilt(sos, x)
    slope = np.gradient(band)
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d(slope ** 2, max(3, int(0.10 * fs))), 0.0))
    step = max(1, int(1.5 * fs))
    tops = [np.max(env[i:i + step]) for i in range(0, max(1, len(env) - step + 1), step)]
    level = float(np.median(tops))
    if level <= 1e-12:
        return np.array([], dtype=int)
    peaks, _ = sps.find_peaks(env, height=0.4 * level, distance=max(1, int(0.3 * fs)))
    if len(peaks) == 0:
        return peaks
    # Align all beats on the same deflection, the one that dominates in this lead
    half = max(1, int(0.08 * fs))
    ups, downs = [], []
    for p in peaks:
        seg = band[max(0, p - half):p + half + 1]
        ups.append(np.max(seg))
        downs.append(-np.min(seg))
    sign = 1.0 if np.median(ups) >= np.median(downs) else -1.0
    out = []
    for p in peaks:
        a = max(0, p - half)
        out.append(a + int(np.argmax(sign * band[a:p + half + 1])))
    return np.unique(np.array(out, dtype=int))


def _qrs_limits(beat, r, fs):
    # Walk outwards from the R peak until the slope stays small for 20 ms
    act = ndimage.uniform_filter1d(np.abs(np.gradient(beat)), 3)
    near = act[max(0, r - int(0.08 * fs)):r + int(0.08 * fs) + 1]
    limit = 0.15 * np.max(near) + 0.5 * np.percentile(act, 20)
    quiet = max(2, int(0.02 * fs))
    first = max(0, r - int(0.14 * fs))
    last = min(len(beat) - 1, r + int(0.18 * fs))
    on = first
    for i in range(r - int(0.015 * fs), first - 1, -1):
        if np.all(act[max(0, i - quiet + 1):i + 1] < limit):
            on = i
            break
    off = last
    for i in range(r + int(0.015 * fs), last + 1):
        if np.all(act[i:i + quiet] < limit):
            off = i
            break
    return on, off


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    # Neutral values, used when no usable beats are found
    heart_rate = 75.0
    rr_jump = 0.0
    odd_beats = 0.0
    qrs_ms = 100.0
    notches = 1.0
    t_concord = 0.0
    qtc_ms = 420.0
    p_ratio = 0.0

    peaks = np.array([], dtype=int)
    if len(x) > int(2 * fs) and np.ptp(x) > 1e-9:
        x = x - np.median(x)
        peaks = _find_beats(x, fs)

    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs
        rr_med = float(np.median(rr))
        heart_rate = 60.0 / max(rr_med, 0.2)
        if len(rr) >= 2:
            rr_jump = float(np.median(np.abs(np.diff(rr))) / max(rr_med, 0.2))

        sos = sps.butter(2, [0.5, min(45.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
        clean = sps.sosfiltfilt(sos, x)
        pre = int(min(0.30, 0.38 * rr_med) * fs)
        post = int(min(0.60, 0.68 * rr_med) * fs)
        full = [p for p in peaks if p - pre >= 0 and p + post < len(clean)]

        if len(full) >= 2:
            beats = np.array([clean[p - pre:p + post + 1] for p in full])
            beats = beats - np.median(beats, axis=1, keepdims=True)
            beat = np.median(beats, axis=0)

            # Odd beats: early, or with a QRS shape unlike the median beat
            odd = set(int(peaks[i + 1]) for i in range(len(rr)) if rr[i] < 0.8 * rr_med)
            a = max(0, pre - int(0.12 * fs))
            b = pre + int(0.16 * fs)
            ref = beat[a:b] - np.mean(beat[a:b])
            ref_norm = np.sqrt(np.sum(ref ** 2))
            for p, one in zip(full, beats):
                seg = one[a:b] - np.mean(one[a:b])
                norm = np.sqrt(np.sum(seg ** 2)) * ref_norm
                if norm > 1e-12 and np.sum(seg * ref) / norm < 0.8:
                    odd.add(int(p))
            odd_beats = len(odd) / float(len(peaks))

            on, off = _qrs_limits(beat, pre, fs)
            qrs_ms = 1000.0 * (off - on) / fs

            # The short level just before the QRS is zero
            beat = beat - np.median(beat[max(0, on - int(0.02 * fs)):on + 1])
            qrs = beat[on:off + 1]
            size = float(np.ptp(qrs)) if len(qrs) > 1 else 0.0

            if size > 1e-9:
                padded = np.concatenate(([0.0], qrs, [qrs[-1]]))
                hi, _ = sps.find_peaks(padded, prominence=0.04 * size)
                lo, _ = sps.find_peaks(-padded, prominence=0.04 * size)
                notches = float(len(hi) + len(lo))

                smooth = ndimage.uniform_filter1d(beat, max(3, int(0.03 * fs)))
                t_from = off + int(0.06 * fs)
                if t_from < len(smooth) - int(0.06 * fs):
                    t_seg = smooth[t_from:]
                    t_at = int(np.argmax(np.abs(t_seg)))
                    t_top = float(t_seg[t_at])
                    direction = 1.0 if np.sum(qrs) >= 0 else -1.0
                    t_concord = direction * t_top / size

                    # T end: the steepest line after the T peak meets the zero level
                    t_sign = 1.0 if t_top >= 0 else -1.0
                    tail = t_sign * t_seg[t_at:]
                    t_end = float(len(smooth) - 1)
                    if len(tail) >= 4:
                        fall = np.gradient(tail)
                        k = int(np.argmin(fall))
                        if fall[k] < -1e-12:
                            t_end = t_from + t_at + k + max(tail[k], 0.0) / (-fall[k])
                    t_end = min(max(t_end, t_from + t_at), len(smooth) - 1)
                    qt = (t_end - on) / fs
                    qtc_ms = 1000.0 * qt / max(rr_med, 0.2) ** (1.0 / 3.0)

                p_to = on - int(0.02 * fs)
                if p_to >= int(0.06 * fs):
                    p_seg = smooth[:p_to]
                    line = np.linspace(p_seg[0], p_seg[-1], len(p_seg))
                    p_ratio = float(np.max(np.abs(p_seg - line)) / size)

    out = {
        "heart_rate_bpm": heart_rate,  # Beats per minute from the median RR interval; a fast rate at rest shows the stress activation of a failing heart.
        "rr_jump_rel": rr_jump,  # Typical change between successive RR intervals relative to the RR interval; very low values mean lost vagal control and high values suggest atrial fibrillation.
        "odd_beat_fraction": odd_beats,  # Share of beats that come early or have an unusual QRS shape; ventricular ectopic beats are linked to cardiac death.
        "qrs_width_ms": qrs_ms,  # Duration of the QRS complex in the median beat; slow conduction or bundle branch block predicts death in heart failure.
        "qrs_turns": notches,  # Number of clear peaks and valleys inside the median QRS; a notched, fragmented QRS points to scar in the ventricle.
        "t_concordance": t_concord,  # T wave height relative to QRS size, positive when it points the same way as the QRS; flat or opposite T waves show abnormal repolarisation, whatever the electrode polarity.
        "qtc_ms": qtc_ms,  # Time from QRS onset to T wave end corrected for heart rate; long repolarisation favours fatal arrhythmias.
        "p_wave_ratio": p_ratio,  # Height of the P wave in the median beat relative to QRS size; a missing P wave suggests atrial fibrillation and a large one an overloaded atrium.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}


def _cut(y, peaks, pre, post):
    return np.array([y[p - pre:p + post + 1] for p in peaks])


def _good_beats(x, fs):
    # Realigned normal beats with the level before each QRS as zero; None when there are too few
    peaks = _find_beats(x, fs)
    if len(peaks) < 3:
        return None
    rr = np.diff(peaks) / fs
    rr_med = max(float(np.median(rr)), 0.3)
    pre = int(min(0.34, 0.42 * rr_med) * fs)
    post = int(min(0.65, 0.68 * rr_med) * fs)
    sos = sps.butter(2, min(45.0, 0.45 * fs), btype="lowpass", fs=fs, output="sos")
    low = sps.sosfiltfilt(sos, x)

    move = max(1, int(0.03 * fs))
    n = len(low)
    keep = [i for i in range(len(peaks)) if peaks[i] - pre - move >= 0 and peaks[i] + post + move < n]
    if len(keep) < 2:
        return None
    early = np.array([i > 0 and rr[i - 1] < 0.8 * rr_med for i in keep])
    pos = np.array([int(peaks[i]) for i in keep])

    first = _cut(low, pos, pre, post)
    beat = np.median(first - np.median(first, axis=1, keepdims=True), axis=0)

    # Shift every beat by a few samples to where its QRS fits the median beat best
    a = max(0, pre - int(0.10 * fs))
    b = min(pre + post + 1, pre + int(0.14 * fs))
    ref = beat[a:b] - np.mean(beat[a:b])
    ref_norm = float(np.sqrt(np.sum(ref ** 2)))
    if ref_norm < 1e-12:
        return None
    fit = np.zeros(len(pos))
    for j in range(len(pos)):
        best, best_lag = -2.0, 0
        for lag in range(-move, move + 1):
            start = pos[j] + lag - pre
            seg = low[start + a:start + b]
            seg = seg - np.mean(seg)
            c = float(np.dot(seg, ref)) / (float(np.sqrt(np.dot(seg, seg))) * ref_norm + 1e-12)
            if c > best:
                best, best_lag = c, lag
        pos[j] += best_lag
        fit[j] = best

    ok = (fit > 0.8) & (~early)
    if np.sum(ok) >= 3:
        pos = pos[ok]
    pos = np.unique(pos)
    if len(pos) < 2:
        return None

    first = _cut(low, pos, pre, post)
    beat = np.median(first - np.median(first, axis=1, keepdims=True), axis=0)
    on, off = _qrs_limits(beat, pre, fs)

    # Remove the slow baseline through the points just before each QRS, which leaves the ST segment intact
    back = int(0.02 * fs)
    knots = pos - pre + on - back // 2
    level = np.array([np.median(low[max(0, k - back):k + back // 2 + 1]) for k in knots])
    base = np.interp(np.arange(n), knots, level)
    beats = _cut(low - base, pos, pre, post)
    return beats, pos, pre, post, on, off


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    # Neutral values, used when no usable beats are found
    qrs_log = -3.0
    st_level = 0.0
    tpe_ms = 90.0
    p_to_qrs = 0.0
    p_repeat = 0.0
    stt_change = 0.0
    late_hf = 0.0
    spike = 0.0

    found = None
    if len(x) > int(2 * fs) and np.ptp(x) > 1e-9:
        x = x - np.median(x)
        found = _good_beats(x, fs)

    if found is not None:
        beats, pos, pre, post, on, off = found
        beat = np.median(beats, axis=0)
        beat = beat - np.median(beat[max(0, on - int(0.02 * fs)):on + 1])
        qrs = beat[on:off + 1]
        size = float(np.ptp(qrs)) if len(qrs) > 1 else 0.0

        if size > 1e-9:
            qrs_log = float(np.log10(max(size, 1e-3)))
            direction = 1.0 if np.sum(qrs) >= 0 else -1.0

            st = beat[off + int(0.04 * fs):off + int(0.08 * fs) + 1]
            if len(st) > 0:
                st_level = direction * float(np.mean(st)) / size

            wide = max(3, int(0.03 * fs))
            smooth = ndimage.uniform_filter1d(beat, wide)
            soft = ndimage.uniform_filter1d(beats, wide, axis=1)

            # T wave: peak, then the steepest return line down to the zero level
            t_from = off + int(0.06 * fs)
            if t_from < len(smooth) - int(0.08 * fs):
                t_seg = smooth[t_from:]
                t_at = int(np.argmax(np.abs(t_seg)))
                t_sign = 1.0 if t_seg[t_at] >= 0 else -1.0
                tail = t_sign * t_seg[t_at:t_at + int(0.22 * fs) + 1]
                if len(tail) >= 4:
                    fall = np.gradient(tail)
                    k = int(np.argmin(fall))
                    if fall[k] < -1e-12:
                        length = k + max(float(tail[k]), 0.0) / float(-fall[k])
                        tpe_ms = 1000.0 * min(length, 0.25 * fs) / fs

                # Change from beat to beat, after removing the offset and drift of each beat
                rest = soft[:, t_from:] - t_seg
                rest = sps.detrend(rest, axis=1)
                stt_change = float(np.sqrt(np.mean(np.median(rest ** 2, axis=0)))) / size

            # P wave: the part before the QRS
            p_to = on - int(0.02 * fs)
            if p_to >= int(0.08 * fs):
                p_seg = smooth[:p_to]
                bump = p_seg - np.linspace(p_seg[0], p_seg[-1], p_to)
                p_at = int(np.argmax(np.abs(bump)))
                if abs(bump[p_at]) > 0.02 * size:
                    p_to_qrs = 1000.0 * (on - p_at) / fs

                parts = sps.detrend(soft[:, :p_to], axis=1)
                total = np.sum(parts, axis=0)
                cors = []
                for one in parts:
                    others = total - one
                    norm = float(np.sqrt(np.sum(one ** 2) * np.sum(others ** 2)))
                    cors.append(float(np.sum(one * others)) / norm if norm > 1e-12 else 0.0)
                p_repeat = float(np.median(cors))

            # Fast activity in the end of the averaged QRS
            sos = sps.butter(2, 0.2 * fs, btype="highpass", fs=fs, output="sos")
            fast = np.median(_cut(sps.sosfiltfilt(sos, x), pos, pre, post), axis=0)
            end = fast[max(0, off - int(0.03 * fs)):off + int(0.01 * fs) + 1]
            if len(end) > 0:
                late_hf = float(np.sqrt(np.mean(end ** 2))) / size

            # Needles narrower than any heart wave, at a fixed time before the R peak
            width = max(3, 2 * int(0.0125 * fs) + 1)
            needle = x - ndimage.median_filter(x, size=width)
            locked = np.median(_cut(needle, pos, pre, post), axis=0)
            spike = float(np.max(np.abs(locked[:pre + 1]))) / size

    out = {
        "qrs_size_log": qrs_log,  # Logarithm of the QRS height in the median normal beat; very large values suggest a thick or dilated ventricle and very small ones lost muscle or fluid.
        "st_level_rel": st_level,  # Level 40 to 80 ms after the QRS relative to QRS size, positive in the QRS direction; an opposite shift shows strain, ischaemia or a conduction block.
        "t_peak_end_ms": tpe_ms,  # Time from the peak to the end of the T wave; a long time means uneven repolarisation, which favours fatal arrhythmias.
        "p_peak_to_qrs_ms": p_to_qrs,  # Time from the P wave peak to QRS onset, or zero without a visible P wave; slow conduction to the ventricles marks advanced disease.
        "p_repeatability": p_repeat,  # Typical correlation of the part before each QRS with that of the other beats; near one for a steady P wave and low in atrial fibrillation.
        "stt_beat_change": stt_change,  # Beat-to-beat change of the ST segment and T wave relative to QRS size; unstable repolarisation is linked to sudden cardiac death.
        "late_qrs_fast": late_hf,  # Strength of fast activity in the last part of the averaged QRS relative to its size; late potentials come from slow conduction through scar.
        "pacing_spike_rel": spike,  # Height of a very narrow deflection locked to the beat up to the R peak, relative to QRS size; high values suggest a pacemaker, which changes the meaning of a wide QRS.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}


def _broad_share(x, pos, fs):
    # Height of the QRS that survives a 45 ms median filter, relative to its full height
    before, after = int(0.08 * fs), int(0.18 * fs)
    inside = [p for p in pos if p - before >= 0 and p + after < len(x)]
    if len(inside) < 2:
        return 0.6
    wide = ndimage.median_filter(x, size=max(3, 2 * int(0.0225 * fs) + 1))
    raw = np.array([x[p - before:p + after + 1] for p in inside])
    slow = np.array([wide[p - before:p + after + 1] for p in inside])
    raw = np.median(raw - np.median(raw, axis=1, keepdims=True), axis=0)
    slow = np.median(slow - np.median(slow, axis=1, keepdims=True), axis=0)
    full = float(np.ptp(raw))
    return float(np.ptp(slow)) / full if full > 1e-9 else 0.6


def _oddest_beat(x, peaks, fs):
    # Largest difference between one beat and the median beat, each beat shifted to its best fit
    sos = sps.butter(2, [0.7, min(25.0, 0.4 * fs)], btype="bandpass", fs=fs, output="sos")
    y = sps.sosfiltfilt(sos, x)
    before, after, move = int(0.12 * fs), int(0.22 * fs), max(1, int(0.03 * fs))
    inside = [p for p in peaks if p - before - move >= 0 and p + after + move < len(y)]
    if len(inside) < 3:
        return 0.0
    cut = np.array([y[p - before:p + after + 1] for p in inside])
    ref = np.median(cut - np.mean(cut, axis=1, keepdims=True), axis=0)
    ref = ref - np.mean(ref)
    power = float(np.mean(ref ** 2))
    if power < 1e-18:
        return 0.0
    worst = 0.0
    for p in inside:
        errors = []
        for lag in range(-move, move + 1):
            seg = y[p + lag - before:p + lag + after + 1]
            errors.append(float(np.mean((seg - np.mean(seg) - ref) ** 2)))
        worst = max(worst, min(errors) / power)
    return min(float(np.sqrt(worst)), 10.0)


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs)

    # Neutral values, used when no usable beats are found
    balance = 0.0
    start = 0.0
    center = 0.5
    broad = 0.6
    stt_area = 0.0
    oddest = 0.0
    rr_log = 1.3
    p_width = 0.0

    found = None
    if len(x) > int(2 * fs) and np.ptp(x) > 1e-9:
        x = x - np.median(x)
        peaks = _find_beats(x, fs)
        if len(peaks) >= 3:
            oddest = _oddest_beat(x, peaks, fs)
            found = _good_beats(x, fs)

    if found is not None:
        beats, pos, pre, post, on, off = found
        broad = _broad_share(x, pos, fs)

        # Intervals between neighbouring normal beats; gaps left by dropped beats are not used
        rr = np.diff(pos) / fs
        rr_all = float(np.median(np.diff(peaks))) / fs
        normal = rr[(rr > 0.8 * rr_all) & (rr < 1.25 * rr_all)]
        if len(normal) >= 3:
            rr_log = float(np.log10(max(1000.0 * float(np.std(normal)), 2.0)))

        beat = np.median(beats, axis=0)
        beat = beat - np.median(beat[max(0, on - int(0.02 * fs)):on + 1])
        qrs = beat[on:off + 1]
        size = float(np.ptp(qrs)) if len(qrs) > 1 else 0.0
        area = float(np.sum(np.abs(qrs)))

        if size > 1e-9 and area > 1e-9:
            balance = float(np.sum(qrs)) / area
            start = float(np.mean(qrs[:max(2, int(0.03 * fs)) + 1])) / size
            place = np.arange(len(qrs)) / float(len(qrs) - 1)
            center = float(np.sum(place * np.abs(qrs))) / area

            stop = min(len(beat), pre + int(0.45 * fs))
            if stop - off > int(0.08 * fs):
                stt_area = float(np.sum(beat[off + 1:stop])) / area
                stt_area = min(max(stt_area, -10.0), 10.0)

            # P wave width at half height, above a straight line under the part before the QRS
            p_to = on - int(0.02 * fs)
            p_from = max(0, on - int(0.26 * fs))
            if p_to - p_from >= int(0.08 * fs):
                smooth = ndimage.uniform_filter1d(beat, max(3, int(0.02 * fs)))
                p_seg = smooth[p_from:p_to]
                bump = p_seg - np.linspace(p_seg[0], p_seg[-1], len(p_seg))
                at = int(np.argmax(np.abs(bump)))
                top = float(bump[at])
                if abs(top) > 0.02 * size:
                    high = bump / top > 0.5
                    left, right = at, at
                    while left > 0 and high[left - 1]:
                        left -= 1
                    while right < len(high) - 1 and high[right + 1]:
                        right += 1
                    p_width = 1000.0 * (right - left + 1) / fs

    out = {
        "qrs_balance": balance,  # Net QRS area divided by its absolute area, from -1 for all downward to 1 for all upward; per lead it shows the heart axis, which shifts with block, scar and enlargement.
        "qrs_start_force": start,  # Mean level of the first 30 ms of the QRS relative to its height, with sign; abnormal first forces are the Q waves of an old infarction.
        "qrs_area_center": center,  # Position of the middle of the QRS area between its onset (0) and end (1); a late middle shows delayed activation of part of the ventricle.
        "broad_qrs_share": broad,  # Share of the QRS height that survives a 45 ms median filter; it is high for wide blocked or paced beats and does not need exact QRS limits.
        "stt_area_signed": stt_area,  # Signed area of the ST segment and T wave relative to the absolute QRS area; its direction in each lead shows abnormal repolarisation, a known risk marker.
        "oddest_beat_diff": oddest,  # Largest difference in shape between one beat and the median beat, relative to the median beat; high values reveal ventricular ectopic beats, which are linked to cardiac death.
        "normal_rr_sd_log": rr_log,  # Logarithm of the standard deviation in ms of intervals between normal beats; low variability shows lost vagal control, which predicts death in heart failure.
        "p_width_ms": p_width,  # Width of the P wave at half its height, or zero without a visible P wave; a wide P wave shows an enlarged, overloaded left atrium.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}
