import numpy as np


def _runs(mask):
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _crossing(x, i, level):
    # sub-sample position where the force crosses the level between i-1 and i
    if i <= 0 or i >= len(x):
        return float(i)
    a, b = x[i - 1], x[i]
    if abs(b - a) < 1e-12:
        return float(i)
    return float(i - 1 + np.clip((level - a) / (b - a), 0.0, 1.0))


def _median(values, default):
    v = [u for u in values if np.isfinite(u)]
    return float(np.median(v)) if len(v) else float(default)


def _contacts(x, fs, level):
    # foot contacts as (start, end) samples, with short gaps closed and scuffs removed
    starts, ends = _runs(x > level)
    merged = []
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] < 0.08 * fs:
            merged[-1][1] = int(e)
        else:
            merged.append([int(s), int(e)])
    n = len(x)
    return [(s, e) for s, e in merged
            if e - s >= 0.25 * fs or s == 0 or e == n]


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs) if fs and fs > 0 else 100.0
    n = len(x)

    load_time, early_load, slope_ratio = [], [], []
    balance, valley, curves = [], [], []
    swing_frac, swings = [], []

    if n >= 10:
        x = x - np.percentile(x, 2)
        top = float(np.percentile(x, 95))
    else:
        top = 0.0

    if top > 1e-6:
        level = 0.07 * top
        steps = _contacts(x, fs, level)

        for k in range(len(steps) - 1):
            off = _crossing(x, steps[k][1], level)
            on = _crossing(x, steps[k + 1][0], level)
            swing = (on - off) / fs
            if 0.1 < swing < 1.5:
                swings.append(swing)
                if steps[k][0] > 0:
                    stride = (on - _crossing(x, steps[k][0], level)) / fs
                    if stride > 0.3:
                        swing_frac.append(swing / stride)

        grid = np.linspace(0.0, 1.0, 101)
        for s, e in steps:
            if s == 0 or e == n or e - s < 0.25 * fs or e - s > 3.0 * fs:
                continue
            y = x[s:e]
            m = len(y)
            peak = float(np.max(y))
            if peak < 0.4 * top:
                continue
            y = y / peak

            rise = int(np.argmax(y >= 0.8))
            load_time.append(rise / m)
            early_load.append(float(y[min(int(round(0.1 * fs)), m - 1)]))

            lag = max(1, int(round(0.03 * fs)))
            seg = x[max(0, s - lag):min(n, e + lag)] / peak
            dy = seg[lag:] - seg[:-lag]
            half = len(dy) // 2
            if half > 0:
                up = max(float(np.max(dy[:half])), 0.0)
                down = max(float(np.max(-dy[half:])), 0.0)
                if up + down > 1e-9:
                    slope_ratio.append((up - down) / (up + down))

            c = np.interp(grid * (m - 1), np.arange(m), y)
            curves.append(c)
            first = float(np.mean(c[5:45]))
            last = float(np.mean(c[56:96]))
            if first + last > 1e-9:
                balance.append((first - last) / (first + last))
            i1 = 8 + int(np.argmax(c[8:50]))
            i2 = 50 + int(np.argmax(c[50:93]))
            low = min(c[i1], c[i2])
            if low > 1e-9:
                valley.append(1.0 - float(np.min(c[i1:i2 + 1])) / low)

    swing_cv = 0.0
    if len(swings) >= 3:
        swing_cv = float(np.std(swings) / max(np.mean(swings), 1e-6))
    shape_var = 0.0
    if len(curves) >= 3:
        shape_var = float(np.mean(np.std(np.array(curves), axis=0)))

    out = {
        "load_time_frac": _median(load_time, 0.0),  # Share of the stance needed to reach 80% of its peak force; a weak heel strike in Parkinson's makes loading slower.
        "force_at_100ms": _median(early_load, 0.0),  # Force 0.1 s after foot contact relative to the stance peak; healthy walkers put weight on the heel quickly and get a higher value.
        "load_unload_slope": _median(slope_ratio, 0.0),  # Steepest loading compared with steepest unloading, from -1 to 1; a flat-footed, shuffling contact loses the sharp loading edge.
        "early_late_balance": _median(balance, 0.0),  # Mean force in the early stance compared with the late stance; a forward-leaning gait with slow loading moves force to the late part.
        "midstance_valley": _median(valley, 0.0),  # Depth of the dip between the heel-strike and push-off peaks; the double hump flattens when walking is slow and shuffling.
        "swing_fraction": _median(swing_frac, 0.0),  # Usual share of the stride with the foot in the air; people with Parkinson's keep the foot on the ground for longer.
        "swing_time_cv": swing_cv,  # Variation of the swing time between steps relative to its mean; Parkinson's impairs rhythm control and makes it larger.
        "stance_shape_var": shape_var,  # Mean spread between the time- and peak-normalised force curves of the steps; less automatic gait repeats its shape less exactly.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}


def _full_steps(x, fs, top, level):
    # complete stances of a plausible length and height, as (start, end) samples
    n = len(x)
    good = []
    for s, e in _contacts(x, fs, level):
        if s == 0 or e == n or e - s < 0.25 * fs or e - s > 3.0 * fs:
            continue
        if float(np.max(x[s:e])) >= 0.4 * top:
            good.append((s, e))
    return good


def _step_change(values):
    # mean absolute change between neighbours relative to the usual value
    v = np.asarray(values, dtype=float)
    if len(v) < 3:
        return 0.0
    mid = float(np.median(v))
    if mid < 1e-9:
        return 0.0
    return float(np.mean(np.abs(np.diff(v))) / mid)


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs) if fs and fs > 0 else 100.0
    n = len(x)

    creep, hesitation, unload, late_peak = [], [], [], []
    fullness, body_weights, strides, peaks = [], [], [], []

    if n >= 10:
        x = x - np.percentile(x, 2)
        top = float(np.percentile(x, 95))
    else:
        top = 0.0

    if top > 1e-6:
        level = 0.07 * top
        steps = _full_steps(x, fs, top, level)
        lag = max(1, int(round(0.03 * fs)))
        reach = int(round(0.4 * fs))

        for s, e in steps:
            raw = x[s:e]
            m = len(raw)
            peak = float(np.max(raw))
            y = raw / peak
            peaks.append(peak)
            fullness.append(float(np.mean(y)))

            # first touch (2% of the usual peak) until a quarter of the step's peak
            j = s
            while j > 0 and s - j < reach and x[j - 1] > 0.02 * top:
                j -= 1
            quarter = s + int(np.argmax(y >= 0.25))
            t_touch = _crossing(x, j, 0.02 * top)
            t_quarter = _crossing(x, quarter, 0.25 * peak)
            creep.append(max(t_quarter - t_touch, 0.0) / fs)

            # slowest part of the loading compared with its average speed
            a = int(np.argmax(y >= 0.15))
            b = int(np.argmax(y >= 0.8))
            seg = y[a:b + 1]
            if len(seg) >= lag + 2:
                mean_rise = (seg[-1] - seg[0]) / (len(seg) - 1) * lag
                if mean_rise > 1e-9:
                    slowest = float(np.min(seg[lag:] - seg[:-lag]))
                    hesitation.append(float(np.clip(1.0 - slowest / mean_rise, 0.0, 4.0)))
                else:
                    hesitation.append(0.0)
            else:
                hesitation.append(0.0)

            # end of the stance: last sample above 80% until last sample above 15%
            last_high = int(np.flatnonzero(y >= 0.8)[-1])
            last_low = int(np.flatnonzero(y >= 0.15)[-1])
            unload.append((last_low - last_high) / m)

            h = m // 2
            late_peak.append((h + int(np.argmax(y[h:]))) / m)

        # whole strides: from one contact to the next one of the same foot
        for (s0, e0), (s1, e1) in zip(steps[:-1], steps[1:]):
            t = (_crossing(x, s1, level) - _crossing(x, s0, level)) / fs
            if 0.5 < t < 2.5:
                strides.append(t)
                mean_load = float(np.mean(x[s0:s1]))
                if mean_load > 1e-9:
                    body_weights.append(float(np.max(x[s0:e0])) / (2.0 * mean_load))

    out = {
        "contact_creep_time": _median(creep, 0.0),  # Usual seconds from the first light touch to a quarter of the peak force; a shuffling foot slides into contact instead of striking with the heel.
        "loading_hesitation": _median(hesitation, 0.0),  # Slowest part of the loading against its average speed, 0 for a steady rise, near 1 for a pause and above 1 for a dip; it separates a smooth rise, the stepwise loading of Parkinson's and the sharp heel transient of healthy walkers.
        "unload_time_frac": _median(unload, 0.0),  # Share of the stance used to fall from 80% to 15% of the peak force; a weak push-off in Parkinson's makes the foot leave the ground more gradually.
        "late_peak_position": _median(late_peak, 0.0),  # Place in the stance of the highest force of its second half; an active push-off puts it late, while a missing push-off moves it towards midstance.
        "stance_fullness": _median(fullness, 0.0),  # Mean force of the stance divided by its peak; a rounded curve with slow edges gives a low value and a quick, box-like stance a high one.
        "peak_in_body_weights": _median(body_weights, 0.0),  # Peak force divided by twice the mean force over the stride, which is about the body weight; slow and cautious walking has less dynamic loading at any weight.
        "stride_time_change": _step_change(strides),  # Mean change of the stride time from one stride to the next relative to its usual value; Parkinson's disturbs the rhythm between neighbouring steps.
        "peak_force_change": _step_change(peaks),  # Mean change of the peak force from one step to the next relative to its usual value; less automatic gait loads the foot less evenly.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}


def _edge_kink(y):
    # y rises from foot-off level to the plateau; finds the first pause after the first burst of speed
    # returns (force level at the pause, depth of the pause); (1, 0) when the rise is one smooth burst
    if len(y) < 6:
        return 1.0, 0.0
    v = np.diff(y)
    p = np.concatenate(([v[0]], v, [v[-1]]))
    v = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    top_v = float(np.max(v))
    if top_v < 1e-9:
        return 1.0, 0.0
    burst, low, low_i = 0.0, None, 0
    for i in range(len(v)):
        if low is None:
            if v[i] > burst:
                burst = float(v[i])
            elif burst >= 0.35 * top_v and v[i] < 0.7 * burst:
                low, low_i = float(v[i]), i
        elif v[i] < low:
            low, low_i = float(v[i]), i
        elif v[i] - low > 0.15 * top_v:
            # the speed picks up again, so this was a real pause
            level = float(np.clip(0.5 * (y[low_i] + y[low_i + 1]), 0.0, 1.0))
            return level, float(np.clip(1.0 - low / burst, 0.0, 2.0))
    return 1.0, 0.0


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(fs) if fs and fs > 0 else 100.0
    n = len(x)

    impact, kink_level, unload_pause, edge_ratio = [], [], [], []
    peak_balance, curvature, ripple, load_times = [], [], [], []

    if n >= 10:
        x = x - np.percentile(x, 2)
        top = float(np.percentile(x, 95))
    else:
        top = 0.0

    if top > 1e-6:
        level = 0.07 * top
        idx = np.arange(n)
        grid = np.linspace(0.0, 1.0, 101)
        u = np.linspace(-1.0, 1.0, 51)

        for s, e in _full_steps(x, fs, top, level):
            raw = x[s:e]
            m = len(raw)
            peak = float(np.max(raw))
            y = raw / peak

            # force shortly after the contact, with a sub-sample contact time
            on = _crossing(x, s, level)
            impact.append(float(np.interp(on + 0.04 * fs, idx, x)) / peak)

            # pauses on the loading edge and, read backwards, on the unloading edge
            first_high = int(np.argmax(y >= 0.9))
            last_high = int(np.flatnonzero(y >= 0.9)[-1])
            a = max(0, s - 2)
            b = min(n, e + 2)
            kink_level.append(_edge_kink(x[a:s + first_high + 1] / peak)[0])
            unload_pause.append(_edge_kink(x[s + last_high:b][::-1] / peak)[1])

            # duration of both edges between 15% and 80% of the peak
            r1 = s + int(np.argmax(y >= 0.15))
            r2 = s + int(np.argmax(y >= 0.8))
            f1 = s + int(np.flatnonzero(y >= 0.8)[-1]) + 1
            f2 = s + int(np.flatnonzero(y >= 0.15)[-1]) + 1
            t_load = (_crossing(x, r2, 0.8 * peak) - _crossing(x, r1, 0.15 * peak)) / fs
            t_unload = (_crossing(x, f2, 0.15 * peak) - _crossing(x, f1, 0.8 * peak)) / fs
            t_load = max(t_load, 0.005)
            t_unload = max(t_unload, 0.005)
            load_times.append(t_load)
            edge_ratio.append(float(np.log(t_load / t_unload)))

            # stance on a common time axis
            c = np.interp(grid * (m - 1), np.arange(m), y)
            p1 = float(np.max(c[8:46]))
            p2 = float(np.max(c[55:93]))
            if p1 + p2 > 1e-9:
                peak_balance.append((p1 - p2) / (p1 + p2))

            # plateau between 25% and 75% of the stance
            mid = c[25:76]
            curvature.append(float(np.polyfit(u, mid, 2)[0]))
            smooth = np.polyval(np.polyfit(u, mid, 4), u)
            ripple.append(float(np.sqrt(np.mean((mid - smooth) ** 2))))

    load_var = 0.0
    if len(load_times) >= 3:
        load_var = float(np.std(load_times) / max(float(np.mean(load_times)), 1e-6))

    out = {
        "force_at_40ms": _median(impact, 0.0),  # Force 40 ms after foot contact relative to the step's peak; it catches the heel strike itself, which is sharp in healthy walkers and weak in Parkinson's.
        "loading_kink_level": _median(kink_level, 1.0),  # Share of the peak force at which the loading first pauses, 1 if it never pauses; a flat or shuffling contact pauses low, a healthy heel strike only near the top.
        "unloading_pause_depth": _median(unload_pause, 0.0),  # How much the unloading slows down, seen from toe-off backwards, before it speeds up again, 0 if smooth; a poor push-off releases the foot in stages.
        "load_unload_time_ratio": _median(edge_ratio, 0.0),  # Logarithm of the loading time divided by the unloading time of the same step; healthy walkers load much faster than they unload, and this comparison cancels walking speed.
        "first_second_peak_balance": _median(peak_balance, 0.0),  # Highest force of the early stance compared with that of the late stance, from -1 to 1; it shows whether heel strike or push-off is the weaker one.
        "midstance_curvature": _median(curvature, 0.0),  # Curvature of the force in the middle half of the stance, positive for a dip and negative for a dome; slow, shuffling gait loses the dip even when no two peaks can be found.
        "plateau_ripple": _median(ripple, 0.0),  # Size of the quick force fluctuations in the middle of the stance after removing the smooth curve; tremor and unsteady balance add small ripples.
        "loading_time_var": load_var,  # Variation of the loading time between steps relative to its mean; people with Parkinson's place the foot less consistently from step to step.
    }
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in out.items()}
