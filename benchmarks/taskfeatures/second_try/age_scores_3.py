import numpy as np
from scipy import signal as sps
from scipy import ndimage


def _find_beats(x, fs):
    # The steepest part of a beat is the QRS complex (ECG) or the upstroke (pressure).
    b, a = sps.butter(2, min(20.0 / (fs / 2.0), 0.9), btype="low")
    smooth = sps.filtfilt(b, a, x)
    energy = np.gradient(smooth) ** 2
    energy = ndimage.gaussian_filter1d(energy, 0.035 * fs)
    block = max(int(2 * fs), 1)
    tops = [np.max(energy[i:i + block]) for i in range(0, len(energy) - block // 2, block)]
    level = 0.2 * float(np.median(tops)) if tops else 0.0
    if not np.isfinite(level) or level <= 1e-20:
        return np.array([])
    idx, _ = sps.find_peaks(energy, height=level, distance=max(int(0.35 * fs), 1))
    if len(idx) == 0:
        return np.array([])
    # A parabola through each peak gives a time finer than one sample.
    left, mid, right = energy[idx - 1], energy[idx], energy[idx + 1]
    den = left - 2 * mid + right
    safe = np.where(np.abs(den) > 1e-30, den, 1.0)
    shift = np.where(np.abs(den) > 1e-30, 0.5 * (left - right) / safe, 0.0)
    return (idx + np.clip(shift, -0.5, 0.5)) / fs


def _mean_beat(x, fs, beats):
    # Median beat on a 5 ms grid; time zero is the steepest point.
    t = np.arange(-24, 131) * 0.005
    good = beats[(beats + t[0] >= 0) & (beats + t[-1] <= (len(x) - 1) / fs)]
    if len(good) < 3:
        return t, None
    grid = good[:, None] + t[None, :]
    waves = np.interp(grid.ravel(), np.arange(len(x)) / fs, x).reshape(grid.shape)
    before = (t >= -0.101) & (t <= -0.059)
    waves = waves - np.median(waves[:, before], axis=1)[:, None]
    wave = np.median(waves, axis=0)
    main = wave[(t >= -0.101) & (t <= 0.25)]
    height = float(np.max(main) - np.min(main))
    if not np.isfinite(height) or height < 1e-9:
        return t, None
    return t, wave / height


def _level(t, wave, start, stop):
    return float(np.mean(wave[(t >= start - 1e-6) & (t <= stop + 1e-6)]))


def round_1(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    short_var, swing, late, width = -4.0, -2.5, 0.0, 0.2
    late_rise, ageing, hump_time, hump_size = 0.0, 0.0, 0.3, 0.0

    beats = np.array([])
    if len(x) > 4 * fs and np.std(x) > 1e-9:
        x = x - np.median(x)
        beats = _find_beats(x, fs)

    if len(beats) >= 5:
        rr = np.diff(beats)
        usual = float(np.median(rr))
        ok = (rr > 0.35) & (rr < 2.2) & (np.abs(rr - usual) < 0.35 * usual)
        if np.sum(ok) >= 4:
            kept = rr[ok]
            low, high = np.percentile(kept, [10, 90])
            swing = float(np.log((high - low) / usual + 0.002))
            both = ok[1:] & ok[:-1]
            if np.sum(both) >= 3:
                steps = np.abs(np.diff(rr))[both]
                short_var = float(np.log(np.mean(steps) / usual + 0.002))

        t, wave = _mean_beat(x, fs, beats)
        if wave is not None:
            late = _level(t, wave, 0.30, 0.42)
            late_rise = _level(t, wave, 0.16, 0.22) - _level(t, wave, 0.06, 0.10)

            main = (t >= -0.101) & (t <= 0.45)
            top = float(np.max(np.abs(wave[main])))
            if top > 1e-9:
                width = float(np.sum(np.abs(wave[main]) > 0.5 * top) * 0.005)

            curve = sps.savgol_filter(wave, 13, 3, deriv=2)
            wave_a = float(np.max(curve[(t >= -0.101) & (t <= 0.03)]))
            wave_b = float(np.min(curve[(t >= 0.0) & (t <= 0.10)]))
            wave_d = float(np.min(curve[(t >= 0.12) & (t <= 0.28)]))
            if wave_a > 1e-9:
                ageing = float(np.clip((wave_b - wave_d) / wave_a, -5, 5))

            stop = float(np.clip(0.65 * usual, 0.38, 0.55))
            part = (t >= 0.199) & (t <= stop)
            seg, seg_t = wave[part], t[part]
            chord = np.linspace(seg[0], seg[-1], len(seg))
            k = int(np.argmax(seg - chord))
            hump_size = float(seg[k] - chord[k])
            hump_time = float(seg_t[k] / np.sqrt(max(usual, 0.35)))

    out = {
        "beat_to_beat_change": short_var,  # Log of the mean change between neighbouring beat intervals relative to the usual interval, which falls with age as vagal control weakens.
        "interval_swing": swing,  # Log of the 10 to 90 percent range of beat intervals relative to the usual interval, because breathing and slow rhythms move the heart rate more in young people.
        "late_beat_level": late,  # Level 0.30 to 0.42 s after the steep point relative to beat height, which reflects the T wave in ECG (flatter with age) and the pressure left after systole in the pressure wave.
        "main_wave_width": width,  # Seconds that the average beat spends above half of its largest deflection, because stiff arteries widen the systolic pressure peak.
        "late_systolic_rise": late_rise,  # Level at about 0.19 s minus level at about 0.08 s relative to beat height, because early wave reflection lifts late systole in older arteries and the same span shows the ST slope in ECG.
        "curvature_ageing_index": ageing,  # Early minus late systolic dip of the second derivative divided by its first peak, a known marker of arterial ageing that rises as arteries stiffen.
        "second_hump_time": hump_time,  # Time of the later hump corrected for heart rate, which is the dicrotic wave in pressure and the T wave in ECG, and both shift with age.
        "second_hump_size": hump_size,  # Height of the later hump above a straight line relative to beat height, because the dicrotic wave and the T wave both become flatter with age.
    }
    return {name: float(value) if np.isfinite(value) else 0.0 for name, value in out.items()}


def _beat_table(x, fs, beats, start, stop):
    # One row per beat on a 5 ms grid, time zero at the steepest point.
    t = np.arange(int(round(start / 0.005)), int(round(stop / 0.005)) + 1) * 0.005
    good = beats[(beats + t[0] >= 0) & (beats + t[-1] <= (len(x) - 1) / fs)]
    if len(good) < 4:
        return t, None
    grid = good[:, None] + t[None, :]
    rows = np.interp(grid.ravel(), np.arange(len(x)) / fs, x).reshape(grid.shape)
    return t, rows


def _breathing_share(times, intervals):
    # Share of the interval rhythm that lies in the breathing band.
    if len(intervals) < 8 or times[-1] - times[0] < 12.0:
        return 0.5
    grid = np.arange(times[0], times[-1], 0.25)
    curve = sps.detrend(np.interp(grid, times, intervals))
    power = np.abs(np.fft.rfft(curve * np.hanning(len(curve)), 512)) ** 2
    freq = np.fft.rfftfreq(512, 0.25)
    slow = float(np.sum(power[(freq >= 0.04) & (freq < 0.15)]))
    fast = float(np.sum(power[(freq >= 0.15) & (freq <= 0.40)]))
    if slow + fast < 1e-12:
        return 0.5
    return fast / (slow + fast)


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    share, foot_swing, height_change = 0.5, -1.5, -3.0
    peak_time, notch, fall, bump, balance = 0.1, 0.0, 0.0, 0.0, 0.0

    beats = np.array([])
    if len(x) > 4 * fs and np.std(x) > 1e-9:
        x = x - np.median(x)
        beats = _find_beats(x, fs)

    if len(beats) >= 6:
        rr = np.diff(beats)
        usual = float(np.clip(np.median(rr), 0.35, 2.0))
        ok = (rr > 0.35) & (rr < 2.2) & (np.abs(rr - usual) < 0.35 * usual)
        if np.sum(ok) >= 8:
            middle = 0.5 * (beats[1:] + beats[:-1])
            share = _breathing_share(middle[ok], rr[ok])

        stop = max(0.75 * usual + 0.03, 0.50)
        t, rows = _beat_table(x, fs, beats, -0.28, stop)
        if rows is not None:
            before = (t >= -0.101) & (t <= -0.059)
            main = (t >= -0.101) & (t <= 0.251)
            feet = np.median(rows[:, before], axis=1)
            heights = np.max(rows[:, main], axis=1) - np.min(rows[:, main], axis=1)
            size = float(np.median(heights))
            if size > 1e-9:
                low, high = np.percentile(feet, [10, 90])
                foot_swing = float(np.log((high - low) / size + 0.005))
                steps = np.abs(np.diff(heights))
                height_change = float(np.log(np.median(steps) / size + 0.002))

            wave = np.median(rows - feet[:, None], axis=0)
            height = float(np.max(wave[main]) - np.min(wave[main]))
            if height > 1e-9:
                wave = wave / height

                part = (t >= -0.051) & (t <= 0.321)
                seg, seg_t = wave[part], t[part]
                top = float(np.max(seg))
                if top > 1e-6:
                    peak_time = float(np.mean(seg_t[seg >= 0.9 * top]))

                curve = sps.savgol_filter(wave, 13, 3, deriv=2)
                part = (t >= 0.179) & (t <= float(np.clip(0.5 * usual, 0.30, 0.42)))
                notch = float(wave[part][int(np.argmax(curve[part]))])

                fall = _level(t, wave, 0.50 * usual - 0.02, 0.50 * usual + 0.02)
                fall -= _level(t, wave, 0.75 * usual - 0.02, 0.75 * usual + 0.02)

                part = (t >= -0.261) & (t <= -0.079)
                seg = wave[part]
                chord = np.linspace(float(np.mean(seg[:3])), float(np.mean(seg[-3:])), len(seg))
                bump = float(np.max(seg - chord))

                part = (t >= -0.081) & (t <= 0.081)
                up = max(float(np.max(wave[part])), 0.0)
                down = max(-float(np.min(wave[part])), 0.0)
                if up + down > 1e-6:
                    balance = (up - down) / (up + down)

    out = {
        "breathing_share_of_rhythm": share,  # Share of the beat interval rhythm at 0.15 to 0.40 Hz against slower waves, because breathing drives the heart rate most in young people and this share does not depend on the size of the variability.
        "beat_foot_swing": foot_swing,  # Log of the 10 to 90 percent range of the level just before each beat relative to beat height, because slow pressure waves and breathing shifts change with age-related vessel stiffness and reflex control.
        "beat_height_change": height_change,  # Log of the usual change in height between neighbouring beats relative to beat height, because breathing changes the stroke volume and the heart position differently in young and old people.
        "main_peak_time": peak_time,  # Mean time in seconds after the steepest point at which the beat is within 10 percent of its top, because the reflected wave moves the pressure peak later in stiff arteries.
        "notch_level": notch,  # Level of the most sharply upward-bending point after the main peak relative to beat height, which marks the dicrotic notch in pressure and the edge of the T wave in ECG, and both change with age.
        "diastolic_fall": fall,  # Level at half of the beat cycle minus the level at three quarters relative to beat height, because the pressure runoff in diastole depends on arterial elasticity and the T wave gets flatter with age.
        "pre_beat_bump": bump,  # Height of the bump 0.26 to 0.08 s before the steepest point above a straight line relative to beat height, which is the P wave in ECG and changes as the atria and the QRS height age.
        "up_down_balance": balance,  # Upward minus downward deflection around the steepest point divided by their sum, because the electrical axis of the heart turns to the left with age and changes the R to S balance in ECG.
    }
    return {name: float(value) if np.isfinite(value) else 0.0 for name, value in out.items()}


def _cross_back(t, wave, k, level):
    # Time of the last crossing of a level before index k, between grid points.
    i = k
    while i > 0 and wave[i] > level:
        i -= 1
    if wave[i] > level or i == k:
        return float(t[i])
    gap = float(wave[i + 1] - wave[i])
    part = (level - float(wave[i])) / gap if gap > 1e-12 else 0.0
    return float(t[i] + part * (t[i + 1] - t[i]))


def _slowing(rr, ok, usual):
    # Mean step of the intervals around every moment at which the heart slows down.
    steps = []
    for i in range(2, len(rr) - 1):
        if np.all(ok[i - 2:i + 2]) and rr[i] > rr[i - 1]:
            steps.append(rr[i] + rr[i + 1] - rr[i - 1] - rr[i - 2])
    if len(steps) < 3:
        return 0.0
    return float(np.mean(steps)) / (4.0 * usual)


def _safe_corr(a, b):
    if len(a) < 8 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    a = (a - np.mean(a)) / np.std(a)
    b = (b - np.mean(b)) / np.std(b)
    return float(np.mean(a * b))


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    usual, pulse_share, rise, hump_width = 0.9, 0.5, 0.05, 0.1
    hump_skew, centre, slowing, link = 0.0, 0.4, 0.0, 0.0

    beats = np.array([])
    middle = 0.0
    if len(x) > 4 * fs and np.std(x) > 1e-9:
        middle = float(np.median(x))
        x = x - middle
        beats = _find_beats(x, fs)

    if len(beats) >= 6:
        rr = np.diff(beats)
        usual = float(np.clip(np.median(rr), 0.35, 2.0))
        ok = (rr > 0.35) & (rr < 2.2) & (np.abs(rr - usual) < 0.35 * usual)
        slowing = _slowing(rr, ok, usual)

        t, rows = _beat_table(x, fs, beats, -0.10, max(usual - 0.10, 0.60))
        if rows is not None:
            before = t <= -0.059
            main = t <= 0.251
            feet = np.median(rows[:, before], axis=1)
            heights = np.max(rows[:, main], axis=1) - np.min(rows[:, main], axis=1)

            # The same choice of beats as in _beat_table, to pair beats with intervals.
            inside = (beats + t[0] >= 0) & (beats + t[-1] <= (len(x) - 1) / fs)
            which = np.flatnonzero(inside)
            if len(which) == len(heights):
                has_past = which >= 1
                past = which[has_past] - 1
                fine = ok[past]
                link = _safe_corr(rr[past][fine], heights[has_past][fine])

            wave = np.median(rows - feet[:, None], axis=0)
            height = float(np.max(wave[main]) - np.min(wave[main]))
            if height > 1e-9:
                foot = abs(float(np.median(feet)) + middle)
                pulse_share = height / (foot + height)
                wave = wave / height

                early = wave[t <= 0.221]
                k = int(np.argmax(early))
                top = float(early[k])
                if top > 0.02 and k > 0:
                    rise = _cross_back(t, wave, k, 0.8 * top) - _cross_back(t, wave, k, 0.2 * top)

                cycle = t <= usual - 0.10 + 1e-6
                area = wave[cycle] - np.min(wave[cycle])
                total = float(np.sum(area))
                if total > 1e-9:
                    centre = float(np.sum(area * (t[cycle] + 0.10)) / total / usual)

                stop = float(np.clip(0.65 * usual, 0.38, 0.55))
                part = (t >= 0.199) & (t <= stop)
                seg, seg_t = wave[part], t[part]
                hump = seg - np.linspace(seg[0], seg[-1], len(seg))
                k = int(np.argmax(hump))
                if hump[k] > 1e-4:
                    half = 0.5 * hump[k]
                    i, j = k, k
                    while i > 0 and hump[i - 1] > half:
                        i -= 1
                    while j < len(hump) - 1 and hump[j + 1] > half:
                        j += 1
                    rising = float(seg_t[k] - seg_t[i]) + 0.0025
                    falling = float(seg_t[j] - seg_t[k]) + 0.0025
                    hump_width = (rising + falling) / float(np.sqrt(usual))
                    hump_skew = (rising - falling) / (rising + falling)

    out = {
        "usual_beat_interval": usual,  # Median time between beats in seconds, because beat variability and wave timing depend on the heart rate and the model needs it to judge them fairly for age.
        "pulse_share_of_top": pulse_share,  # Beat height divided by the foot level plus the beat height, which is pulse pressure over systolic pressure in the pressure wave and changes as the large arteries stiffen.
        "upstroke_time": rise,  # Seconds that the average beat needs to climb from 20 to 80 percent of its early peak, because vessel stiffness changes the pressure upstroke and conduction changes the QRS rise.
        "second_hump_width": hump_width,  # Width of the later hump at half its height corrected for heart rate, because the T wave and the dicrotic wave become broader and less distinct with age.
        "second_hump_skew": hump_skew,  # Rising minus falling time of the later hump divided by their sum, because a young T wave rises slowly and falls quickly while an older one tends to be more symmetric.
        "beat_centre_of_area": centre,  # Position of the centre of the beat area as a share of the beat cycle, because wave reflection moves pressure from diastole into systole with age whatever the heart rate is.
        "slowing_capacity": slowing,  # Mean lengthening of the intervals around moments when the heart slows down relative to the usual interval, which measures vagal braking and declines steadily from young to middle age.
        "interval_height_link": link,  # Correlation between each interval and the height of the beat that follows it, because filling, breathing and reflexes tie them together and this coupling changes with age.
    }
    return {name: float(value) if np.isfinite(value) else 0.0 for name, value in out.items()}
