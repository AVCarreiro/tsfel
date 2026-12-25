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


def _long_beat(x, fs, beats, usual):
    # Median beat from 0.3 s before to 1.3 s after the steepest point, and the height of every beat.
    t = np.arange(-60, 261) * 0.005
    good = beats[(beats - 0.3 >= 0) & (beats + min(usual, 1.3) <= (len(x) - 1) / fs)]
    if len(good) < 3:
        return t, None, np.array([]), np.array([])
    grid = good[:, None] + t[None, :]
    waves = np.interp(grid.ravel(), np.arange(len(x)) / fs, x).reshape(grid.shape)
    before = (t >= -0.101) & (t <= -0.059)
    waves = waves - np.median(waves[:, before], axis=1)[:, None]
    main = (t >= -0.101) & (t <= 0.251)
    heights = np.max(waves[:, main], axis=1) - np.min(waves[:, main], axis=1)
    wave = np.median(waves, axis=0)
    height = float(np.max(wave[main]) - np.min(wave[main]))
    if not np.isfinite(height) or height < 1e-9:
        return t, None, good, heights
    return t, wave / height, good, heights


def _slow_to_fast(times, rr, usual):
    # Log power ratio of slow (0.04-0.15 Hz) and breathing (0.15-0.4 Hz) changes of the beat interval.
    if len(rr) < 10 or times[-1] - times[0] < 15.0:
        return 0.0
    grid = np.arange(times[0], times[-1], 0.25)
    y = sps.detrend(np.interp(grid, times, rr / usual))
    power = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1024)) ** 2
    freq = np.fft.rfftfreq(1024, 0.25)
    slow = float(np.sum(power[(freq >= 0.04) & (freq < 0.15)]))
    fast = float(np.sum(power[(freq >= 0.15) & (freq < 0.40)]))
    total = slow + fast
    if not np.isfinite(total) or total < 1e-12:
        return 0.0
    return float(np.log((slow + 0.01 * total) / (fast + 0.01 * total)))


def round_2(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    period, slow_fast, height_var = 0.9, 0.0, -3.0
    rise, notch_time, notch_level, fill, pre_time = 0.15, 0.3, 0.3, 0.3, 0.15

    beats = np.array([])
    if len(x) > 4 * fs and np.std(x) > 1e-9:
        x = x - np.median(x)
        beats = _find_beats(x, fs)

    if len(beats) >= 5:
        rr = np.diff(beats)
        usual = float(np.clip(np.median(rr), 0.35, 2.2))
        period = usual
        ok = (rr > 0.35) & (rr < 2.2) & (np.abs(rr - usual) < 0.35 * usual)
        middle = 0.5 * (beats[1:] + beats[:-1])
        slow_fast = _slow_to_fast(middle[ok], rr[ok], usual)

        t, wave, good, heights = _long_beat(x, fs, beats, usual)
        if len(heights) >= 5:
            typical = float(np.median(heights))
            if typical > 1e-9:
                line = np.polyfit(good - good[0], heights, 1)
                rest = heights - np.polyval(line, good - good[0])
                low, high = np.percentile(rest, [10, 90])
                height_var = float(np.log((high - low) / typical + 0.005))

        if wave is not None:
            root = float(np.sqrt(usual))

            # Foot and top of the main wave.
            foot = float(np.min(wave[(t >= -0.151) & (t <= 0.021)]))
            places = np.where((t >= -0.021) & (t <= 0.301))[0]
            top_at = int(places[np.argmax(wave[places])])
            size = float(wave[top_at]) - foot
            if size > 0.02:
                under = np.where(wave[:top_at] < foot + 0.1 * size)[0]
                if len(under) > 0:
                    rise = float(np.clip(t[top_at] - t[under[-1]], 0.0, 0.5))

            # Sharpest upward bend after the main wave: dicrotic notch, or edge of the T wave.
            curve = sps.savgol_filter(wave, 13, 3, deriv=2)
            stop = min(0.46, usual - 0.12)
            places = np.where((t >= 0.179) & (t <= max(stop, 0.23)))[0]
            bend = int(places[np.argmax(curve[places])])
            notch_time = float(t[bend] / root)
            if size > 0.02:
                notch_level = float(np.clip((wave[bend] - foot) / size, -5, 5))

            # One full cycle: where its mean lies between its lowest and highest point.
            cycle = wave[(t >= -0.101) & (t <= min(usual, 1.35) - 0.1)]
            span = float(np.max(cycle) - np.min(cycle))
            if span > 1e-9:
                fill = float((np.mean(cycle) - np.min(cycle)) / span)

            # Highest bump above a straight line just before the beat.
            part = (t >= -0.281) & (t <= -0.069)
            seg, seg_t = wave[part], t[part]
            chord = np.linspace(seg[0], seg[-1], len(seg))
            pre_time = float(-seg_t[int(np.argmax(seg - chord))])

    out = {
        "usual_beat_interval": period,  # Median seconds between beats, which gives the model the resting heart rate needed to judge the variability and timing features that depend on it.
        "slow_to_breathing_ratio": slow_fast,  # Log power of slow interval changes against breathing-paced changes, because the breathing part driven by the vagus nerve fades with age faster than the slow part.
        "beat_height_variation": height_var,  # Log of the 10 to 90 percent range of detrended beat heights relative to the usual height, because breathing and reflex control change pulse size and ECG amplitude differently with age.
        "foot_to_top_time": rise,  # Seconds from the foot of the main wave to its highest point, because in stiff arteries the reflected wave moves the pressure top later into systole.
        "notch_time": notch_time,  # Time of the sharpest upward bend after the main wave corrected for heart rate, which marks the end of ejection in pressure and the T wave edge in ECG, and both intervals change with age.
        "notch_level": notch_level,  # Height of that bend between the foot and top of the main wave, because the dicrotic notch position depends on arterial stiffness and wave reflection.
        "cycle_mean_position": fill,  # Position of the cycle mean between its lowest and highest point, which is the form factor of the pressure pulse and in ECG shows the balance of R and S waves that shifts as the heart axis turns with age.
        "pre_beat_bump_time": pre_time,  # Seconds from the bump before the beat to the steepest point, which in ECG is the P wave lead time that grows as conduction slows with age.
    }
    return {name: float(value) if np.isfinite(value) else 0.0 for name, value in out.items()}


def _breath_swing(times, rr, usual):
    # Log size of the fast (breathing-paced) part of the beat intervals, after a slow trend is removed.
    if len(rr) < 8 or times[-1] - times[0] < 10.0:
        return -4.0
    grid = np.arange(times[0], times[-1], 0.25)
    y = np.interp(grid, times, rr / usual)
    fast = y - ndimage.gaussian_filter1d(y, 6.0)
    return float(np.log(1.4826 * np.median(np.abs(fast - np.median(fast))) + 0.002))


def _foot_levels(x, fs, beats):
    # Signal level just before every beat.
    offsets = np.arange(-20, -11) * 0.005
    good = beats[beats + offsets[0] >= 0]
    grid = good[:, None] + offsets[None, :]
    levels = np.interp(grid.ravel(), np.arange(len(x)) / fs, x).reshape(grid.shape)
    return good, np.mean(levels, axis=1)


def round_3(signal, fs):
    x = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    breath, foot_var, steep, balance = -4.0, -2.0, 10.0, 0.0
    late_peak, fall_time, bump, bulge = 0.0, 0.3, 0.0, 0.0

    beats = np.array([])
    if len(x) > 4 * fs and np.std(x) > 1e-9:
        x = x - np.median(x)
        beats = _find_beats(x, fs)

    if len(beats) >= 5:
        rr = np.diff(beats)
        usual = float(np.clip(np.median(rr), 0.35, 2.2))
        ok = (rr > 0.35) & (rr < 2.2) & (np.abs(rr - usual) < 0.35 * usual)
        middle = 0.5 * (beats[1:] + beats[:-1])
        breath = _breath_swing(middle[ok], rr[ok], usual)

        t, wave, _, heights = _long_beat(x, fs, beats, usual)
        typical = float(np.median(heights)) if len(heights) else 0.0
        when, feet = _foot_levels(x, fs, beats)
        if typical > 1e-9 and len(feet) >= 5:
            line = np.polyfit(when - when[0], feet, 1)
            rest = feet - np.polyval(line, when - when[0])
            low, high = np.percentile(rest, [10, 90])
            foot_var = float(np.log((high - low) / typical + 0.005))

        if wave is not None:
            root = float(np.sqrt(usual))

            # Sharpness and direction of the main deflection.
            slope = np.gradient(wave, 0.005)
            core = (t >= -0.061) & (t <= 0.061)
            steep = float(np.max(np.abs(slope[core])))
            near = wave[(t >= -0.081) & (t <= 0.081)]
            span = float(np.max(near) - np.min(near))
            if span > 1e-9:
                balance = float((np.max(near) + np.min(near)) / span)

            # Largest signed deflection after the main wave.
            stop = float(np.clip(0.65 * usual, 0.30, 0.50))
            part = wave[(t >= 0.179) & (t <= stop)]
            late_peak = float(np.clip(part[int(np.argmax(np.abs(part)))], -5, 5))

            # Steepest fall after the main wave.
            smooth_slope = sps.savgol_filter(wave, 11, 2, deriv=1)
            stop = float(np.clip(usual - 0.15, 0.25, 0.50))
            places = np.where((t >= 0.159) & (t <= stop))[0]
            fall_time = float(t[places[np.argmin(smooth_slope[places])]] / root)

            # Bump above a straight line just before the beat.
            seg = wave[(t >= -0.281) & (t <= -0.069)]
            bump = float(np.clip(np.max(seg - np.linspace(seg[0], seg[-1], len(seg))), 0, 5))

            # Bulge or sag between the top and the end of systole.
            places = np.where((t >= -0.021) & (t <= 0.221))[0]
            top_at = int(places[np.argmax(wave[places])])
            end_at = int(np.argmin(np.abs(t - max(0.34 * root, t[top_at] + 0.08))))
            seg = wave[top_at:end_at + 1]
            if len(seg) >= 5:
                bulge = float(np.mean(seg - np.linspace(seg[0], seg[-1], len(seg))))

    out = {
        "breathing_interval_swing": breath,  # Log size of the fast changes of the beat interval after removing the slow trend, because breathing moves the heart rate much less in older people.
        "foot_level_variation": foot_var,  # Log of the 10 to 90 percent range of the level just before each beat relative to beat height, because slow and breathing-paced pressure swings compare differently with the pulse height as arteries and reflexes age.
        "main_slope_sharpness": steep,  # Steepest slope of the average beat in beat heights per second, which reflects the speed of the pressure upstroke and of the QRS complex, and both can change with age.
        "up_down_balance": balance,  # Balance of the upward and downward parts of the main deflection from -1 to 1, because the electrical heart axis turns left with age and changes the R to S ratio.
        "late_peak_level": late_peak,  # Largest signed deflection after the main wave relative to beat height, which is the T wave size in ECG that shrinks with age and the late systolic level in pressure.
        "steepest_fall_time": fall_time,  # Time of the steepest fall after the main wave corrected for heart rate, which follows the QT interval in ECG and the ejection time in pressure, and both tend to lengthen with age.
        "pre_beat_bump_size": bump,  # Height of the bump just before the beat relative to beat height, which is the P wave size in ECG and the curvature of late pressure decay, and both depend on the ageing heart and arteries.
        "systolic_bulge": bulge,  # Mean height of the wave above a straight line from its top to the end of systole, because reflected waves in stiff arteries fill this part while young pulses sag.
    }
    return {name: float(value) if np.isfinite(value) else 0.0 for name, value in out.items()}
