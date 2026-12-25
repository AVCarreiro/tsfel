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
