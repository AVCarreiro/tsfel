```python
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


def _median_beat(signal, fs):
    """The median beat between 0 and 1, from 0.15 s before the top to 0.5 s after it, or None."""
    clean = sosfiltfilt(butter(2, [0.6, 12], "bandpass", fs=fs, output="sos"), signal)
    tops, _ = find_peaks(clean, height=np.quantile(clean, 0.8), distance=int(0.45 * fs))
    before, after = int(0.15 * fs), int(0.5 * fs)
    beats = [clean[top - before : top + after] for top in tops if top >= before and top + after <= len(clean)]
    if len(beats) < 3 or np.ptp(clean) < 1e-9:
        return None
    beat = np.median(beats, axis=0)
    return (beat - beat.min()) / (np.ptp(beat) + 1e-12)


def round_1(signal, fs):
    names = ["level_200", "level_300", "width_half", "late_area"]
    beat = _median_beat(signal, fs)
    if beat is None:
        return dict.fromkeys(names, 0.0)
    top = int(0.15 * fs)
    return {
        "level_200": beat[
            top + int(0.2 * fs)
        ],  # The height 0.2 s after the top, higher when the echo comes back early.
        "level_300": beat[top + int(0.3 * fs)],  # The height 0.3 s after the top, higher when the echo comes back late.
        "width_half": np.mean(
            beat > 0.5
        ),  # How long the wave stays above half its height, longer when the echo joins it.
        "late_area": beat[top + int(0.2 * fs) :].mean(),  # How much of the wave comes late.
    }
```
