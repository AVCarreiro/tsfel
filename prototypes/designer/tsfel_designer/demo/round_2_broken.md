```python
import numpy as np


def _echo(signal, fs):
    """The time and height of the echo after the top of the median beat, or None."""
    beat = _median_beat(signal, fs)
    if beat is None:
        return None
    start = int(0.15 * fs) + int(0.16 * fs)
    late = beat[start : start + int(0.22 * fs)]
    # The echo is where the late part stands out most from a straight line
    line = np.linspace(late[0], late[-1], len(late))
    place = np.argmax(late - line)
    return 0.16 + place / fs, late[place], (late - line)[len(late)]


def round_2(signal, fs):
    found = _echo(signal, fs)
    if found is None:
        return {"echo_time": 0.0, "echo_height": 0.0, "echo_size": 0.0}
    time, height, size = found
    return {
        "echo_time": time,  # When the echo arrives after the top, earlier in stiff arteries.
        "echo_height": height,  # How high the wave is at the echo.
        "echo_size": size,  # How clearly the echo stands out, which tells how far its time can be trusted.
    }
```
