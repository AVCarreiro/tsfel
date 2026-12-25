"""Examples of the signals for the model, as text and as a picture. Only used with share="signals"."""

import base64
import io

import numpy as np


def _numbers(values):
    return " ".join(f"{value:.3g}" for value in values)


def text(X, chosen, labels, names, fs, points=80):
    """The chosen windows as numbers: the whole window in few points, and a stretch of the original samples."""
    lines = []
    for i, label in zip(chosen, labels, strict=True):
        lines.append(f"\n{label}")
        for j, name in enumerate(names):
            signal = X[i, :, j]
            lines.append(
                f"{name}: lowest {signal.min():.3g}, median {np.median(signal):.3g}, highest {signal.max():.3g}"
            )
            if len(signal) > points:
                means = [part.mean() for part in np.array_split(signal, points)]
                start = (len(signal) - points // 2) // 2
                lines.append(f"  whole window as {points} averages: {_numbers(means)}")
                lines.append(
                    f"  original samples from {start / fs:.3g} s: {_numbers(signal[start : start + points // 2])}"
                )
            else:
                lines.append(f"  all samples: {_numbers(signal)}")
    return "\n".join(lines)


def picture(X, chosen, labels, names, fs):
    """A PNG with a row for each window, with the whole window on the left and its middle on the right."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    time = np.arange(X.shape[1]) / fs
    middle = slice(None)
    if X.shape[1] > 600:
        start = X.shape[1] // 2 - 150
        middle = slice(start, start + 300)
    figure = Figure(figsize=(13, 1.7 * len(chosen)), dpi=80, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(chosen), 2, squeeze=False, width_ratios=[2, 1])
    for row, i, label in zip(axes, chosen, labels, strict=True):
        for axis, part in zip(row, (slice(None), middle), strict=True):
            for j, name in enumerate(names):
                signal = X[i, :, j]
                scale = np.ptp(signal) or 1
                # Channels stand below each other, each on its own scale
                axis.plot(time[part], (signal[part] - signal.min()) / scale - 1.1 * j, linewidth=0.8, label=str(name))
            axis.set_yticks([])
        row[0].set_title(label, fontsize=9, loc="left")
    axes[0, 1].legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("seconds")
    file = io.BytesIO()
    figure.savefig(file, format="png")
    return file.getvalue()


def as_content(message, image):
    """The content of a message in the common format of chat models."""
    if image is None:
        return message
    url = "data:image/png;base64," + base64.b64encode(image).decode()
    return [{"type": "text", "text": message}, {"type": "image_url", "image_url": {"url": url}}]
