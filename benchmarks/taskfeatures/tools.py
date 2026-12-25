"""Signal processing shared by the feature files of the experiment. All of it works on one channel."""

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt, welch

TINY = 1e-12


def band(signal, fs, low, high):
    """Band-pass filter without delay. With low = 0 it is a low-pass filter."""
    high = min(high, 0.49 * fs)
    sos = (
        butter(2, high, "low", fs=fs, output="sos") if low == 0 else butter(2, (low, high), "band", fs=fs, output="sos")
    )
    return sosfiltfilt(sos, signal)


def envelope(signal, fs, low, high):
    return np.abs(hilbert(band(signal, fs, low, high)))


def smooth(signal, width):
    width = max(1, int(width))
    return np.convolve(np.pad(signal, (width // 2, width - 1 - width // 2), "edge"), np.ones(width) / width, "valid")


def spectrum(signal, fs, seconds):
    return welch(signal - signal.mean(), fs, nperseg=min(len(signal), int(seconds * fs)))


def power(frequency, density, low, high):
    return density[(frequency >= low) & (frequency < high)].sum() + TINY


def share(frequency, density, low, high, total_low, total_high):
    return power(frequency, density, low, high) / power(frequency, density, total_low, total_high)


def peak_frequency(frequency, density, low, high):
    inside = (frequency >= low) & (frequency <= high)
    return frequency[inside][density[inside].argmax()]


def sharpness(frequency, density, low, high):
    """The highest value of the spectrum in a band, compared with the average there."""
    inside = density[(frequency >= low) & (frequency <= high)]
    return inside.max() / (inside.mean() + TINY)


def entropy(values):
    p = np.asarray(values, float)
    p = p[p > 0] / (p.sum() + TINY)
    return -(p * np.log(p)).sum() / np.log(max(2, len(values)))


def variation(values):
    """Standard deviation over mean."""
    return np.std(values) / (abs(np.mean(values)) + TINY) if len(values) > 1 else 0.0


def runs(mask):
    """Start and end of every stretch in which the mask is true."""
    edges = np.diff(np.concatenate([[0], np.asarray(mask, int), [0]]))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def longest(mask):
    start, end = runs(mask)
    return (end - start).max() if len(start) else 0


def similarity(signal, low, high):
    """The highest autocorrelation between two delays in samples, and its delay."""
    x = signal - signal.mean()
    full = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * len(x))) ** 2)[: len(x)]
    full = full / (full[0] + TINY) * len(x) / np.arange(len(x), 0, -1)
    low, high = max(1, int(low)), min(len(x) - 2, int(high))
    best = low + full[low : high + 1].argmax()
    return full[best], best


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + TINY)


def order_entropy(signal, step):
    """How evenly the six orders of three samples `step` apart are used."""
    a, b, c = signal[: -2 * step], signal[step:-step], signal[2 * step :]
    return entropy(np.bincount((a < b) * 4 + (b < c) * 2 + (a < c), minlength=8))


def heart_beats(signal, fs):
    """Positions of the R peaks of an ECG."""
    steep = smooth(np.gradient(band(signal, fs, 5, 20)) ** 2, 0.12 * fs)
    peaks, _ = find_peaks(steep, distance=int(0.25 * fs), height=0.25 * np.quantile(steep, 0.98))
    strong = np.abs(band(signal, fs, 1, 40))
    reach = int(0.08 * fs)
    beats = [max(0, p - reach) + strong[max(0, p - reach) : p + reach + 1].argmax() for p in peaks]
    return np.unique(beats)


def cut_beats(signal, beats, before, after):
    kept = [b for b in beats if b >= before and b + after <= len(signal)]
    return np.array([signal[b - before : b + after] for b in kept]) if kept else np.zeros((1, before + after))
