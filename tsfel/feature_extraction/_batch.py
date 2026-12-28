"""Batched feature extraction: each feature computed for many windows at once.

``time_series_features_extractor`` spends most of its time on Python and NumPy
call overhead when it runs every feature on every window separately. For
windows of equal length, the functions here compute a feature for all windows
in one set of array operations along the last axis. They follow the
single-window functions in ``features.py`` step by step, so results match
them up to floating-point rounding.

Each batched function takes a 2D array ``X`` (one window per row), a
:class:`_BatchContext` that shares intermediate results (spectra, wavelet
transforms) between features, and the feature's parameters. It returns
``(values, fallback)``: ``values`` has one row per window, and ``fallback`` is
``None`` or a boolean mask of windows whose value must be computed with the
single-window function instead (for cases that are rare and awkward to
vectorize, such as ties at a threshold).
"""

from functools import lru_cache

import numpy as np
import pywt
import scipy

from tsfel.constants import FEATURES_MIN_SIZE
from tsfel.feature_extraction.features_utils import (
    _SAMPLE_ENTROPY_BRUTE_FORCE_MAX_SIZE,
    _energy_position,
    _fourier_shape,
    _mel_filters,
    _next_regular,
    _segment_deviation,
    _segment_mean,
    _standardise,
    safe_eval_string,
    sample_entropy,
)


class _NotBatched(Exception):
    """Raised when a feature cannot be batched with the given parameters."""


class _BatchContext:
    """Intermediate results shared by the features of one set of windows."""

    def __init__(self, X):
        self.X = X
        self._cache = {}

    def get(self, key, compute):
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def fft(self, fs, demean=False):
        """Batched equivalent of ``calc_fft`` (optionally of the demeaned windows)."""

        def compute():
            X = self.X - np.mean(self.X, axis=1, keepdims=True) if demean else self.X
            n = X.shape[1]
            fmag = np.abs(np.fft.rfft(X, axis=1))
            round_off = n * np.finfo(fmag.dtype).eps * fmag.max(axis=1, initial=0, keepdims=True)
            fmag[fmag < round_off] = 0
            f = np.fft.rfftfreq(n, d=1 / fs)
            return f, fmag

        return self.get(("fft", fs, demean), compute)

    def sorted(self):
        return self.get(("sorted",), lambda: np.sort(self.X, axis=1))

    def diff(self):
        return self.get(("diff",), lambda: np.diff(self.X, axis=1))

    def std(self):
        return self.get(("std",), lambda: np.std(self.X, axis=1))

    def standardised(self):
        return self.get(("standardised",), lambda: _standardise(self.X))

    def welch(self, fs):
        """Batched ``scipy.signal.welch`` of each window divided by its standard deviation."""

        def compute():
            std = self.std()
            scaled = np.where(std[:, None] == 0, self.X, self.X / np.where(std == 0, 1, std)[:, None])
            return scipy.signal.welch(scaled, fs, nperseg=self.X.shape[1], axis=-1)

        return self.get(("welch", fs), compute)

    def cwt(self, fs, wavelet, max_width):
        def compute():
            from tsfel.feature_extraction.features_utils import _continuous_wavelet

            widths = np.arange(1, int(max_width))
            w = _continuous_wavelet(wavelet) if isinstance(wavelet, str) else wavelet
            if isinstance(w, pywt.ContinuousWavelet) and not w.complex_cwt:
                coeffs = _batched_cwt(self.X, widths, w, wavelet_name=wavelet if isinstance(wavelet, str) else None)
                if coeffs is not None:
                    return coeffs
            coeffs, _ = pywt.cwt(self.X, widths, w, sampling_period=1 / fs, axis=-1)
            return coeffs  # (scales, windows, samples)

        return self.get(("cwt", fs, wavelet, int(max_width)), compute)

    def cwt_moments(self, fs, wavelet, max_width):
        """Mean and variance of the wavelet coefficients, the same values as ``np.mean`` and ``np.var`` give."""

        def compute():
            coeffs = self.cwt(fs, wavelet, max_width)
            mean = np.mean(coeffs, axis=2)
            deviation = np.abs(coeffs - mean[..., None])  # the coefficients of some wavelets are complex
            np.multiply(deviation, deviation, out=deviation)
            return mean, np.sum(deviation, axis=2) / coeffs.shape[2]

        return self.get(("cwt moments", fs, wavelet, int(max_width)), compute)

    def higuchi_lengths(self):
        """Batched ``calc_lengths_higuchi``."""

        def compute():
            nw, n = self.X.shape
            k_values = np.arange(1, n // 10)
            lk = np.empty((nw, len(k_values)))
            for idx, k in enumerate(k_values):
                n_rows = -(-(n - k) // k)
                padded = np.zeros((nw, n_rows * k))
                padded[:, : n - k] = np.abs(self.X[:, k:] - self.X[:, :-k])
                sum_length = padded.reshape(nw, n_rows, k).sum(axis=1)
                m = np.arange(1, k + 1)
                lmk = sum_length * (n - 1) / (((n - m) // k) * k**2)
                lk[:, idx] = np.sum(lmk, axis=1) / k
            return k_values, lk

        return self.get(("higuchi",), compute)


def _cwt_kernels(wavelet, scales, precision):
    """The scaled wavelets that ``pywt.cwt`` convolves with, reversed as in pywt."""
    int_psi, x = pywt.integrate_wavelet(wavelet, precision=precision)
    int_psi = np.asarray(int_psi, dtype=float)
    x = np.asarray(x, dtype=float)
    kernels = []
    for scale in scales:
        step = x[1] - x[0]
        j = np.arange(scale * (x[-1] - x[0]) + 1) / (scale * step)
        j = j.astype(int)
        if j[-1] >= int_psi.size:
            j = np.extract(j < int_psi.size, j)
        kernels.append(int_psi[j][::-1])
    return kernels


# Up to this many samples per window, a matrix product is faster than FFT convolutions
_CWT_MATRIX_MAX_SIZE = 512


# Each matrix takes up to 9 * 512 * 512 * 8 bytes (19 MB); usually one window length is used at a time
@lru_cache(maxsize=2)
def _cwt_matrices(wavelet_name, scales, n, precision):
    """Matrices ``M`` such that ``X @ M[i]`` gives the coefficients of scale ``scales[i]``, or None.

    pywt convolves with the scaled wavelet, takes the difference of consecutive
    values, multiplies by ``-sqrt(scale)`` and keeps the central ``n`` values.
    All of these steps are linear, so they are one ``n`` x ``n`` matrix per
    scale. Its column ``t`` holds the differences of the kernel, shifted by ``t``.
    """
    from tsfel.feature_extraction.features_utils import _continuous_wavelet

    kernels = _cwt_kernels(_continuous_wavelet(wavelet_name), scales, precision)
    matrices = np.empty((len(scales), n, n))
    for i, (scale, kernel) in enumerate(zip(scales, kernels, strict=True)):
        length = len(kernel)
        excess = (length - 2) / 2.0  # the full convolution, after the difference, has n + length - 2 values
        if excess < 0:
            return None
        start = int(np.floor(excess)) + 1
        # Coefficient t is sum_j X[j] * h[t - j + start], with h the differences of the zero-padded kernel
        h = -np.sqrt(scale) * np.diff(np.concatenate(([0.0], kernel, [0.0])))
        # diagonal[u + n - 1] = h[u + start], for the offsets u = t - j from -(n - 1) to n - 1
        diagonal = np.zeros(2 * n - 1)
        u = np.arange(max(-start, -(n - 1)), min(length - start, n - 1) + 1)
        diagonal[u + n - 1] = h[u + start]
        matrices[i] = np.lib.stride_tricks.sliding_window_view(diagonal, n)[::-1]
    matrices.flags.writeable = False
    return matrices


def _batched_cwt(X, scales, wavelet, precision=12, wavelet_name=None):
    """``pywt.cwt`` (method "conv") of every row of ``X``, with FFT convolutions or a matrix product.

    pywt convolves each row with each scaled wavelet separately. For short
    windows, all the steps for one scale form a matrix that multiplies all rows
    at once (see ``_cwt_matrices``). Otherwise the FFT of all rows is taken once
    and multiplied by the FFT of each scaled wavelet. Both give the same
    coefficients up to rounding. Returns None when a scale is too small for
    pywt, so that pywt reports it.
    """
    n = X.shape[1]
    if wavelet_name is not None and n <= _CWT_MATRIX_MAX_SIZE:
        matrices = _cwt_matrices(wavelet_name, tuple(int(s) for s in scales), n, precision)
        return None if matrices is None else X @ matrices

    kernels = _cwt_kernels(wavelet, scales, precision)
    nfft = scipy.fft.next_fast_len(n + max(len(k) for k in kernels) - 1, real=True)
    X_f = np.fft.rfft(X, nfft, axis=1)
    out = np.empty((len(scales), X.shape[0], n))
    for i, (scale, kernel) in enumerate(zip(scales, kernels, strict=True)):
        conv = np.fft.irfft(X_f * np.fft.rfft(kernel, nfft), nfft, axis=1)[:, : n + len(kernel) - 1]
        coef = -np.sqrt(scale) * np.diff(conv, axis=-1)
        d = (coef.shape[-1] - n) / 2.0
        if d > 0:
            coef = coef[:, int(np.floor(d)) : -int(np.ceil(d))]
        elif d < 0:
            return None
        out[i] = coef
    return out


def _percentiles(percentile):
    if percentile is None:
        percentile = [0.2, 0.8]
    if isinstance(percentile, str):
        percentile = safe_eval_string(percentile)
    if isinstance(percentile, (float, int)):
        percentile = [percentile]
    return list(percentile)


def _first_true(mask):
    """Index of the first True per row and whether there is one."""
    return np.argmax(mask, axis=1), mask.any(axis=1)


# ############################################ STATISTICAL ######################################################## #


def _abs_energy(X, ctx):
    return np.sum(np.abs(X) ** 2, axis=1), None


def _average_power(X, ctx, fs):
    time = np.arange(0, X.shape[1]) / fs
    return np.sum(X**2, axis=1) / (time[-1] - time[0]), None


def _ecdf(X, ctx, d=10):
    n = X.shape[1]
    y = np.arange(1, n + 1) / n
    if n > d:
        y = y[:d]
    return np.tile(y, (X.shape[0], 1)), None


def _ecdf_percentile_common(X, ctx, percentile, count):
    percentile = _percentiles(percentile)
    n = X.shape[1]
    y = np.arange(1, n + 1) / n
    flat = np.ptp(X, axis=1) == 0
    columns = []
    for p in percentile:
        k = np.count_nonzero(y <= p)
        if k == 0:
            # The single-window function raises here
            raise _NotBatched
        columns.append(np.full(X.shape[0], k, dtype=float) if count else ctx.sorted()[:, k - 1])
    values = np.column_stack(columns)
    values[flat] = X[flat, :1]
    return (values if len(percentile) > 1 else values[:, 0]), None


def _ecdf_percentile(X, ctx, percentile=None):
    return _ecdf_percentile_common(X, ctx, percentile, count=False)


def _ecdf_percentile_count(X, ctx, percentile=None):
    return _ecdf_percentile_common(X, ctx, percentile, count=True)


def _entropy(X, ctx, prob="standard"):
    if prob != "standard":
        raise _NotBatched
    n_windows, n = X.shape
    resolution = 1e-10 * np.max(np.abs(X), axis=1, initial=0)
    positive = resolution > 0
    rounded = X.copy()
    rounded[positive] = np.round(X[positive] / resolution[positive, None])
    S = np.sort(rounded, axis=1)
    # Start of each run of equal values, row by row
    starts = np.ones_like(S, dtype=bool)
    starts[:, 1:] = S[:, 1:] != S[:, :-1]
    flat_starts = np.flatnonzero(starts)
    run_ends = np.append(flat_starts[1:], S.size)
    counts = run_ends - flat_starts
    p = counts / n
    terms = p * np.log2(p)
    runs_per_row = np.count_nonzero(starts, axis=1)
    row_first_run = np.concatenate(([0], np.cumsum(runs_per_row)[:-1]))
    total = np.add.reduceat(terms, row_first_run)
    log_n = np.log2(n)
    if log_n == 1:
        return np.zeros(n_windows), None
    values = -total / log_n
    values[total / log_n == 0] = 0.0
    return values, None


def _hist_mode(X, ctx, nbins=10):
    if not isinstance(nbins, (int, np.integer)) or nbins < 1:
        raise _NotBatched
    first = X.min(axis=1)
    last = X.max(axis=1)
    same = first == last
    first = np.where(same, first - 0.5, first)
    last = np.where(same, last + 0.5, last)
    edges = np.linspace(first, last, nbins + 1, endpoint=True, axis=1)
    f_indices = (X - first[:, None]) / (last - first)[:, None] * nbins
    indices = f_indices.astype(np.intp)
    indices[indices == nbins] -= 1
    rows = np.arange(X.shape[0])[:, None]
    decrement = X < edges[rows, indices]
    indices[decrement] -= 1
    increment = (X >= edges[rows, indices + 1]) & (indices != nbins - 1)
    indices[increment] += 1
    counts = np.zeros((X.shape[0], nbins), dtype=np.intp)
    np.add.at(counts, (np.broadcast_to(rows, indices.shape), indices), 1)
    idx = np.argmax(counts, axis=1)
    r = np.arange(X.shape[0])
    return (edges[r, idx] + edges[r, idx + 1]) / 2.0, None


def _interq_range(X, ctx):
    return np.percentile(X, 75, axis=1) - np.percentile(X, 25, axis=1), None


def _standardized_moment(X, order):
    mean = np.mean(X, axis=1, keepdims=True)
    zero_mean = X - mean
    squared = zero_mean**2
    m2 = np.mean(squared, axis=1)
    m_order = np.mean(squared * zero_mean, axis=1) if order == 3 else np.mean(squared**2, axis=1)
    eps = np.finfo(m2.dtype).resolution * 10
    with np.errstate(all="ignore"):
        values = m_order / m2 ** (order / 2)
    values[m2 <= (eps * mean[:, 0]) ** 2] = np.nan
    return values


def _kurtosis(X, ctx):
    return _standardized_moment(X, 4) - 3, None


def _skewness(X, ctx):
    return _standardized_moment(X, 3), None


def _calc_max(X, ctx):
    return np.max(X, axis=1), None


def _calc_min(X, ctx):
    return np.min(X, axis=1), None


def _calc_mean(X, ctx):
    return np.mean(X, axis=1), None


def _calc_median(X, ctx):
    return np.median(X, axis=1), None


def _mean_abs_deviation(X, ctx):
    return np.mean(np.abs(X - np.mean(X, axis=1, keepdims=True)), axis=1), None


def _median_abs_deviation(X, ctx):
    return np.median(np.abs(X - np.median(X, axis=1, keepdims=True)), axis=1), None


def _pk_pk_distance(X, ctx):
    return np.abs(np.max(X, axis=1) - np.min(X, axis=1)), None


def _rms(X, ctx):
    return np.sqrt(np.sum(X**2, axis=1) / X.shape[1]), None


def _calc_std(X, ctx):
    return ctx.std(), None


def _calc_var(X, ctx):
    return np.var(X, axis=1), None


# ############################################ TEMPORAL ########################################################### #


def _auc(X, ctx, fs):
    return scipy.integrate.trapezoid(np.abs(X), dx=1.0 / fs, axis=1), None


def _autocorr(X, ctx):
    threshold = 0.36787944117144233
    n_windows, n = X.shape
    nlags = int(n / 3)
    constant = np.all(X == X[:, :1], axis=1)
    if nlags < 1:
        raise _NotBatched
    zero_mean = X - np.mean(X, axis=1, keepdims=True)
    if n > 450:
        nfft = _next_regular(2 * n + 1)
        spectrum = np.fft.fft(zero_mean, n=nfft, axis=1)
        acov = np.fft.ifft(spectrum * np.conjugate(spectrum), axis=1)[:, : nlags + 1].real
    else:
        acov = np.empty((n_windows, nlags + 1))
        for lag in range(nlags + 1):
            acov[:, lag] = np.einsum("ij,ij->i", zero_mean[:, lag:], zero_mean[:, : n - lag])
    acov /= n - np.arange(nlags + 1)
    with np.errstate(all="ignore"):
        acf = acov[:, 1:] / acov[:, :1]
    below = acf < threshold
    first, found = _first_true(below)
    values = np.where(found, first + 1, np.nan).astype(float)
    values[constant] = 1
    # A value within rounding of the threshold could be on either side of it in the
    # single-window computation, and windows without a crossing return None there
    near = np.any(np.abs(acf - threshold) < 1e-9, axis=1)
    fallback = (~found | near) & ~constant
    return values, fallback


def _calc_centroid(X, ctx, fs):
    time = np.arange(0, X.shape[1]) / fs
    energy = X**2
    t_energy = energy @ time
    energy_sum = np.sum(energy, axis=1)
    zero = (energy_sum == 0) | (t_energy == 0)
    with np.errstate(all="ignore"):
        values = t_energy / energy_sum
    values[zero] = 0
    return values, None


def _turning(X, ctx, positive):
    d = ctx.diff()
    left, right = d[:, :-1], d[:, 1:]
    if positive:
        mask = (right < 0) & (left > 0)
    else:
        mask = (left < 0) & (right > 0)
    return np.count_nonzero(mask, axis=1).astype(float), None


def _negative_turning(X, ctx):
    return _turning(X, ctx, positive=False)


def _positive_turning(X, ctx):
    return _turning(X, ctx, positive=True)


def _mean_abs_diff(X, ctx):
    return np.mean(np.abs(ctx.diff()), axis=1), None


def _mean_diff(X, ctx):
    return np.mean(ctx.diff(), axis=1), None


def _median_abs_diff(X, ctx):
    return np.median(np.abs(ctx.diff()), axis=1), None


def _median_diff(X, ctx):
    return np.median(ctx.diff(), axis=1), None


def _distance(X, ctx):
    return np.sum(np.sqrt(1 + ctx.diff() ** 2), axis=1), None


def _sum_abs_diff(X, ctx):
    return np.sum(np.abs(ctx.diff()), axis=1), None


def _zero_cross(X, ctx):
    return np.count_nonzero(np.diff(np.sign(X), axis=1), axis=1).astype(float), None


def _slope(X, ctx):
    n = X.shape[1]
    t = np.linspace(0, n - 1, n)
    return np.polyfit(t, X.T, 1)[0], None


def _neighbourhood_peaks(X, ctx, n=10):
    size = X.shape[1] - 2 * n
    if n < 1 or size <= 0:
        raise _NotBatched
    sub = X[:, n : n + size]
    peaks = np.ones(sub.shape, dtype=bool)
    for i in range(1, n + 1):
        peaks &= sub > X[:, n - i : n - i + size]
        peaks &= sub > X[:, n + i : n + i + size]
    return np.count_nonzero(peaks, axis=1).astype(float), None


# ############################################ SPECTRAL ########################################################### #


def _spectral_distance(X, ctx, fs):
    _, fmag = ctx.fft(fs)
    cum = np.cumsum(fmag, axis=1)
    points_y = np.linspace(0, cum[:, -1], cum.shape[1], axis=1)
    return np.sum(points_y - cum, axis=1), None


def _fundamental_frequency(X, ctx, fs):
    f, fmag = ctx.fft(fs, demean=True)
    height = np.max(fmag, axis=1, keepdims=True) * 0.3
    mid = fmag[:, 1:-1]
    # Strict local maxima at or above the height, as scipy.signal.find_peaks finds them
    peaks = (mid > fmag[:, :-2]) & (mid > fmag[:, 2:]) & (mid >= height)
    first, found = _first_true(peaks)
    values = np.where(found, f[first + 1], 0).astype(float)
    # Flat peaks (equal neighbours at or above the height) are left to find_peaks
    flat = np.any((np.diff(fmag, axis=1) == 0) & (fmag[:, 1:] >= height), axis=1)
    return values, flat


def _human_range_energy(X, ctx, fs):
    f, fmag = ctx.fft(fs)
    allenergy = np.sum(fmag**2, axis=1)
    lo, hi = np.argmin(np.abs(0.6 - f)), np.argmin(np.abs(2.5 - f))
    hr_energy = np.sum(fmag[:, lo:hi] ** 2, axis=1)
    with np.errstate(all="ignore"):
        values = hr_energy / allenergy
    values[allenergy == 0] = 0.0
    return values, None


def _lpcc(X, ctx, n_coeff=12):
    n_windows, n = X.shape
    if n_coeff > n or n_coeff < 2:
        raise _NotBatched
    order = n_coeff - 1
    nx = min(order + 1, n)
    # The first autocorrelation lags, as sums of products. scipy.signal.correlate computes them with a different
    # rounding, which almost never shows after the conversion to float32 below
    r = np.zeros((n_windows, order + 1), "float32")
    for k in range(nx):
        r[:, k] = np.einsum("ij,ij->i", X[:, k:], X[:, : n - k])
    # create_symmetric_matrix for every window: entry (i, j) is r[|i - j|]
    lags = np.abs(np.subtract.outer(np.arange(order), np.arange(order)))
    smatrices = r[:, :-1][:, lags].astype(float)
    singular = np.sum(smatrices, axis=(1, 2)) == 0
    smatrices[singular] = np.eye(order)
    lpc_coeffs = np.einsum("ijk,ik->ij", np.linalg.inv(smatrices), -r[:, 1:])
    coeffs = np.concatenate((np.ones((n_windows, 1)), lpc_coeffs), axis=1)
    zero = singular | (np.sum(coeffs, axis=1) == 0)
    with np.errstate(all="ignore"):
        powerspectrum = np.abs(np.fft.fft(coeffs, axis=1)) ** 2
        values = np.abs(np.fft.ifft(np.log(powerspectrum), axis=1))
    values[zero] = 0
    return values, None


def _mfcc(X, ctx, fs, pre_emphasis=0.97, nfft=512, nfilt=40, num_ceps=12, cep_lifter=22):
    nfft = max(nfft, X.shape[1])
    emphasized = np.concatenate((X[:, :1], X[:, 1:] - pre_emphasis * X[:, :-1]), axis=1)
    mag_frames = np.absolute(np.fft.rfft(emphasized, nfft, axis=1))
    pow_frames = (1.0 / nfft) * (mag_frames**2)
    filter_banks = pow_frames @ _mel_filters(fs, nfft, nfilt).T
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    filter_banks = 20 * np.log10(filter_banks)
    mel_coeff = scipy.fft.dct(filter_banks, type=2, axis=1, norm="ortho")[:, 1 : (num_ceps + 1)]
    mel_coeff -= np.mean(mel_coeff, axis=1, keepdims=True) + 1e-8
    n = np.arange(mel_coeff.shape[1])
    lift = 1 + (cep_lifter / 2) * np.sin(np.pi * n / cep_lifter)
    mel_coeff *= lift
    return mel_coeff, None


def _max_power_spectrum(X, ctx, fs):
    _, power = ctx.welch(fs)
    return np.max(power, axis=1), None


def _power_bandwidth(X, ctx, fs):
    freq, power = ctx.welch(fs)
    total = np.sum(power, axis=1)
    cum_power = np.cumsum(power, axis=1)
    cum_power_inv = np.cumsum(power[:, ::-1], axis=1)
    target = cum_power[:, -1:] * 0.95
    lower, _ = _first_true(cum_power >= target)
    upper, _ = _first_true(cum_power_inv >= target)
    f_lower = freq[lower]
    f_upper = freq[np.abs(upper - power.shape[1] + 1)]
    values = np.abs(f_upper - f_lower)
    values[total == 0] = 0.0
    near = np.any(np.abs(cum_power - target) <= 1e-12 * np.abs(target), axis=1) | np.any(
        np.abs(cum_power_inv - target) <= 1e-12 * np.abs(target), axis=1
    )
    return values, near & (total != 0)


def _cumulative_frequency(X, ctx, fs, fraction):
    f, fmag = ctx.fft(fs)
    cum = np.cumsum(fmag, axis=1)
    target = cum[:, -1:] * fraction
    above = cum > target
    first, found = _first_true(above)
    idx = np.where(found, first, np.argmax(cum, axis=1))
    near = np.any(np.abs(cum - target) <= 1e-12 * np.abs(target), axis=1)
    return f[idx], near


def _max_frequency(X, ctx, fs):
    return _cumulative_frequency(X, ctx, fs, 0.95)


def _median_frequency(X, ctx, fs):
    return _cumulative_frequency(X, ctx, fs, 0.5)


def _centroid_parts(ctx, fs):
    def compute():
        f, fmag = ctx.fft(fs)
        total = np.sum(fmag, axis=1)
        with np.errstate(all="ignore"):
            norm = fmag / total[:, None]
        centroid = norm @ f
        centroid[total == 0] = 0
        spread = np.einsum("ij,ij->i", (f[None, :] - centroid[:, None]) ** 2, norm) ** 0.5
        spread[total == 0] = 0
        return f, fmag, total, norm, centroid, spread

    return ctx.get(("centroid", fs), compute)


def _spectral_centroid(X, ctx, fs):
    return _centroid_parts(ctx, fs)[4], None


def _spectral_spread(X, ctx, fs):
    return _centroid_parts(ctx, fs)[5], None


def _spectral_moment(ctx, fs, power):
    f, fmag, total, norm, centroid, spread = _centroid_parts(ctx, fs)
    with np.errstate(all="ignore"):
        values = np.sum((f[None, :] - centroid[:, None]) ** power * norm, axis=1) / spread**power
    values[spread == 0] = 0
    return values, None


def _spectral_kurtosis(X, ctx, fs):
    return _spectral_moment(ctx, fs, 4)


def _spectral_skewness(X, ctx, fs):
    return _spectral_moment(ctx, fs, 3)


def _spectral_decrease(X, ctx, fs):
    _, fmag = ctx.fft(fs)
    band = fmag[:, 1:]
    k = np.arange(2, fmag.shape[1] + 1)
    soma_num = np.sum((band - fmag[:, :1]) / (k - 1), axis=1)
    band_sum = np.sum(band, axis=1)
    with np.errstate(all="ignore"):
        values = (1 / band_sum) * soma_num
    values[band_sum == 0] = 0
    return values, None


def _spectral_entropy(X, ctx, fs):
    _, fmag = ctx.fft(fs, demean=True)
    power = fmag**2
    total = power.sum(axis=1)
    with np.errstate(all="ignore"):
        prob = power / total[:, None]
        terms = np.where(prob != 0, prob * np.log2(np.where(prob != 0, prob, 1)), 0)
        size = np.count_nonzero(prob, axis=1)
        values = -terms.sum(axis=1) / np.log2(size)
    values[(total == 0) | (size == 1)] = 0.0
    return values, None


def _spectral_positive_turning(X, ctx, fs):
    _, fmag = ctx.fft(fs)
    d = np.diff(fmag, axis=1)
    return np.count_nonzero((d[:, 1:] < 0) & (d[:, :-1] > 0), axis=1).astype(float), None


def _spectral_roll(ctx, fs, fraction):
    f, fmag = ctx.fft(fs)
    cum = np.cumsum(fmag, axis=1)
    value = fraction * np.sum(fmag, axis=1, keepdims=True)
    first, found = _first_true(cum >= value)
    near = np.any(np.abs(cum - value) <= 1e-12 * np.abs(value), axis=1)
    # No crossing raises IndexError in the single-window function
    return f[first], near | ~found


def _spectral_roll_off(X, ctx, fs):
    return _spectral_roll(ctx, fs, 0.95)


def _spectral_roll_on(X, ctx, fs):
    return _spectral_roll(ctx, fs, 0.05)


def _spectral_slope(X, ctx, fs):
    f, fmag = ctx.fft(fs)
    sum_fmag = fmag.sum(axis=1)
    dot_ff = (f * f).sum()
    sum_f = f.sum()
    len_f = len(f)
    denom = len_f * dot_ff - sum_f**2
    if not denom:
        return np.zeros(X.shape[0]), None
    with np.errstate(all="ignore"):
        num = 1 / sum_fmag * (len_f * np.sum(f * fmag, axis=1) - sum_f * sum_fmag)
    values = num / denom
    values[sum_fmag == 0] = 0
    return values, None


def _spectral_variation(X, ctx, fs):
    _, fmag = ctx.fft(fs)
    sum1 = np.sum(fmag[:, :-1] * fmag[:, 1:], axis=1)
    sum2 = np.sum(fmag[:, 1:] ** 2, axis=1)
    sum3 = np.sum(fmag[:, :-1] ** 2, axis=1)
    with np.errstate(all="ignore"):
        values = 1 - sum1 / (sum2**0.5 * sum3**0.5)
    values[(sum2 == 0) | (sum3 == 0)] = 1
    return values, None


def _spectrogram_mean_coeff(X, ctx, fs, bins=32):
    if bins > X.shape[1] // 2 + 1:
        bins = X.shape[1] // 2 + 1
    _, _, Sxx = scipy.signal.spectrogram(X, fs, nperseg=bins * 2 - 2, axis=-1)
    return Sxx.mean(axis=-1), None


def _wavelet_entropy(X, ctx, fs, wavelet="mexh", max_width=10):
    coeffs = ctx.cwt(fs, wavelet, max_width)
    energy_scale = np.sum(np.abs(coeffs), axis=2)  # (scales, windows)
    t_energy = np.sum(energy_scale, axis=0)
    with np.errstate(all="ignore"):
        prob = energy_scale / t_energy
        values = -np.sum(prob * np.log(prob), axis=0)
    values[np.all(X == 0, axis=1)] = 0.0
    return values, None


def _wavelet_abs_mean(X, ctx, fs, wavelet="mexh", max_width=10):
    return np.abs(ctx.cwt_moments(fs, wavelet, max_width)[0]).T, None


def _wavelet_std(X, ctx, fs, wavelet="mexh", max_width=10):
    return np.sqrt(ctx.cwt_moments(fs, wavelet, max_width)[1]).T, None


def _wavelet_var(X, ctx, fs, wavelet="mexh", max_width=10):
    return ctx.cwt_moments(fs, wavelet, max_width)[1].T, None


def _wavelet_energy(X, ctx, fs, wavelet="mexh", max_width=10):
    coeffs = ctx.cwt(fs, wavelet, max_width)
    return np.sqrt(np.sum(coeffs**2, axis=2) / coeffs.shape[2]).T, None


# ############################################## SHAPE ############################################################# #


def _shape_feature(compute, **defaults):
    """Batch a feature of the standardised windows, which has the same code for one window."""

    def batched(X, ctx, **parameters):
        try:
            return compute(ctx.standardised(), **{**defaults, **parameters}), None
        except ValueError:  # too short, which the single-window function handles
            raise _NotBatched from None

    return batched


def _position_max(X, ctx):
    return np.argmax(X, axis=1) / X.shape[1], None


def _position_min(X, ctx):
    return np.argmin(X, axis=1) / X.shape[1], None


def _position_steepest(X, ctx):
    return np.argmax(np.abs(ctx.diff()), axis=1) / X.shape[1], None


def _batched_energy_position(X, ctx, percentile=(0.1, 0.25, 0.5, 0.75, 0.9)):
    if isinstance(percentile, str):
        percentile = safe_eval_string(percentile)
    return _energy_position(ctx.standardised(), percentile), None


# ############################################ FRACTAL ############################################################ #


def _fractal_sizes(n):
    """The window sizes of ``dfa`` and ``hurst_exponent``, in the same (set) order."""
    return np.array(list(set(np.linspace(4, n // 10, n // 2, dtype=int))))


def _check_fractal_size(X):
    # The single-window functions give a warning and NaN for short windows
    if X.shape[1] < FEATURES_MIN_SIZE:
        raise _NotBatched


def _line_fit(x, Y, mask=None):
    """Slope and intercept of the least-squares line through ``(x, Y[i])`` for each row, as ``np.polyfit(x, y, 1)``,
    using only the points where ``mask`` is True."""
    mask = np.ones(Y.shape, dtype=bool) if mask is None else mask
    count = np.sum(mask, axis=1)
    x_mean = np.sum(np.where(mask, x, 0), axis=1) / count
    y_mean = np.sum(np.where(mask, Y, 0), axis=1) / count
    dx = np.where(mask, x - x_mean[:, None], 0)
    slope = np.sum(dx * np.where(mask, Y - y_mean[:, None], 0), axis=1) / np.sum(dx**2, axis=1)
    return slope, y_mean - slope * x_mean


def _constant_rows(X):
    return np.ptp(X, axis=1) == 0


def _dfa(X, ctx):
    _check_fractal_size(X)
    nw, n = X.shape
    accumulated = np.cumsum(X - np.mean(X, axis=1, keepdims=True), axis=1)
    sizes = _fractal_sizes(n)
    fluct = np.empty((nw, len(sizes)))
    for idx, w in enumerate(sizes):
        # calc_rms of every window at once
        windowed = accumulated[:, : (n // w) * w].reshape(nw, n // w, w)
        t = np.arange(w) - (w - 1) / 2
        centered = windowed - np.mean(windowed, axis=2, keepdims=True)
        detrended = centered - (centered @ t / np.dot(t, t))[..., None] * t
        rms = np.sqrt(np.mean(detrended**2, axis=2))
        fluct[:, idx] = np.sqrt(np.mean(rms**2, axis=1))
    y = np.log(fluct)

    # find_plateau of every window at once
    n_starts = len(sizes) - 5
    i_plateau = np.full(nw, len(sizes))
    if n_starts > 0:
        windows_y = np.lib.stride_tricks.sliding_window_view(y, 5, axis=1)[:, :n_starts]
        flat = np.lib.stride_tricks.sliding_window_view(np.abs(np.diff(y, axis=1)) < 0.1, 5, axis=1).all(axis=2)
        found = flat & (np.mean(windows_y, axis=2) > np.mean(y, axis=1, keepdims=True))
        i_plateau = np.where(found.any(axis=1), np.argmax(found, axis=1), i_plateau)

    slope, _ = _line_fit(np.log(sizes), y, np.arange(len(sizes)) < i_plateau[:, None])
    fallback = _constant_rows(X) | (i_plateau < 2) | ~np.isfinite(y).all(axis=1)
    return slope, fallback


def _hurst_exponent(X, ctx):
    _check_fractal_size(X)
    nw, n = X.shape
    lags = _fractal_sizes(n)
    rs = np.empty((nw, len(lags)))
    for idx, lag in enumerate(lags):
        # compute_rs of every window at once
        windowed = X[:, : n - n % lag].reshape(nw, -1, lag)
        accumulated = np.cumsum(windowed - np.mean(windowed, axis=2, keepdims=True), axis=2)
        r = np.max(accumulated, axis=2) - np.min(accumulated, axis=2)
        rs[:, idx] = np.mean(np.divide(r, np.std(windowed, axis=2)), axis=1)
    finite = np.isfinite(rs)
    log_rs = np.log10(np.where(finite, rs, 1))
    slope, _ = _line_fit(np.log10(lags), log_rs, finite)
    slope[np.sum(finite, axis=1) < 2] = np.nan
    fallback = _constant_rows(X) | ~np.isfinite(log_rs).all(axis=1)
    return slope, fallback


def _higuchi_fit(X, ctx, log):
    _check_fractal_size(X)
    k_values, lk = ctx.higuchi_lengths()
    log_lk = log(lk)
    slope, intercept = _line_fit(log(1 / k_values), log_lk)
    return slope, intercept, ~np.isfinite(log_lk).all(axis=1)


def _higuchi_fractal_dimension(X, ctx):
    slope, _, fallback = _higuchi_fit(X, ctx, np.log)
    return slope, fallback


def _maximum_fractal_length(X, ctx):
    _, intercept, fallback = _higuchi_fit(X, ctx, np.log10)
    return intercept, fallback


def _petrosian_fractal_dimension(X, ctx):
    n = X.shape[1]
    num_sign_changes = np.sum(np.diff(np.sign(ctx.diff()), axis=1) != 0, axis=1)
    return np.log10(n) / (np.log10(n) + np.log10(n / (n + 0.4 * num_sign_changes))), None


def _batched_sample_entropy(C, m, tolerance):
    """``_sample_entropy_brute_force`` of every row of ``C``, with a tolerance per row."""
    nw, length = C.shape
    n_templates = length - m
    values = np.full(nw, np.nan)
    if n_templates < 2:
        return values
    rows = max(1, 2**22 // length**2)
    for start in range(0, nw, rows):
        part = slice(start, start + rows)
        close = np.abs(C[part, :, None] - C[part, None, :]) <= tolerance[part, None, None]
        matches_b = close[:, :n_templates, :n_templates].copy()
        for k in range(1, m):
            matches_b &= close[:, k : n_templates + k, k : n_templates + k]
        matches_a = matches_b & close[:, m : n_templates + m, m : n_templates + m]
        count_b = np.count_nonzero(matches_b, axis=(1, 2)) - n_templates
        count_a = np.count_nonzero(matches_a, axis=(1, 2)) - n_templates
        found = (count_b > 0) & (count_a > 0)
        values[part][found] = -np.log(count_a[found] / count_b[found])
    return values


def _mse(X, ctx, m=3, maxscale=None, tolerance=None):
    _check_fractal_size(X)
    nw, n = X.shape
    try:
        tolerance = 0.2 * ctx.std() if tolerance is None else np.full(nw, float(tolerance))
        maxscale = n // (10 + 3) if maxscale is None else int(maxscale)
        if m != int(m) or m < 1:
            raise ValueError
        m = int(m)
    except (TypeError, ValueError) as error:
        raise _NotBatched from error

    mse_values = np.empty((nw, maxscale))
    for scale in range(1, maxscale + 1):
        # coarse_graining of every window at once
        length = n // scale
        coarse = np.nanmean(X[:, : length * scale].reshape(nw, length, scale), axis=2)
        if length <= _SAMPLE_ENTROPY_BRUTE_FORCE_MAX_SIZE:
            mse_values[:, scale - 1] = _batched_sample_entropy(coarse, m, tolerance)
        else:
            mse_values[:, scale - 1] = [sample_entropy(c, m, t) for c, t in zip(coarse, tolerance, strict=True)]

    areas = np.empty(nw)
    for i, values in enumerate(mse_values):
        finite = values[np.isfinite(values)]
        areas[i] = scipy.integrate.trapezoid(finite) / len(finite)
    return areas, _constant_rows(X)


BATCHED_FEATURES = {
    "abs_energy": _abs_energy,
    "average_power": _average_power,
    "ecdf": _ecdf,
    "ecdf_percentile": _ecdf_percentile,
    "ecdf_percentile_count": _ecdf_percentile_count,
    "entropy": _entropy,
    "hist_mode": _hist_mode,
    "interq_range": _interq_range,
    "kurtosis": _kurtosis,
    "skewness": _skewness,
    "calc_max": _calc_max,
    "calc_min": _calc_min,
    "calc_mean": _calc_mean,
    "calc_median": _calc_median,
    "mean_abs_deviation": _mean_abs_deviation,
    "median_abs_deviation": _median_abs_deviation,
    "pk_pk_distance": _pk_pk_distance,
    "rms": _rms,
    "calc_std": _calc_std,
    "calc_var": _calc_var,
    "auc": _auc,
    "autocorr": _autocorr,
    "calc_centroid": _calc_centroid,
    "negative_turning": _negative_turning,
    "positive_turning": _positive_turning,
    "mean_abs_diff": _mean_abs_diff,
    "mean_diff": _mean_diff,
    "median_abs_diff": _median_abs_diff,
    "median_diff": _median_diff,
    "distance": _distance,
    "sum_abs_diff": _sum_abs_diff,
    "zero_cross": _zero_cross,
    "slope": _slope,
    "neighbourhood_peaks": _neighbourhood_peaks,
    "spectral_distance": _spectral_distance,
    "fundamental_frequency": _fundamental_frequency,
    "human_range_energy": _human_range_energy,
    "lpcc": _lpcc,
    "mfcc": _mfcc,
    "max_power_spectrum": _max_power_spectrum,
    "power_bandwidth": _power_bandwidth,
    "max_frequency": _max_frequency,
    "median_frequency": _median_frequency,
    "spectral_centroid": _spectral_centroid,
    "spectral_spread": _spectral_spread,
    "spectral_kurtosis": _spectral_kurtosis,
    "spectral_skewness": _spectral_skewness,
    "spectral_decrease": _spectral_decrease,
    "spectral_entropy": _spectral_entropy,
    "spectral_positive_turning": _spectral_positive_turning,
    "spectral_roll_off": _spectral_roll_off,
    "spectral_roll_on": _spectral_roll_on,
    "spectral_slope": _spectral_slope,
    "spectral_variation": _spectral_variation,
    "spectrogram_mean_coeff": _spectrogram_mean_coeff,
    "wavelet_entropy": _wavelet_entropy,
    "wavelet_abs_mean": _wavelet_abs_mean,
    "wavelet_std": _wavelet_std,
    "wavelet_var": _wavelet_var,
    "wavelet_energy": _wavelet_energy,
    "segment_mean": _shape_feature(_segment_mean, n_segments=10),
    "segment_deviation": _shape_feature(_segment_deviation, n_segments=10),
    "fourier_shape": _shape_feature(_fourier_shape, n_harmonics=10),
    "position_max": _position_max,
    "position_min": _position_min,
    "position_steepest": _position_steepest,
    "energy_position": _batched_energy_position,
    "dfa": _dfa,
    "hurst_exponent": _hurst_exponent,
    "higuchi_fractal_dimension": _higuchi_fractal_dimension,
    "maximum_fractal_length": _maximum_fractal_length,
    "petrosian_fractal_dimension": _petrosian_fractal_dimension,
    "mse": _mse,
}
