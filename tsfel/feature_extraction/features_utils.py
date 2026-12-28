from functools import lru_cache

import numpy as np
import pywt
import scipy


def set_domain(key, value):
    def decorate_func(func):
        setattr(func, key, value)
        return func

    return decorate_func


def compute_time(signal, fs):
    """Creates the signal correspondent time array.

    Parameters
    ----------
    signal: nd-array
        Input from which the time is computed.
    fs: int
        Sampling Frequency

    Returns
    -------
    time : float list
        Signal time
    """

    return np.arange(0, len(signal)) / fs


def safe_eval_string(list_string):
    """Safely evaluate a string containing a Python literal list of floats or
    integers. This method is safer and faster on runtime than
    `ast.eval_literal`.

    Parameters
    ----------
    list_string : str
        A string representation of a list literal.

    Returns
    ----------
    parsed_list
        A list containing integers or floats.
    """
    list_elements = list_string.strip("[] \n").split(",")
    parsed_list = [float(x) if "." in x else int(x) for x in list_elements if x.strip()]

    return parsed_list


def calc_fft(signal, fs):
    """This functions computes the fft of a signal.

    Parameters
    ----------
    signal : nd-array
        The input signal from which fft is computed
    fs : float
        Sampling frequency

    Returns
    -------
    f: nd-array
        Frequency values (xx axis)
    fmag: nd-array
        Amplitude of the frequency values (yy axis)
    """

    fmag = np.abs(np.fft.rfft(signal))
    # FFT round-off grows with the signal length, up to about 0.3 * N * eps of
    # the peak. Bins below N * eps of the peak are round-off, not signal content.
    # Without this, features of clean signals (e.g. a pure tone) depend on
    # round-off and change between FFT implementations.
    round_off = len(signal) * np.finfo(fmag.dtype).eps * fmag.max(initial=0)
    fmag[fmag < round_off] = 0
    f = np.fft.rfftfreq(len(signal), d=1 / fs)

    return f.copy(), fmag.copy()


def filterbank(signal, fs, pre_emphasis=0.97, nfft=512, nfilt=40):
    """Computes the MEL-spaced filterbank.

    It provides the information about the power in each frequency band.

    Implementation details and description on:
    https://www.kaggle.com/ilyamich/mfcc-implementation-and-tutorial
    https://haythamfayek.com/2016/04/21/speech-processing-for-machine-learning.html#fnref:1

    Parameters
    ----------
    signal : nd-array
        Input from which filterbank is computed
    fs : float
        Sampling frequency
    pre_emphasis : float
        Pre-emphasis coefficient for pre-emphasis filter application
    nfft : int
        Number of points of fft. Longer signals use their own length
    nfilt : int
        Number of filters

    Returns
    -------
    nd-array
        MEL-spaced filterbank
    """

    # Signal is already a window from the original signal, so no frame is needed.
    # According to the references it is needed the application of a window function such as
    # hann window. However if the signal windows don't have overlap, we will lose information,
    # as the application of a hann window will overshadow the windows signal edges.

    # A shorter FFT would leave out the end of the signal
    nfft = max(nfft, len(signal))

    # pre-emphasis filter to amplify the high frequencies

    emphasized_signal = np.append(
        np.array(signal)[0],
        np.array(signal[1:]) - pre_emphasis * np.array(signal[:-1]),
    )

    # Fourier transform and Power spectrum
    mag_frames = np.absolute(
        np.fft.rfft(emphasized_signal, nfft),
    )  # Magnitude of the FFT

    pow_frames = (1.0 / nfft) * (mag_frames**2)  # Power Spectrum

    filter_banks = np.dot(pow_frames, _mel_filters(fs, nfft, nfilt).T)
    filter_banks = np.where(
        filter_banks == 0,
        np.finfo(float).eps,
        filter_banks,
    )  # Numerical Stability
    filter_banks = 20 * np.log10(filter_banks)  # dB

    return filter_banks


@lru_cache(maxsize=32)
def _mel_filters(fs, nfft, nfilt):
    """Triangular MEL-spaced filters used by :func:`filterbank`.

    They depend only on the parameters, not on the signal, so they are built
    once per set of parameters. The returned array is read-only.

    Parameters
    ----------
    fs : float
        Sampling frequency
    nfft : int
        Number of points of fft
    nfilt : int
        Number of filters

    Returns
    -------
    nd-array
        Area-normalized filters, with shape (nfilt, nfft // 2 + 1)
    """
    low_freq_mel = 0
    high_freq_mel = 2595 * np.log10(1 + (fs / 2) / 700)  # Convert Hz to Mel
    mel_points = np.linspace(
        low_freq_mel,
        high_freq_mel,
        nfilt + 2,
    )  # Equally spaced in Mel scale
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)  # Convert Mel to Hz
    filter_bin = np.floor((nfft + 1) * hz_points / fs)

    fbank = np.zeros((nfilt, int(np.floor(nfft / 2 + 1))))
    for m in np.arange(1, nfilt + 1):
        f_m_minus = int(filter_bin[m - 1])  # left
        f_m = int(filter_bin[m])  # center
        f_m_plus = int(filter_bin[m + 1])  # right

        for k in np.arange(f_m_minus, f_m):
            fbank[m - 1, k] = (k - filter_bin[m - 1]) / (filter_bin[m] - filter_bin[m - 1])
        for k in np.arange(f_m, f_m_plus):
            fbank[m - 1, k] = (filter_bin[m + 1] - k) / (filter_bin[m + 1] - filter_bin[m])

    # Area Normalization
    # If we don't normalize the noise will increase with frequency because of the filter width.
    enorm = 2.0 / (hz_points[2 : nfilt + 2] - hz_points[:nfilt])
    fbank *= enorm[:, np.newaxis]
    fbank.flags.writeable = False

    return fbank


def autocorr_norm(signal):
    """Computes the autocorrelation.

    Implementation details and description in:
    https://ccrma.stanford.edu/~orchi/Documents/speaker_recognition_report.pdf

    Parameters
    ----------
    signal : nd-array
        Input from linear prediction coefficients are computed

    Returns
    -------
    nd-array
        Autocorrelation result
    """

    variance = np.var(signal)
    signal = np.copy(signal - signal.mean())
    r = scipy.signal.correlate(signal, signal)[-len(signal) :]

    if (signal == 0).all():
        return np.zeros(len(signal))

    acf = r / variance / len(signal)

    return acf


def _next_regular(target):
    """Smallest 5-smooth number (2**a * 3**b * 5**c) greater than or equal to ``target``."""
    if target <= 6:
        return target

    best = 2 ** (target - 1).bit_length()
    p5 = 1
    while p5 < target:
        p35 = p5
        while p35 < target:
            # Smallest power of 2 that brings p35 to at least target
            quotient = -(-target // p35)
            best = min(best, 2 ** (quotient - 1).bit_length() * p35)
            p35 *= 3
        best = min(best, p35)
        p5 *= 5
    return min(best, p5)


def calc_adjusted_acf(signal, nlags, fft=False):
    """Computes the adjusted autocorrelation function (ACF) of the signal.

    Matches ``statsmodels.tsa.stattools.acf(signal, adjusted=True, fft=fft, nlags=nlags)``:
    the autocovariance at lag k is divided by ``n - k``, and the ACF is the
    autocovariance divided by the variance. With ``fft``, the autocovariance is
    computed with an FFT of 5-smooth length, as in statsmodels.

    Parameters
    ----------
    signal : nd-array
        Input signal
    nlags : int
        Number of lags to return
    fft : bool
        Whether to compute the autocovariance with an FFT (faster for long signals)

    Returns
    -------
    nd-array
        ACF for lags 0 to ``nlags``
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    zero_mean = signal - signal.mean()
    divisor = n - np.arange(n)

    if fft:
        nfft = _next_regular(2 * n + 1)
        spectrum = np.fft.fft(zero_mean, n=nfft)
        acov = (np.fft.ifft(spectrum * np.conjugate(spectrum))[:n] / divisor).real
    else:
        acov = np.correlate(zero_mean, zero_mean, "full")[n - 1 :] / divisor

    return acov[: nlags + 1] / acov[0]


def create_symmetric_matrix(acf, order=11):
    """Computes a symmetric matrix.

    Implementation details and description in:
    https://ccrma.stanford.edu/~orchi/Documents/speaker_recognition_report.pdf

    Parameters
    ----------
    acf : nd-array
        Input from which a symmetric matrix is computed
    order : int
        Order

    Returns
    -------
    nd-array
        Symmetric Matrix
    """

    smatrix = np.empty((order, order))
    xx = np.arange(order)
    j = np.tile(xx, order)
    i = np.repeat(xx, order)
    smatrix[i, j] = acf[np.abs(i - j)]

    return smatrix


def lpc(signal, n_coeff=12):
    """Computes the linear prediction coefficients.

    Implementation details and description in:
    https://ccrma.stanford.edu/~orchi/Documents/speaker_recognition_report.pdf

    Parameters
    ----------
    signal : nd-array
        Input from linear prediction coefficients are computed
    n_coeff : int
        Number of coefficients

    Returns
    -------
    nd-array
        Linear prediction coefficients
    """

    if signal.ndim > 1:
        raise ValueError("Only 1 dimensional arrays are valid")
    if n_coeff > signal.size:
        raise ValueError("Input signal must have a length >= n_coeff")

    # Calculate the order based on the number of coefficients
    order = n_coeff - 1

    # Calculate LPC with Yule-Walker
    acf = scipy.signal.correlate(signal, signal, "full")

    r = np.zeros(order + 1, "float32")
    # Assuring that works for all type of input lengths
    nx = np.min([order + 1, len(signal)])
    r[:nx] = acf[len(signal) - 1 : len(signal) + order]

    smatrix = create_symmetric_matrix(r[:-1], order)

    if np.sum(smatrix) == 0:
        return tuple(np.zeros(order + 1))

    lpc_coeffs = np.dot(np.linalg.inv(smatrix), -r[1:])

    return tuple(np.concatenate(([1.0], lpc_coeffs)))


def create_xx(features):
    """Computes the range of features amplitude for the probability density
    function calculus.

    Parameters
    ----------
    features : nd-array
        Input features

    Returns
    -------
    nd-array
        range of features amplitude
    """

    min_f, max_f = np.min(features), np.max(features)
    if min_f == max_f:
        max_f = min_f + 10

    return np.linspace(min_f, max_f, len(features))


def kde(features):
    """Computes the probability density function of the input signal using a
    Gaussian KDE (Kernel Density Estimate)

    Parameters
    ----------
    features : nd-array
        Input from which probability density function is computed

    Returns
    -------
    nd-array
        probability density values
    """
    features_ = np.copy(features)
    xx = create_xx(features_)

    if min(features_) == max(features_):
        noise = np.random.randn(len(features_)) * 0.0001
        features_ = np.copy(features_ + noise)

    kernel = scipy.stats.gaussian_kde(features_, bw_method="silverman")

    return np.array(kernel(xx) / np.sum(kernel(xx)))


def gaussian(features):
    """Computes the probability density function of the input signal using a
    Gaussian function.

    Parameters
    ----------
    features : nd-array
        Input from which probability density function is computed
    Returns
    -------
    nd-array
        probability density values
    """

    features_ = np.copy(features)

    xx = create_xx(features_)
    std_value = np.std(features_)
    mean_value = np.mean(features_)

    if std_value == 0:
        return 0.0
    pdf_gauss = scipy.stats.norm.pdf(xx, mean_value, std_value)

    return np.array(pdf_gauss / np.sum(pdf_gauss))


# The wavelet features all compute the same CWT of each window. The last few CWTs of
# signals up to this many samples are kept (about 1.3 MB each), so the CWT runs once per window.
_CWT_CACHE_MAX_SIZE = 2**14
_CWT_CACHE_ENTRIES = 16


class _SampledContinuousWavelet(pywt.ContinuousWavelet):
    """A ``pywt.ContinuousWavelet`` that samples its wavelet function only once.

    ``pywt.cwt`` samples the wavelet function twice per call (to integrate it
    and to find its central frequency), which costs more than the transform
    itself on short signals. The samples depend only on the wavelet and the
    precision, so they are kept and reused. They are read-only.
    """

    def wavefun(self, level=8, length=None):
        samples = self.__dict__.setdefault("_samples", {})
        if (level, length) not in samples:
            arrays = super().wavefun(level=level, length=length)
            for array in arrays:
                array.flags.writeable = False
            samples[(level, length)] = arrays
        return samples[(level, length)]


@lru_cache(maxsize=64)
def _continuous_wavelet(name):
    """The continuous wavelet with this name, or the name itself if it is not one,
    so that ``pywt.cwt`` reports the error as usual."""
    try:
        return _SampledContinuousWavelet(name)
    except ValueError:
        return name


@lru_cache(maxsize=_CWT_CACHE_ENTRIES)
def _cached_cwt(signal_bytes, dtype, fs, wavelet, widths):
    signal = np.frombuffer(signal_bytes, dtype=dtype)
    coefficients, frequencies = pywt.cwt(signal, np.array(widths), _continuous_wavelet(wavelet), sampling_period=1 / fs)
    # Shared by every caller, so they must not be changed in place
    coefficients.flags.writeable = False
    frequencies.flags.writeable = False
    return coefficients, frequencies


def continuous_wavelet_transform(signal, fs, wavelet="mexh", widths=np.arange(1, 10)):
    """Computes CWT (continuous wavelet transform) of the signal.

    Results for short 1D signals are cached, because the wavelet features
    request the same transform one after the other. The cached arrays are
    read-only. Continuous wavelets given by name are sampled only once.

    Parameters
    ----------
    signal : nd-array
        Input from which CWT is computed
    wavelet : string
        Wavelet to use, defaults to "mexh" which represents the mexican hat wavelet (Ricker wavelet)
    widths :  nd-array
        Widths to use for transformation
        Default: np.arange(1,10)

    Returns
    -------
    nd-array
        The result of the CWT along the time axis
        matrix with size (len(widths),len(signal))
    """
    signal = np.asarray(signal)
    widths = np.asarray(widths)

    if (
        signal.ndim == 1
        and signal.size <= _CWT_CACHE_MAX_SIZE
        and signal.dtype.kind in "biuf"
        and isinstance(wavelet, str)
        and np.ndim(fs) == 0
        and widths.ndim == 1
    ):
        return _cached_cwt(
            np.ascontiguousarray(signal).tobytes(),
            signal.dtype.str,
            float(fs),
            wavelet,
            tuple(widths.tolist()),
        )

    if isinstance(wavelet, str):
        wavelet = _continuous_wavelet(wavelet)

    coefficients, frequencies = pywt.cwt(signal, widths, wavelet, sampling_period=1 / fs)

    return coefficients, frequencies


def calc_standardized_moment(signal, order):
    """Computes the biased standardized moment of order 3 (skewness) or 4 (kurtosis).

    Gives the same result as ``scipy.stats.skew`` and ``scipy.stats.kurtosis``
    (with ``fisher=False``) with their default arguments, using the same
    operations, but without their per-call overhead, which dominates for the
    short windows TSFEL usually works on. As in SciPy, the result is NaN when
    the signal is (numerically) constant.

    Parameters
    ----------
    signal : nd-array
        Input signal
    order : int
        3 for skewness or 4 for kurtosis

    Returns
    -------
    float
        Standardized moment
    """
    signal = np.asarray(signal, dtype=float)
    mean = np.mean(signal)
    zero_mean = signal - mean
    squared = zero_mean**2
    m2 = np.mean(squared)
    if order == 3:
        m_order = np.mean(squared * zero_mean)
    elif order == 4:
        m_order = np.mean(squared**2)
    else:
        raise ValueError("order must be 3 or 4.")

    # Same threshold as SciPy for a signal that is constant up to rounding errors
    eps = np.finfo(m2.dtype).resolution * 10
    if m2 <= (eps * mean) ** 2:
        return np.float64(np.nan)

    return m_order / m2 ** (order / 2)


def calc_ecdf(signal):
    """Computes the ECDF of the signal.

    Parameters
    ----------
    signal : nd-array
        Input from which ECDF is computed
    Returns
    -------
    nd-array
      Sorted signal and computed ECDF.
    """
    return np.sort(signal), np.arange(1, len(signal) + 1) / len(signal)


def coarse_graining(signal, scale):
    """Applies a coarse-graining process to a time series: for a given scale factor, it splits
    the signal into non-overlapping windows and averages the data points.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.
    scale : int
        Scale factor, determines the length of the non-overlapping windows.

    Returns
    -------
    coarsegrained_signal : np.ndarray
        Coarse-grained signal.
    """

    n = len(signal)
    windows = n // scale
    usable_n = windows * scale

    windowed_signal = np.reshape(signal[0:usable_n], (windows, scale))
    coarsegrained_signal = np.nanmean(windowed_signal, axis=1)

    return coarsegrained_signal


def get_templates(signal, m=3):
    """Helper function for the sample entropy calculation. Divides a signal
    into templates vectors of length m.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.
    m : int
        Embedding dimension that defines the length of the template vectors, defaults to 3.

    Returns
    -------
    np.ndarray
        Array of template vectors.
    """
    return np.lib.stride_tricks.sliding_window_view(np.asarray(signal), m).copy()


# Below this many samples, comparing all pairs of templates directly is faster than building KD-trees
_SAMPLE_ENTROPY_BRUTE_FORCE_MAX_SIZE = 300


def _sample_entropy_brute_force(signal, m, tolerance):
    """Sample entropy computed by comparing all pairs of templates at once.

    Gives the same counts as the KD-tree version: two templates match when
    their Chebyshev distance is at most ``tolerance``. Uses O(len(signal)**2)
    memory, so it is only used for short signals.
    """
    signal = np.asarray(signal, dtype=float)
    n_templates = len(signal) - m
    if n_templates < 2:
        return np.nan

    close = np.abs(signal[:, None] - signal[None, :]) <= tolerance
    # Templates i and j of length m match when samples i + k and j + k are close for every k < m
    matches_b = close[:n_templates, :n_templates].copy()
    for k in range(1, m):
        matches_b &= close[k : n_templates + k, k : n_templates + k]
    matches_a = matches_b & close[m : n_templates + m, m : n_templates + m]

    # Matching pairs of distinct templates; the diagonal (each template with itself) always matches
    count_b = np.count_nonzero(matches_b) - n_templates
    count_a = np.count_nonzero(matches_a) - n_templates

    if count_b > 0 and count_a > 0:
        return -np.log(count_a / count_b)
    return np.nan


# Up to this many samples, sorting the templates by their first value beats building KD-trees
_SAMPLE_ENTROPY_SORTED_MAX_SIZE = 1200


def _sample_entropy_sorted(signal, m, tolerance, chunk=2**20):
    """Sample entropy computed by sorting the templates by their first value.

    Only pairs of templates whose first values are within ``tolerance`` can
    match, and after sorting these are the pairs up to a searchsorted bound.
    Each candidate pair is then checked exactly, so the counts are the same
    as those of the other versions. Candidates are processed ``chunk`` pairs
    at a time to bound the memory use.
    """
    x = np.asarray(signal, dtype=float)
    n_templates = len(x) - m
    if n_templates < 2:
        return np.nan

    order = np.argsort(x[:n_templates], kind="stable")
    sorted_first = x[:n_templates][order]
    # The bound has slack for rounding; the exact test below removes the extra candidates
    upper = np.searchsorted(sorted_first, sorted_first + tolerance * (1 + 1e-9) + 1e-300, side="right")
    counts = np.maximum(upper - np.arange(n_templates) - 1, 0)
    ends = np.cumsum(counts)
    # With many ties (such as a mostly constant signal), most pairs are candidates and comparing all is faster
    if ends[-1] > n_templates**2 / 10 and len(x) <= _SAMPLE_ENTROPY_SORTED_MAX_SIZE:
        return _sample_entropy_brute_force(x, m, tolerance)

    count_b = count_a = 0
    start = 0
    while start < n_templates:
        base = ends[start - 1] if start else 0
        stop = max(int(np.searchsorted(ends, base + chunk, side="right")), start + 1)
        c = counts[start:stop]
        p = np.repeat(np.arange(start, stop), c)
        q = p + 1 + np.arange(p.size) - np.repeat(np.cumsum(c) - c, c)
        i, j = order[p], order[q]
        ok = np.abs(x[i] - x[j]) <= tolerance
        for k in range(1, m):
            ok &= np.abs(x[i + k] - x[j + k]) <= tolerance
        count_b += np.count_nonzero(ok)
        count_a += np.count_nonzero(ok & (np.abs(x[i + m] - x[j + m]) <= tolerance))
        start = stop

    # Each pair is counted once here and twice in the other versions, which does not change the ratio
    if count_b > 0 and count_a > 0:
        return -np.log(count_a / count_b)
    return np.nan


def sample_entropy(signal, m, tolerance):
    """Computes the sample entropy of a signal.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.
    m : int
        Embedding dimension that defines the length of the template vectors, defaults to 3.
    tolerance : float
        Tolerance value, defaults to 0.2 times the standard deviation of the input signal.

    Returns
    -------
    float
        Sample Entropy of a signal.
    """
    if len(signal) <= _SAMPLE_ENTROPY_BRUTE_FORCE_MAX_SIZE:
        return _sample_entropy_brute_force(signal, m, tolerance)
    if len(signal) <= _SAMPLE_ENTROPY_SORTED_MAX_SIZE:
        return _sample_entropy_sorted(signal, m, tolerance)

    # Imported here, as scikit-learn takes about 0.5 s to import and is only needed for this
    from sklearn.neighbors import KDTree

    templates_B = get_templates(signal, m)
    templates_B = templates_B[:-1]
    kdtree_B = KDTree(templates_B, metric="chebyshev")
    count_B = kdtree_B.query_radius(templates_B, tolerance, count_only=True).astype(
        np.float64,
    )
    proportion_B = np.mean((count_B - 1) / (templates_B.shape[0] - 1))

    templates_A = get_templates(signal, m + 1)
    kdtree_A = KDTree(templates_A, metric="chebyshev")
    count_A = kdtree_A.query_radius(templates_A, tolerance, count_only=True).astype(
        np.float64,
    )
    proportion_A = np.mean((count_A - 1) / (templates_A.shape[0] - 1))

    if proportion_B > 0 and proportion_A > 0:
        return -np.log(proportion_A / proportion_B)
    return np.nan


def calc_rms(signal, window):
    """Windowed Root Mean Square (RMS) with linear detrending.

    All windows are detrended at once with the closed-form least-squares line,
    which matches fitting each window with ``np.polyfit(..., 1)``.

    Parameters
    ----------
    signal: nd-array
        Signal
    window: int
        Length of the window in which RMS will be calculated

    Returns
    -------
    rms : nd-array
        RMS data in each window with length len(signal)//window
    """
    num_windows = len(signal) // window
    windowed_signal = np.reshape(np.asarray(signal, dtype=float)[: num_windows * window], (num_windows, window))

    t = np.arange(window) - (window - 1) / 2
    centered = windowed_signal - np.mean(windowed_signal, axis=1, keepdims=True)
    t_norm = np.dot(t, t)
    slope = centered @ t / t_norm if t_norm > 0 else np.zeros(num_windows)
    detrended = centered - slope[:, None] * t

    return np.sqrt(np.mean(detrended**2, axis=1))


def compute_rs(signal, lag):
    """Computes the average rescaled range for a window of length lag.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.
    lag : int
        Window length.

    Returns
    -------
    float
        Average R/S.
    """
    n = len(signal)

    windowed_signal = np.reshape(signal[: n - n % lag], (-1, lag))
    mean_windows = np.mean(windowed_signal, axis=1)
    accumulated_windowed_signal = np.cumsum(
        windowed_signal - np.reshape(mean_windows, (-1, 1)),
        axis=1,
    )

    r = np.max(accumulated_windowed_signal, axis=1) - np.min(
        accumulated_windowed_signal,
        axis=1,
    )
    s = np.std(windowed_signal, axis=1)

    rs = np.divide(r, s)

    return np.mean(rs)


def calc_lengths_higuchi(signal):
    """Computes the lengths for different subdivisions, using the Higuchi's
    method.

    For each delay ``k``, the absolute increments ``|x[j + k] - x[j]|`` are
    computed once and summed per starting offset ``m`` (the increments with
    ``j % k == m - 1``), which avoids looping over every sample in Python.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.

    Returns
    -------
    k_values : nd-array
        Subdivisions (delays) used
    lk : nd-array
        Length of curve for different subdivisions
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    k_values = np.arange(1, n // 10)
    lk = np.empty(len(k_values))

    for idx, k in enumerate(k_values):
        increments = np.abs(signal[k:] - signal[:-k])
        # Pad to a multiple of k, so that column m - 1 holds the increments of offset m
        n_rows = -(-len(increments) // k)
        padded = np.zeros(n_rows * k)
        padded[: len(increments)] = increments
        sum_length = padded.reshape(n_rows, k).sum(axis=0)

        m = np.arange(1, k + 1)
        lmk = sum_length * (n - 1) / (((n - m) // k) * k**2)
        lk[idx] = np.sum(lmk) / k

    return k_values, lk


def calc_lempel_ziv_complexity(sequence):
    """Manual implementation of the Lempel-Ziv complexity.

    It is defined as the number of different substrings encountered as
    the stream is viewed from beginning to the end.

    Reference:
    https://github.com/Naereen/Lempel-Ziv_Complexity/blob/master/src/lempel_ziv_complexity.py

    Parameters
    ----------
    sequence : string
        Binarised signal, as a string of characters

    Returns
    -------
        LZ index
    """

    sub_strings = set()

    ind = 0
    inc = 1
    while True:
        if ind + inc > len(sequence):
            break
        sub_str = sequence[ind : ind + inc]
        if sub_str in sub_strings:
            inc += 1
        else:
            sub_strings.add(sub_str)
            ind += inc
            inc = 1

    return len(sub_strings) / len(sequence)


def find_plateau(y, threshold=0.1, consecutive_points=5):
    """Finds a plateau (if it exists).

    Parameters
    ----------
    y : np.ndarray
        Array of y-axis values.
    threshold : float
        Slope threshold to consider as a plateau (default is 0.1).
    consecutive_points: int
        Number of consecutive points with a small derivative to consider as a plateau (default is 5).

    Returns
    -------
        Index of the beginning of the plateau if it is found, length of y otherwise.
    """

    dy = np.diff(y)

    for i in np.arange(len(dy) - consecutive_points + 1):
        if np.all(np.abs(dy[i : i + consecutive_points]) < threshold):
            plateau_value = np.mean(y[i : i + consecutive_points])
            if plateau_value > np.mean(y):
                return i

    # No plateau found
    return len(y)


def frequency_labels(frequencies, decimals=2):
    """Labels frequencies with the fewest decimals (at least ``decimals``) that keep them distinct.

    Parameters
    ----------
    frequencies : array_like
        Frequencies in Hz.
    decimals : int
        Minimum number of decimals (default is 2).

    Returns
    -------
    np.ndarray
        Frequencies as strings, one per frequency.
    """

    frequencies = np.asarray(frequencies, dtype=float)
    for d in range(decimals, 16):  # np.finfo(float).precision + 1 = 16
        rounded = np.round(frequencies, d)
        if len(set(rounded.tolist())) == rounded.size:
            return rounded.astype(str)
    return frequencies.astype(str)  # only reached if a frequency repeats


def _standardise(X):
    """Subtract the mean of each window and divide by its standard deviation. A constant window becomes zeros."""
    Z = X - np.mean(X, axis=-1, keepdims=True)
    Z[np.max(X, axis=-1) == np.min(X, axis=-1)] = 0
    deviation = np.std(Z, axis=-1, keepdims=True)
    return np.divide(Z, deviation, out=np.zeros_like(Z), where=deviation > 0)


# The features of the shape domain, for standardised windows in the rows of Z. The single-window functions
# and the batched ones both use these.


def _segments(Z, n_segments):
    """Split windows into segments whose lengths differ by one sample at most."""
    n = Z.shape[-1]
    if not isinstance(n_segments, (int, np.integer)) or n_segments < 1:
        raise TypeError(f"n_segments must be a positive integer. Got {n_segments!r}.")
    if n < n_segments:
        raise ValueError(f"{n_segments} segments need at least {n_segments} samples.")
    edges = np.round(np.linspace(0, n, n_segments + 1)).astype(int)
    return [Z[..., start:end] for start, end in zip(edges[:-1], edges[1:], strict=True)]


def _segment_mean(Z, n_segments):
    return np.stack([segment.mean(axis=-1) for segment in _segments(Z, n_segments)], axis=-1)


def _segment_deviation(Z, n_segments):
    return np.stack([segment.std(axis=-1) for segment in _segments(Z, n_segments)], axis=-1)


def _fourier_shape(Z, n_harmonics):
    n = Z.shape[-1]
    if not isinstance(n_harmonics, (int, np.integer)) or n_harmonics < 1:
        raise TypeError(f"n_harmonics must be a positive integer. Got {n_harmonics!r}.")
    if n < 2 * n_harmonics:
        raise ValueError(f"{n_harmonics} harmonics need at least {2 * n_harmonics} samples.")
    harmonics = np.fft.rfft(Z, axis=-1)[..., 1 : n_harmonics + 1] * 2 / n
    return np.concatenate([harmonics.real, -harmonics.imag], axis=-1)


def _energy_position(Z, percentile):
    energy = np.cumsum(Z**2, axis=-1)
    total = energy[..., -1:]
    return np.stack([np.argmax(energy >= p * total, axis=-1) for p in percentile], axis=-1) / Z.shape[-1]
