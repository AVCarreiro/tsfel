import numpy as np
import pandas as pd

from tsfel.feature_extraction.calc_features import time_series_features_extractor
from tsfel.utils.signal_processing import _as_pandas, signal_window_splitter, window_step

__all__ = ["StreamingExtractor"]


class StreamingExtractor:
    """Extract features from a signal that arrives in pieces, such as the data of a wearable.

    The features are the ones that :func:`tsfel.time_series_features_extractor` gives for the whole signal,
    whatever the size of the pieces. Only the samples that later windows need stay in memory.

    Parameters
    ----------
    config : dict
        A dictionary containing the settings for feature extraction.
    window_size : int
        The number of samples per window.
    fs : float or None, default=None
        Sampling frequency of the signal. None means the one in the configuration.
    overlap : float, default=0
        A value between 0 and 1 that defines the percentage of overlap between consecutive windows.
    step : int or None, default=None
        The number of samples between the starts of consecutive windows, as an alternative to ``overlap``.
    channel_names : list of str or None, default=None
        Names of the channels. None means the columns of the first piece if it is a DataFrame, and otherwise
        the position of the channel.
    representations : str or sequence of str, default=("raw",)
        One or more of ``"raw"`` for the features of the signal, ``"diff"`` for the features of its differences, and
        ``"direction_free"`` for the features of signals that do not depend on the angle at which a motion sensor is
        worn. The last one needs ``triads``, see :ref:`direction_free`.
    triads : dict or None, default=None
        The three channels of each motion sensor, for the ``"direction_free"`` representation, such as
        ``{"acc": ["acc_x", "acc_y", "acc_z"]}``. The first sensor must be an accelerometer whose signal includes gravity.
    stable_names : bool, default=False
        Whether to name the spectrogram and wavelet features by position instead of by frequency.

    Examples
    --------
    >>> import numpy as np
    >>> import tsfel
    >>> config = tsfel.get_features_by_domain("statistical")
    >>> stream = tsfel.StreamingExtractor(config, window_size=100, fs=50, step=50)
    >>> signal = np.arange(240.0)
    >>> for start in range(0, 240, 80):
    ...     features = stream.update(signal[start : start + 80])
    ...     for position, row in features.iterrows():
    ...         print(position, row["0_Mean"])
    0 49.5
    50 99.5
    100 149.5
    """

    def __init__(
        self,
        config,
        window_size,
        *,
        fs=None,
        overlap=0,
        step=None,
        channel_names=None,
        representations=("raw",),
        triads=None,
        stable_names=False,
    ):
        if isinstance(window_size, bool) or not isinstance(window_size, (int, np.integer)) or window_size < 1:
            raise ValueError(f"window_size must be a positive integer. Got {window_size!r}.")
        self.config = config
        self.window_size = int(window_size)
        self.fs = fs
        self.step = window_step(self.window_size, overlap, step)
        if self.step < 1:
            raise ValueError("The overlap leaves no samples between windows. Choose a lower one.")
        self.channel_names = channel_names
        self.representations = representations
        self.triads = triads
        self.stable_names = stable_names
        self.reset()

    def reset(self):
        """Forget the samples received so far, to start with a new signal."""
        self._buffer = None  # the samples from the start of the next window
        self._start = 0  # the position of the next window in the signal
        self._skip = 0  # samples to leave out before the next window, if step is larger than the window
        self._names = None if self.channel_names is None else list(self.channel_names)
        self._columns = None

    def update(self, samples):
        """Add samples and extract the features of the windows that they complete.

        Parameters
        ----------
        samples : array-like, pd.DataFrame, pd.Series, polars.DataFrame or pyarrow.Table
            The new samples, of shape (samples,) for one channel, or (samples, channels). One sample of
            several channels has shape (1, channels).

        Returns
        -------
        pd.DataFrame
            One row per completed window, which may be none. The index is the position of the first sample of
            the window, counted from the first sample received.
        """
        samples = _as_pandas(samples)
        names = list(samples.columns) if isinstance(samples, pd.DataFrame) else None
        samples = np.asarray(samples, dtype=float)
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2:
            raise ValueError("Pass samples of shape (samples,) or (samples, channels).")
        if self._names is None:
            self._names = names or list(range(samples.shape[1]))
        if samples.shape[1] != len(self._names):
            raise ValueError(f"The samples have {samples.shape[1]} channels instead of {len(self._names)}.")
        if names is not None and self.channel_names is None and names != self._names:
            raise ValueError(f"The samples have channels {names} instead of {self._names}.")

        skipped = min(self._skip, len(samples))
        self._skip -= skipped
        samples = samples[skipped:]
        # A copy, because the caller may reuse the memory of the samples for the next ones
        buffer = samples.copy() if self._buffer is None else np.concatenate([self._buffer, samples])
        windows = signal_window_splitter(buffer, self.window_size, step=self.step)
        if not windows:
            self._buffer = buffer
            return pd.DataFrame(columns=self._columns, index=pd.RangeIndex(0, name="start"), dtype=float)

        features = time_series_features_extractor(
            self.config,
            windows,
            fs=self.fs,
            header_names=self._names,
            representations=self.representations,
            triads=self.triads,
            stable_names=self.stable_names,
            n_jobs=None,
            verbose=0,
        )
        used = len(windows) * self.step
        features.index = pd.RangeIndex(self._start, self._start + used, self.step, name="start")
        self._start += used
        self._skip = max(0, used - len(buffer))
        self._buffer = buffer[used:].copy()
        self._columns = features.columns
        return features
