import glob
import importlib
import importlib.util
import multiprocessing as mp
import numbers
import os
import pathlib
import sys
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from tsfel.constants import FEATURES_MIN_SIZE
from tsfel.feature_extraction import features as tsfel_features
from tsfel.feature_extraction.features_utils import _SAMPLE_ENTROPY_SORTED_MAX_SIZE
from tsfel.utils.signal_processing import _as_pandas, merge_time_series, signal_window_splitter, window_step


def _in_notebook():
    """Whether TSFEL runs in a Jupyter notebook or Google Colab.

    Notebooks always import IPython, so if it isn't imported we can't be in one. Checking
    ``sys.modules`` avoids depending on IPython.

    Returns
    -------
    bool
        True in a Jupyter (``ZMQInteractiveShell``) or Colab (``Shell``) kernel
    """
    ipython = sys.modules.get("IPython")
    if ipython is None:
        return False
    return type(ipython.get_ipython()).__name__ in ("ZMQInteractiveShell", "Shell")


# What a built-in feature raises when the window is too short for it
_SHORT_WINDOW_ERRORS = (ValueError, IndexError, ZeroDivisionError, np.linalg.LinAlgError)

# Lengths tried to find out which values a feature returns when the window is too short for it
_LAYOUT_LENGTHS = (16, 64, 256, 1024)

# catch_warnings changes the filters of the whole process, so two threads must not nest it
_WARNING_FILTERS = threading.Lock()


class _EmptyTuple(tuple):
    """Tuple of NaN for a feature that was not computed.

    The extractor replaces a tuple that starts with NaN by zeros. This type marks the ones to keep.
    """


def _empty_result(func, parameters, n_samples):
    """The result of a feature with every value replaced by NaN.

    The number of values and their names come from running the feature on noise, of the same
    length as the window if the feature supports it, or else of the first length that it supports.

    Parameters
    ----------
    func : callable
        The feature function.
    parameters : dict
        The parameters of the feature.
    n_samples : int
        The length of the window.

    Returns
    -------
    float, _EmptyTuple, dict or None
        NaN in the shape of the feature's result, or None if the feature raises for every length.
    """
    for length in (n_samples, *(n for n in _LAYOUT_LENGTHS if n > n_samples)):
        try:
            with _WARNING_FILTERS, warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                result = func(np.random.default_rng(0).standard_normal(length), **parameters)
        except _SHORT_WINDOW_ERRORS:
            continue
        if isinstance(result, tuple):
            return _EmptyTuple([np.nan] * len(result))
        if isinstance(result, dict):
            return {"names": result["names"], "values": np.full(len(result["values"]), np.nan)}
        return np.nan
    return None


def _is_too_short(func, parameters, n_samples):
    """Whether a feature that raised cannot be computed for any window of this length."""
    if n_samples >= FEATURES_MIN_SIZE:
        return False
    try:
        with _WARNING_FILTERS, warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            func(np.random.default_rng(0).standard_normal(n_samples), **parameters)
    except _SHORT_WINDOW_ERRORS:
        return True
    return False


def _is_builtin(func):
    return getattr(func, "__module__", "").startswith("tsfel.")


def _evaluate_feature(func, signal, parameters, feat, skipped):
    """Compute a feature, or return NaN for a built-in feature that the window does not allow.

    That is the case for windows with missing or infinite values, for which most features would
    raise or return a misleading number, and for windows too short for the feature. Errors of
    personal features, and of windows that are long enough, are raised as usual.

    Parameters
    ----------
    func : callable
        The feature function.
    signal : np.ndarray
        One channel of a window.
    parameters : dict
        The parameters of the feature.
    feat : str
        The name of the feature in the configuration.
    skipped : dict
        Filled with the reason for each feature that was not computed.

    Returns
    -------
    float, tuple or dict
        The result of the feature.
    """
    if _is_builtin(func) and not np.isfinite(signal).all():
        empty = _empty_result(func, parameters, len(signal))
        if empty is not None:
            skipped[_NON_FINITE] = None
            return empty
    try:
        result = func(signal, **parameters)
        # None, for example when the autocorrelation never drops below 1/e, would turn the table into objects
        return np.nan if result is None else result
    except _SHORT_WINDOW_ERRORS:
        if not _is_builtin(func) or not _is_too_short(func, parameters, len(signal)):
            raise
        empty = _empty_result(func, parameters, len(signal))
        if empty is None:
            raise
        skipped[feat] = None
        return empty


# Number of samples per channel that the batched path processes at once
_BLOCK_SAMPLES = 2**17
# threadpoolctl changes the number of BLAS threads of the whole process and restores it on exit. Two extractions
# that overlap could restore each other's limit, so only one at a time sets it.
_BLAS_LIMIT = threading.Lock()

# Key that marks windows with missing or infinite values among the skipped features
_NON_FINITE = "non-finite values"


def _warn_skipped(skipped):
    """Give one warning for all the features that were not computed."""
    too_short = [feat for feat in skipped if feat != _NON_FINITE]
    if _NON_FINITE in skipped:
        warnings.warn(
            "Some windows contain missing or infinite values. Their features are NaN for the affected channels. "
            "Interpolate or drop those samples to compute them.",
            stacklevel=3,
        )
    if too_short:
        warnings.warn(
            f"Some windows are too short for these features, which are NaN: {', '.join(too_short)}.",
            stacklevel=3,
        )


def dataset_features_extractor(main_directory, feat_dict, verbose=1, **kwargs):
    r"""Extracts features from a dataset.

    Parameters
    ----------
    main_directory : String
        Input directory
    feat_dict : dict
        Dictionary with features
    verbose : int
        Verbosity mode. 0 = silent, 1 = progress bar.
        (0 or 1 (Default))
    \**kwargs:
    See below:
        * *search_criteria* (``str`` or ``list``) --
            File name, or list of file names, to compute features. (Example: 'Accelerometer.txt')
            (default: ``None``)

        * *time_unit* (``float``) --
            Number of timestamp units in one second, such as ``1e9`` for nanoseconds
            (default: ``1e9``)

        * *resample_rate* (``int``) --
            Resampling rate, in Hz
            (default: ``30``)

        * *window_size* (``int``) --
            Window size in number of samples
            (default: ``100``)

        * *overlap* (``float``) --
            Overlap between 0 and 1
            (default: ``0``)

        * *pre_process* (``function``) --
            Function with pre processing code

            (default: ``None``)

        * *output_directory* (``String``) --
            Output directory
            (default: ``'output_directory', str(Path.home()) + '/tsfel_output'``)

        * *features_path* (``string``) --
            Directory of script with personal features

        * *header_names* (``list or array``) --
            Names of each column window

        * *n_jobs* (``int``) --
            The number of jobs to run in parallel. ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
            ``-1`` means using all processors.
            (default: ``None`` in Windows and ``-1`` for other systems)

    Returns
    -------
    file
        csv file with the extracted features
    """
    search_criteria = kwargs.get("search_criteria", None)
    if isinstance(search_criteria, str):
        search_criteria = [search_criteria]
    time_unit = kwargs.get("time_unit", 1e9)
    resample_rate = kwargs.get("resample_rate", 30)
    window_size = kwargs.get("window_size", 100)
    overlap = kwargs.get("overlap", 0)
    pre_process = kwargs.get("pre_process", None)
    output_directory = kwargs.get(
        "output_directory",
        str(Path.home()) + "/tsfel_output",
    )
    features_path = kwargs.get("features_path", None)
    names = kwargs.get("header_names", None)

    # Choosing default of n_jobs by operating system
    if sys.platform[:-2] == "win":
        n_jobs_default = None
    else:
        n_jobs_default = -1

    # Choosing default of n_jobs by python interface
    if _in_notebook():
        n_jobs_default = -1

    n_jobs = kwargs.get("n_jobs", n_jobs_default)

    if main_directory[-1] != os.sep:
        main_directory = main_directory + os.sep

    folders = list(glob.glob(main_directory + "**/", recursive=True))

    if folders:
        for fl in folders:
            sensor_data = {}
            if search_criteria:
                for c in search_criteria:
                    if os.path.isfile(fl + c):
                        key = c.split(".")[0]
                        sensor_data[key] = pd.read_csv(fl + c, header=None)
            else:
                all_files = np.concatenate(
                    (glob.glob(fl + "/*.txt"), glob.glob(fl + "/*.csv")),
                )
                for c in all_files:
                    key = c.split(os.sep)[-1].split(".")[0]
                    try:
                        data_file = pd.read_csv(c, header=None)
                    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
                        warnings.warn(f"Skipped {c}, which is not a table: {error}", stacklevel=2)
                        continue

                    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in data_file.dtypes):
                        continue

                    sensor_data[key] = data_file

            if not sensor_data:
                continue

            pp_sensor_data = sensor_data if pre_process is None else pre_process(sensor_data)

            data_new = merge_time_series(pp_sensor_data, resample_rate, time_unit)

            windows = signal_window_splitter(data_new, window_size, overlap)

            if not windows:
                warnings.warn(
                    f"Skipped {fl}: its recording has {len(data_new)} samples after resampling, "
                    f"fewer than one window of {window_size}.",
                    stacklevel=2,
                )
                continue

            if features_path:
                features = time_series_features_extractor(
                    feat_dict,
                    windows,
                    fs=resample_rate,
                    verbose=0,
                    features_path=features_path,
                    header_names=names,
                    n_jobs=n_jobs,
                )
            else:
                features = time_series_features_extractor(
                    feat_dict,
                    windows,
                    fs=resample_rate,
                    verbose=0,
                    header_names=names,
                    n_jobs=n_jobs,
                )

            fl = "/".join(fl.split(os.sep))
            # Only Windows forbids these. Removing them elsewhere could give two folders the same output
            invalid_char = '<>:"|?*' if sys.platform == "win32" else ""
            for char in invalid_char:
                fl = fl.replace(char, "")

            # Without "..", which would lead out of the output folder
            output_folder = pathlib.Path(output_directory, *(part for part in fl.split("/") if part not in ("", "..")))
            output_folder.mkdir(parents=True, exist_ok=True)
            features.to_csv(
                output_folder / "Features.csv",
                sep=",",
                encoding="utf-8",
            )

        if verbose == 1:
            print("Features files saved in: ", output_directory)
    else:
        raise FileNotFoundError("There is no folder(s) in directory: " + main_directory)


def _calc_features(timeseries, config, fs, **kwargs):
    r"""Extraction of time series features.

    Parameters
    ----------
    timeseries: list
        The input signal window from which features will be extracted.
    config : dict
        A dictionary containing the settings for feature extraction.
    fs : float, default=None
        Sampling frequency of the input signal.
    \**kwargs:
        Additional keyword arguments, see below:

        * *features_path* (str) --
            Path to a script with custom features.

        * *header_names* (list or array-like) --
            Names of each column window.

    Returns
    -------
    tuple of (pd.DataFrame, dict)
        A DataFrame containing the extracted features, and the features that were not computed.
    """
    skipped = {}
    features = _calc_window_features(config, timeseries, fs, skipped=skipped, **kwargs)

    return features, skipped


def time_series_features_extractor(
    config,
    timeseries,
    fs=None,
    window_size=None,
    overlap=0,
    verbose=1,
    *,
    step=None,
    representations=("raw",),
    triads=None,
    stable_names=False,
    **kwargs,
):
    """Extract features from univariate or multivariate time series.

    Parameters
    ----------
    config : dict
        A dictionary containing the settings for feature extraction.
    timeseries : list, np.ndarray, pd.DataFrame, pd.Series
        The input signal from which features will be extracted. Polars and Arrow tables and columns
        are also accepted, on their own or as the windows of a list.
    fs : float, default=None
        Sampling frequency of the input signal.
    window_size : int or None, optional, default=None
        The size of the windows used to split the input signal, measured in the number of samples.
    overlap : float, optional, default=0
        A value between 0 and 1 that defines the percentage of overlap between consecutive windows.
    n_jobs : int, optional
        The number of jobs to run in parallel. Windows of equal length use threads. Other windows, and
        personal features, use worker processes.

        - ``None`` means 1.
        - ``-1`` means using all available processors, ``-2`` all but one, and so on. Worker processes take
          time to start, so the first four start alone, and the others only when enough work remains.
        - default: ``None`` on Windows, ``-1`` for other systems
    verbose : int, default=1
        The verbosity mode. 0 means silent, and 1 means showing a progress bar.
    step : int or None, optional, default=None
        The number of samples between the starts of consecutive windows, as an alternative to ``overlap``.
        A step larger than ``window_size`` leaves samples out.
    representations : str or sequence of str, optional, default=("raw",)
        The versions of the signal from which features are extracted:

        - ``"raw"``: The signal itself.
        - ``"diff"``: The differences between consecutive samples. The names of these features have ``diff``
          after the channel name, such as ``0_diff_Mean``. Differences often improve classification, and they
          do not depend on the offset of the signal.
        - ``"direction_free"``: Three signals per motion sensor that do not change when the sensor is worn at another
          angle: the magnitude, the part along gravity and the size of the part across gravity. Needs ``triads``. The
          guide :ref:`direction_free` has the definitions and the limits.
    triads : dict or None, optional, default=None
        The three axes of each motion sensor, for the ``"direction_free"`` representation. The keys are the names of the
        sensors, which start the names of the features, and the values are the names of three channels, such as
        ``{"acc": ["acc_x", "acc_y", "acc_z"], "gyr": ["gyr_x", "gyr_y", "gyr_z"]}``. Channels without a name are numbered
        from 0. The first sensor must be an accelerometer whose signal includes gravity. The others must be fixed to it,
        with their axes in the same directions.
    stable_names : bool, optional, default=False
        Whether to name the spectrogram and wavelet features by position, such as ``0_Wavelet energy_3``, instead of
        by frequency, such as ``0_Wavelet energy_6.25Hz``. Names by position do not depend on ``fs``. The same
        position then stands for another frequency when ``fs`` changes.

    **kwargs :
        Additional keyword arguments, see below:

        * *features_path* (str) --
            Path to a script with custom features.

        * *header_names* (list or array-like) --
            Names of each column window.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the extracted features, where:
        - Columns represent the names of the features.
        - Rows contain the feature values for each signal window.
    """
    features_path = kwargs.get("features_path", None)
    names = kwargs.get("header_names", None)

    # Choosing default of n_jobs by operating system
    if sys.platform[:-2] == "win":
        n_jobs_default = None
    else:
        n_jobs_default = -1

    # Choosing default of n_jobs by python interface
    if _in_notebook():
        n_jobs_default = -1

    n_jobs = kwargs.get("n_jobs", n_jobs_default)

    representations = (representations,) if isinstance(representations, str) else tuple(representations)
    unknown = [r for r in representations if r not in ("raw", "diff", "direction_free")]
    if unknown or not representations or len(set(representations)) < len(representations):
        raise ValueError(
            "representations must be one or more of 'raw', 'diff' and 'direction_free', without repetition. "
            f"Got {representations}."
        )
    if triads is not None and "direction_free" not in representations:
        warnings.warn("triads has no effect without 'direction_free' in representations.", stacklevel=2)
    if step is not None and window_size is None:
        raise ValueError("step needs a window_size.")

    if fs is None:
        warnings.warn(
            "Using default sampling frequency set in configuration file.",
            stacklevel=2,
        )

    timeseries = [_as_pandas(w) for w in timeseries] if isinstance(timeseries, list) else _as_pandas(timeseries)

    if names is not None:
        names = list(names)
    else:
        # Name of each column to be concatenated with feature name
        if isinstance(timeseries, pd.DataFrame):
            names = timeseries.columns.values
        elif not isinstance(timeseries, pd.Series) and isinstance(timeseries[0], pd.DataFrame):
            names = timeseries[0].columns.values

    unsplit = None
    if window_size is not None:
        if isinstance(timeseries, list) and np.ndim(timeseries[0]) > 0:
            raise ValueError(
                "window_size splits one signal, but this is a list of signals. Extract each signal on its own, "
                "or pass one signal with several channels as an array or a DataFrame.",
            )
        unsplit = timeseries
        timeseries = signal_window_splitter(timeseries, window_size, overlap, step)

    if len(timeseries) == 0:
        raise ValueError(
            "Empty signal windows. Please check window size input parameter.",
        )

    if isinstance(timeseries, list) and isinstance(timeseries[0], numbers.Real):
        timeseries = np.array(timeseries)

    if not isinstance(timeseries, list) and len(np.shape(timeseries)) > 2:
        timeseries = list(timeseries)

    if not isinstance(timeseries, list) and np.ndim(timeseries) == 2 and np.shape(timeseries)[1] > len(timeseries):
        n_samples, n_channels = np.shape(timeseries)
        warnings.warn(
            f"The input is read as one window with {n_samples} samples of {n_channels} channels. "
            f"If it holds {n_samples} windows of {n_channels} samples, pass a list of windows instead, "
            "such as list(X).",
            stacklevel=2,
        )

    skipped = {}
    tables = []
    for representation in representations:
        signals, stacked, channels = timeseries, None, names
        if representation == "diff":
            signals = [_difference(w) for w in timeseries] if isinstance(timeseries, list) else _difference(timeseries)
        elif representation == "direction_free":
            signals, channels = _direction_free_signals(timeseries, triads, names)
        elif unsplit is not None:
            stacked = _stack_windows(unsplit, len(timeseries), window_size, overlap, step)
        tables.append(
            _extract_table(
                config,
                signals,
                fs,
                n_jobs=n_jobs,
                verbose=verbose,
                features_path=features_path,
                names=channels,
                stacked=stacked,
                skipped=skipped,
                naming=_Naming("diff_" if representation == "diff" else "", stable_names),
            )
        )
    _warn_skipped(skipped)

    features_final = pd.concat([table.reset_index(drop=True) for table in tables], axis=1)

    # Assuring the same feature extraction order
    features_final = features_final.reindex(sorted(features_final.columns), axis=1)
    return features_final.reset_index(drop=True)


def table_features_extractor(
    config,
    table,
    column_id,
    column_sort=None,
    column_kind=None,
    column_value=None,
    *,
    fs=None,
    window_size=None,
    overlap=0,
    step=None,
    **kwargs,
):
    """Extract features from a table that holds many time series.

    Parameters
    ----------
    config : dict
        A dictionary containing the settings for feature extraction.
    table : pd.DataFrame, polars.DataFrame or pyarrow.Table
        The time series, below each other. The table can be

        - wide, with one column per channel, or
        - long, with the values of all channels in ``column_value`` and their names in ``column_kind``.
    column_id : str
        The column that tells which series a row belongs to.
    column_sort : str or None, default=None
        The column that orders the samples of a series, such as the time. None keeps the order of the rows.
    column_kind : str or None, default=None
        The column with the name of the channel, for long tables.
    column_value : str, list of str or None, default=None
        The columns with the samples. None means all other columns, for wide tables.
    fs : float or None, default=None
        Sampling frequency of the time series.
    window_size : int or None, default=None
        The number of samples per window. None means one window per series.
    overlap : float, default=0
        A value between 0 and 1 that defines the percentage of overlap between consecutive windows.
    step : int or None, default=None
        The number of samples between the starts of consecutive windows, as an alternative to ``overlap``.
    **kwargs :
        Other arguments of :func:`time_series_features_extractor`, such as ``n_jobs``, ``verbose`` and
        ``representations``.

    Returns
    -------
    pd.DataFrame
        One row per series, with ``column_id`` as the index, in ascending order. With ``window_size``, one row
        per window, and the index also has the position of the window in the series. Series that are shorter
        than ``window_size`` are left out.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import tsfel
    >>> table = pd.DataFrame({"device": ["a"] * 100 + ["b"] * 100, "acc": np.arange(200.0)})
    >>> config = tsfel.get_features_by_domain("statistical")
    >>> X = tsfel.table_features_extractor(config, table, "device", fs=100, verbose=0)
    >>> X["acc_Mean"].to_dict()
    {'a': 49.5, 'b': 149.5}
    """
    if "header_names" in kwargs:
        raise TypeError("header_names is not supported. The names of the channels come from the table.")
    table = _as_pandas(table)
    values = [column_value] if isinstance(column_value, str) else column_value
    if column_kind is not None and (values is None or len(values) != 1):
        raise ValueError("A long table, with column_kind, needs the name of one column in column_value.")
    if column_kind is not None and "direction_free" in np.atleast_1d(kwargs.get("representations", "raw")):
        raise ValueError("The 'direction_free' representation needs a wide table, with one column per channel.")
    if values is None:
        values = [column for column in table.columns if column not in (column_id, column_sort)]
    used = [column_id, column_sort, column_kind, *values]
    missing = [column for column in used if column is not None and column not in table.columns]
    if missing:
        raise ValueError(f"The table has no columns {missing}.")
    if len(table) == 0 or not values:
        raise ValueError("The table has no samples.")
    keys = [column for column in (column_id, column_kind) if column is not None]
    if table[keys].isna().any(axis=None):
        raise ValueError(f"The columns {keys} have missing values.")

    order = [column for column in (column_id, column_sort) if column is not None]
    table = table.sort_values(order, kind="stable")
    if column_kind is None:
        parts = [(values, table)]
    else:
        parts = [([kind], part) for kind, part in table.groupby(column_kind, observed=True)]

    # Channels of a long table may have different numbers of samples, so each one is extracted on its own
    features = []
    for names, part in parts:
        samples = part[values].to_numpy(dtype=float)
        ids = part[column_id].to_numpy()
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        windows, index = [], []
        for start, end in zip(starts, np.r_[starts[1:], len(ids)], strict=True):
            series = samples[start:end]
            split = [series] if window_size is None else signal_window_splitter(series, window_size, overlap, step)
            windows += split
            index += [(ids[start], i) for i in range(len(split))]
        if not windows:
            continue
        extracted = time_series_features_extractor(config, windows, fs=fs, header_names=names, **kwargs)
        extracted.index = pd.MultiIndex.from_tuples(index, names=[column_id, "window"])
        features.append(extracted)
    if not features:
        raise ValueError(f"No series has {window_size} samples, the size of a window.")

    features = pd.concat(features, axis=1).sort_index()
    features = features.reindex(sorted(features.columns), axis=1)
    return features.droplevel("window") if window_size is None else features


class _Naming(NamedTuple):
    """How the columns of a table are named."""

    prefix: str = ""  # between the channel and the feature, for example "diff_"
    by_position: bool = False  # whether positions replace the names that a feature returns

    def feature(self, channel, feat):
        return f"{channel}_{self.prefix}{feat}"

    def values(self, channel, feat, names):
        if self.by_position:
            names = range(len(names))
        return [f"{self.feature(channel, feat)}_{name}" for name in names]


def _difference(window):
    """Differences between consecutive samples of a window."""
    if len(window) < 2:
        raise ValueError("The differences of a window need at least 2 samples.")
    return np.diff(np.asarray(window).astype(float), axis=0)


def _direction_free_signals(timeseries, triads, names):
    """The direction-free signals of one window, or of a list of windows, and their names.

    Parameters
    ----------
    timeseries : list, np.ndarray, pd.DataFrame, pd.Series
        One window, or a list of windows.
    triads : dict
        The names of the three channels of each sensor. The first sensor measures acceleration with gravity.
    names : list or None
        Names of the channels. None means their positions.

    Returns
    -------
    tuple of (list or np.ndarray, list of str)
        The signals in the shape of the input, with three channels per sensor, and the names of these channels.
    """
    if not isinstance(triads, dict) or not triads:
        raise ValueError(
            "The 'direction_free' representation needs triads, a dictionary with the three axes of each sensor, "
            "such as {'acc': ['acc_x', 'acc_y', 'acc_z']}."
        )
    windows = timeseries if isinstance(timeseries, list) else [timeseries]
    n_channels = 1 if np.ndim(windows[0]) == 1 else np.shape(windows[0])[1]
    names = list(range(n_channels)) if names is None else list(names)

    columns = []
    for sensor, axes in triads.items():
        axes = [axes] if isinstance(axes, str) else list(axes)
        if len(axes) != 3 or len(set(axes)) != 3:
            raise ValueError(f"The sensor {sensor!r} needs three different channels in triads. Got {axes}.")
        missing = [axis for axis in axes if axis not in names]
        if missing:
            raise ValueError(f"The signal has no channels {missing} for the sensor {sensor!r}. It has {names}.")
        columns.append([names.index(axis) for axis in axes])
    new_names = [f"{sensor}_{part}" for sensor in triads for part in ("magnitude", "vertical", "horizontal")]
    repeated = sorted({name for name in new_names if name in names or new_names.count(name) > 1})
    if repeated:
        raise ValueError(f"The names {repeated} are already taken. Choose other names for the sensors in triads.")

    signals, shares = [], []
    for window in windows:
        signal, share = _direction_free(np.asarray(window).astype(float)[:, columns])
        signals.append(signal)
        shares.append(share)
    shares = [share for share in shares if np.isfinite(share)]
    if shares and np.median(shares) < 0.2:
        warnings.warn(
            f"The mean of the accelerometer {next(iter(triads))!r} is close to zero, as if gravity had been removed. "
            "The vertical and horizontal signals then have no meaning. The first sensor in triads must be an "
            "accelerometer whose signal includes gravity.",
            stacklevel=3,
        )
    return (signals if isinstance(timeseries, list) else signals[0]), new_names


def _direction_free(window):
    """Signals that stay the same when all sensors are turned together.

    Parameters
    ----------
    window : np.ndarray
        Samples of shape (samples, sensors, 3). The first sensor measures acceleration with gravity.

    Returns
    -------
    tuple of (np.ndarray, float)
        The magnitude, vertical part and horizontal size of each sensor, of shape (samples, 3 * sensors), and the size
        of the mean acceleration as a share of the mean magnitude, which is close to 1 for a sensor at rest.
    """
    with np.errstate(invalid="ignore", over="ignore"):  # missing and infinite values
        gravity = window[:, 0].mean(axis=0)
        size = np.linalg.norm(gravity)
        # The mean acceleration points up, against gravity. Without any acceleration there is no vertical.
        up = np.zeros(3) if size == 0 else gravity / size
        magnitude = np.linalg.norm(window, axis=2)
        vertical = window @ up
        horizontal = np.linalg.norm(window - vertical[..., None] * up, axis=2)
        mean_magnitude = magnitude[:, 0].mean()
        share = size / mean_magnitude if mean_magnitude > 0 else np.nan
    return np.stack([magnitude, vertical, horizontal], axis=2).reshape(len(window), -1), share


# With all cores, start with this many worker processes, and look at their progress after at most this many seconds
_FIRST_WORKERS = 4
_FIRST_LOOK = 5

# Start the other workers if the first ones still need this many times as long as they took to start. On a laptop
# with 20 logical cores, 20 workers took about 5 times as long to start as 4
_WORTH_MORE_WORKERS = 5


def _extract_chunk(extract, windows):
    """Results for some windows, with the times when the first one started and the last one ended."""
    start = time.time()
    return [extract(window) for window in windows], start, time.time()


def _map_in_processes(extract, windows, n_workers, *, start_small, bar):
    """Apply a function to each window in worker processes.

    Starting a worker takes a second or more on Windows, and the time grows with their number. For short jobs, all
    cores are then slower than a few.

    Parameters
    ----------
    extract : callable
        Function of one window.
    windows : list
        The windows.
    n_workers : int
        The most worker processes to use.
    start_small : bool
        Whether to start with a few workers, and add the others only if enough work remains.
    bar : tqdm
        Progress bar, updated with the number of windows.

    Returns
    -------
    list
        The results, in the order of the windows.
    """
    # Sending windows in batches cuts the per-window inter-process overhead,
    # while about four batches per process keep the progress bar and the load balanced
    size = max(1, len(windows) // (4 * n_workers))
    chunks = [windows[i : i + size] for i in range(0, len(windows), size)]
    context = mp.get_context("spawn")
    n_first = min(n_workers, _FIRST_WORKERS) if start_small else n_workers
    pools = []

    def submit(pool, chunk):
        future = pool.submit(_extract_chunk, extract, chunk)
        future.add_done_callback(lambda f: None if f.cancelled() else bar.update(len(chunk)))
        return future

    # Unlike multiprocessing.Pool, which restarts dead workers forever, the executor
    # raises when a worker cannot start
    try:
        begin = time.time()
        pools.append(ProcessPoolExecutor(n_first, mp_context=context))
        futures = [submit(pools[0], chunk) for chunk in chunks]
        if n_first < n_workers:
            # The first chunk of each worker includes imports, so two each give a better estimate
            wait(futures[: 2 * n_first], timeout=_FIRST_LOOK)
            done = [future.result() for future in futures if future.done()]
            if _needs_more_workers(done, begin, len(chunks), n_first):
                # The first workers keep their share of the chunks that still wait, and the new ones take the others
                waiting = [i for i in range(len(chunks)) if not futures[i].done() and not futures[i].running()]
                moved = [i for i in waiting[len(waiting) * n_first // n_workers :] if futures[i].cancel()]
                if moved:
                    pools.append(ProcessPoolExecutor(min(n_workers - n_first, len(moved)), mp_context=context))
                for i in moved:
                    futures[i] = submit(pools[1], chunks[i])
        return [result for future in futures for result in future.result()[0]]
    finally:
        for pool in pools:  # after an error, do not compute the remaining windows
            pool.shutdown(cancel_futures=True)


def _needs_more_workers(done, begin, n_chunks, n_workers):
    """Whether the chunks that are not done take much longer than starting the workers did.

    ``done`` has the results of :func:`_extract_chunk`. Without any, the chunks are slow and more workers help.
    """
    if not done:
        return True
    start_up = min(start for _, start, _ in done) - begin
    seconds = min(end - start for _, start, end in done)
    return (n_chunks - len(done)) * seconds / n_workers > _WORTH_MORE_WORKERS * start_up


def _extract_table(config, timeseries, fs, *, n_jobs, verbose, features_path, names, stacked, skipped, naming):
    """Extract the features of one window, or of a list of windows, with the fastest path that applies.

    Parameters
    ----------
    config : dict
        A dictionary containing the settings for feature extraction.
    timeseries : list, np.ndarray, pd.DataFrame, pd.Series
        One window, or a list of windows.
    fs : float or None
        Sampling frequency of the input signal.
    n_jobs : int or None
        The number of worker processes.
    verbose : int
        The verbosity mode. 1 shows a progress bar.
    features_path : str or None
        Path to a script with custom features.
    names : list or None
        Names of each column window.
    stacked : np.ndarray or None
        The windows already stacked in one float array, if available.
    skipped : dict
        Filled with the features that were not computed.
    naming : _Naming
        How the columns are named.

    Returns
    -------
    pd.DataFrame
        The features, one row per window.
    """
    all_cores = isinstance(n_jobs, numbers.Integral) and n_jobs < 0
    if isinstance(n_jobs, numbers.Integral):
        n_jobs = int(n_jobs) if n_jobs >= 0 else max(1, mp.cpu_count() + 1 + int(n_jobs))

    batched = None
    if isinstance(timeseries, list) and features_path is None and (n_jobs is None or isinstance(n_jobs, int)):
        # Windows of equal length: compute each feature for all windows at once
        batched = _extract_windows_batched(
            config,
            timeseries,
            fs,
            header_names=names,
            verbose=verbose,
            data=stacked,
            # Features without a batched version are computed window by window; with
            # n_jobs, the per-window path runs them in parallel instead
            allow_unbatched=n_jobs is None,
            skipped=skipped,
            naming=naming,
            n_threads=n_jobs or 1,
        )

    if batched is not None:
        features_final = batched
    # more than one window
    elif isinstance(timeseries, list):
        extract = partial(
            _calc_features, config=config, fs=fs, features_path=features_path, header_names=names, naming=naming
        )
        progress = partial(tqdm, total=len(timeseries), desc="Extracting features", unit="window", disable=verbose != 1)

        if n_jobs is None or n_jobs == 1 or (isinstance(n_jobs, int) and len(timeseries) == 1):
            results = list(progress(map(extract, timeseries)))
        elif isinstance(n_jobs, int):
            # Starting a process is expensive, so never start more than there are windows
            cpu_count = max(1, min(n_jobs, len(timeseries)))
            if sys.platform == "win32":
                # ProcessPoolExecutor does not accept more on Windows
                cpu_count = min(cpu_count, 61)
            with progress(None) as bar:
                try:
                    results = _map_in_processes(extract, timeseries, cpu_count, start_small=all_cores, bar=bar)
                except BrokenProcessPool as error:
                    raise RuntimeError(
                        "The worker processes stopped unexpectedly. In a script, call TSFEL inside "
                        "`if __name__ == '__main__':`, or pass n_jobs=None to extract without worker processes.",
                    ) from error
        else:
            raise ValueError(
                "n_jobs value is not valid. Choose an integer value or None for no multiprocessing.",
            )

        # Concatenating once at the end, instead of after every window, keeps this linear in the number of windows
        features_final = pd.concat([features for features, _ in results], axis=0)
        for _, window_skipped in results:
            skipped.update(window_skipped)
    # single window
    else:
        features_final = _calc_window_features(
            config,
            timeseries,
            fs,
            verbose=verbose,
            features_path=features_path,
            header_names=names,
            single_window=True,
            skipped=skipped,
            naming=naming,
        )

    return features_final


def _is_integer_result(value):
    if isinstance(value, dict):
        value = value["values"]
    if isinstance(value, (tuple, list, np.ndarray)):
        return all(_is_integer_result(v) for v in value)
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _stack_windows(signal, n_windows, window_size, overlap, step=None):
    """The windows signal_window_splitter makes from a NumPy or pandas signal, as one array.

    Slicing the array directly is much faster than converting each window
    (often a DataFrame) separately. The array is a read-only view of one copy of the signal, so
    overlapping windows take no extra memory. Returns None for other inputs.
    """
    if not isinstance(signal, (np.ndarray, pd.DataFrame, pd.Series)):
        return None
    try:
        array = np.asarray(signal).astype(float)
    except (TypeError, ValueError):
        return None
    step = window_step(window_size, overlap, step)
    if array.ndim not in (1, 2) or n_windows == 0 or (n_windows - 1) * step + window_size > len(array):
        return None
    windows = np.lib.stride_tricks.sliding_window_view(array, window_size, axis=0)[::step][:n_windows]
    return np.moveaxis(windows, -1, 1)


def _extract_windows_batched(
    config,
    windows,
    fs,
    header_names=None,
    verbose=1,
    data=None,
    allow_unbatched=False,
    skipped=None,
    naming=_Naming(),
    n_threads=1,
):
    """Extract features from equal-length windows, one feature at a time for all windows.

    Gives the same table as running :func:`calc_window_features` on every window
    and concatenating the results, for the built-in features that have a batched
    implementation in ``_batch.py``. Returns None when this path does not apply
    (windows of different shapes or shorter than 8 samples, a feature without a batched
    implementation or that worker processes compute faster, or results that the per-window path would store as integers),
    so that the caller uses the per-window path.

    Parameters
    ----------
    config : dict
        A dictionary containing the settings for feature extraction.
    windows : list
        The signal windows.
    fs : float or None
        Sampling frequency of the input signal.
    header_names : list or None
        Names of each column window.
    verbose : int
        The verbosity mode. 1 shows a progress bar over the windows.
    data : np.ndarray or None
        The windows already stacked in one float array, if available.
    allow_unbatched : bool
        Whether to compute features without a batched version window by window
        (otherwise None is returned when there is such a feature).
    skipped : dict or None
        Filled with the features that were not computed.
    naming : _Naming
        How the columns are named.
    n_threads : int
        The number of threads.

    Returns
    -------
    pd.DataFrame or None
        The features of every window (one row per window), or None.
    """
    from tsfel.feature_extraction._batch import BATCHED_FEATURES, _BatchContext, _NotBatched

    def unbatched(*args, **kwargs):
        raise _NotBatched

    if len(windows) < 2:
        return None
    shape = np.shape(windows[0])
    if len(shape) not in (1, 2) or shape[0] < 8 or any(np.shape(w) != shape for w in windows):
        return None
    if data is None or data.shape[1:] != shape:
        try:
            data = np.array([np.asarray(w) for w in windows]).astype(float)
        except (TypeError, ValueError):
            return None
    skipped = {} if skipped is None else skipped

    single_axis = data.ndim == 2
    n_axes = 1 if single_axis else data.shape[2]
    if header_names is None:
        header_names = np.array([0]) if single_axis else np.arange(n_axes)
    elif (len(header_names) != n_axes and not single_axis) or (len(header_names) != 1 and single_axis):
        return None  # the per-window path raises the error

    # The features to compute, in the order calc_window_features computes them
    plan = []
    for _type in config.keys():
        for feat, settings in config[_type].items():
            if settings["use"] != "yes":
                continue
            func_name = settings["function"]
            if func_name.find("tsfel.") == 0:
                func_name = func_name.replace("tsfel.", "")
            func = getattr(tsfel_features, func_name, None)
            batched = BATCHED_FEATURES.get(func_name)
            if func is None or (batched is None and not allow_unbatched):
                return None
            if func_name == "mse" and n_threads > 1 and shape[0] > _SAMPLE_ENTROPY_SORTED_MAX_SIZE:
                return None  # its KD-trees keep the interpreter lock, so worker processes are faster than threads
            batched = batched or unbatched
            parameters = {}
            if settings["parameters"] != "":
                parameters = dict(settings["parameters"])
                if "fs" in parameters:
                    if fs is None:
                        if not (type(parameters["fs"]) is int or type(parameters["fs"]) is float):
                            raise Exception("No sampling frequency assigned.")
                    else:
                        parameters["fs"] = fs
            plan.append((feat, func, batched, parameters))

    channels = [data] if single_axis else [data[:, :, ax] for ax in range(n_axes)]
    tasks = [(ax, *feature) for feature in plan for ax in range(n_axes)]
    too_short = {}  # features that no window allows
    failures = {}  # features that some windows do not allow

    # The first window gives the names and the number of values of each feature
    layout = []
    all_integer = True
    for ax, feat, func, _, parameters in tasks:
        signal = channels[ax][0]
        if not np.isfinite(signal).all():
            signal = np.random.default_rng(0).standard_normal(len(signal))
        first = _evaluate_feature(func, signal, parameters, feat, too_short)
        all_integer = all_integer and _is_integer_result(first)
        if isinstance(first, tuple):
            layout.append((tuple, naming.values(header_names[ax], feat, range(len(first)))))
        elif isinstance(first, dict):
            layout.append((dict, naming.values(header_names[ax], feat, first["names"])))
        else:
            layout.append((None, [naming.feature(header_names[ax], feat)]))
    if all_integer:
        return None

    names = [name for _, feature_names in layout for name in feature_names]
    offsets = np.cumsum([0] + [len(feature_names) for _, feature_names in layout])
    n_windows = len(data)
    table = np.empty((n_windows, len(names)))
    # Blocks that fit in the processor's cache are faster than all windows at once, and keep the
    # memory use independent of the number of windows
    block = max(1, _BLOCK_SAMPLES // shape[0])
    blocks = [slice(i, min(i + block, n_windows)) for i in range(0, n_windows, block)]
    incomplete = np.concatenate([~np.isfinite(data[rows]).all(axis=1) for rows in blocks]).reshape(n_windows, n_axes)

    def extract(rows):
        """Fill the rows of the table for some of the windows."""
        for ax, channel in enumerate(channels):
            X = np.ascontiguousarray(channel[rows])
            if incomplete[rows, ax].any():
                # Noise stands in for the windows that get NaN in the end
                X = np.where(incomplete[rows, ax, None], np.random.default_rng(0).standard_normal(X.shape[1]), X)
            extract_channel(rows, ax, _BatchContext(X))
        return rows.stop - rows.start

    def extract_channel(rows, ax, context):
        X = context.X
        for (task_ax, feat, func, batched, parameters), (kind, feature_names), start in zip(
            tasks, layout, offsets, strict=False
        ):
            if task_ax != ax:
                continue
            columns = slice(start, start + len(feature_names))
            if feat in too_short:
                table[rows, columns] = np.nan
                continue
            try:
                values, fallback = batched(X, context, **parameters)
                values = np.asarray(values, dtype=float).reshape(len(X), -1)
                if values.shape[1] != len(feature_names):
                    raise _NotBatched
            except _NotBatched:
                values = np.empty((len(X), len(feature_names)))
                fallback = np.ones(len(X), dtype=bool)

            empty = incomplete[rows, ax].copy()
            for i in np.flatnonzero(fallback) if fallback is not None else ():
                failed = {}
                result = _evaluate_feature(func, X[i], parameters, feat, failed)
                empty[i] |= bool(failed)
                failures.update(failed)
                if kind is dict:
                    result = result["values"]
                values[i] = np.asarray(result, dtype=float).reshape(-1)

            if kind is tuple:
                values[np.isnan(values[:, 0])] = 0
            values[empty] = np.nan
            table[rows, columns] = values

    with tqdm(total=n_windows, desc="Extracting features", unit="window", disable=verbose != 1) as progress:
        if n_threads == 1 or len(blocks) == 1:
            for rows in blocks:
                progress.update(extract(rows))
        else:
            # NumPy releases the interpreter lock in most array operations, so threads work in parallel
            with _one_blas_thread(), ThreadPoolExecutor(min(n_threads, len(blocks))) as pool:
                for done in pool.map(extract, blocks):
                    progress.update(done)

    skipped.update(too_short)
    skipped.update(failures)
    if incomplete.any():
        skipped[_NON_FINITE] = None
    return pd.DataFrame(table, columns=names)


@contextmanager
def _one_blas_thread():
    """One BLAS thread per extraction thread, as more of them compete for the same cores.

    Does nothing when threadpoolctl (a dependency of scikit-learn) is missing, or when another extraction holds
    the limit.
    """
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
        return
    if not _BLAS_LIMIT.acquire(blocking=False):
        yield
        return
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            yield
    finally:
        _BLAS_LIMIT.release()


def calc_window_features(
    config,
    window,
    fs,
    verbose=1,
    single_window=False,
    **kwargs,
):
    """Extract features from a univariate or multivariate window.

    Parameters
    ----------
    config : dict
        A dictionary containing the settings for feature extraction.
    window : np.ndarray, pd.DataFrame, pd.Series
        The input signal from which features will be extracted.
    fs : float, default=None
        Sampling frequency of the input signal.
    verbose : int, default=1
        The verbosity mode. 0 means silent, and 1 means showing a progress bar.
    single_window : bool
        If `True`, the progress bar will be shown only for the extraction of features from a single window.

    **kwargs :
        Additional keyword arguments, see below:

        * *features_path* (str) --
            Path to a script with custom features.

        * *header_names* (list or array-like) --
            Names of each column window.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the extracted features.
    """
    skipped = {}
    features = _calc_window_features(config, window, fs, verbose, single_window, skipped=skipped, **kwargs)
    _warn_skipped(skipped)

    return features


def _calc_window_features(config, window, fs, verbose=1, single_window=False, skipped=None, naming=_Naming(), **kwargs):
    """Same as :func:`calc_window_features`, but adds the features that were not computed to
    ``skipped`` instead of giving a warning."""
    skipped = {} if skipped is None else skipped
    features_path = kwargs.get("features_path", None)
    header_names = kwargs.get("header_names", None)

    # To handle object type signals
    window = np.array(window).astype(float)

    single_axis = True if len(window.shape) == 1 else False

    if header_names is None:
        header_names = np.array([0]) if single_axis else np.arange(window.shape[-1])
    else:
        if (len(header_names) != window.shape[-1] and not single_axis) or (len(header_names) != 1 and single_axis):
            raise Exception("header_names dimension does not match input columns.")

    domain = config.keys()

    # Load all available functions
    feature_funcs = load_combined_feature_modules(features_path)

    # Create global arrays
    feature_results = []
    feature_names = []

    # Progress over the features, shown only when extracting a single window
    progress = tqdm(
        total=sum(feat["use"] == "yes" for _type in domain for feat in config[_type].values()),
        desc="Extracting features",
        unit="feature",
        disable=not (verbose == 1 and single_window),
    )

    for _type in domain:
        domain_feats = config[_type].keys()

        for feat in domain_feats:
            # Only returns used functions
            if config[_type][feat]["use"] == "yes":
                # Read Function (real name of function)
                func_total = config[_type][feat]["function"]

                if func_total.find("tsfel.") == 0:
                    func_total = func_total.replace("tsfel.", "")

                # Check for parameters
                parameters_total = {}

                if config[_type][feat]["parameters"] != "":
                    # Copy, so that setting fs below does not change the caller's config
                    parameters_total = dict(config[_type][feat]["parameters"])

                    # Check assert fs parameter:
                    if "fs" in parameters_total:
                        # Select which fs to use
                        if fs is None:
                            # Check if features dict has default sampling frequency value
                            if not (type(parameters_total["fs"]) is int or type(parameters_total["fs"]) is float):
                                raise Exception("No sampling frequency assigned.")
                        else:
                            parameters_total["fs"] = fs

                # Eval feature results
                for ax in range(len(header_names)):
                    sig_ax = window if single_axis else window[:, ax]
                    eval_result_ax = _evaluate_feature(
                        feature_funcs[func_total], sig_ax, parameters_total, feat, skipped
                    )
                    # Function returns more than one element
                    if isinstance(eval_result_ax, tuple):
                        if np.isnan(eval_result_ax[0]) and not isinstance(eval_result_ax, _EmptyTuple):
                            eval_result_ax = np.zeros(len(eval_result_ax))
                        feature_results += list(eval_result_ax)
                        feature_names += naming.values(header_names[ax], feat, range(len(eval_result_ax)))

                    elif isinstance(eval_result_ax, dict):
                        feature_results += list(eval_result_ax["values"])
                        feature_names += naming.values(header_names[ax], feat, eval_result_ax["names"])
                    else:
                        feature_results += [eval_result_ax]
                        feature_names += [naming.feature(header_names[ax], feat)]
                progress.update()

    progress.close()

    features = pd.DataFrame(
        data=np.array(feature_results).reshape(1, len(feature_results)),
        columns=np.array(feature_names),
    )

    return features


def load_combined_feature_modules(features_path=None):
    """Load feature functions from both the TSFEL features module and an
    optional user module.

    Parameters
    ----------
    features_path : str or None
        Path to user-defined Python feature module (.py).
        If None, only the default TSFEL features module is used.

    Returns
    -------
    dict
        A dictionary mapping function names to function objects from both sources.
        User-defined functions override TSFEL ones with the same name.
    """
    # Start with default TSFEL functions
    feature_funcs = {name: obj for name, obj in tsfel_features.__dict__.items() if callable(obj)}

    if features_path:
        module_name = os.path.splitext(os.path.basename(features_path))[0]
        spec = importlib.util.spec_from_file_location(module_name, features_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module from {features_path}")

        user_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = user_module
        spec.loader.exec_module(user_module)

        # Add or override with user-defined functions
        user_funcs = {name: obj for name, obj in user_module.__dict__.items() if callable(obj)}
        feature_funcs.update(user_funcs)

    return feature_funcs
