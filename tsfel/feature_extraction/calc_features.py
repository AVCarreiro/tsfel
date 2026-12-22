import glob
import importlib
import importlib.util
import multiprocessing as mp
import numbers
import os
import pathlib
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from tsfel.feature_extraction import features as tsfel_features
from tsfel.utils.signal_processing import merge_time_series, signal_window_splitter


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
        * *search_criteria* (``list``) --
            List of file names to compute features. (Example: 'Accelerometer.txt')
            (default: ``None``)

        * *time_unit* (``float``) --
            Time unit
            (default: ``1e9``)

        * *resampling_rate* (``int``) --
            Resampling rate
            (default: ``100``)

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
                    except pd.io.common.CParserError:
                        continue

                    if np.dtype("O") in np.array(data_file.dtypes):
                        continue

                    sensor_data[key] = pd.read_csv(c, header=None)

            if not sensor_data:
                continue

            pp_sensor_data = sensor_data if pre_process is None else pre_process(sensor_data)

            data_new = merge_time_series(pp_sensor_data, resample_rate, time_unit)

            windows = signal_window_splitter(data_new, window_size, overlap)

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
            invalid_char = r'<>:"\|?* '
            for char in invalid_char:
                fl = fl.replace(char, "")

            pathlib.Path(output_directory + fl).mkdir(parents=True, exist_ok=True)
            features.to_csv(
                output_directory + fl + "/Features.csv",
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
    pd.DataFrame
        A DataFrame containing the extracted features.
    """
    features_path = kwargs.get("features_path", None)
    names = kwargs.get("header_names", None)
    feat_val = calc_window_features(
        config,
        timeseries,
        fs,
        features_path=features_path,
        header_names=names,
    )
    feat_val.reset_index(drop=True)

    return feat_val


def time_series_features_extractor(
    config,
    timeseries,
    fs=None,
    window_size=None,
    overlap=0,
    verbose=1,
    **kwargs,
):
    """Extract features from univariate or multivariate time series.

    Parameters
    ----------
    config : dict
        A dictionary containing the settings for feature extraction.
    timeseries : list, np.ndarray, pd.DataFrame, pd.Series
        The input signal from which features will be extracted.
    fs : float, default=None
        Sampling frequency of the input signal.
    window_size : int or None, optional, default=None
        The size of the windows used to split the input signal, measured in the number of samples.
    overlap : float, optional, default=0
        A value between 0 and 1 that defines the percentage of overlap between consecutive windows.
    n_jobs : int, optional
        The number of jobs to run in parallel.
            - ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
            - ``-1`` means using all available processors.
            - default: ``None`` on Windows, ``-1`` for other systems
    verbose : int, default=1
        The verbosity mode. 0 means silent, and 1 means showing a progress bar.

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

    if fs is None:
        warnings.warn(
            "Using default sampling frequency set in configuration file.",
            stacklevel=2,
        )

    if names is not None:
        names = list(names)
    else:
        # Name of each column to be concatenated with feature name
        if isinstance(timeseries, pd.DataFrame):
            names = timeseries.columns.values
        elif isinstance(timeseries[0], pd.DataFrame):
            names = timeseries[0].columns.values

    unsplit = None
    if window_size is not None:
        unsplit = timeseries
        timeseries = signal_window_splitter(timeseries, window_size, overlap)

    if len(timeseries) == 0:
        raise SystemExit(
            "Empty signal windows. Please check window size input parameter.",
        )

    if isinstance(timeseries, list) and isinstance(timeseries[0], numbers.Real):
        timeseries = np.array(timeseries)

    if not isinstance(timeseries, list) and len(np.shape(timeseries)) > 2:
        timeseries = list(timeseries)

    batched = None
    if isinstance(timeseries, list) and features_path is None and (n_jobs is None or isinstance(n_jobs, int)):
        # Windows of equal length: compute each feature for all windows at once
        batched = _extract_windows_batched(
            config,
            timeseries,
            fs,
            header_names=names,
            verbose=verbose,
            data=_stack_windows(unsplit, len(timeseries), window_size, overlap),
            # Features without a batched version are computed window by window; with
            # n_jobs, the per-window path runs them in parallel instead
            allow_unbatched=n_jobs is None,
        )

    if batched is not None:
        features_final = batched
    # more than one window
    elif isinstance(timeseries, list):
        if isinstance(n_jobs, int):
            # Determine number of processes
            cpu_count = mp.cpu_count() if n_jobs == -1 else n_jobs
            # Starting a process is expensive, so never start more than there are windows
            cpu_count = max(1, min(cpu_count, len(timeseries)))
            # Sending windows in batches cuts the per-window inter-process overhead,
            # while about four batches per process keep the progress bar and the load balanced
            chunksize = max(1, len(timeseries) // (4 * cpu_count))

            ctx = mp.get_context("spawn")
            pool = ctx.Pool(cpu_count)

            features = pool.imap(
                partial(
                    _calc_features,
                    config=config,
                    fs=fs,
                    features_path=features_path,
                    header_names=names,
                ),
                timeseries,
                chunksize=chunksize,
            )

            # Concatenating once at the end, instead of after every window, keeps this linear in the number of windows
            features_windows = list(
                tqdm(features, total=len(timeseries), desc="Extracting features", unit="window", disable=verbose != 1)
            )

            pool.close()
            pool.join()

            features_final = pd.concat(features_windows, axis=0)

        elif n_jobs is None:
            features_windows = [
                calc_window_features(
                    config,
                    feat,
                    fs,
                    features_path=features_path,
                    header_names=names,
                )
                for feat in tqdm(timeseries, desc="Extracting features", unit="window", disable=verbose != 1)
            ]
            features_final = pd.concat(features_windows, axis=0)
        else:
            raise SystemExit(
                "n_jobs value is not valid. Choose an integer value or None for no multiprocessing.",
            )
    # single window
    else:
        features_final = calc_window_features(
            config,
            timeseries,
            fs,
            verbose=verbose,
            features_path=features_path,
            header_names=names,
            single_window=True,
        )

    # Assuring the same feature extraction order
    features_final = features_final.reindex(sorted(features_final.columns), axis=1)
    return features_final.reset_index(drop=True)


def _is_integer_result(value):
    if isinstance(value, dict):
        value = value["values"]
    if isinstance(value, (tuple, list, np.ndarray)):
        return all(_is_integer_result(v) for v in value)
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _stack_windows(signal, n_windows, window_size, overlap):
    """The windows signal_window_splitter makes from a NumPy or pandas signal, as one array.

    Slicing the array directly is much faster than converting each window
    (often a DataFrame) separately. Returns None for other inputs.
    """
    if not isinstance(signal, (np.ndarray, pd.DataFrame, pd.Series)):
        return None
    try:
        array = np.asarray(signal).astype(float)
    except (TypeError, ValueError):
        return None
    step = int(round(window_size)) if overlap == 0 else int(round(window_size * (1 - overlap)))
    starts = np.arange(n_windows) * step
    if array.ndim not in (1, 2) or n_windows == 0 or starts[-1] + window_size > len(array):
        return None
    return np.stack([array[i : i + window_size] for i in starts])


def _extract_windows_batched(config, windows, fs, header_names=None, verbose=1, data=None, allow_unbatched=False):
    """Extract features from equal-length windows, one feature at a time for all windows.

    Gives the same table as running :func:`calc_window_features` on every window
    and concatenating the results, for the built-in features that have a batched
    implementation in ``_batch.py``. Returns None when this path does not apply
    (windows of different shapes, non-finite values, a feature without a batched
    implementation, or results that the per-window path would store as integers),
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
    if len(shape) not in (1, 2) or shape[0] < 2 or any(np.shape(w) != shape for w in windows):
        return None
    if data is None or data.shape[1:] != shape:
        try:
            data = np.array([np.asarray(w) for w in windows]).astype(float)
        except (TypeError, ValueError):
            return None
    if not np.isfinite(data).all():
        return None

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

    n_windows = data.shape[0]
    columns = {}  # (feature index, axis) -> (names, values)
    special_windows = np.zeros(n_windows, dtype=bool)
    all_integer = True

    # Progress over the windows, as in the per-window path: all windows advance together
    progress = tqdm(total=n_windows, desc="Extracting features", unit="window", disable=verbose != 1)
    n_steps = max(len(plan) * n_axes, 1)
    done = 0
    for ax in range(n_axes):
        X = np.ascontiguousarray(data if single_axis else data[:, :, ax])
        ctx = _BatchContext(X)
        for idx, (feat, func, batched, parameters) in enumerate(plan):
            first = func(X[0], **parameters)
            all_integer = all_integer and _is_integer_result(first)
            if first is None:
                special_windows[0] = True

            if isinstance(first, tuple):
                kind, n_values = "tuple", len(first)
                names = [f"{header_names[ax]}_{feat}_{rr}" for rr in range(n_values)]
            elif isinstance(first, dict):
                kind, n_values = "dict", len(first["values"])
                names = [f"{header_names[ax]}_{feat}_{name}" for name in first["names"]]
            else:
                kind, n_values = "scalar", 1
                names = [str(header_names[ax]) + "_" + feat]

            try:
                values, fallback = batched(X, ctx, **parameters)
                values = np.asarray(values, dtype=float).reshape(n_windows, -1)
                if values.shape[1] != n_values:
                    raise _NotBatched
            except _NotBatched:
                values = np.full((n_windows, n_values), np.nan)
                fallback = np.ones(n_windows, dtype=bool)
            if fallback is None:
                fallback = np.zeros(n_windows, dtype=bool)
            fallback[0] = True

            for i in np.flatnonzero(fallback):
                result = first if i == 0 else func(X[i], **parameters)
                if result is None:
                    special_windows[i] = True
                    continue
                if kind == "dict":
                    result = result["values"]
                values[i] = np.asarray(result, dtype=float).reshape(-1)

            if kind == "tuple":
                values[np.isnan(values[:, 0])] = 0
            columns[(idx, ax)] = (names, values)
            done += 1
            progress.update(n_windows * done // n_steps - progress.n)
    progress.close()

    if all_integer:
        return None

    names = []
    blocks = []
    for idx in range(len(plan)):
        for ax in range(n_axes):
            block_names, block_values = columns[(idx, ax)]
            names += block_names
            blocks.append(block_values)
    table = pd.DataFrame(np.concatenate(blocks, axis=1) if blocks else np.empty((n_windows, 0)), columns=names)

    if not special_windows.any():
        return table

    # Windows with a value the per-window path stores as an object (such as None) are
    # extracted window by window, so that the table has the same values and types
    pieces = []
    start = 0
    for i in np.flatnonzero(special_windows):
        if i > start:
            pieces.append(table.iloc[start:i])
        pieces.append(calc_window_features(config, windows[i], fs, header_names=header_names))
        start = i + 1
    if start < n_windows:
        pieces.append(table.iloc[start:])
    return pd.concat(pieces, axis=0)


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
                    eval_result_ax = feature_funcs[func_total](sig_ax, **parameters_total)
                    # Function returns more than one element
                    if isinstance(eval_result_ax, tuple):
                        eval_result_ax = (
                            np.zeros(len(eval_result_ax)) if np.isnan(eval_result_ax[0]) else eval_result_ax
                        )
                        for rr, value in enumerate(eval_result_ax):
                            feature_results.append(value)
                            feature_names.append(f"{header_names[ax]}_{feat}_{rr}")

                    elif isinstance(eval_result_ax, dict):
                        names = eval_result_ax["names"]
                        values = eval_result_ax["values"]
                        eval_result_ax = np.zeros(len(values)) if np.isnan(values[0]) else eval_result_ax
                        for name, value in zip(names, values, strict=True):
                            feature_results.append(value)
                            feature_names.append(f"{header_names[ax]}_{feat}_{name}")
                    else:
                        feature_results += [eval_result_ax]
                        feature_names += [str(header_names[ax]) + "_" + feat]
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
