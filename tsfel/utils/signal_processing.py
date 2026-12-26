import numbers

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


def _as_pandas(data):
    """Convert a Polars or Arrow table to a DataFrame, and a Polars or Arrow column to an array.

    Neither library needs to be installed. Any other input, including lists, is returned as it is.
    """
    library = type(data).__module__.split(".")[0]
    if library == "polars":
        if hasattr(data, "collect"):
            raise TypeError("Call collect() on the Polars LazyFrame before extracting features.")
        columns = data.columns if hasattr(data, "columns") else None
        if columns is None:
            return data.to_numpy()
        return pd.DataFrame({name: data[name].to_numpy() for name in columns})
    if library == "pyarrow":
        if not hasattr(data, "schema"):
            return np.asarray(data)
        return pd.DataFrame({name: np.asarray(data.column(i)) for i, name in enumerate(data.schema.names)})
    return data


def window_step(window_size, overlap=0, step=None):
    """The number of samples between the starts of consecutive windows.

    Parameters
    ----------
    window_size : int
        number of points of window size
    overlap : float
        percentage of overlap, value between 0 and 1 (exclusive)
        Default: 0
    step : int or None
        the step itself, as an alternative to ``overlap``
        Default: None

    Returns
    -------
    int
        number of samples
    """
    if step is None:
        return int(round(window_size)) if overlap == 0 else int(round(window_size * (1 - overlap)))
    if overlap != 0:
        raise ValueError("Pass either overlap or step, not both.")
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError(f"step must be a positive integer. Got {step!r}.")
    return int(step)


def signal_window_splitter(signal, window_size, overlap=0, step=None):
    """Splits the signal into windows.

    Parameters
    ----------
    signal : nd-array or pandas DataFrame
        input signal
    window_size : int
        number of points of window size
    overlap : float
        percentage of overlap, value between 0 and 1 (exclusive)
        Default: 0
    step : int or None
        number of points between the starts of consecutive windows, as an alternative to ``overlap``
        Default: None

    Returns
    -------
    list
        list of signal windows
    """
    if not isinstance(window_size, numbers.Integral):
        raise ValueError("window_size must be an integer.")
    step = window_step(window_size, overlap, step)
    if step == 0:
        raise ValueError(
            "Invalid overlap. Choose a lower overlap value.",
        )
    # Plain slicing goes by label, not by position, when a pandas index holds floats such as seconds
    rows = signal.iloc if isinstance(signal, (pd.DataFrame, pd.Series)) else signal
    return [rows[i : i + window_size] for i in range(0, len(signal) - window_size + 1, step)]


def merge_time_series(data, fs_resample, time_unit):
    """Time series data interpolation.

    Parameters
    ----------
    data : dict
        data to interpolate
    fs_resample :
        resample sampling frequency
    time_unit :
        number of timestamp units in one second, such as 1e9 for nanoseconds

    Returns
    -------
    DataFrame
        Interpolated data
    """

    # time interval for interpolation
    sensors_time = np.array([[dn.iloc[0, 0], dn.iloc[-1, 0]] for k, dn in data.items()])
    t0 = np.max(sensors_time[:, 0])
    tn = np.min(sensors_time[:, 1])
    step = (1 / fs_resample) * time_unit
    x_new = t0 + np.arange(int((tn - t0) / step)) * step

    # interpolation
    data_new = np.copy(x_new.reshape(len(x_new), 1))
    header_values = ["time"]
    for k, dn in data.items():
        header_values += [k + str(i) for i in range(1, np.shape(dn)[1])]
        data_new = np.hstack(
            (
                data_new,
                np.array(
                    [interp1d(dn.iloc[:, 0], dn.iloc[:, ax])(x_new) for ax in range(1, np.shape(dn)[1])],
                ).T,
            ),
        )

    return pd.DataFrame(data=data_new[:, 1:], columns=header_values[1:])


def correlated_features(
    features: pd.DataFrame,
    threshold: float = 0.95,
    method: str = "pearson",
    drop_correlated: bool = False,
) -> list[str] | tuple[list[str], pd.DataFrame]:
    """Identify and optionally remove highly correlated features from a
    DataFrame.

    This function computes the pairwise Pearson correlation of features using
    pandas.corr() and identifies features that have an absolute value of the
    correlation coefficient higher than the specified threshold. Supported
    methods are 'pearson', 'spearman', or 'kendall'.

    To drop the same features from training and test data, use
    :class:`tsfel.transformers.DropCorrelated` instead, which has fit and transform methods.

    Parameters
    ----------
    features : pd.DataFrame
        A DataFrame containing the feature data.
    threshold : float
        The correlation value for removing highly correlated features.
    method : str
        Method to compute correlation. Must be one of {'pearson', 'kendall', 'spearman'}
    drop_correlated : bool:
        If True, drop the highly correlated features from the DataFrame.

    Returns
    -------
    Union[List[str], Tuple[List[str], pd.DataFrame]]:
        - A list of names of highly correlated features.
        - If `drop_correlated` is True, a tuple containing the list of dropped feature names and a new DataFrame without
          those features. The input DataFrame is not modified.
    """

    corr_matrix = features.corr(method=method).abs()
    # Select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    # Find index and column name of features with correlation greater than the threshold
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]

    if drop_correlated:
        features = features.drop(columns=to_drop)

        return to_drop, features

    else:
        return to_drop
