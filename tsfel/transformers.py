"""Transformers that use TSFEL in scikit-learn pipelines."""

import numpy as np
import pandas as pd
import scipy.stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_array, check_is_fitted

from tsfel.feature_extraction.calc_features import time_series_features_extractor
from tsfel.feature_extraction.features_settings import get_features_by_domain
from tsfel.feature_sets import FeatureSet, _join
from tsfel.utils.signal_processing import _as_pandas

try:
    from sklearn.utils.validation import validate_data

    _ANY_VALUE = {"ensure_all_finite": False}
except ImportError:  # scikit-learn < 1.6
    _ANY_VALUE = {"force_all_finite": False}

    def validate_data(estimator, X="no_validation", y="no_validation", **kwargs):
        if "ensure_all_finite" in kwargs:
            kwargs["force_all_finite"] = kwargs.pop("ensure_all_finite")
        return estimator._validate_data(X, y, **kwargs)


class _AllowsMissingValues:
    """Tells scikit-learn that a transformer accepts missing values."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _more_tags(self):  # scikit-learn < 1.6
        return {"allow_nan": True}


class TSFELTransformer(_AllowsMissingValues, TransformerMixin, BaseEstimator):
    """Extract features from windows of time series, as a scikit-learn transformer.

    Every transform returns the same features in the same order as learned by ``fit``, so that a
    model trained on them keeps working.

    Parameters
    ----------
    config : str, list, dict, FeatureSet or None, default=None
        The features to extract: the domains accepted by :func:`tsfel.get_features_by_domain`, or
        the dictionary that it returns. None means the statistical, temporal and spectral domains.
        A :class:`tsfel.FeatureSet` adds custom features, alone or in a list with domains, such as
        ``["statistical", "spectral", my_features]``. Its features are extracted from the raw signal only.
    fs : float or None, default=None
        Sampling frequency of the signals. None means the one in the configuration.
    representations : str or sequence of str, default=("raw",)
        One or more of ``"raw"`` for the features of the signal, ``"diff"`` for the features of its differences, and
        ``"direction_free"`` for the features of signals that do not depend on the angle at which a motion sensor is
        worn. The last one needs ``triads``, see :ref:`direction_free`.
    triads : dict or None, default=None
        The three channels of each motion sensor, for the ``"direction_free"`` representation, such as
        ``{"acc": ["acc_x", "acc_y", "acc_z"]}``. The first sensor must be an accelerometer whose signal includes gravity.
    stable_names : bool, default=False
        Whether to name the spectrogram and wavelet features by position instead of by frequency.
    channel_names : list of str or None, default=None
        Names of the channels. None means the columns of the windows if they are DataFrames, and
        otherwise the position of the channel.
    n_jobs : int or None, default=None
        The number of threads for windows of equal length, or of worker processes for other windows.
        None means 1, and -1 means all processors.
    verbose : int, default=0
        1 shows a progress bar.

    Attributes
    ----------
    feature_names_out_ : np.ndarray of str
        The names of the extracted features.
    n_features_in_ : int
        The number of samples per window seen by ``fit``. Only set for arrays and DataFrames.

    Notes
    -----
    ``X`` holds one window per row. It can be

    - a 2D array or DataFrame of shape (windows, samples),
    - a 3D array of shape (windows, samples, channels), or
    - a list of windows, each an array or DataFrame of shape (samples,) or (samples, channels).
      The windows of a list may have different lengths.

    Polars and Arrow tables are accepted wherever DataFrames are.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.linear_model import LogisticRegression
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> import tsfel
    >>> t = np.arange(200) / 100
    >>> X = np.array([np.sin(2 * np.pi * f * t) for f in (2, 3, 20, 21)])
    >>> y = ["slow", "slow", "fast", "fast"]
    >>> model = make_pipeline(tsfel.TSFELTransformer("spectral", fs=100), StandardScaler(), LogisticRegression())
    >>> print(model.fit(X, y).predict([np.sin(2 * np.pi * 2.5 * t)])[0])
    slow
    """

    def __init__(
        self,
        config=None,
        *,
        fs=None,
        representations=("raw",),
        triads=None,
        stable_names=False,
        channel_names=None,
        n_jobs=None,
        verbose=0,
    ):
        self.config = config
        self.fs = fs
        self.representations = representations
        self.triads = triads
        self.stable_names = stable_names
        self.channel_names = channel_names
        self.n_jobs = n_jobs
        self.verbose = verbose

    def fit(self, X, y=None):
        """Learn the names of the features.

        Parameters
        ----------
        X : array-like or list
            The windows.
        y : None
            Ignored.

        Returns
        -------
        TSFELTransformer
            The fitted transformer.
        """
        windows = self._windows(X, reset=True)
        # The number of spectrogram features grows with the length of the window
        longest = max(windows, key=len)
        self.feature_names_out_ = self._extract([longest], verbose=0).columns.to_numpy(dtype=object)
        return self

    def transform(self, X):
        """Extract the features.

        Parameters
        ----------
        X : array-like or list
            The windows.

        Returns
        -------
        np.ndarray
            One row per window and one column per feature. Features that a window does not allow are NaN.
        """
        check_is_fitted(self)
        features = self._extract(self._windows(X, reset=False), verbose=self.verbose)
        known = features.columns.intersection(self.feature_names_out_)
        if len(known) == 0:
            raise ValueError(
                "The windows give none of the features seen in fit. Check the channel names and the configuration."
            )
        return features.reindex(columns=self.feature_names_out_).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        """The names of the extracted features.

        Parameters
        ----------
        input_features : None
            Ignored.

        Returns
        -------
        np.ndarray of str
            The names, in the order of the columns.
        """
        check_is_fitted(self)
        return self.feature_names_out_

    def _windows(self, X, reset):
        """Convert the input to a list of windows, and learn or check the channels."""
        X = [_as_pandas(window) for window in X] if isinstance(X, (list, tuple)) else _as_pandas(X)
        is_list = isinstance(X, (list, tuple)) and len(X) > 0 and np.ndim(X[0]) > 0
        if is_list and (hasattr(X[0], "shape") or np.ndim(X[0]) > 1 or len({len(window) for window in X}) > 1):
            channels = [tuple(window.columns) if isinstance(window, pd.DataFrame) else None for window in X]
            if len(set(channels)) > 1:
                raise ValueError("All windows need the same columns.")
            windows = [check_array(w, ensure_2d=False, dtype=float, **_ANY_VALUE) for w in X]
            if len({w.shape[1:] for w in windows}) > 1 or windows[0].ndim > 2:
                raise ValueError("Each window needs shape (samples,) or (samples, channels), with the same channels.")
            names = channels[0]
        else:
            X = validate_data(self, X, reset=reset, dtype=float, allow_nd=True, ensure_all_finite=False)
            if X.ndim > 3:
                raise ValueError(f"X needs 2 or 3 dimensions. Got {X.ndim}.")
            windows, names = list(X), None

        n_channels = 1 if windows[0].ndim == 1 else windows[0].shape[1]
        names = list(names or range(n_channels)) if self.channel_names is None else list(self.channel_names)
        if len(names) != n_channels:
            raise ValueError(f"channel_names has {len(names)} names, but the windows have {n_channels} channels.")
        if reset:
            self._channels = names
        elif names != self._channels:
            raise ValueError(f"The windows have channels {names}, but fit saw {self._channels}.")
        return windows

    def _extract(self, windows, verbose):
        config = self.config
        sets = [part for part in (config if isinstance(config, list) else [config]) if isinstance(part, FeatureSet)]
        custom = [s.extract(windows, self.fs, channel_names=self._channels, n_jobs=self.n_jobs) for s in sets]
        if sets:
            config = [part for part in config if not isinstance(part, FeatureSet)] if isinstance(config, list) else []
            if not config:
                return _join(custom)
        config = config if isinstance(config, dict) else get_features_by_domain(config)
        table = time_series_features_extractor(
            config,
            windows,
            fs=self.fs,
            header_names=self._channels,
            representations=self.representations,
            triads=self.triads,
            stable_names=self.stable_names,
            n_jobs=self.n_jobs,
            verbose=verbose,
        )
        return _join([table, *custom]) if custom else table


class DropCorrelated(_AllowsMissingValues, SelectorMixin, BaseEstimator):
    """Drop features that are highly correlated with an earlier feature.

    The features to drop are learned by ``fit``, so that training and test data keep the same ones.

    Parameters
    ----------
    threshold : float, default=0.95
        Features whose absolute correlation with an earlier feature is higher than this are dropped.
    method : {"pearson", "spearman", "kendall"}, default="pearson"
        The correlation coefficient.

    Attributes
    ----------
    support_ : np.ndarray of bool
        Which features are kept.
    n_features_in_ : int
        The number of features seen by ``fit``.
    """

    def __init__(self, threshold=0.95, *, method="pearson"):
        self.threshold = threshold
        self.method = method

    def fit(self, X, y=None):
        """Learn which features to keep.

        Parameters
        ----------
        X : array-like of shape (samples, features)
            The features. Missing values are left out of each correlation.
        y : None
            Ignored.

        Returns
        -------
        DropCorrelated
            The fitted transformer.
        """
        X = validate_data(self, X, dtype=float, ensure_all_finite="allow-nan")
        if self.method == "pearson" and not np.isnan(X).any():
            self.support_ = ~_correlated_with_earlier(X, self.threshold)
        else:
            correlation = pd.DataFrame(X).corr(method=self.method).abs().to_numpy()
            self.support_ = ~(np.triu(correlation, k=1) > self.threshold).any(axis=0)
        return self

    def _get_support_mask(self):
        check_is_fitted(self)
        return self.support_


class SelectRelevant(_AllowsMissingValues, SelectorMixin, BaseEstimator):
    """Keep the features that are related to the target.

    Each feature is tested on its own with a rank test, which does not assume a distribution:
    Kruskal-Wallis for classes, and Spearman's correlation for numbers. The Benjamini-Hochberg
    procedure then limits the expected share of irrelevant features among the ones that are kept.
    Use it inside a pipeline, so that the test data does not influence the selection.

    Parameters
    ----------
    fdr : float, default=0.05
        The expected share of irrelevant features among the ones that are kept.
    task : {"auto", "classification", "regression"}, default="auto"
        What ``y`` is. ``"auto"`` means regression if ``y`` holds numbers with decimals, and
        classification otherwise. It raises an error for more than 10 different whole numbers, which
        may be classes or a quantity such as an age.
    min_features : int, default=10
        The number of features with the lowest p-values that are kept in any case. With little
        training data, no feature may pass the test, and the next step of a pipeline would fail.

    Attributes
    ----------
    pvalues_ : np.ndarray
        The p-value of each feature. It is 1 for features that are constant or have too few values.
    support_ : np.ndarray of bool
        Which features are kept.
    n_features_in_ : int
        The number of features seen by ``fit``.
    """

    def __init__(self, fdr=0.05, *, task="auto", min_features=10):
        self.fdr = fdr
        self.task = task
        self.min_features = min_features

    def fit(self, X, y):
        """Learn which features to keep.

        Parameters
        ----------
        X : array-like of shape (samples, features)
            The features. Missing values are left out of the test.
        y : array-like of shape (samples,)
            The target.

        Returns
        -------
        SelectRelevant
            The fitted transformer.
        """
        if self.task not in ("auto", "classification", "regression"):
            raise ValueError(f"task must be 'auto', 'classification' or 'regression'. Got {self.task!r}.")
        X, y = validate_data(self, X, y, dtype=float, ensure_all_finite="allow-nan")
        task = self.task
        if task == "auto":
            task = "regression" if type_of_target(y).startswith("continuous") else "classification"
            if task == "classification" and np.issubdtype(y.dtype, np.number) and len(np.unique(y)) > 10:
                raise ValueError(
                    f"y has {len(np.unique(y))} different whole numbers. Pass task='regression' if they are a quantity, "
                    "or task='classification' if each one is a class."
                )
        if task == "classification":
            y = np.unique(y, return_inverse=True)[1]
            test = _kruskal
        else:
            test = _spearman

        valid = ~np.isnan(X)
        complete = valid.all(axis=0)
        self.pvalues_ = np.ones(X.shape[1])
        if complete.any():
            self.pvalues_[complete] = test(X[:, complete], y)
        for column in np.flatnonzero(~complete):
            rows = valid[:, column]
            self.pvalues_[column] = test(X[rows][:, [column]], y[rows])[0]

        # Benjamini-Hochberg: keep the features up to the last one below the rising limit
        order = np.argsort(self.pvalues_, kind="stable")
        below = np.flatnonzero(self.pvalues_[order] <= self.fdr * np.arange(1, len(order) + 1) / len(order))
        n_selected = max(below[-1] + 1 if below.size else 0, self.min_features)
        self.support_ = np.zeros(len(order), dtype=bool)
        self.support_[order[:n_selected]] = True
        return self

    def _get_support_mask(self):
        check_is_fitted(self)
        return self.support_

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags

    def _more_tags(self):  # scikit-learn < 1.6
        return {"allow_nan": True, "requires_y": True}


def _correlated_with_earlier(X, threshold, block=1000):
    """Whether the Pearson correlation of each column of X with an earlier column exceeds the threshold.

    It works in blocks of columns, because the full matrix of the features of many channels does not fit in memory.
    """
    lowest, highest = X.min(axis=0), X.max(axis=0)
    varies = np.flatnonzero(highest > lowest)  # the correlation with a constant is not defined
    correlated = np.zeros(X.shape[1], dtype=bool)
    # The scale keeps the squares of very large and very small values within range
    Z = X[:, varies] / np.maximum(np.abs(lowest), np.abs(highest))[varies]
    Z -= Z.mean(axis=0)
    norm = np.sqrt((Z**2).sum(axis=0))
    Z = np.divide(Z, norm, out=np.zeros_like(Z), where=norm > 0)
    for start in range(0, len(varies), block):
        stop = start + block
        above = np.abs(Z[:, :stop].T @ Z[:, start:stop]) > threshold
        # Only pairs with an earlier column count
        correlated[varies[start:stop]] = np.triu(above, k=1 - start).any(axis=0)
    return correlated


def _kruskal(X, y):
    """p-value of the Kruskal-Wallis test of each column of X between the classes in y."""
    n = len(X)
    counts = np.bincount(y) if n else np.array([])
    n_classes = np.count_nonzero(counts)
    if n_classes < 2 or n < 3:
        return np.ones(X.shape[1])
    ranks = scipy.stats.rankdata(X, axis=0)
    total = ((ranks - (n + 1) / 2) ** 2).sum(axis=0)
    between = sum(counts[c] * (ranks[y == c].mean(axis=0) - (n + 1) / 2) ** 2 for c in np.flatnonzero(counts))
    statistic = (n - 1) * np.divide(between, total, out=np.zeros(X.shape[1]), where=total > 0)
    return scipy.stats.chi2.sf(statistic, n_classes - 1)


def _spearman(X, y):
    """p-value of Spearman's correlation of each column of X with y."""
    n = len(X)
    if n < 3:
        return np.ones(X.shape[1])
    ranks = scipy.stats.rankdata(X, axis=0) - (n + 1) / 2
    target = scipy.stats.rankdata(y) - (n + 1) / 2
    scale = np.sqrt((ranks**2).sum(axis=0) * (target**2).sum())
    r = np.divide(target @ ranks, scale, out=np.zeros(X.shape[1]), where=scale > 0)
    r = np.clip(r, -1, 1)
    with np.errstate(divide="ignore"):
        t = r * np.sqrt((n - 2) / ((1 - r) * (1 + r)))
    return 2 * scipy.stats.t.sf(np.abs(t), n - 2)
