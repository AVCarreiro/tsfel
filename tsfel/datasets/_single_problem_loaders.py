"""Convenience methods to load single problem datasets.

Mainly for testing and supporting the documentation.
"""

import io
import os
import shutil
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_ROOT_DIR = os.path.join(os.path.expanduser("~"), ".tsfel")


def _download_dataset(url):
    # Imported here, as only downloads need it and it is slow to import
    import requests

    warnings.warn("The dataset is not in the cache folder. Downloading it...", UserWarning)
    response = requests.get(url)
    response.raise_for_status()
    return response.content


def load_biopluxecg(use_cache=True) -> pd.Series:
    """Load an example single-lead ECG signal collected using BioSignalsPlux.

    Parameters
    ----------
    use_cache : bool, default=True
        If True, caches a local copy of the dataset in the user's home directory.

    Returns
    -------
    X : np.ndarray
        The time series data.

    Notes
    -----
    The signal is sampled at 100 Hz and has a duration of 10 s.

    Examples
    --------
    >>> from tsfel.datasets import load_biopluxecg
    >>> X = load_biopluxecg()
    """

    REF_URL = (
        "https://raw.githubusercontent.com/hgamboa/novainstrumentation/master/novainstrumentation/data/cleanecg.txt"
    )
    cache_dir = os.path.join(CACHE_ROOT_DIR, "BioPluxECG")

    file_path = os.path.join(cache_dir, "biopluxecg.txt")

    if not os.path.exists(file_path) or not use_cache:
        content = _download_dataset(REF_URL)
        np.loadtxt(io.BytesIO(content))  # raises an error for a damaged file, before it is saved
        os.makedirs(cache_dir, exist_ok=True)
        Path(file_path).write_bytes(content)

    X = np.loadtxt(file_path)[1]
    X = pd.Series(X, name="LeadII")

    return X


def _get_uci_train_test_splits(
    dataset_dir: str,
    data_modality: list[pd.DataFrame],
    split: str,
) -> (list[pd.DataFrame], np.ndarray):

    raw_signals_split_dir = os.path.join(dataset_dir, "UCI HAR Dataset", split, "Inertial Signals")
    raw_signals_split_label_path = os.path.join(dataset_dir, "UCI HAR Dataset", split, f"y_{split}.txt")
    _, _, filenames = next(os.walk(raw_signals_split_dir), (None, None, []))

    columns = [
        filename[: -len(f"{split}.txt")] if filename.endswith(f"{split}.txt") else filename for filename in filenames
    ]
    filtered_columns = [
        col for col in columns if not data_modality or any(substring in col for substring in data_modality)
    ]

    data = {col: np.loadtxt(os.path.join(raw_signals_split_dir, f"{col}{split}.txt")) for col in columns}
    X = [
        pd.DataFrame({col: data[col][i] for col in filtered_columns}) for i in range(data[filtered_columns[0]].shape[0])
    ]
    y = np.loadtxt(raw_signals_split_label_path)

    return X, y


def get_uci_splits(cache_dir, data_modality):
    return (_get_uci_train_test_splits(cache_dir, data_modality, split) for split in ["train", "test"])


# TODO: Write a parser for this dataset.
def load_ucihar(use_cache=True, data_modality=None) -> (list[pd.DataFrame], np.ndarray, list[pd.DataFrame], np.ndarray):
    """Loads the Human Activity Recognition Using Smartphones dataset from the
    UC Irvine Machine Learning Repository [1]_. Retrieves the raw inertial data
    for both the training and test sets.

    Parameters
    ----------
    use_cache: bool, default=True
        If True, caches a local copy of the dataset in the user's home directory.

    data_modality: None or list of data modalities, default=None
        If set to None, all available data modalities are loaded. Otherwise,
        only the specified modalities are loaded. The supported modalities are
        defined as "body_acc," "body_gyro," and "total_acc".

    Returns
    -------
    X_train : list
        A list of DataFrames containing windows of multivariate time series
        from the training set. The number of channels (columns) in each
        DataFrame depends on the `data_modality`.

    y_train : ndarray
        The corresponding labels for the training set.

    X_test : list
        A list of DataFrames containing windows of multivariate time series
        from the test set. The number of channels (columns) in each
        DataFrame depends on the `data_modality`.

    y_test : ndarray
        The corresponding labels for the test set.

    Notes
    -----
    The signal is sampled at 50 Hz, and it's divided in short fixed-size
    windows.

    .. versionadded:: 0.1.8

    Examples
    --------
    >>> from tsfel.datasets import load_ucihar
    >>> X_train, y_train, X_test, y_test = load_ucihar()

    References
    ----------
    .. [1] Anguita, D., et. al (2013). A Public Domain Dataset for Human
       Activity Recognition using Smartphones. The European Symposium on
       Artificial Neural Networks.
    """

    data_modality = [] if data_modality is None else data_modality
    cache_dir = os.path.join(CACHE_ROOT_DIR, "UCIHAR")
    REF_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"

    if not isinstance(data_modality, list):
        raise ValueError("data_modality must be a list of strings.")

    if not all(
        any(element.startswith(prefix) for prefix in ["body_acc", "body_gyro", "total_acc"])
        for element in data_modality
    ):
        raise ValueError("Elements of the list should be `body_acc`, `body_gyro`, or `total_acc`")

    dataset_dir = os.path.join(cache_dir, "UCI HAR Dataset")

    if not os.path.exists(dataset_dir) or not use_cache:
        content = _download_dataset(REF_URL)
        os.makedirs(cache_dir, exist_ok=True)
        # Moved when complete, so that an interrupted extraction does not count as cached
        with tempfile.TemporaryDirectory(dir=cache_dir) as folder:
            with zipfile.ZipFile(io.BytesIO(content)) as zip_ref:
                zip_ref.extractall(folder)
            shutil.rmtree(dataset_dir, ignore_errors=True)
            os.replace(os.path.join(folder, "UCI HAR Dataset"), dataset_dir)

    (X_train, y_train), (X_test, y_test) = get_uci_splits(cache_dir, data_modality)

    return X_train, y_train, X_test, y_test
