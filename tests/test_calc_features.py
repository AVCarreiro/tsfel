import contextlib
import glob
import io
import os
import sys
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tsfel.feature_extraction import features as tsfel_features
from tsfel.feature_extraction.calc_features import (
    _in_notebook,
    calc_window_features,
    dataset_features_extractor,
    time_series_features_extractor,
)
from tsfel.feature_extraction.features_settings import get_features_by_domain, get_number_features, load_json
from tsfel.utils.add_personal_features import add_feature_json
from tsfel.utils.signal_processing import merge_time_series, signal_window_splitter


# Example of user preprocess sensor data
def pre_process(sensor_data):
    if "Accelerometer" in sensor_data:
        sensor_data["Accelerometer"].iloc[:, 1] = sensor_data["Accelerometer"].iloc[:, 1] * 10
    return sensor_data


# DATASET DIR
main_directory = os.path.join("tests", "tests_tools", "test_dataset", "")

# JSON DIR
# tsfel_path_json = tsfel.__path__[0] + os.sep + "feature_extraction" + os.sep + "features.json"
personal_path_json = os.path.join("tests", "tests_tools", "test_features.json")
personal_features_path = os.path.join(
    "tests",
    "tests_tools",
    "test_personal_features.py",
)

# DEFAULT PARAM for testing
time_unit = 1e9  # seconds
resample_rate = 30  # resample sampling frequency
window_size = 100  # number of points
overlap = 0  # varies between 0 and 1
search_criteria = ["Accelerometer.txt", "Gyroscope.txt"]
output_directory = str(Path.home()) + os.sep + "Documents" + os.sep + "tsfel_output" + os.sep
sensor_data = {}
key = "Accelerometer"
domains = ["statistical", "temporal", "spectral", "fractal"]

# Sorted, because glob returns folders in filesystem order, which differs between machines
folders = sorted(glob.glob(main_directory + "**/", recursive=True))
sensor_data[key] = pd.read_csv(folders[-1] + key + ".txt", header=None)


# Features Dictionary
# settings0 = json.load(open(tsfel_path_json))
settings2 = get_features_by_domain(domains[0])  # statistical
settings3 = get_features_by_domain(domains[1])  # temporal
settings4 = get_features_by_domain(domains[2])  # spectral
settings5 = get_features_by_domain(domains[3])  # fractal
settings6 = get_features_by_domain()

# Signal processing
data_new = merge_time_series(sensor_data, resample_rate, time_unit)
data_new = data_new[data_new.columns[:-1]]
windows = signal_window_splitter(data_new, window_size, overlap)

n_jobs = 1


class TestCalcFeatures(unittest.TestCase):
    def test_input_list_window_multi_axis_multi(self):
        # multi windows and multi axis
        # input: list
        features0 = time_series_features_extractor(
            settings6,
            windows,
            fs=resample_rate,
            n_jobs=n_jobs,
        )
        np.testing.assert_array_equal(
            features0.shape,
            (16, 468),
        )

    def test_input_array_window_tosplit_axis_single(self):
        # multiple windows and single axis
        # input: np.array
        features1 = time_series_features_extractor(
            settings6,
            data_new.values[:, 0],
            fs=resample_rate,
            n_jobs=n_jobs,
            window_size=window_size,
            overlap=overlap,
        )

        np.testing.assert_array_equal(
            features1.shape,
            (16, 156),
        )

    def test_input_series_window_tosplit_axis_single(self):
        # input: pd.series
        features2 = time_series_features_extractor(
            settings6,
            data_new.iloc[:, 0],
            fs=resample_rate,
            n_jobs=n_jobs,
            window_size=window_size,
            overlap=overlap,
        )

        np.testing.assert_array_equal(
            features2.shape,
            (16, 156),
        )

    def test_input_dataframe_window_single_axis_multi(self):
        # single window and multi axis
        # input: pd.DataFrame
        features3 = time_series_features_extractor(
            settings3,
            data_new,
            fs=resample_rate,
            n_jobs=n_jobs,
        )

        np.testing.assert_array_equal(
            features3.shape,
            (1, 42),
        )

    def test_input_array_window_single_axis_multi(self):
        # input: np.array
        features4 = time_series_features_extractor(
            settings4,
            data_new.values,
            fs=resample_rate,
            n_jobs=n_jobs,
        )

        np.testing.assert_array_equal(
            features4.shape,
            (1, 333),
        )

    def test_input_series_window_single_axis_single(self):
        # single window and single axis
        # input: pd.Series
        features5 = time_series_features_extractor(
            settings2,
            data_new.iloc[:, 0],
            fs=resample_rate,
            n_jobs=n_jobs,
        )

        np.testing.assert_array_equal(
            features5.shape,
            (1, 31),
        )

    def test_input_array_window_single_axis_single(self):
        # input: np.array
        features6 = time_series_features_extractor(
            settings5,
            data_new.values[:, 0],
            fs=resample_rate,
            n_jobs=n_jobs,
        )

        np.testing.assert_array_equal(
            features6.shape,
            (1, 6),
        )

    def test_low_sampling_frequency(self):
        # At low sampling frequency, rounding to 2 decimals gave duplicate frequency names and pandas raised
        features = time_series_features_extractor(settings4, data_new.values[:, 0], fs=1, n_jobs=n_jobs)
        self.assertTrue(features.columns.is_unique)

    def test_personal_features(self):
        # personal features
        settings1 = load_json(personal_path_json)
        add_feature_json(personal_features_path, personal_path_json)
        features7 = time_series_features_extractor(
            settings1,
            data_new.values[:, 0],
            fs=resample_rate,
            n_jobs=n_jobs,
            features_path=personal_features_path,
        )

        np.testing.assert_array_equal(
            features7.shape,
            (1, 160),
        )

    def test_features_are_evaluated_once_per_axis(self):
        # Univariate input used to evaluate every feature twice.
        calls = []

        def counting_feature(signal):
            calls.append(1)
            return 0

        config = {"statistical": {"Counting": {"function": "counting_feature", "parameters": "", "use": "yes"}}}
        tsfel_features.counting_feature = counting_feature
        try:
            calc_window_features(config, data_new.values[:, 0], resample_rate, verbose=0)
            calc_window_features(config, data_new.values[:, :2], resample_rate, verbose=0)
        finally:
            del tsfel_features.counting_feature

        np.testing.assert_array_equal(len(calls), 3)

    def test_get_number_features(self):
        feature_sets_size = [get_number_features(get_features_by_domain(domain)) for domain in domains]
        np.testing.assert_array_equal(
            feature_sets_size,
            [31, 14, 124, 6],  # 184 is the total
        )

    def test_dataset_extractor(self):

        # Dataset features extractor
        dataset_features_extractor(
            main_directory,
            settings4,
            search_criteria=search_criteria,
            time_unit=time_unit,
            resample_rate=resample_rate,
            window_size=window_size,
            overlap=overlap,
            pre_process=pre_process,
            output_directory=output_directory,
        )

    def test_in_notebook(self):
        self.assertFalse(_in_notebook())

        # get_ipython() returns the running shell; only kernel shells count as notebooks
        for shell, expected in [("ZMQInteractiveShell", True), ("Shell", True), ("TerminalInteractiveShell", False)]:
            with self.subTest(shell=shell):
                fake_ipython = types.SimpleNamespace(get_ipython=type(shell, (), {}))
                with mock.patch.dict(sys.modules, {"IPython": fake_ipython}):
                    self.assertEqual(_in_notebook(), expected)

    def test_progress_bar(self):
        # tqdm writes the bar to stderr and verbose=0 silences it. One window shows a bar over the
        # features; several windows show a bar over the windows.
        x = data_new.values[:, 0]
        for unit, kwargs in [("feature", {}), ("window", {"window_size": window_size, "n_jobs": None})]:
            for verbose in (1, 0):
                with self.subTest(unit=unit, verbose=verbose):
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        time_series_features_extractor(settings2, x, fs=resample_rate, verbose=verbose, **kwargs)
                    if verbose:
                        self.assertIn("Extracting features: 100%", stderr.getvalue())
                        self.assertIn(f"{unit}/s", stderr.getvalue())
                    else:
                        self.assertNotIn("Extracting features", stderr.getvalue())

    def test_missing_values(self):
        # A missing value gives NaN for its own window and channel only, and one warning
        clean = np.random.default_rng(0).standard_normal((3, 200, 2))
        damaged = clean.copy()
        damaged[1, 50, 0] = np.nan
        damaged[2, 10, 1] = np.inf
        expected = time_series_features_extractor(settings6, list(clean), fs=100, verbose=0, n_jobs=None)
        first = expected.columns.str.startswith("0_")
        expected.loc[1, first] = np.nan
        expected.loc[2, ~first] = np.nan

        for jobs in (None, 2):
            with self.subTest(n_jobs=jobs):
                with self.assertWarnsRegex(UserWarning, "missing or infinite values") as caught:
                    features = time_series_features_extractor(settings6, list(damaged), fs=100, verbose=0, n_jobs=jobs)
                self.assertEqual(sum("missing or infinite" in str(w.message) for w in caught.warnings), 1)
                pd.testing.assert_frame_equal(features, expected)

    def test_missing_values_in_single_window(self):
        window = data_new.values[:200].copy()
        window[5, 0] = np.nan
        for extract in (time_series_features_extractor, calc_window_features):
            with self.subTest(extract=extract.__name__):
                with self.assertWarnsRegex(UserWarning, "missing or infinite values") as caught:
                    features = extract(settings2, window, resample_rate, verbose=0)
                self.assertEqual(caught.filename, __file__)
                np.testing.assert_array_equal(features.isna().all(), features.columns.str.startswith("0_"))

    def test_missing_values_in_personal_features(self):
        # Personal features may handle missing values themselves, so they receive the signal as it is
        def nan_mean(signal):
            return np.nanmean(signal)

        config = {"statistical": {"Nan mean": {"function": "nan_mean", "parameters": "", "use": "yes"}}}
        with (
            mock.patch.object(tsfel_features, "nan_mean", nan_mean, create=True),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error")
            features = calc_window_features(config, np.array([1.0, np.nan, 3.0]), 100, verbose=0)
        self.assertEqual(features.iloc[0, 0], 2)

    def test_short_windows(self):
        rng = np.random.default_rng(0)
        full = time_series_features_extractor(settings2 | settings3, rng.standard_normal(200), fs=100, verbose=0)
        # ECDF returns one value per sample, up to 10
        columns = {name for name in full.columns if not name.startswith("0_ECDF_")}
        for length in range(1, 12):
            short = list(rng.standard_normal((2, length)))
            with self.subTest(length=length):
                with self.assertWarnsRegex(UserWarning, "too short for these features.*LPCC") as caught:
                    features = time_series_features_extractor(settings6, short, fs=100, verbose=0, n_jobs=None)
                self.assertEqual(sum("too short" in str(w.message) for w in caught.warnings), 1)
                self.assertTrue(all(dtype.kind in "if" for dtype in features.dtypes))
                self.assertLessEqual(columns, set(features.columns))
                self.assertEqual(features.filter(like="LPCC").shape, (2, 12))
                self.assertTrue(features.filter(like="LPCC").isna().all(axis=None))
                np.testing.assert_allclose(features["0_Mean"], np.mean(short, axis=1))

    def test_short_window_with_missing_value(self):
        with self.assertWarnsRegex(UserWarning, "missing or infinite values"):
            features = time_series_features_extractor(settings6, np.array([1.0, np.nan, 3.0]), fs=100, verbose=0)
        self.assertTrue(features.isna().all(axis=None))

    def test_other_errors_are_raised(self):
        def config(function, **parameters):
            return {"spectral": {"Feature": {"function": function, "parameters": parameters, "use": "yes"}}}

        def personal(signal):
            raise ValueError("personal")

        def only_noise(signal):
            if np.all(signal == 1):
                raise ValueError("not about the length")
            return 0

        only_noise.__module__ = tsfel_features.__name__
        with mock.patch.multiple(tsfel_features, create=True, personal=personal, only_noise=only_noise):
            for settings, error in [
                (config("tsfel.lpcc", wrong=1), TypeError),
                (config("personal"), ValueError),
                (config("only_noise"), ValueError),
            ]:
                with self.subTest(error=error), self.assertRaises(error):
                    calc_window_features(settings, np.ones(5), 100, verbose=0)


if __name__ == "__main__":
    unittest.main()
