import contextlib
import glob
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import tracemalloc
import types
import unittest
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tsfel.feature_extraction import calc_features
from tsfel.feature_extraction import features as tsfel_features
from tsfel.feature_extraction.calc_features import (
    _in_notebook,
    calc_window_features,
    dataset_features_extractor,
    time_series_features_extractor,
)
from tsfel.feature_extraction.features_settings import (
    get_features_by_domain,
    get_features_by_tag,
    get_number_features,
    load_json,
)
from tsfel.utils.add_personal_features import add_feature_json
from tsfel.utils.calculate_complexity import compute_complexity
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

    def test_list_of_recordings_with_window_size(self):
        # The list was split instead of each recording, which gave a wrong table
        recording = data_new.values[:, 0]
        kwargs = {"fs": resample_rate, "window_size": window_size, "n_jobs": None, "verbose": 0}
        for signal in (recording, data_new):
            with self.subTest(type=type(signal)), self.assertRaisesRegex(ValueError, "a list of signals"):
                time_series_features_extractor(settings3, [signal] * window_size, **kwargs)
        expected = time_series_features_extractor(settings3, recording, **kwargs)
        pd.testing.assert_frame_equal(time_series_features_extractor(settings3, recording.tolist(), **kwargs), expected)

    def test_low_sampling_frequency(self):
        # At low sampling frequency, rounding to 2 decimals gave duplicate frequency names and pandas raised
        features = time_series_features_extractor(settings4, data_new.values[:, 0], fs=1, n_jobs=n_jobs)
        self.assertTrue(features.columns.is_unique)

    def test_invalid_arguments_raise_errors(self):
        # SystemExit is not an Exception, so it closed programs that handle errors
        x = data_new.values[:, 0]
        for kwargs in ({"window_size": 10.5}, {"window_size": 10, "overlap": 0.99}, {"window_size": len(x) + 1}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                time_series_features_extractor(settings3, x, fs=resample_rate, n_jobs=None, verbose=0, **kwargs)
        with self.assertRaisesRegex(ValueError, "n_jobs"):
            time_series_features_extractor(settings3, x, fs=resample_rate, window_size=window_size, n_jobs="all")
        with self.assertRaisesRegex(ValueError, "No valid tag"):
            get_features_by_tag("unknown")

    def test_integers_of_numpy_and_negative_n_jobs(self):
        x = data_new.values[:300, 0]
        tables = [
            time_series_features_extractor(settings3, x, fs=resample_rate, window_size=size, n_jobs=jobs, verbose=0)
            for size, jobs in [(100, None), (np.int64(100), np.int64(1)), (100, -2)]
        ]
        self.assertEqual(len(tables[0]), 3)
        for table in tables[1:]:
            pd.testing.assert_frame_equal(table, tables[0])

    def test_personal_features(self):
        # personal features
        settings1 = load_json(personal_path_json)
        with tempfile.TemporaryDirectory() as folder:  # a copy, because the function changes the file
            add_feature_json(personal_features_path, shutil.copy(personal_path_json, folder))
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

    def test_fs_does_not_change_config(self):
        # Passing fs used to overwrite the fs stored in the config, so later calls without fs reused it
        config = get_features_by_domain("spectral")
        stored_fs = {
            name: feat["parameters"]["fs"] for name, feat in config["spectral"].items() if "fs" in feat["parameters"]
        }
        self.assertTrue(stored_fs)

        time_series_features_extractor(config, data_new.values[:, 0], fs=1, verbose=0)

        self.assertEqual(
            {name: feat["parameters"]["fs"] for name, feat in config["spectral"].items() if "fs" in feat["parameters"]},
            stored_fs,
        )

    def test_number_of_personal_features(self):
        code = """
from tsfel import set_domain

@set_domain("domain", "new_domain")
def one(signal):
    return signal.max()

@set_domain("domain", "new_domain")
def three(signal, fs):
    return tuple(signal[:3])
"""
        with tempfile.TemporaryDirectory() as folder:
            features_path, json_path = os.path.join(folder, "number_of_features.py"), os.path.join(folder, "mine.json")
            Path(features_path).write_text(code)
            Path(json_path).write_text("{}")
            add_feature_json(features_path, json_path)
            self.assertEqual(get_number_features(load_json(json_path)), 4)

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

    def test_dataset_extractor_skips_other_files(self):
        recording = pd.DataFrame({"time": np.arange(300) * 1e9 / 30, "x": np.sin(np.arange(300))})
        with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as output:
            recording.to_csv(Path(data, "x.csv"), header=False, index=False)
            Path(data, "uneven.csv").write_text("1,2\n3,4,5\n")
            Path(data, "empty.txt").touch()
            Path(data, "notes.txt").write_text("Recorded on Monday\nLeft wrist\n")
            with self.assertWarnsRegex(UserWarning, "not a table") as caught:
                dataset_features_extractor(data, settings3, output_directory=output, n_jobs=None, verbose=0)
            self.assertEqual(sum("not a table" in str(w.message) for w in caught.warnings), 2)
            (file,) = Path(output).rglob("Features.csv")
            self.assertEqual(pd.read_csv(file, index_col=0).shape, (2, 14))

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

    def test_errors_in_worker_processes_are_raised(self):
        config = {"statistical": {"Mean": {"function": "tsfel.calc_mean", "parameters": {"wrong": 1}, "use": "yes"}}}
        with self.assertRaisesRegex(TypeError, "wrong"):
            time_series_features_extractor(config, windows, fs=resample_rate, verbose=0, n_jobs=2)

    def test_input_series_with_its_own_index(self):
        # A slice of a longer signal has no label 0
        signal = data_new.iloc[:, 0]
        expected = time_series_features_extractor(settings3, signal[100:].values, fs=resample_rate, verbose=0)
        features = time_series_features_extractor(settings3, signal[100:], fs=resample_rate, verbose=0)
        pd.testing.assert_frame_equal(features, expected)

    def test_dataset_extractor_with_one_file_name(self):
        with tempfile.TemporaryDirectory() as output:
            for name, criteria in [("text", "Accelerometer.txt"), ("list", ["Accelerometer.txt"])]:
                dataset_features_extractor(
                    main_directory, settings3, search_criteria=criteria, output_directory=f"{output}/{name}/", verbose=0
                )
            text, expected = (sorted(Path(output, name).rglob("Features.csv")) for name in ("text", "list"))
            self.assertGreater(len(expected), 0)
            self.assertEqual([f.read_text() for f in text], [f.read_text() for f in expected])

    def test_dataset_extractor_skips_short_recordings(self):
        recording = pd.DataFrame({"time": np.arange(300) * 1e9 / 30, "x": np.sin(np.arange(300))})
        with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as output:
            for folder, n_samples in [("a", 300), ("b", 50), ("c", 300)]:
                Path(data, folder).mkdir()
                recording[:n_samples].to_csv(Path(data, folder, "x.csv"), header=False, index=False)
            with self.assertWarnsRegex(UserWarning, "fewer than one window of 100"):
                dataset_features_extractor(data, settings3, output_directory=output, n_jobs=None, verbose=0)
            self.assertEqual(sorted(f.parent.name for f in Path(output).rglob("Features.csv")), ["a", "c"])

    def test_dataset_extractor_keeps_folders_apart(self):
        recording = pd.DataFrame({"time": np.arange(300) * 1e9 / 30, "x": np.sin(np.arange(300))})
        folders = ["a b", "ab"] if sys.platform == "win32" else ["a b", "ab", "a:b"]
        with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as output:
            for folder in folders:
                Path(data, folder).mkdir()
                recording.to_csv(Path(data, folder, "x.csv"), header=False, index=False)
            dataset_features_extractor(data, settings3, output_directory=output, n_jobs=None, verbose=0)
            self.assertEqual({f.parent.name for f in Path(output).rglob("Features.csv")}, set(folders))

    def test_dataset_extractor_skips_sensors_without_common_time(self):
        with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as output:
            for folder, delay in [("a", 0), ("b", 60), ("c", 0)]:
                Path(data, folder).mkdir()
                for name, start in [("x", 0), ("y", delay)]:
                    recording = pd.DataFrame({"time": (start + np.arange(300) / 30) * 1e9, "x": np.sin(np.arange(300))})
                    recording.to_csv(Path(data, folder, f"{name}.csv"), header=False, index=False)
            with self.assertWarnsRegex(UserWarning, "0 samples after resampling"):
                dataset_features_extractor(data, settings3, output_directory=output, n_jobs=None, verbose=0)
            self.assertEqual(sorted(f.parent.name for f in Path(output).rglob("Features.csv")), ["a", "c"])

    def test_in_notebook(self):
        self.assertFalse(_in_notebook())

        # get_ipython() returns the running shell; only kernel shells count as notebooks
        for shell, expected in [("ZMQInteractiveShell", True), ("Shell", True), ("TerminalInteractiveShell", False)]:
            with self.subTest(shell=shell):
                fake_ipython = types.SimpleNamespace(get_ipython=type(shell, (), {}))
                with mock.patch.dict(sys.modules, {"IPython": fake_ipython}):
                    self.assertEqual(_in_notebook(), expected)

    def test_dataset_extractor_saves_inside_the_output_folder(self):
        recording = pd.DataFrame({"time": np.arange(300) * 1e9 / 30, "x": np.sin(np.arange(300))})
        kwargs = {"n_jobs": None, "verbose": 0}
        start = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "data", "a").mkdir(parents=True)
            Path(folder, "work").mkdir()
            recording.to_csv(Path(folder, "data", "a", "x.csv"), header=False, index=False)
            try:
                for i, data in enumerate(("data", "../data", os.path.join(folder, "data"))):
                    os.chdir(Path(folder, "work") if data == "../data" else folder)
                    for end in ("", "/"):
                        output = Path(folder, f"out{i}{len(end)}")
                        with self.subTest(data=data, end=end):
                            dataset_features_extractor(data, settings3, output_directory=f"{output}{end}", **kwargs)
                            self.assertEqual(len(list(output.rglob("data/a/Features.csv"))), 1)
            finally:
                os.chdir(start)

    def test_complexity_times_each_length_on_its_own(self):
        clock = [0.0]

        def extract(config, signal, fs, **kwargs):
            clock[0] += len(signal)

        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch("tsfel.feature_extraction.calc_features.calc_window_features", extract),
            mock.patch("tsfel.utils.calculate_complexity.time.time", lambda: clock[0]),
            mock.patch("tsfel.utils.calculate_complexity.find_best_curve", return_value="linear") as find_best_curve,
        ):
            path = os.path.join(folder, "features.json")
            Path(path).write_text('{"statistical": {"feature": {}}}')
            compute_complexity("feature", "statistical", path)
        lengths, times = find_best_curve.call_args.args
        np.testing.assert_array_equal(times, lengths.astype(int))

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

    def test_batched_extraction_matches_per_window(self):
        # Equal-length windows are extracted one feature at a time for all windows; the result
        # must be the table the per-window path gives
        from tsfel.feature_extraction import calc_features

        rng = np.random.default_rng(0)
        n = 30 * 120
        signals = {
            "random walk": pd.DataFrame({"a": np.cumsum(rng.standard_normal(n)), "b": rng.standard_normal(n)}),
            "flat parts": np.where(np.arange(n) % 400 < 200, 1.0, rng.standard_normal(n)),
            "pure tone": np.sin(2 * np.pi * 5 * np.arange(n) / 100),
        }
        for name, signal in signals.items():
            for config in (get_features_by_domain(), get_features_by_domain("all")):
                with self.subTest(signal=name, domains=list(config)):
                    kwargs = {"fs": 100, "window_size": 120, "verbose": 0, "n_jobs": None}
                    batched = time_series_features_extractor(config, signal, **kwargs)
                    with mock.patch.object(calc_features, "_extract_windows_batched", return_value=None):
                        per_window = time_series_features_extractor(config, signal, **kwargs)
                    self.assertEqual(list(batched.columns), list(per_window.columns))
                    self.assertEqual(list(batched.dtypes), list(per_window.dtypes))
                    np.testing.assert_allclose(
                        batched.to_numpy(dtype=float), per_window.to_numpy(dtype=float), rtol=1e-9, atol=1e-12
                    )

    def test_batched_fractal_features_match_per_window(self):
        # The fractal features need windows of at least 160 samples
        from tsfel.feature_extraction import calc_features

        rng = np.random.default_rng(1)
        n = 8 * 400
        signals = {
            "random walk": np.cumsum(rng.standard_normal(n)),
            "noise": rng.standard_normal(n),
            "flat parts": np.where(np.arange(n) % 800 < 400, 1.0, rng.standard_normal(n)),
        }
        config = get_features_by_domain("fractal")
        for name, signal in signals.items():
            with self.subTest(signal=name):
                kwargs = {"fs": 100, "window_size": 400, "verbose": 0, "n_jobs": None}
                batched = time_series_features_extractor(config, signal, **kwargs)
                with mock.patch.object(calc_features, "_extract_windows_batched", return_value=None):
                    per_window = time_series_features_extractor(config, signal, **kwargs)
                pd.testing.assert_frame_equal(batched, per_window, rtol=1e-9)

    def test_batched_wavelet_features_match_for_complex_wavelets(self):
        X = list(np.random.default_rng(0).standard_normal((3, 200)))
        config = get_features_by_domain("spectral")
        # Not the wavelet energy, which is a complex number for these wavelets
        names = ("Wavelet absolute mean", "Wavelet entropy", "Wavelet standard deviation", "Wavelet variance")
        config["spectral"] = {name: config["spectral"][name] for name in names}
        for wavelet in ("cmor1.5-1.0", "cgau2"):
            with self.subTest(wavelet=wavelet):
                for settings in config["spectral"].values():
                    settings["parameters"]["wavelet"] = wavelet
                batched = time_series_features_extractor(config, X, fs=100, verbose=0, n_jobs=None)
                with self._per_window():
                    per_window = time_series_features_extractor(config, X, fs=100, verbose=0, n_jobs=None)
                pd.testing.assert_frame_equal(batched, per_window, rtol=1e-9)

    def test_multiscale_entropy_of_long_windows_uses_processes(self):
        from tsfel.feature_extraction import calc_features

        config = {"fractal": {"Multiscale entropy": get_features_by_domain("fractal")["fractal"]["Multiscale entropy"]}}
        for length, uses_processes in ((1200, False), (1201, True)):
            X = list(np.random.default_rng(0).standard_normal((2, length)))
            with self.subTest(length=length), mock.patch.object(calc_features, "ProcessPoolExecutor") as pool:
                pool.side_effect = ZeroDivisionError
                with self.assertRaises(ZeroDivisionError) if uses_processes else contextlib.nullcontext():
                    time_series_features_extractor(config, X, fs=100, verbose=0, n_jobs=2)

    def test_batched_features_match_on_unusual_signals(self):
        rng = np.random.default_rng(0)
        config = get_features_by_domain("all")
        for length in (8, 33, 200):
            noise = rng.standard_normal((9, length))
            t = np.arange(length)
            signals = {
                "small": 1e-9 * noise,
                "large": 1e9 * noise,
                "offset": noise + 1e6,
                "integers": np.round(3 * noise),
                "binary": (noise > 0).astype(float),
                "constant": np.repeat(noise[:, :1], length, axis=1),
                "zeros": np.zeros((9, length)),
                "some constant": np.where(np.arange(9)[:, None] % 2, noise, 3.0),
                "ramp": t * noise[:, :1],
                "spike": 100 * np.eye(9, length),
                "equal ends": np.concatenate([noise[:, :-1], noise[:, :1]], axis=1),
                "sine": np.sin(2 * np.pi * rng.uniform(0.01, 0.4, (9, 1)) * t),
            }
            for name, X in signals.items():
                with self.subTest(length=length, signal=name), warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    batched = time_series_features_extractor(config, list(X), fs=100, verbose=0, n_jobs=None)
                    with self._per_window():
                        per_window = time_series_features_extractor(config, list(X), fs=100, verbose=0, n_jobs=None)
                    self.assertEqual(list(batched.columns), list(per_window.columns))
                    np.testing.assert_allclose(
                        batched.to_numpy(float), per_window.to_numpy(float), rtol=1e-6, atol=1e-9
                    )

    def test_blocks_and_threads_give_the_same_table(self):
        from tsfel.feature_extraction import calc_features

        X = np.random.default_rng(0).standard_normal((50, 100, 2))
        X[7, 3, 1] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = time_series_features_extractor(settings6, list(X), fs=100, verbose=0, n_jobs=None)
            with mock.patch.object(calc_features, "_BLOCK_SAMPLES", 700):  # blocks of 7 windows
                for jobs in (None, 3):
                    features = time_series_features_extractor(settings6, list(X), fs=100, verbose=0, n_jobs=jobs)
                    pd.testing.assert_frame_equal(features, expected, rtol=1e-9)

    def test_threaded_extraction_restores_blas_threads(self):
        try:
            import threadpoolctl
        except ImportError:
            self.skipTest("threadpoolctl is not installed")

        def blas_threads():
            return [info["num_threads"] for info in threadpoolctl.threadpool_info() if info["user_api"] == "blas"]

        before = blas_threads()
        X = list(np.random.default_rng(0).standard_normal((3000, 100)))
        config = get_features_by_domain("statistical")
        extract = partial(time_series_features_extractor, config, X, fs=100, verbose=0, n_jobs=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Extractions that overlap must not restore each other's limit
            threads = [threading.Thread(target=extract) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(blas_threads(), before)

    def test_representations_do_not_affect_each_other(self):
        # LPCC needs 12 samples: the signal has them, its differences do not
        X = list(np.random.default_rng(0).standard_normal((3, 12)))
        with self.assertWarnsRegex(UserWarning, "LPCC"):
            features = time_series_features_extractor(
                settings4, X, fs=100, verbose=0, n_jobs=None, representations=("diff", "raw")
            )
        self.assertTrue(features.filter(regex="^0_LPCC").notna().all(axis=None))
        self.assertTrue(features.filter(like="diff_LPCC").isna().all(axis=None))

    def test_missing_values(self):
        # A missing value gives NaN for its own window and channel only, and a warning
        rng = np.random.default_rng(0)
        clean = rng.standard_normal((4, 200, 2))
        damaged = clean.copy()
        damaged[1, 50, 0] = np.nan
        damaged[2, 10, 1] = np.inf
        config = get_features_by_domain("all")
        expected = time_series_features_extractor(config, list(clean), fs=100, verbose=0, n_jobs=None)

        for batched in (True, False):
            with self.subTest(batched=batched):
                skip_batch = contextlib.nullcontext() if batched else self._per_window()
                with skip_batch, self.assertWarnsRegex(UserWarning, "missing or infinite values"):
                    features = time_series_features_extractor(config, list(damaged), fs=100, verbose=0, n_jobs=None)
                self.assertEqual(list(features.columns), list(expected.columns))
                first = features.columns.str.startswith("0_")
                self.assertTrue(features.loc[1, first].isna().all())
                self.assertTrue(features.loc[2, ~first].isna().all())
                valid = features.notna().to_numpy()
                self.assertEqual((~valid).sum(), len(features.columns))
                np.testing.assert_allclose(features.to_numpy()[valid], expected.to_numpy()[valid], rtol=1e-9)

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
        with mock.patch.object(tsfel_features, "nan_mean", nan_mean, create=True):
            features = calc_window_features(config, np.array([1.0, np.nan, 3.0]), 100, verbose=0)
        self.assertEqual(features.iloc[0, 0], 2)

    def test_short_windows(self):
        config = get_features_by_domain()
        rng = np.random.default_rng(0)
        for length in (2, 3, 5, 11):
            windows_short = list(rng.standard_normal((3, length)))
            with self.subTest(length=length):
                with self.assertWarnsRegex(UserWarning, "too short for these features.*LPCC"):
                    features = time_series_features_extractor(config, windows_short, fs=100, verbose=0, n_jobs=None)
                with self._per_window(), self.assertWarns(UserWarning):
                    per_window = time_series_features_extractor(config, windows_short, fs=100, verbose=0, n_jobs=None)
                self.assertTrue(features.filter(like="LPCC").isna().all(axis=None))
                self.assertEqual(features.filter(like="LPCC").shape, (3, 12))
                np.testing.assert_allclose(features["0_Mean"], np.mean(windows_short, axis=1))
                self.assertEqual(list(features.columns), list(per_window.columns))
                np.testing.assert_allclose(features.to_numpy(float), per_window.to_numpy(float), rtol=1e-9, atol=1e-12)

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

    def test_errors_in_long_windows_are_raised(self):
        config = get_features_by_domain("spectral")
        config = {"spectral": {"LPCC": config["spectral"]["LPCC"]}}
        config["spectral"]["LPCC"]["parameters"]["n_coeff"] = 500
        with self.assertRaises(ValueError):
            time_series_features_extractor(config, np.random.default_rng(0).standard_normal(300), fs=100, verbose=0)

    def test_more_workers_only_for_long_jobs(self):
        started = []

        def pool(n_workers, **kwargs):
            started.append(n_workers)
            return ProcessPoolExecutor(n_workers, **kwargs)

        windows = [np.full(3, i) for i in range(50)]
        for long, expected in [(False, [4]), (True, [4, 2])]:
            started.clear()
            with (
                self.subTest(long=long),
                mock.patch.object(calc_features, "ProcessPoolExecutor", pool),
                mock.patch.object(calc_features, "_needs_more_workers", return_value=long),
                mock.patch.object(calc_features, "_FIRST_LOOK", 0 if long else 60),
            ):
                bar = mock.Mock()
                results = calc_features._map_in_processes(np.sum, windows, 6, start_small=True, bar=bar)
                self.assertEqual(results, [3 * i for i in range(50)])
                self.assertEqual(started, expected)
                self.assertEqual(sum(call.args[0] for call in bar.update.call_args_list), 50)

        # Four workers that needed 1 s to start: 5 more seconds of work are worth it, and less is not
        done = [(None, 1.0, 2.0)] * 4
        self.assertTrue(calc_features._needs_more_workers(done, 0.0, 4 + 24, 4))
        self.assertFalse(calc_features._needs_more_workers(done, 0.0, 4 + 16, 4))
        self.assertTrue(calc_features._needs_more_workers([], 0.0, 28, 4))

    def test_script_without_main_guard(self):
        # Worker processes import the script again. This used to restart them forever.
        script = """
import sys
import numpy as np
import tsfel
config = tsfel.get_features_by_domain(sys.argv[1])
if sys.argv[1] == "temporal":
    config["temporal"]["Lempel-Ziv complexity"]["use"] = "yes"
tsfel.time_series_features_extractor(config, list(np.random.rand(4, 200)), fs=100, verbose=0, n_jobs=2)
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "script.py"
            path.write_text(script)
            runs = {
                domain: subprocess.run([sys.executable, path, domain], capture_output=True, text=True, timeout=100)
                for domain in ("statistical", "temporal")
            }
        # The first set runs without workers. The second needs them, as Lempel-Ziv complexity has no batched version
        self.assertEqual(runs["statistical"].returncode, 0, runs["statistical"].stderr)
        self.assertEqual(runs["temporal"].returncode, 1)
        self.assertIn("if __name__ == '__main__':", runs["temporal"].stderr)

    def test_script_with_main_guard(self):
        script = """
import numpy as np
import tsfel

if __name__ == "__main__":
    config = tsfel.get_features_by_domain("temporal")
    config["temporal"]["Lempel-Ziv complexity"]["use"] = "yes"  # it has no batched version, so workers compute it
    features = tsfel.time_series_features_extractor(config, list(np.random.rand(4, 200)), fs=100, verbose=0, n_jobs=2)
    print(len(features))
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "script.py"
            path.write_text(script)
            run = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=100)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(), "4")

    def test_warns_when_windows_look_like_channels(self):
        config = {"statistical": {"Mean": get_features_by_domain("statistical")["statistical"]["Mean"]}}
        X = np.random.default_rng(0).standard_normal((20, 100))
        with self.assertWarnsRegex(UserWarning, r"one window with 20 samples of 100 channels.*list\(X\)"):
            time_series_features_extractor(config, X, fs=100, verbose=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(time_series_features_extractor(config, list(X), fs=100, verbose=0).shape, (20, 1))

    def test_step(self):
        x = np.arange(1000.0)
        for overlap, step in ((0, 100), (0.5, 50), (0.75, 25)):
            with self.subTest(step=step):
                expected = signal_window_splitter(x, 100, overlap)
                np.testing.assert_array_equal(signal_window_splitter(x, 100, step=step), expected)
        # A step longer than the window leaves samples out
        np.testing.assert_array_equal([w[0] for w in signal_window_splitter(x, 100, step=300)], [0, 300, 600, 900])

        config = {"statistical": {"Min": get_features_by_domain("statistical")["statistical"]["Min"]}}
        kwargs = {"fs": 100, "verbose": 0, "n_jobs": None}
        features = time_series_features_extractor(config, x, window_size=100, step=30, **kwargs)
        np.testing.assert_array_equal(features["0_Min"], np.arange(0, 901, 30))

        for wrong in (0, -1, 2.5, True):
            with self.subTest(step=wrong), self.assertRaisesRegex(ValueError, "positive integer"):
                signal_window_splitter(x, 100, step=wrong)
        with self.assertRaisesRegex(ValueError, "not both"):
            signal_window_splitter(x, 100, 0.5, step=10)
        with self.assertRaisesRegex(ValueError, "needs a window_size"):
            time_series_features_extractor(config, x, step=10, **kwargs)

    def test_overlapping_windows_are_not_copied(self):
        x = np.random.default_rng(0).standard_normal(20000)
        config = {"statistical": {"Min": get_features_by_domain("statistical")["statistical"]["Min"]}}
        tracemalloc.start()
        try:
            time_series_features_extractor(config, x, fs=100, window_size=1000, step=1, verbose=0, n_jobs=None)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 50e6)  # all windows together are 152 MB

    def test_representations(self):
        signal = pd.DataFrame(np.random.default_rng(0).standard_normal((600, 2)).cumsum(axis=0), columns=["a", "b"])
        kwargs = {"fs": 100, "verbose": 0, "n_jobs": None}
        both = time_series_features_extractor(
            settings6, signal, window_size=200, representations=("raw", "diff"), **kwargs
        )
        raw = time_series_features_extractor(settings6, signal, window_size=200, **kwargs)
        self.assertEqual(both.shape, (3, 4 * 156))
        pd.testing.assert_frame_equal(both[raw.columns], raw)
        # Differences are taken within each window
        differences = [np.diff(w, axis=0) for w in signal_window_splitter(signal.to_numpy(), 200)]
        diff = time_series_features_extractor(settings6, differences, header_names=["a_diff", "b_diff"], **kwargs)
        pd.testing.assert_frame_equal(both[diff.columns], diff)

        single = time_series_features_extractor(settings6, signal["a"], representations="diff", **kwargs)
        self.assertEqual(single.shape, (1, 156))
        with self.assertRaisesRegex(ValueError, "at least 2 samples"):
            time_series_features_extractor(settings6, np.ones((3, 1, 1)), representations="diff", **kwargs)
        for wrong in ("fft", (), ("raw", "raw")):
            with self.subTest(representations=wrong), self.assertRaisesRegex(ValueError, "representations must be"):
                time_series_features_extractor(settings6, signal, representations=wrong, **kwargs)

    def test_stable_names(self):
        x = np.random.default_rng(0).standard_normal(600)
        for window in (None, 200):  # one window, and several windows
            with self.subTest(window_size=window):
                kwargs = {"window_size": window, "verbose": 0, "n_jobs": None}
                stable = [
                    time_series_features_extractor(settings6, x, fs=fs, stable_names=True, **kwargs) for fs in (50, 100)
                ]
                self.assertEqual(list(stable[0].columns), list(stable[1].columns))
                named = time_series_features_extractor(settings6, x, fs=100, **kwargs)
                self.assertEqual(stable[1].shape, named.shape)
                np.testing.assert_array_equal(np.sort(stable[1].to_numpy(), axis=1), np.sort(named.to_numpy(), axis=1))

    @staticmethod
    def _per_window():
        from tsfel.feature_extraction import calc_features

        return mock.patch.object(calc_features, "_extract_windows_batched", return_value=None)


if __name__ == "__main__":
    unittest.main()
