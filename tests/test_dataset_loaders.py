"""A test suite for the convenient data loader methods."""

import hashlib
import io
import os
import tempfile
import unittest
import zipfile
from unittest import mock

import numpy as np
import pytest
import requests

import tsfel
from tsfel.datasets import _single_problem_loaders as loaders


class TestDownloads(unittest.TestCase):
    """The download and the cache, without the internet."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(loaders, "CACHE_ROOT_DIR", folder.name)
        patch.start()
        self.addCleanup(patch.stop)

    def respond(self, content, status=200):
        response = requests.Response()
        response.status_code, response._content = status, content
        return mock.patch("requests.get", return_value=response)

    def check(self, load, content):
        """Failed downloads raise their error and leave nothing behind, and a good one is kept."""
        with self.respond(b"unavailable", 503), self.assertRaisesRegex(requests.HTTPError, "503"):
            load()
        for _ in range(2):
            with self.respond(b"half a file"), self.assertRaises((ValueError, zipfile.BadZipFile)):
                load()
        with self.respond(content) as get:
            load()
            load()
            self.assertEqual(get.call_count, 1)
            load(use_cache=False)
            self.assertEqual(get.call_count, 2)

    def test_biopluxecg(self):
        self.check(tsfel.datasets.load_biopluxecg, b"0 1 2\n3 4 5\n")
        np.testing.assert_array_equal(tsfel.datasets.load_biopluxecg(), [3, 4, 5])

    def test_ucihar(self):
        file = io.BytesIO()
        with zipfile.ZipFile(file, "w") as archive:
            for split in ("train", "test"):
                archive.writestr(f"UCI HAR Dataset/{split}/Inertial Signals/body_acc_x_{split}.txt", "1 2 3\n4 5 6\n")
                archive.writestr(f"UCI HAR Dataset/{split}/y_{split}.txt", "1\n2\n")
        self.check(tsfel.datasets.load_ucihar, file.getvalue())
        X_train, y_train, _, _ = tsfel.datasets.load_ucihar()
        self.assertEqual((len(X_train), X_train[0].shape, len(y_train)), (2, (3, 1), 2))
        self.assertEqual(os.listdir(os.path.join(loaders.CACHE_ROOT_DIR, "UCIHAR")), ["UCI HAR Dataset"])


@pytest.mark.network
class TestDataLoaders(unittest.TestCase):
    def test_load_biopluxecg(self):
        X = tsfel.datasets.load_biopluxecg(use_cache=True)
        checksum = self.calculate_sha256_of_ndarray(X.values)

        return np.testing.assert_string_equal(
            checksum,
            "8e2a2c0f18860b23eb6ebb76b7ceff1cf1fab78f743345fab1f03d315dbc8e21",
        )

    def test_load_ucihar_all(self):
        X_train, y_train, X_test, y_test = tsfel.datasets.load_ucihar(use_cache=True)
        np.testing.assert_equal(
            (len(X_train), len(y_train), len(X_test), len(y_test), X_train[0].shape, X_test[0].shape),
            (7352, 7352, 2947, 2947, (128, 9), (128, 9)),
        )

    def test_load_ucihar_single_data_modality(self):
        X_train, y_train, X_test, y_test = tsfel.datasets.load_ucihar(use_cache=True, data_modality=["body_gyro"])
        np.testing.assert_equal(
            (len(X_train), len(y_train), len(X_test), len(y_test), X_train[0].shape, X_test[0].shape),
            (7352, 7352, 2947, 2947, (128, 3), (128, 3)),
        )

    @staticmethod
    def calculate_sha256_of_ndarray(array: np.ndarray) -> str:
        sha256_hash = hashlib.sha256()
        sha256_hash.update(array.tobytes())

        return sha256_hash.hexdigest()


if __name__ == "__main__":
    unittest.main()
