import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tsfel

CODE = '''
import numpy as np

def _size(signal):
    return np.sqrt(np.mean(signal**2))

def crest(signal):
    """The peak compared with the usual size.

    More text.
    """
    return np.abs(signal).max() / _size(signal)

def early(signal, fs):
    "Levels soon after the start."
    return {"level_10": signal[int(0.01 * fs)], "level_20": signal[int(0.02 * fs)]}
'''


@pytest.fixture
def X():
    return np.random.default_rng(0).standard_normal((6, 200, 2))


@pytest.fixture
def features():
    return tsfel.FeatureSet(CODE, name="demo", fs=100, card="# Demo\n")


def test_extract(X, features):
    table = features.extract(X)
    assert list(table.columns) == [f"{c}_{name}" for c in (0, 1) for name in ("crest", "level_10", "level_20")]
    np.testing.assert_allclose(table["1_level_20"], X[:, 2, 1])
    np.testing.assert_allclose(features.extract(X, fs=200)["1_level_20"], X[:, 4, 1])
    pd.testing.assert_frame_equal(features.extract(list(X), n_jobs=2), table)
    assert features.functions == {
        "crest": "The peak compared with the usual size.",
        "early": "Levels soon after the start.",
    }


def test_extract_names_and_lengths(X, features):
    windows = [pd.DataFrame(window[: 100 + i], columns=["x", "y"]) for i, window in enumerate(X)]
    assert list(features.extract(windows).columns)[:2] == ["x_crest", "x_level_10"]
    assert features.extract(X[:, :, 0]).shape == (6, 3)


def test_save_and_load(X, features, tmp_path):
    chosen = features.select(["level_20", "crest"])
    chosen.save(tmp_path / "demo")
    loaded = tsfel.FeatureSet.load(tmp_path / "demo")
    pd.testing.assert_frame_equal(loaded.extract(X), chosen.extract(X))
    assert list(loaded.extract(X).columns) == ["0_level_20", "0_crest", "1_level_20", "1_crest"]
    assert (loaded.name, loaded.fs, loaded.card) == ("demo", 100, "# Demo\n")
    with pytest.raises(FileExistsError):
        features.save(tmp_path / "demo")
    features.save(tmp_path / "demo", overwrite=True)
    assert tsfel.FeatureSet.load(tmp_path / "demo").extract(X).shape == (6, 6)


def test_the_code_only_runs_during_extraction(tmp_path):
    features = tsfel.FeatureSet("raise RuntimeError('ran')\n\ndef one(signal):\n    return 1\n")
    features.save(tmp_path / "set")
    features = tsfel.FeatureSet.load(tmp_path / "set")
    with pytest.raises(RuntimeError, match="ran"):
        features.extract(np.zeros((2, 10)))


def test_features_cannot_change_the_signal():
    code = "def a(signal):\n    signal[:] = 0\n    return 0\n\ndef b(signal):\n    return signal.sum()\n"
    X = np.ones((2, 10))
    assert list(tsfel.FeatureSet(code).extract(X)["0_b"]) == [10, 10]
    assert X.all()


def test_errors(X):
    with pytest.raises(ValueError, match="no feature functions"):
        tsfel.FeatureSet("def _helper(signal):\n    return 1\n")
    with pytest.raises(ValueError, match="needs the sampling frequency"):
        tsfel.FeatureSet(CODE).extract(X)
    with pytest.raises(ValueError, match="has no features"):
        tsfel.FeatureSet(CODE, fs=100).select(["other"]).extract(X)
    with pytest.raises(ValueError, match="two features with the name"):
        tsfel.FeatureSet("def a(signal):\n    return {'b': 1}\n\ndef b(signal):\n    return 1\n").extract(X)
    with pytest.raises(ValueError, match="no windows"):
        tsfel.FeatureSet(CODE, fs=100).extract([])


def test_transformer(X, features):
    alone = tsfel.TSFELTransformer(features, fs=100).fit(X)
    assert list(alone.get_feature_names_out()) == list(features.extract(X).columns)
    np.testing.assert_allclose(alone.transform(X), features.extract(X))

    both = clone(tsfel.TSFELTransformer(["statistical", features], fs=100)).fit(X)
    plain = tsfel.TSFELTransformer("statistical", fs=100).fit(X)
    np.testing.assert_allclose(both.transform(X), np.hstack([plain.transform(X), features.extract(X)]))
    with pytest.raises(ValueError, match="same name"):
        tsfel.TSFELTransformer([features, features], fs=100).fit(X)


def test_pickled_pipeline(X, features):
    model = make_pipeline(
        tsfel.TSFELTransformer(["temporal", features], fs=100), StandardScaler(), LogisticRegression()
    )
    model.fit(X, [0, 1] * 3)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(X), model.predict(X))
