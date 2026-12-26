import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.stats
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

import tsfel
from tsfel import DropCorrelated, SelectRelevant, TSFELTransformer

pytestmark = pytest.mark.filterwarnings("ignore:Some windows", "ignore:Using default sampling")


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@parametrize_with_checks([TSFELTransformer("statistical"), DropCorrelated(), SelectRelevant()])
@pytest.mark.filterwarnings("ignore")
def test_sklearn_checks(estimator, check):
    if sklearn.__version__.startswith("1.3.") and getattr(check, "keywords", {}).get("readonly_memmap"):
        pytest.skip("The check is broken in scikit-learn 1.3 with recent joblib: StandardScaler fails it too")
    check(estimator)


def test_transformer_matches_the_extractor(rng):
    X = rng.standard_normal((5, 200, 2))
    expected = tsfel.time_series_features_extractor(
        tsfel.get_features_by_domain(), list(X), fs=50, verbose=0, n_jobs=None
    )
    transformer = TSFELTransformer(fs=50).fit(X)
    assert list(transformer.get_feature_names_out()) == list(expected.columns)
    np.testing.assert_allclose(transformer.transform(X), expected.to_numpy(), rtol=1e-9, atol=1e-12)


def test_grid_search_over_a_pipeline(rng):
    t = np.arange(200) / 100
    y = np.repeat(["slow", "fast"], 15)
    frequency = np.where(y == "slow", 2, 20) + rng.random(30)
    X = np.sin(2 * np.pi * frequency[:, None] * t) + 0.1 * rng.standard_normal((30, 200))
    pipeline = make_pipeline(
        TSFELTransformer("spectral", fs=100),
        StandardScaler(),
        DropCorrelated(),
        SelectRelevant(),
        LogisticRegression(),
    )
    search = GridSearchCV(pipeline, {"tsfeltransformer__representations": ["raw", ("raw", "diff")]}, cv=3)
    assert search.fit(X, y).best_score_ == 1


def test_pandas_output_keeps_the_index(rng):
    X = pd.DataFrame(rng.standard_normal((3, 50)), index=["a", "b", "c"], columns=[f"t{i}" for i in range(50)])
    features = TSFELTransformer("statistical").set_output(transform="pandas").fit_transform(X)
    assert list(features.index) == ["a", "b", "c"]
    np.testing.assert_allclose(features["0_Mean"], X.mean(axis=1))


def test_columns_stay_the_same_for_other_lengths(rng):
    transformer = TSFELTransformer(fs=100).fit([rng.standard_normal(200), rng.standard_normal(300)])
    features = transformer.transform([rng.standard_normal(20), rng.standard_normal(300)])
    assert features.shape == (2, 156)
    assert np.isnan(features[0]).any()
    assert not np.isnan(features[1]).any()


def test_channels(rng):
    frames = [pd.DataFrame(rng.standard_normal((40, 2)), columns=["x", "y"]) for _ in range(2)]
    transformer = TSFELTransformer("statistical").fit(frames)
    assert {name.split("_")[0] for name in transformer.get_feature_names_out()} == {"x", "y"}
    with pytest.raises(ValueError, match="fit saw"):
        transformer.transform([frame[["y", "x"]] for frame in frames])
    with pytest.raises(ValueError, match="channel_names has 1 names"):
        TSFELTransformer(channel_names=["x"]).fit(frames)
    with pytest.raises(ValueError, match="same columns"):
        TSFELTransformer().fit([frames[0], frames[1].rename(columns={"x": "z"})])


def test_drop_correlated_uses_the_training_data(rng):
    a, b = rng.standard_normal((2, 50))
    train = pd.DataFrame({"a": a, "b": b, "copy of a": -2 * a})
    selector = DropCorrelated().set_output(transform="pandas").fit(train)
    to_drop = tsfel.correlated_features(train)
    assert to_drop == ["copy of a"]
    # In the test data other columns are correlated, which must not matter
    test = pd.DataFrame({"a": a, "b": a, "copy of a": b})
    assert list(selector.transform(test).columns) == ["a", "b"]


def test_drop_correlated_matches_the_full_matrix(rng):
    X = rng.standard_normal((50, 2500))
    X[:, 1500:] = X[:, rng.integers(0, 1500, 1000)] * rng.choice([-1e200, 1e-200], 1000)
    X[:, 1500:2000] *= 1 + 0.3 * rng.standard_normal((50, 500))  # some of these stay above the threshold
    X[:, [3, 2000]] = 0.1  # constant
    varies = np.delete(np.arange(2500), [3, 2000])
    correlation = np.abs(np.corrcoef(X[:, varies] / np.abs(X[:, varies]).max(axis=0), rowvar=False))
    expected = np.ones(2500, dtype=bool)
    expected[varies] = ~(np.triu(correlation, k=1) > 0.95).any(axis=0)
    support = DropCorrelated().fit(X).support_
    assert 1500 < support.sum() < 2000
    np.testing.assert_array_equal(support, expected)


@pytest.mark.parametrize("ties", [False, True])
def test_select_relevant_p_values(rng, ties):
    X = rng.standard_normal((40, 3))
    X = np.round(X) if ties else X
    X[:5, 1] = np.nan
    classes = np.arange(40) % 3
    target = X[:, 0] + rng.standard_normal(40)
    valid = [~np.isnan(x) for x in X.T]
    kruskal = [
        scipy.stats.kruskal(*(x[v & (classes == c)] for c in range(3))).pvalue for x, v in zip(X.T, valid, strict=True)
    ]
    spearman = [scipy.stats.spearmanr(x[v], target[v]).pvalue for x, v in zip(X.T, valid, strict=True)]
    np.testing.assert_allclose(SelectRelevant().fit(X, classes).pvalues_, kruskal)
    np.testing.assert_allclose(SelectRelevant().fit(X, target).pvalues_, spearman)


def test_select_relevant_asks_what_whole_numbers_are(rng):
    age = rng.permutation(60)
    X = rng.standard_normal((60, 40))
    X[:, 30] = age + rng.standard_normal(60)
    with pytest.raises(ValueError, match="60 different whole numbers"):
        SelectRelevant().fit(X, age)
    assert SelectRelevant(task="regression").fit(X, age).support_[30]
    SelectRelevant(task="classification").fit(X, age % 12)
    SelectRelevant().fit(X, (age % 12).astype(str))  # text is always a class


@pytest.mark.parametrize("names", [["x", "y"], np.array(["x", "y"]), pd.Index(["x", "y"])])
def test_channel_names_of_any_type(rng, names):
    windows = rng.standard_normal((4, 50, 2))
    transformer = TSFELTransformer("temporal", fs=100, channel_names=names).fit(windows)
    assert {name[:2] for name in transformer.get_feature_names_out()} == {"x_", "y_"}


def test_select_relevant_limits_false_discoveries(rng):
    y = np.repeat([0, 1], 50)
    shares = []
    for _ in range(100):
        X = rng.standard_normal((100, 100))
        X[:, :20] += 1.5 * y[:, None]
        support = SelectRelevant(fdr=0.1).fit(X, y).get_support()
        assert support[:20].sum() >= 18
        shares.append(support[20:].sum() / support.sum())
    # Benjamini-Hochberg gives fdr times the share of irrelevant features: 0.1 * 80 / 100
    assert np.mean(shares) == pytest.approx(0.08, abs=0.02)


def test_select_relevant_keeps_a_minimum(rng):
    X, y = rng.standard_normal((12, 50)), np.arange(12) % 2
    selector = SelectRelevant(fdr=1e-9).fit(X, y)
    np.testing.assert_array_equal(
        np.sort(np.argsort(selector.pvalues_, kind="stable")[:10]), selector.get_support(indices=True)
    )
    assert SelectRelevant(fdr=1e-9, min_features=0).fit(X, y).get_support().sum() == 0


def test_importing_tsfel_does_not_import_sklearn():
    code = "import sys, tsfel; sys.exit('sklearn' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
