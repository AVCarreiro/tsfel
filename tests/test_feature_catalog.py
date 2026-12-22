"""The catalogue must describe what the features really do."""

import json

import numpy as np
import pytest

import tsfel
from tsfel.feature_extraction.features_settings import load_json

CATALOG = tsfel.feature_catalog()
PROPERTIES = load_json(tsfel.__path__[0] + "/feature_extraction/feature_properties.json")

pytestmark = pytest.mark.filterwarnings("ignore")


def compute(feature, signal, **changes):
    result = getattr(tsfel, CATALOG.loc[feature, "function"])(
        signal, **{**CATALOG.loc[feature, "parameters"], **changes}
    )
    result = result["values"] if isinstance(result, dict) else result
    return np.atleast_1d(np.asarray(result, dtype=float))


@pytest.fixture(params=["noise", "random walk", "sine", "positive"])
def signal(request):
    noise = np.random.default_rng(7).standard_normal(400)
    return {
        "noise": noise,
        "random walk": noise.cumsum(),
        "sine": np.sin(0.3 * np.arange(400)) + 0.3 * noise,
        "positive": np.abs(noise) + 2,
    }[request.param]


def same(a, b):
    return np.allclose(a, b, rtol=1e-6, atol=1e-9 * max(1, np.abs(a).max()))


@pytest.mark.parametrize("feature", CATALOG.index)
def test_reaction_to_the_signal(feature, signal):
    known = PROPERTIES[CATALOG.loc[feature, "function"]]
    value = compute(feature, signal)
    if known["signal_exponent"] is not None:
        assert same(compute(feature, 2.3 * signal), value * 2.3 ** known["signal_exponent"])
    if known["fs_exponent"] is not None and "fs" in CATALOG.loc[feature, "parameters"]:
        assert same(compute(feature, signal, fs=170), value * 1.7 ** known["fs_exponent"])
    if known["offset_invariant"]:
        assert same(compute(feature, signal + 11), value)


@pytest.mark.parametrize("feature", CATALOG.index)
def test_shortest_window(feature):
    n = int(CATALOG.loc[feature, "min_samples"])

    def works(length, seed):
        try:
            return np.isfinite(compute(feature, np.random.default_rng(seed).standard_normal(length))).all()
        except (ValueError, IndexError, ZeroDivisionError):
            return False

    assert all(works(n, seed) for seed in range(20))
    assert n == 1 or not all(works(n - 1, seed) for seed in range(20))


def test_number_of_values():
    signal = np.random.default_rng(0).standard_normal(400)
    for feature in CATALOG.index:
        assert len(compute(feature, signal)) == CATALOG.loc[feature, "n_values"], feature
    table = tsfel.time_series_features_extractor(tsfel.get_features_by_domain(), signal, fs=100, verbose=0)
    assert table.shape[1] == CATALOG.loc[CATALOG["default"], "n_values"].sum()


def test_table():
    assert len(CATALOG) == 67
    assert CATALOG.index.is_unique
    assert CATALOG.loc["Spectral centroid", "unit"] == "Hz"
    assert CATALOG.loc["Area under the curve", "unit"] == "signal * s"
    assert CATALOG.loc["Variance", "unit"] == "signal^2"
    assert CATALOG.loc["Kurtosis", "unit"] == "1"
    assert CATALOG["unit"].isna()["MFCC"]
    assert set(tsfel.feature_catalog("temporal")["domain"]) == {"temporal"}
    json.loads(CATALOG.to_json(orient="index"))  # readable by other tools
