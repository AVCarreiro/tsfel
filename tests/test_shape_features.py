"""The features of the shape domain tell when things happen in a window."""

import numpy as np
import pandas as pd
import pytest

import tsfel

CONFIG = tsfel.get_features_by_domain("shape")


def extract(windows, config=CONFIG, **kwargs):
    return tsfel.time_series_features_extractor(config, windows, fs=100, n_jobs=None, verbose=0, **kwargs)


def test_segments():
    signal = np.repeat([0.0, 3.0, 0.0, 1.0], 25)
    means = np.array([0, 3, 0, 1])
    np.testing.assert_allclose(tsfel.segment_mean(signal, 4), (means - signal.mean()) / signal.std())
    np.testing.assert_allclose(tsfel.segment_deviation(signal, 4), 0, atol=1e-12)
    np.testing.assert_allclose(tsfel.segment_deviation(np.r_[np.zeros(50), [1, -1] * 25], 2), [0, np.sqrt(2)])

    # The lengths of the segments differ by one sample at most
    ramp = np.arange(23.0)
    steps = np.diff(tsfel.segment_mean(ramp, 10)) * ramp.std()
    assert steps.min() >= 2 and steps.max() <= 3


def test_fourier_shape_gives_the_phase():
    t = np.arange(200) / 200
    signal = 5 + 3 * np.cos(2 * np.pi * 2 * t) + 4 * np.sin(2 * np.pi * 7 * t)
    result = tsfel.fourier_shape(signal)
    found = dict(zip(result["names"], result["values"] * signal.std(), strict=True))
    assert found.pop("cos 2") == pytest.approx(3)
    assert found.pop("sin 7") == pytest.approx(4)
    np.testing.assert_allclose(list(found.values()), 0, atol=1e-12)


def test_positions():
    signal = np.zeros(100)
    signal[20], signal[60] = 5, -8
    assert tsfel.position_max(signal) == 0.2
    assert tsfel.position_min(signal) == 0.6
    assert tsfel.position_steepest(signal) == 0.59
    burst = np.r_[np.zeros(50), [1.0, -1.0] * 25]
    np.testing.assert_allclose(tsfel.energy_position(burst, [0.49, 0.03]), [0.74, 0.51])
    assert tsfel.energy_position(burst, "[0.49]") == (0.74,)


def test_order_matters_only_for_this_domain():
    window = np.random.default_rng(0).standard_normal(200).cumsum()
    statistical = tsfel.get_features_by_domain("statistical")
    pd.testing.assert_frame_equal(extract(window, statistical), extract(window[::-1], statistical), atol=1e-9)
    assert not np.allclose(extract(window), extract(window[::-1]))


@pytest.mark.parametrize("length", [8, 15, 20, 101, 500])
def test_batch_matches_single_window(length):
    generator = np.random.default_rng(length)
    windows = generator.standard_normal((30, length)) * 10.0 ** generator.integers(-6, 6, (30, 1)) + 7
    windows[:5] = windows[:5].cumsum(axis=1)
    windows[5] = 3.3
    windows[6] = np.round(windows[6])
    single = pd.concat([extract(window) for window in windows], ignore_index=True)
    pd.testing.assert_frame_equal(extract(list(windows)), single, rtol=1e-9, atol=1e-9)


def test_constant_and_short_windows():
    constant = extract([np.full(50, 0.1), np.full(50, 1e9)])
    assert (constant == 0).all(axis=None)
    with pytest.warns(UserWarning, match="too short.*Fourier shape"):
        short = extract(np.random.default_rng(0).standard_normal(15))
    assert short.filter(like="Fourier").isna().all(axis=None)
    assert short.filter(like="Segment").notna().all(axis=None)
    with pytest.raises(TypeError, match="n_segments"):
        tsfel.segment_mean(np.arange(50.0), 0)


def test_the_domain_is_optional():
    window = np.random.default_rng(0).standard_normal(200)
    assert extract(window).shape == (1, 48)
    assert not extract(window, tsfel.get_features_by_domain()).columns.str.contains("Segment").any()
    names = tsfel.get_features_by_domain(["statistical", "shape"])
    assert extract(window, names).columns.str.contains("Segment").any()
