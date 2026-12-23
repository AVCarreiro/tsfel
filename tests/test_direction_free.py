"""The signals that do not depend on the angle at which a motion sensor is worn."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

import tsfel
from tsfel.feature_extraction.calc_features import _direction_free

CONFIG = tsfel.get_features_by_domain("statistical")
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
TRIADS = {"acc": CHANNELS[:3], "gyr": CHANNELS[3:]}
OPTIONS = {"fs": 50, "verbose": 0, "n_jobs": None}


@pytest.fixture
def signal():
    samples = np.random.default_rng(0).standard_normal((400, 6))
    return pd.DataFrame(samples + [1, 2, 9, 0, 0, 0], columns=CHANNELS)


def turn(signal, degrees=70):
    matrix = Rotation.from_rotvec(np.radians(degrees) * np.array([0.6, 0, 0.8])).as_matrix()
    samples = signal.to_numpy().reshape(-1, 2, 3) @ matrix.T
    return pd.DataFrame(samples.reshape(-1, 6), columns=signal.columns)


def extract(signal, representations=("raw", "direction_free"), triads=TRIADS, **kwargs):
    return tsfel.time_series_features_extractor(
        CONFIG, signal, representations=representations, triads=triads, **(OPTIONS | kwargs)
    )


def test_definition():
    # Gravity along Y. The movement is 3 up and 4 across in one sample, and the opposite in the next
    acceleration = np.array([[4.0, 10 + 3, 0], [-4, 10 - 3, 0]])
    turning = np.array([[0.0, -2, 0], [1, 0, 0]])
    signals, share = _direction_free(np.stack([acceleration, turning], axis=1))
    np.testing.assert_allclose(signals[:, 0], [np.hypot(4, 13), np.hypot(4, 7)])
    np.testing.assert_allclose(signals[:, 1], [13, 7])
    np.testing.assert_allclose(signals[:, 2], [4, 4])
    np.testing.assert_allclose(signals[:, 3:], [[2, -2, 0], [1, 0, 1]], atol=1e-12)
    assert share == pytest.approx(10 / signals[:, 0].mean())


def test_off_by_default(signal):
    default = tsfel.time_series_features_extractor(CONFIG, signal, **OPTIONS)
    assert not default.columns.str.contains("magnitude|vertical|horizontal").any()
    both = extract(signal)
    assert both.shape[1] == 2 * default.shape[1]
    pd.testing.assert_frame_equal(both[default.columns], default)


def test_same_features_when_the_sensor_is_turned(signal):
    # The full config has features that are sensitive to rounding, such as the entropy, so compare the signals too
    names = {f"{sensor}_{part}" for sensor in TRIADS for part in ("magnitude", "vertical", "horizontal")}
    before, after = (extract(s, "direction_free", window_size=100) for s in (signal, turn(signal)))
    assert {"_".join(column.split("_")[:2]) for column in before} == names
    pd.testing.assert_frame_equal(before, after, rtol=1e-6, atol=1e-6)
    raw = [extract(s, "raw", None, window_size=100) for s in (signal, turn(signal))]
    assert not np.allclose(*raw, rtol=0.01)


def test_input_formats_agree(signal):
    windows = tsfel.signal_window_splitter(signal, 100)
    expected = extract(signal, window_size=100)
    pd.testing.assert_frame_equal(extract(windows), expected)
    arrays = [window.to_numpy() for window in windows]
    pd.testing.assert_frame_equal(extract(arrays, header_names=CHANNELS), expected)
    pd.testing.assert_frame_equal(extract(windows[0]), expected.iloc[:1], rtol=1e-9)
    by_position = extract(arrays, "direction_free", {"acc": [0, 1, 2], "gyr": [3, 4, 5]})
    pd.testing.assert_frame_equal(by_position, expected[by_position.columns])
    # Windows of different lengths take another path
    unequal = extract([windows[0], windows[1][:60]])
    pd.testing.assert_frame_equal(unequal.iloc[:1], expected.iloc[:1], rtol=1e-9)


def test_transformer_stream_and_table(signal):
    expected = extract(signal, window_size=100)
    options = {"fs": 50, "representations": ("raw", "direction_free"), "triads": TRIADS}
    windows = tsfel.signal_window_splitter(signal, 100)

    transformer = tsfel.TSFELTransformer("statistical", **options).fit(windows)
    assert list(transformer.get_feature_names_out()) == list(expected.columns)
    np.testing.assert_allclose(transformer.transform(windows), expected, rtol=1e-9)

    stream = tsfel.StreamingExtractor(CONFIG, 100, **options)
    pieces = [stream.update(signal.iloc[i : i + 70]) for i in range(0, 400, 70)]
    streamed = pd.concat([piece for piece in pieces if len(piece)]).reset_index(drop=True)
    pd.testing.assert_frame_equal(streamed, expected, rtol=1e-9)

    table = signal.assign(id=np.repeat(range(4), 100))
    rows = tsfel.table_features_extractor(CONFIG, table, "id", verbose=0, n_jobs=None, **options)
    pd.testing.assert_frame_equal(rows.reset_index(drop=True), expected, rtol=1e-9)
    long = table.melt("id")
    with pytest.raises(ValueError, match="wide table"):
        tsfel.table_features_extractor(CONFIG, long, "id", None, "variable", "value", **options)


@pytest.mark.parametrize(
    "triads, message",
    [
        (None, "needs triads"),
        ({}, "needs triads"),
        (CHANNELS[:3], "needs triads"),
        ({"acc": CHANNELS[:2]}, "three different channels"),
        ({"acc": ["acc_x", "acc_x", "acc_y"]}, "three different channels"),
        ({"acc": "acc_x"}, "three different channels"),
        ({"acc": ["acc_x", "acc_y", "z"]}, r"no channels \['z'\]"),
    ],
)
def test_wrong_triads(signal, triads, message):
    with pytest.raises(ValueError, match=message):
        extract(signal, triads=triads)


def test_names_that_are_taken(signal):
    signal = signal.assign(acc_vertical=0.0)
    with pytest.raises(ValueError, match=r"\['acc_vertical'\] are already taken"):
        extract(signal)


def test_warnings(signal):
    with pytest.warns(UserWarning, match="triads has no effect"):
        extract(signal, "raw")
    with pytest.warns(UserWarning, match="gravity had been removed"):
        extract(signal - signal.mean())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        extract(signal)


def test_missing_values_and_zeros(signal):
    signal.iloc[10, 0] = np.nan
    signal.iloc[100:200] = 0
    with pytest.warns(UserWarning, match="Some windows"):
        features = extract(signal, "direction_free", window_size=100)
    means = features[[column for column in features if column.endswith("_Mean")]]
    missing = means.columns[means.iloc[0].isna()]
    assert set(missing) == {f"{s}_{p}_Mean" for s in TRIADS for p in ("vertical", "horizontal")} | {
        "acc_magnitude_Mean"
    }
    assert (means.iloc[1] == 0).all()
    assert means.iloc[2:].notna().all(axis=None)
