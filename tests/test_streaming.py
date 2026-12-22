"""The features of a stream are the ones of the whole signal."""

import numpy as np
import pandas as pd
import pytest

import tsfel

CONFIG = tsfel.get_features_by_domain()
OPTIONS = {"fs": 100, "representations": ("raw", "diff")}


def whole(signal, window_size, **kwargs):
    return tsfel.time_series_features_extractor(
        CONFIG, signal, window_size=window_size, n_jobs=None, verbose=0, **OPTIONS, **kwargs
    )


@pytest.mark.parametrize("piece", [1, 7, 60, 333, 700])
@pytest.mark.parametrize("window, spacing", [(60, {}), (60, {"overlap": 0.75}), (60, {"step": 100}), (50, {"step": 1})])
def test_matches_whole_signal(piece, window, spacing):
    signal = np.random.default_rng(0).standard_normal((200 if piece == 1 or spacing == {"step": 1} else 700, 2))
    stream = tsfel.StreamingExtractor(CONFIG, window, **OPTIONS, **spacing)
    parts = [stream.update(signal[i : i + piece]) for i in range(0, len(signal), piece)]
    features = pd.concat([part for part in parts if len(part)])
    expected = whole(signal, window, **spacing)
    step = stream.step
    assert features.index.tolist() == list(range(0, len(expected) * step, step))
    assert stream._buffer.shape[0] < max(window, step)
    pd.testing.assert_frame_equal(features.reset_index(drop=True), expected, rtol=1e-9, atol=1e-9)


def test_pieces_without_a_complete_window():
    stream = tsfel.StreamingExtractor(CONFIG, 50, fs=100)
    assert stream.update(np.ones(20)).shape == (0, 0)
    assert stream.update([]).shape == (0, 0)
    first = stream.update(np.arange(30.0))
    assert first.shape[0] == 1
    empty = stream.update([1.0])
    assert len(empty) == 0
    assert empty.columns.equals(first.columns)


def test_reset_starts_a_new_signal():
    signal = np.random.default_rng(0).standard_normal(130)
    stream = tsfel.StreamingExtractor(CONFIG, 50, fs=100)
    first = stream.update(signal)
    stream.reset()
    pd.testing.assert_frame_equal(stream.update(signal), first)


def test_reused_memory_does_not_change_the_features():
    signal = np.random.default_rng(0).standard_normal((100, 1))
    stream = tsfel.StreamingExtractor(CONFIG, 100, **OPTIONS)
    memory = np.empty((50, 1))
    for i in (0, 50):
        memory[:] = signal[i : i + 50]
        features = stream.update(memory)
    pd.testing.assert_frame_equal(features.reset_index(drop=True), whole(signal, 100))


def test_channels():
    table = pd.DataFrame(np.random.default_rng(0).standard_normal((60, 2)), columns=["x", "y"])
    stream = tsfel.StreamingExtractor(CONFIG, 60, fs=100)
    stream.update(table[:30])
    with pytest.raises(ValueError, match="1 channels instead of 2"):
        stream.update(table["x"][30:])
    with pytest.raises(ValueError, match=r"channels \['y', 'x'\]"):
        stream.update(table[["y", "x"]][30:])
    assert "x_Mean" in stream.update(table[30:])

    renamed = tsfel.StreamingExtractor(CONFIG, 60, fs=100, channel_names=["a", "b"])
    assert "b_Mean" in renamed.update(table)


@pytest.mark.parametrize("window_size, spacing", [(0, {}), (2.5, {}), (10, {"overlap": 0.99}), (10, {"step": 0})])
def test_invalid_windows(window_size, spacing):
    with pytest.raises(ValueError):
        tsfel.StreamingExtractor(CONFIG, window_size, **spacing)
