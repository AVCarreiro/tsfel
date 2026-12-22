"""Extraction from tables with many series, and from Polars and Arrow data."""

import numpy as np
import pandas as pd
import pytest

import tsfel

CONFIG = tsfel.get_features_by_domain(["statistical", "spectral"])


def extract(windows, names=("x", "y"), **kwargs):
    return tsfel.time_series_features_extractor(
        CONFIG, windows, fs=100, n_jobs=None, verbose=0, header_names=list(names), **kwargs
    )


def from_table(table, **kwargs):
    return tsfel.table_features_extractor(CONFIG, table, "id", fs=100, n_jobs=None, verbose=0, **kwargs)


@pytest.fixture
def series():
    rng = np.random.default_rng(0)
    return {name: rng.standard_normal((n, 2)) for name, n in (("a", 150), ("b", 100), ("c", 150))}


@pytest.fixture
def wide(series):
    parts = [
        pd.DataFrame({"id": name, "time": np.arange(len(s)), "x": s[:, 0], "y": s[:, 1]}) for name, s in series.items()
    ]
    return pd.concat(parts).sample(frac=1, random_state=0)


def test_wide_table(series, wide):
    features = from_table(wide, column_sort="time")
    assert features.index.tolist() == ["a", "b", "c"]
    assert features.index.name == "id"
    pd.testing.assert_frame_equal(features.reset_index(drop=True), extract(list(series.values())))


def test_row_order_is_kept_without_column_sort(series, wide):
    table = wide.sort_values(["time", "id"]).drop(columns="time")
    pd.testing.assert_frame_equal(from_table(table).reset_index(drop=True), extract(list(series.values())))


def test_long_table_with_channels_of_different_lengths(series, wide):
    long = wide.melt(["id", "time"], ["x", "y"], "kind", "value")
    options = {"column_sort": "time", "column_kind": "kind", "column_value": "value"}
    expected = from_table(wide, column_sort="time")
    pd.testing.assert_frame_equal(from_table(long, **options), expected)

    long = long[(long["kind"] == "x") | (long["time"] < 50)]
    features = from_table(long[(long["kind"] == "x") | (long["id"] != "b")], **options)
    x = [c for c in expected if c.startswith("x_")]
    pd.testing.assert_frame_equal(features[x], expected[x])
    y = extract([series[name][:50, 1:] for name in "ac"], names="y")
    np.testing.assert_allclose(features.loc[["a", "c"], y.columns], y)
    assert features.loc["b", y.columns].isna().all()


def test_table_with_windows(series, wide):
    features = from_table(wide, column_sort="time", window_size=60, step=30)
    counts = {name: (len(s) - 60) // 30 + 1 for name, s in series.items()}
    assert features.index.tolist() == [(name, i) for name, n in counts.items() for i in range(n)]
    expected = extract([s[i * 30 : i * 30 + 60] for name, s in series.items() for i in range(counts[name])])
    pd.testing.assert_frame_equal(features.reset_index(drop=True), expected)

    long_enough = from_table(wide, column_sort="time", window_size=120)
    assert long_enough.index.get_level_values("id").tolist() == ["a", "c"]
    with pytest.raises(ValueError, match="No series has 500 samples"):
        from_table(wide, window_size=500)


@pytest.mark.parametrize(
    "change, options, message",
    [
        (lambda t: t, {"column_sort": "when"}, r"no columns \['when'\]"),
        (lambda t: t, {"column_kind": "x"}, "one column in column_value"),
        (lambda t: t.iloc[:0], {}, "no samples"),
        (lambda t: t.assign(id=t["id"].where(t["id"] != "a")), {}, "missing values"),
    ],
)
def test_unusable_tables(wide, change, options, message):
    with pytest.raises(ValueError, match=message):
        from_table(change(wide), **options)


def converters():
    def polars(table):
        return pytest.importorskip("polars").DataFrame({c: table[c].to_numpy() for c in table})

    def arrow(table):
        return pytest.importorskip("pyarrow").table({c: table[c].to_numpy() for c in table})

    def record_batch(table):
        return arrow(table).combine_chunks().to_batches()[0]

    return [polars, arrow, record_batch]


@pytest.mark.parametrize("convert", converters())
def test_polars_and_arrow(series, wide, convert):
    expected = from_table(wide, column_sort="time")
    pd.testing.assert_frame_equal(from_table(convert(wide), column_sort="time"), expected)

    frames = [pd.DataFrame(s, columns=["x", "y"]) for s in series.values()]
    converted = [convert(frame) for frame in frames]
    options = {"fs": 100, "n_jobs": None, "verbose": 0}
    features = tsfel.time_series_features_extractor(CONFIG, converted, **options)
    pd.testing.assert_frame_equal(features, extract(frames))
    whole = tsfel.time_series_features_extractor(CONFIG, converted[0], window_size=50, **options)
    pd.testing.assert_frame_equal(whole, extract(frames[0], window_size=50))
    column = tsfel.time_series_features_extractor(CONFIG, converted[0]["x"], header_names=["x"], **options)
    pd.testing.assert_frame_equal(column, extract(frames[0]["x"], names="x"))

    transformer = tsfel.TSFELTransformer(CONFIG, fs=100)
    np.testing.assert_array_equal(transformer.fit_transform(converted), transformer.fit_transform(frames))
    assert transformer.feature_names_out_[0].startswith("x_")


def test_missing_values_of_polars_and_arrow_are_nan():
    values = [1, None, 3] * 20
    for column in (pytest.importorskip("polars").Series(values), pytest.importorskip("pyarrow").array(values)):
        with pytest.warns(UserWarning):
            features = tsfel.time_series_features_extractor(CONFIG, column, fs=100, verbose=0)
        assert features["0_Mean"].isna().all()


def test_lazy_frames_are_refused():
    lazy = pytest.importorskip("polars").LazyFrame({"x": [1.0, 2.0]})
    with pytest.raises(TypeError, match="collect"):
        tsfel.time_series_features_extractor(CONFIG, lazy, fs=100)


def test_one_series_does_not_start_worker_processes(monkeypatch, wide):
    def refuse(*args, **kwargs):
        raise AssertionError("started worker processes")

    monkeypatch.setattr("tsfel.feature_extraction.calc_features.ProcessPoolExecutor", refuse)
    table = wide[wide["id"] == "b"]
    features = tsfel.table_features_extractor(CONFIG, table, "id", "time", fs=100, verbose=0, n_jobs=-1)
    pd.testing.assert_frame_equal(features, from_table(table, column_sort="time"))
