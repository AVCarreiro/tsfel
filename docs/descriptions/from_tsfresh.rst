===================
Moving from tsfresh
===================

This page shows the TSFEL equivalent of common tsfresh code. The two libraries compute different features, so a model needs to be trained again.

Input
-----

tsfresh reads one table with a column that identifies each series. ``tsfel.table_features_extractor`` reads the same tables, wide or long, from pandas, Polars or Arrow.

.. code:: python

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    y = pd.Series([0, 1] * 10)
    table = pd.DataFrame({
        "id": np.repeat(np.arange(20), 100),
        "time": np.tile(np.arange(100), 20),
        "x": rng.standard_normal(2000) * np.repeat(1 + y, 100).to_numpy(),
        "y": rng.standard_normal(2000),
    })

Extraction
----------

.. code:: python

    # tsfresh
    from tsfresh import extract_features
    features = extract_features(table, column_id="id", column_sort="time")

.. code:: python

    # TSFEL. fs is the sampling frequency in Hz, which gives the spectral features their unit
    import tsfel
    features = tsfel.table_features_extractor(
        tsfel.get_features_by_domain(), table, column_id="id", column_sort="time", fs=100, n_jobs=None
    )

``column_kind`` and ``column_value`` work as in tsfresh, for tables with the values of all channels in one column.

Selection and pipelines
-----------------------

.. list-table::
   :header-rows: 1

   * - tsfresh
     - TSFEL
   * - ``extract_features``
     - ``tsfel.table_features_extractor``, or ``tsfel.time_series_features_extractor`` for arrays and lists of windows
   * - ``select_features``, ``FeatureSelector``
     - ``tsfel.SelectRelevant``
   * - ``FeatureAugmenter``, ``RelevantFeatureAugmenter``
     - ``tsfel.TSFELTransformer``, followed by ``tsfel.SelectRelevant``
   * - ``MinimalFCParameters``, ``EfficientFCParameters``
     - ``tsfel.get_features_by_domain("statistical")``, or other domains
   * - ``roll_time_series``
     - ``window_size`` with ``overlap`` or ``step``
   * - ``impute``
     - An imputer of scikit-learn. TSFEL gives ``NaN`` only for windows with missing values or too few samples

The transformer reads one window per row, or a list of windows.

.. code:: python

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(
        tsfel.TSFELTransformer(fs=100),
        tsfel.DropCorrelated(),
        tsfel.SelectRelevant(),
        RandomForestClassifier(random_state=0),
    )
    windows = [series[["x", "y"]] for _, series in table.sort_values("time").groupby("id")]
    model.fit(windows, y)

Both selections use the Benjamini-Hochberg procedure to limit the share of irrelevant features. The tests differ: ``SelectRelevant`` uses the Kruskal-Wallis test for classes and Spearman's correlation for numbers, and it always keeps at least ten features.
