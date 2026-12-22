=================
Feature Catalogue
=================

The table shows how each feature reacts to changes of the signal, which helps to choose features. For example, if a sensor drifts or its offset differs between devices, prefer features that ignore the offset. ``tsfel.feature_catalog()`` returns the same table as a ``DataFrame``, with the description, function and default parameters of each feature.

.. code:: python

    import tsfel

    catalog = tsfel.feature_catalog()
    catalog[catalog["offset_invariant"] & catalog["scale_invariant"]].index

* **Default** tells whether ``tsfel.get_features_by_domain()`` includes the feature.
* **Values** is the number of values with the default parameters. Short windows give fewer spectrogram values.
* **Unit** is written in terms of the unit of the signal, with the sampling frequency in Hz. A feature with unit 1 has no unit, and time counted in samples has none either. *Other* marks features that do not follow a power of the signal or of the sampling frequency.
* **Ignores scale** and **ignores offset** tell whether the feature stays the same when the signal is multiplied by a positive number, or when a constant is added to it.
* **Shortest window** is the number of samples that the feature needs.

With the default parameters, ``ECDF`` returns the same ten numbers for all windows of the same length, and ``ECDF Percentile Count`` and ``Entropy`` do not vary between signals without repeated values. Leave them out unless the signal has repeated values, and leave ``ECDF`` out in any case.

.. csv-table::
   :file: _generated/feature_catalog.csv
   :header-rows: 1
