===========
Get Started
===========

``TSFEL`` is a simple yet powerful package for time series feature extraction. This page summarizes the key points to help you get started with using ``TSFEL`` for your feature extraction tasks. We begin by presenting the input data types, window splitting configurations, and the output data structure. Finally, we describe the available feature sets and important aspects of feature extraction configuration.

Extract from time series stored in DataFrames, Series or ndarrays
-----------------------------------------------------------------

Let's start by downloading some data. The following method returns a single-lead electrocardiogram (ECG) recorded at 100 Hz for a duration of 10 seconds.

.. code:: python

    import tsfel
    import pandas as pd

    data = tsfel.datasets.load_biopluxecg()    # A single-lead ECG collected during 10 s at 100 Hz.

Let us look to the input data structure:

.. code:: python

    data.head()
    0    2.898565
    1    2.462342
    2    -0.513560
    3    -5.263333
    4    -8.934970
    dtype: float64

Our input data is a ``Series`` named *LeadII*. Note that ``TSFEL`` can also handle multivariate time series. In such cases, you will need to include the additional time series as a ``DataFrame`` or ``ndarray``.

Now that we have the input data, we are ready for the feature extraction step. ``TSFEL`` relies on JSON configuration files to set up the configuration for feature extraction. We provide a set of template JSON configurations that can be used out of the box to extract all or individual feature sets.

In this example, we will use the configuration that extracts all available features from the temporal, statistical, and spectral sets.

.. code:: python

    cfg = tsfel.get_features_by_domain() # Extracts the temporal, statistical and spectral feature sets.
    X = tsfel.time_series_features_extractor(cfg, data, fs=100)
    X.shape    # (1, 165)

We now have ``X`` as the extracted feature vector, composed of 165 features calculated for the entire length of the input data.

Alternatively, if we are interested in performing window splitting before the feature extraction, we can divide the input data into shorter 10 equal-length windows of size 100 (corresponding to 1 second).

.. code:: python

    cfg = tsfel.get_features_by_domain()    # Extracts the temporal, statistical and spectral feature sets.
    X = tsfel.time_series_features_extractor(cfg, data, fs=100, window_size=100)    # Performs window splitting before feature extraction
    X.shape    # (10, 165)


Extract from time series stored in datasets
-------------------------------------------

In the previous section, we observed how TSFEL can be used for feature extraction on time series stored in memory. The process of training machine learning models requires significant amounts of data. Time series datasets are often organised in a multitude of different schemas defined by the entities who collected and curated the data.
TSFEL provides a method to increase flexibility when extracting features over multiple files stored in datasets. We provide below a list of assumptions when using this method and how TSFEL handles it:

* **Time series are stored on different file locations**

  * TSFEL crawls over a given dataset root directory and extracts features from all text files which match filenames provided by the user


* **Files store time series in delimited format**

  * TSFEL expects that the first column must contain the timestamp and following columns contain the time series values.


* **Files might not be synchronised in time**

  * TSFEL handles this assumption by conducting a linear interpolation to ensure all the time series are synchronised in time before feature extraction. The resampling frequency is set by the user.


The following code block extracts features on data residing over ``main_directory``, from all files named ``Accelerometer.txt``. Timestamps were recorded in nanoseconds and the resampling frequency is set to 100 Hz.

.. code:: python

  import tsfel

  main_directory = '/my_root_dataset_directory/'        # The root directory of the dataset
  output_directory = '/my_output_feature_directory/'    # The resulted file from the feature extraction will be saved on this directory

  data = tsfel.dataset_features_extractor(
                        main_directory, tsfel.get_features_by_domain(), search_criteria="Accelerometer.txt",
                        time_unit=1e-9, resample_rate=100, window_size=250,
                        output_directory=output_directory
         )


Input data formats
------------------

``TSFEL`` offers flexibility concerning the datatypes and dimensions that specify the format of the time series data. It supports both univariate and multivariate series.

A time series is a series of real valued observations taken at successive equally spaced points in time. We usually define the total number of observations as *length*. Univariate series consists of a single variable evolving over time (e.g., the daily closing stock prices for a given company). Multivariate series are composed of several variables concurrently evolving over time and we usually refer to each variable as a *dimension*. For instance, the input data from an accelerometer that measures the tridimensional acceleration (x, y, and z) has 3 dimensions. Note we assume that all dimensions share the same sampling frequency.

``TSFEL`` supports time series stored in  ``ndarray``, ``Series`` and ``DataFrame`` . We provide below an intuitive visual guide that summarizes the supported input data types and dimensions.

.. _visual_guide:

.. figure:: ../imgs/tsfel_visual_guide.png
    :align: center
    :scale: 15 %
    :alt: A visual guide do data representation in TSFEL.

    A visual intro to data representation in TSFEL.

Feature extraction relies on the ``time_series_features_extractor`` method. Its base arguments are ``input_data``, which stores the time series data, and ``features_dict``, which contains the feature extraction configuration. Further explanation on feature extraction configuration is available :ref:`here <feature-config>`.

A univariate time series must be stored in one column with several rows of observations. The ``time_series_features_extractor`` extracts features from the whole length of a time series (:numref:`visual_guide` A) or from shorter fixed-size windows (:numref:`visual_guide` B).

The several variables of multivariate time series must be stored in separate columns. Similarly, to the univariate case, ``time_series_features_extractor`` extracts features from the whole length of a time series (:numref:`visual_guide` C) or from shorter fixed-size windows (:numref:`visual_guide` D).

Output data format
------------------

The output is always provided as a ``DataFrame`` object, with the results from different features along the columns. If the input is multivariate, the features from the various dimensions are horizontally stacked together. The rows correspond to the values extracted from the entire time series (or from the windows, in the case of window division).

.. list-table::
   :widths: 15 15 15 15 15 15 10
   :header-rows: 0

   * -
     - 0_feature_1
     - 0_feature_2
     - ...
     - 1_feature_1
     - 1_feature_2
     - ...
   * - Window / Time Series
     -
     -
     - ...
     -
     -
     - ...
   * - ...
     -
     -
     - ...
     -
     -
     - ...

Note: If the input is stored in a ``Series`` or ``DataFrame`` objects with column names, the prefixes 0_* and 1_* are replaced by the variable names (e.g., AccX_feature_1, AccY_feature_1).

Use TSFEL in a scikit-learn pipeline
------------------------------------

``TSFELTransformer`` puts the feature extraction in a scikit-learn pipeline, together with the steps that select features and the model. Each row of the input is one window, given as an array of shape (windows, samples) or (windows, samples, channels), or as a list of windows.

.. code:: python

    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    import tsfel

    # 40 windows of 2 s at 100 Hz: slow and fast oscillations with noise
    rng = np.random.default_rng(0)
    t = np.arange(200) / 100
    y = np.repeat(["slow", "fast"], 20)
    frequency = np.where(y == "slow", 2, 4) + rng.random(40)
    X = np.sin(2 * np.pi * frequency[:, None] * t) + rng.standard_normal((40, 200))

    model = make_pipeline(
        tsfel.TSFELTransformer(fs=100, representations=("raw", "diff")),
        tsfel.DropCorrelated(threshold=0.95),    # drops features that repeat another one
        RandomForestClassifier(random_state=0),
    )
    cross_val_score(model, X, y).mean()

The features to drop are learned from the training data only, so cross-validation does not leak the test data. ``representations=("raw", "diff")`` also extracts the features of the differences between consecutive samples, which often improves classification.

If you need a smaller set of features, for example to interpret a model, add ``tsfel.SelectRelevant()`` before the model. It keeps the features that are related to ``y``.

Which settings to use
---------------------

Two questions decide the settings:

- **Does each window hold one event that starts at about the same place?** Heartbeats, gestures and machine cycles do. Add the *shape* domain, which tells when things happen. A window cut from a continuous signal, such as walking, starts at any moment and gains nothing from it.
- **Does the signal have one channel or several?** The features of the differences, ``representations=("raw", "diff")``, helped on single-channel signals. They made no clear difference on multichannel ones, where they double the number of features.

If a motion sensor may be worn at another angle than in the training data, see :ref:`direction_free`.

In both cases, ``DropCorrelated`` before the model removes redundant features.

.. code:: python

    # One event per window, one channel
    events = tsfel.TSFELTransformer(
        ["statistical", "temporal", "spectral", "shape"], fs=100, representations=("raw", "diff")
    )

    # Windows of a continuous signal with several channels
    continuous = tsfel.TSFELTransformer(fs=100)

The advice comes from the benchmark in ``benchmarks/README.md``. Compare both settings on your own data, with cross-validation.

Tables with many series
-----------------------

``table_features_extractor`` reads one table that holds many series, and returns one row per series. The table can come from pandas, Polars or Arrow. For a table with the values of all channels in one column, also pass ``column_kind`` and ``column_value``.

.. code:: python

    import numpy as np
    import pandas as pd
    import tsfel

    table = pd.DataFrame({
        "patient": np.repeat(["p1", "p2"], 300),
        "time": np.tile(np.arange(300) / 100, 2),
        "ecg": np.random.default_rng(0).standard_normal(600),
    })
    cfg = tsfel.get_features_by_domain()
    X = tsfel.table_features_extractor(cfg, table, column_id="patient", column_sort="time", fs=100)

Signals that arrive in pieces
-----------------------------

``StreamingExtractor`` keeps the samples that the next windows need, and returns the features of each window once it is complete. The features are the same as for the whole signal.

.. code:: python

    stream = tsfel.StreamingExtractor(cfg, window_size=200, step=100, fs=100)
    for piece in np.array_split(table["ecg"].to_numpy(), 10):  # for example, packets from a sensor
        features = stream.update(piece)
        for start, row in features.iterrows():
            print(f"Window from sample {start}: mean {row['0_Mean']:.3f}")

Small labelled datasets
-----------------------

`TabPFN <https://github.com/PriorLabs/TabPFN>`_ is a pretrained model for small tables, and it works well on extracted features. On 17 regression datasets with 65 to 567 training series, this pipeline had a lower error than extra trees on 16, by 7% on average. Compare both on your data, because on the remaining one its error was much higher. It needs ``pip install tabpfn`` and downloads its weights on first use. Check the licence of the weights: those of version 2 are open, those of later versions may not allow commercial use.

.. code:: python

    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.pipeline import make_pipeline
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    model = make_pipeline(
        tsfel.TSFELTransformer(
            ["statistical", "temporal", "spectral", "shape"], fs=100, representations=("raw", "diff")
        ),
        tsfel.DropCorrelated(),
        SelectKBest(f_regression, k=200),
        TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu"),
    )

Missing values and short windows
--------------------------------

A window with missing or infinite values gives ``NaN`` for all the features of the affected channel. A window that is too short for a feature gives ``NaN`` for that feature. A warning tells when this happens. Interpolate the signal first if only a few samples are missing, or use a model that accepts missing values, such as ``HistGradientBoostingClassifier``.

Feature sets
------------

Our feature sets are divided according to the *temporal*, *statistical*, *spectral*, *fractal*, and *shape* domains.

.. figure:: ../imgs/tsfel_feature_sets_squared.png
    :align: center
    :scale: 15 %
    :alt: The available feature sets in TSFEL - temporal, statistical, spectral and fractal.

    The available feature sets in TSFEL - temporal, statistical, spectral and fractal.

**Temporal** features analyze the changes and patterns in data over time. They capture information such as trends, cycles, and temporal correlations, which are essential for understanding dynamic behaviors and predicting future values. Time-domain features sensitive to the ordering of observations are included in this set.

**Statistical** features summarize data using descriptive statistics. They include measures such as mean, variance, skewness, and kurtosis, providing a comprehensive overview of the data distribution, central tendency, dispersion, and shape. Features insensitive to the ordering of observations are included in this set.

**Spectral** features focus on the frequency domain of the data. By transforming data using techniques like Fourier or wavelet transforms, they reveal underlying periodicities, harmonics, and frequency components, which are crucial for identifying cyclical patterns and oscillations.

**Fractal** features describe the complexity and self-similarity of data across different scales. They are derived from fractal theory and include measures like fractal dimension, capturing the intricate patterns and irregularities that are often present in natural and complex systems.

**Shape** features describe when things happen in a window, such as the position of the maximum or the mean of each tenth of the signal. They suit windows that are cut around an event, such as a heartbeat or a gesture. In windows of a continuous signal, which start at any moment, the position has no meaning. These features are not part of the default set:

.. code:: python

  cfg = tsfel.get_features_by_domain(["statistical", "temporal", "spectral", "shape"])

The description of each feature is available :ref:`here <feature-list>`.

.. _feature-config:

Set up the feature extraction config file
------------------------------------------
``TSFEL`` provides a large number of time series features by default. However, there are occasions when you might not need to extract the complete feature set. Examples include scenarios where models will be deployed on low-power embedded devices or when you simply want to specify which features are extracted.

The ``TSFEL`` complete feature set includes features from the statistical, temporal, spectral, and fractal domains. Some features also have their own hyperparameters, such as the number of bins for the histogram or the wavelet family. Information regarding which features to extract and their hyperparameters is stored in a JSON feature configuration file.

We provide convenient methods to easily set up JSON configuration files to extract the complete feature set or feature sets related to individual domains. An example is provided below:

.. code:: python

  import tsfel

  cfg_file = tsfel.get_features_by_domain()               # All features will be extracted.
  cgf_file = tsfel.get_features_by_domain("statistical")  # All statistical domain features will be extracted
  cgf_file = tsfel.get_features_by_domain("temporal")     # All temporal domain features will be extracted
  cgf_file = tsfel.get_features_by_domain("spectral")     # All spectral domain features will be extracted
  cgf_file = tsfel.get_features_by_domain("fractal")      # All fractal domain features will be extracted
  cgf_file = tsfel.get_features_by_domain("shape")        # All shape domain features will be extracted

To create a customized set of features, you need to edit the JSON feature configuration file accordingly by setting the value of the ``use`` key to ``yes`` or ``no`` as appropriate. Some feature extractors also have a ``parameter`` key to configure individual settings. An example file is available `here <https://github.com/fraunhoferportugal/tsfel/blob/development/tsfel/feature_extraction/features.json/>`_.

Usage example
-------------

We provide an `example notebook <https://colab.research.google.com/github/fraunhoferportugal/tsfel/blob/master/notebooks/TSFEL_HAR_Example.ipynb>`_ that summarizes the complete development stack using ``TSFEL``, including feature extraction, modeling, and model evaluation applied to a Human Activity Recognition (HAR) dataset.
