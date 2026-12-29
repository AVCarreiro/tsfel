=========
Changelog
=========

Version 0.3.1 (unreleased)
==========================
- New features
    - ``TSFELTransformer`` extracts features in scikit-learn pipelines. Every transform returns the features learned by ``fit``
    - The new ``shape`` domain has seven features that tell when things happen in a window, for windows that are cut around an event. It is not part of the default set. Use ``get_features_by_domain(["statistical", "temporal", "spectral", "shape"])``
    - ``DropCorrelated`` and ``SelectRelevant`` select features in scikit-learn pipelines. ``DropCorrelated`` replaces the class announced for ``correlated_features``, and ``SelectRelevant`` keeps the features related to the target
    - ``FeatureSet`` saves, loads and extracts custom features written as Python functions, on their own or in ``TSFELTransformer`` next to the built-in ones. The new section of the personalised features guide shows how
    - ``feature_catalog`` describes each feature: its unit, whether it ignores the scale and the offset of the signal, and the shortest window it needs
    - ``table_features_extractor`` extracts features from a table that holds many time series, wide or long, and returns one row per series
    - ``StreamingExtractor`` extracts features from a signal that arrives in pieces, with the same results as for the whole signal
    - The extractors and ``TSFELTransformer`` accept Polars and Arrow tables and columns
    - ``time_series_features_extractor`` accepts ``representations=("raw", "diff")`` to also extract the features of the signal's differences
    - ``representations`` also accepts ``"direction_free"``, for motion sensors that may be worn at another angle. It extracts the features of the magnitude of the signal, its part along gravity and the size of its part across gravity. It is off by default and needs ``triads``, the three axes of each sensor. The new guide has the definitions and the limits
    - ``time_series_features_extractor`` and ``signal_window_splitter`` accept ``step``, the number of samples between windows, as an alternative to ``overlap`` (`#171 <https://github.com/fraunhoferportugal/tsfel/issues/171>`_)
    - ``time_series_features_extractor`` accepts ``stable_names=True`` to name spectrogram and wavelet features by position, so that names do not depend on ``fs``

- Changes
    - Windows of equal length are extracted together, one feature at a time for all windows, which is 8 to 80 times faster for the default features and many windows. Results match the previous ones within rounding. Windows are processed in blocks, so that memory use does not grow with their number, and ``n_jobs`` sets the number of threads
    - ``n_jobs=-1`` starts with four worker processes, and starts the others only when enough work remains. Starting one for each core took longer than short jobs, mostly on Windows. A positive ``n_jobs`` still starts that many
    - Feature extraction is about twice as fast for single-axis input, which computed every feature twice. Thanks to Madson Dias (`#189 <https://github.com/fraunhoferportugal/tsfel/pull/189>`_)
    - ``mfcc`` uses the whole signal. It ignored every sample after the first 512. Its values change for windows longer than 512 samples
    - Windows with missing or infinite values, and windows too short for a feature, no longer stop the extraction. The features that cannot be computed are NaN, and one warning lists them. Personal features still receive the signal as it is
    - Passing a 2D array with more channels than samples gives a warning, because it is often a set of windows
    - ``merge_time_series`` and ``dataset_features_extractor`` resample to exactly the requested sampling frequency. It was slightly lower, by one part in the number of samples, so the features of resampled data change slightly
    - Invalid arguments raise a ``ValueError`` instead of ``SystemExit``, which closed programs that handle errors. ``window_size`` and ``n_jobs`` accept NumPy integers, and ``n_jobs`` accepts ``-2`` and lower, as in scikit-learn

- Bugfixes
    - A script that extracts features in parallel without ``if __name__ == "__main__":`` no longer runs forever. It raises an error that explains the fix
    - ``hurst_exponent`` returns NaN instead of raising an error for signals with long constant parts, such as a step
    - ``Autocorrelation`` is NaN instead of ``None`` when the function never drops below 1/e, so the feature table no longer turns into objects
    - Passing ``fs`` to ``time_series_features_extractor`` or ``calc_window_features`` no longer overwrites the sampling frequency stored in the config, so later calls without ``fs`` use the config's own value again
    - ``correlated_features`` no longer modifies the input DataFrame, and no longer raises a ``Pandas4Warning`` on pandas 3.1 or newer (`#208 <https://github.com/fraunhoferportugal/tsfel/pull/208>`_, by `Daniel Carradinha <https://github.com/Carradinha>`_)
    - On pandas 2, a signal whose index holds floats, such as time in seconds, is split into windows by position. It was split by index value, which gave windows of the wrong length
    - ``time_series_features_extractor`` accepts a Series whose index has no label 0, such as a slice of a longer signal. It raised a ``KeyError``
    - ``dataset_features_extractor`` accepts one file name as ``search_criteria``, as the documentation shows. It read the name letter by letter, found no files and saved nothing
    - ``dataset_features_extractor`` skips a recording shorter than one window, with a warning. It raised an ``IndexError`` and left the remaining folders without features
    - ``dataset_features_extractor`` keeps the folder names in the output. It removed spaces and some other characters, so the features of ``a b`` and ``ab`` overwrote each other
    - ``dataset_features_extractor`` skips a recording whose sensors have no time in common, with the same warning. It raised a ``ValueError``
    - ``time_series_features_extractor`` raises an error for a list of signals with ``window_size``. It split the list instead of each signal, which gave a wrong table
    - ``ecdf_percentile``, ``ecdf_percentile_count`` and ``ecdf_slope`` treat only constant signals as constant. They also did so for signals whose first and last values are equal
    - ``dataset_features_extractor`` saves the features inside ``output_directory`` when ``main_directory`` is a relative path. Without a slash at the end of ``output_directory``, or with ``..`` in ``main_directory``, they were saved beside it
    - ``dataset_features_extractor`` skips files that are not numeric tables again. A file with uneven rows raised an ``AttributeError``, and on pandas 3 a text file stopped the run
    - ``entropy`` with ``prob="kde"`` or ``prob="gauss"`` is correct for signals with only negative values. An unknown ``prob`` raises a clear ``ValueError``
    - ``get_number_features`` counts personal features. ``add_feature_json`` did not save their number of values, so it raised a ``KeyError``
    - The complexity of a personal feature is measured for each signal length on its own. The times of shorter signals were included, which made features look faster than they are
    - The dataset loaders raise the error of a failed download, and keep only complete datasets. They printed or ignored the error, and a partly downloaded dataset stayed in the cache

- Documentation
    - Added pages on scikit-learn pipelines, the feature catalogue and moving from tsfresh
    - Added a two-page cheat sheet (``docs/cheatsheet``), linked from the README and the Get Started page
    - Corrected ``time_unit`` in the ``dataset_features_extractor`` example, and the name and default of ``resample_rate`` in its docstring
    - Corrected the sampling frequencies in the docstrings of ``load_biopluxecg`` (100 Hz) and ``load_ucihar`` (50 Hz)

- Development
    - Added ``benchmarks/run.py``, which compares TSFEL with other feature sets on accuracy and speed

Version 0.3.0
=============
- New features
    - Added support for Python 3.14
    - Added ``tsfel.__version__``

- Changes
    - TSFEL now requires Python 3.11 or newer. On Python 3.8–3.10, ``pip`` keeps installing TSFEL 0.2.0
    - Raised the minimum dependency versions: NumPy 1.26, SciPy 1.11.2, pandas 2.1.1, scikit-learn 1.3.1, PyWavelets 1.9, statsmodels 0.14 and requests 2.32.4. PyWavelets 1.9 gives identical wavelet features on NumPy 1.x and 2.x
    - ``setuptools`` is no longer installed as a runtime dependency
    - Some feature values differ from 0.2.0 because of the bugfixes below: ``auc``, ``entropy``, ``wavelet_entropy`` and, for synthetic signals, the spectral features based on the FFT
    - Progress bars use tqdm and show what is being counted (windows or features), and elapsed and remaining time. They are written to stderr. In Jupyter, install ``ipywidgets`` for a widget bar
    - IPython is no longer a dependency

- Removed
    - The undocumented ``progress_bar_terminal``, ``progress_bar_notebook`` and ``display_progress_bar``, and ``tsfel.get_ipython``, ``tsfel.HTML`` and ``tsfel.display``, which were exposed by accident

- Bugfixes
    - ``auc`` underestimated the area of signals that cross zero
    - ``entropy`` depended on floating-point round-off: computed signals with repeated values, such as sine waves, gave different results on Linux, macOS and Windows. Values that differ only by round-off are now counted as the same value
    - ``wavelet_entropy`` returned 0 for any signal whose values sum to zero, such as ``[1, -1, 2, -2]``. It now returns 0 only for an all-zero signal
    - Spectral features ignore FFT round-off. A pure tone had a spectral skewness of about 10\ :sup:`7` and 161 spectral peaks, values that also changed between NumPy 1.x and 2.x; it now has zero spread, skewness and kurtosis, and one peak. On real signals, only ``spectral_entropy`` changes, by about 0.03%

- Documentation
    - Migrated the documentation to the PyData Sphinx theme, with light and dark modes (`#186 <https://github.com/fraunhoferportugal/tsfel/pull/186>`_)
    - Rewrote the personalised features guide as three steps (write, register and extract), with a working example

- Development
    - ``pyproject.toml`` is now the only source of packaging metadata; ``setup.py`` and ``requirements/*.txt`` were removed. Set up a development environment with ``pip install -e . --group dev`` (pip 25.1 or newer)
    - CI tests Python 3.11–3.14 on Linux, macOS and Windows, the lowest supported dependency versions, the dataset loaders (in a separate job) and the pre-commit hooks
    - GitHub Actions are pinned to commit SHAs and kept up to date by Dependabot
    - The wavelet and spectral tests now check values derived from theory instead of values recorded from earlier runs

Version 0.2.0
=============
- New features
    - Added support for Python 3.13 (`#176 <https://github.com/fraunhoferportugal/tsfel/pull/176>`_)

- Changes
    - Replaced ``numpy.trapz`` with ``scipy.integrate.trapezoid`` for consistent behavior and compatibility with NumPy < 2 (`#178 <https://github.com/fraunhoferportugal/tsfel/issues/178>`_)

Version 0.1.9
=============
- Changes
    - Replaced the ``Histogram`` feature with ``Histogram mode`` (`#167 <https://github.com/fraunhoferportugal/tsfel/pull/167>`_)

- Improvements
    - The ``correlated_features`` method now supports returning a filtered feature vector (`#163 <https://github.com/fraunhoferportugal/tsfel/pull/163>`_)

- Documentation
    - Set up a Slack community invite (`#164 <https://github.com/fraunhoferportugal/tsfel/issues/164>`_)
    - Enhanced documentation for ``the time_series_feature_extraction`` and ``get_features_by_domain functions``
    - Updated the main example notebook on Human Activity Recognition (`#159 <https://github.com/fraunhoferportugal/tsfel/issues/159>`_)

Version 0.1.8
=============
- New Features
    - Added a new Datasets module with convenient methods to load single-problem datasets (`#156 <https://github.com/fraunhoferportugal/tsfel/pull/156>`_)
    - Improved the ``get_features_by_domain`` method, allowing easier selection of multiple feature domain combinations

- Improvements
    - Significantly reduced the computational time for the LPCC feature (`#153 <https://github.com/fraunhoferportugal/tsfel/pull/153>`_)
    - Resolved deprecation issues with SciPy Wavelets by switching to PyWavelets for features that rely on wavelets (`#147 <https://github.com/fraunhoferportugal/tsfel/pull/147>`_)
    - Renamed the ``fft_mean_coefficient`` feature to ``spectrogram_mean_coefficient`` for descriptive correctness (`#145 <https://github.com/fraunhoferportugal/tsfel/pull/145>`_)

- Bugfixes
    - Fixed a bug causing a circular import issue (`#154 <https://github.com/fraunhoferportugal/tsfel/pull/154>`_)
    - Fixed a ResourceWarning when loading the feature configuration file (`#152 <https://github.com/fraunhoferportugal/tsfel/pull/152>`_)
    - Removed the use of ``eval`` (`#150 <https://github.com/fraunhoferportugal/tsfel/pull/150>`_)

- Documentation
    - Major documentation updates, including detailed explanations of the expected input and output data formats

Version 0.1.7
=============
- New features
    - Implemented the Lempel-Ziv-Complexity in the temporal domain (`#146 <https://github.com/fraunhoferportugal/tsfel/pull/146>`_)
    - Added the fractal domain with the following features (`#144 <https://github.com/fraunhoferportugal/tsfel/pull/144>`_):
        - Detrended fluctuation analysis (DFA)
        - Higuchi fractal dimension
        - Hurst exponent
        - Maximum fractal length
        - Multiscale entropy (MSE)
        - Petrosian fractal dimension

- Changes
    - Changed the ``autocorrelation`` logic. It now measures the first lag below (1/e) from the ACF (`#142 <https://github.com/fraunhoferportugal/tsfel/issues/142>`_).

Version 0.1.6
=============
- Changes
    - Feature ``total energy`` changed name to ``average power``
    - Features ``peak to peak``, ``absolute energy`` and ``entropy`` are now classified as statistical

- Bugfixes
    - Fixed a bug on numpy bool usage (`#133 <https://github.com/fraunhoferportugal/tsfel/issues/133>`_)
    - Fixed a bug on features' header names

- Improvements
    - Correlated features are now computed using absolute value
    - Unit tests improvements
    - Refactoring of some code sections and overall improved stability\


Version 0.1.5
=============
-  Bugfixes
   - Fixed a bug on scipy function median_absolute_deviation to median_abs_deviation (`#128 <https://github.com/fraunhoferportugal/tsfel/pull/128>`_)
   - Fixed on pandas function df.append to pd.concat (`#120 <https://github.com/fraunhoferportugal/tsfel/pull/120>`_)


Version 0.1.4
=============
- Bugfixes
    - Fixed a bug on the progress bar not being displayed if the signal is passed already divided into windows (`#49 <https://github.com/fraunhoferportugal/tsfel/issues/49>`_)
    - Fixed a bug on the ``distance`` feature (`#54 <https://github.com/fraunhoferportugal/tsfel/issues/54>`_)
    - Fixed a bug raising zero division in the ECDF slope feature (`#57 <https://github.com/fraunhoferportugal/tsfel/pull/57>`_)
    - Fixed a bug when adding customised features using the JSON
    - Fixed a bug on LPC was returning inconsistent values (`#58 <https://github.com/fraunhoferportugal/tsfel/pull/58>`_)
    - Fixed a bug on normalised autocorrelation (`#64 <https://github.com/fraunhoferportugal/tsfel/pull/64>`_)

- Improvements
    - Refactoring of some code sections and overall improved stability
    - The documentation has been improved and a FAQ section was created
    - The ``window_splitter`` parameter is now deprecated. If the user selected a ``window_size`` it is assumed that the signal must be divided into windows.
    - Unit tests improvements

- New features
    - Added to return the size of the feature vector from the configuration dictionary (`#50 <https://github.com/fraunhoferportugal/tsfel/issues/50>`_)


Version 0.1.3
=============
- Bugfixes
    - Bug fixes on computational complexity calculation (`#15 <https://github.com/fraunhoferportugal/tsfel/pull/15>`_)
    - Fixed an error on `lpcc` feature (`#38 <https://github.com/fraunhoferportugal/tsfel/pull/38>`_)
    - Removed `entropy` warning (`#38 <https://github.com/fraunhoferportugal/tsfel/pull/38>`_)

- Improvements
    - Code cleaning on (`TSFEL_HAR_Example.ipynb <https://github.com/fraunhoferportugal/tsfel/blob/development/notebooks/TSFEL_HAR_Example.ipynb>`_)
    - `ecdf` code cleaning and computational optimization
    - Overlap value is now optional and set to default as 0
    - Unit test improvements
    - Nomenclature review of peak-related features

- New features:
    - Added new tutorials based on Jupyter notebooks (`#19 <https://github.com/fraunhoferportugal/tsfel/issues/19>`_)
    - Added progress bar during feature extraction (`#16 <https://github.com/fraunhoferportugal/tsfel/issues/16>`_)
    - Implemented multiprocessing. The `n_jobs` kwarg selects the number of CPUs to be scheduled (`#30 <https://github.com/fraunhoferportugal/tsfel/pull/30>`_)
    - Added the `neighbourhood_peaks` feature


Version 0.1.1
=============

- Added new features
    - Empirical cumulative distribution function
    - Empirical cumulative distribution function percentile
    - Empirical cumulative distribution function slope
    - Empirical cumulative distribution function percentile count
    - Spectral entropy
    - Wavelet entropy
    - Wavelet absolute mean
    - Wavelet standard deviation
    - Wavelet variance
    - Wavelet energy

- Minor fixes for Google Colab


Version 0.1.0
=============

- Release of TSFEL with documentation
