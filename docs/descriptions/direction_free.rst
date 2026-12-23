.. _direction_free:

===========================
Motion Sensors at Any Angle
===========================

An accelerometer measures along its own X, Y and Z axes. If a phone or a watch is worn at another angle, the same walk gives other numbers on each axis, and a model trained on the first angle makes more mistakes.

The ``"direction_free"`` representation adds three signals per sensor that stay the same at every angle, and extracts the usual features from them. It is **off by default**. Turn it on by naming it in ``representations`` and giving the axes of each sensor in ``triads``.

.. code:: python

    import numpy as np
    import pandas as pd
    import tsfel

    # 10 s of walking at 50 Hz, in m/s² and with gravity. The Z axis points up
    t = np.arange(500) / 50
    rng = np.random.default_rng(0)
    walk = pd.DataFrame({
        "acc_x": 1.5 * np.sin(2 * np.pi * t),
        "acc_y": 0.5 * np.sin(np.pi * t),
        "acc_z": 9.81 + 3 * np.sin(4 * np.pi * t),
    }) + rng.normal(0, 0.1, (500, 3))

    features = tsfel.time_series_features_extractor(
        tsfel.get_features_by_domain(),
        walk,
        fs=50,
        window_size=100,
        representations=("raw", "direction_free"),
        triads={"acc": ["acc_x", "acc_y", "acc_z"]},
        verbose=0,
    )
    features[["acc_x_Mean", "acc_magnitude_Mean", "acc_vertical_Mean", "acc_horizontal_Mean"]]

``TSFELTransformer``, ``StreamingExtractor`` and ``table_features_extractor`` (for wide tables) take the same two arguments. Use ``representations="direction_free"`` to leave out the features of the axes themselves.

Definition
----------

TSFEL first finds which way is up, once per window. It averages each axis of the accelerometer over the window. Movement mostly cancels out in this mean and gravity remains. Dividing the mean by its length gives the vertical direction, *u*::

    mean = (mean of x, mean of y, mean of z)
    u    = mean / length of mean

A sensor at rest measures an acceleration of 1 g upwards, so *u* points up. Each sample (x, y, z) of a sensor then gives three values, in the unit of the sensor:

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - Signal
     - Definition
     - Meaning for an accelerometer
   * - ``magnitude``
     - √(x² + y² + z²)
     - The strength of the acceleration in any direction. It includes gravity, so it is about 9.81 m/s² at rest, not 0.
   * - ``vertical``
     - x · u\ :sub:`x` + y · u\ :sub:`y` + z · u\ :sub:`z`
     - The part along gravity, such as the bounce of each step. It has a sign, and it also includes gravity.
   * - ``horizontal``
     - √(magnitude² − vertical²)
     - The size of the part across gravity, such as swaying and pushing forward. It is never negative.

Sensors other than accelerometers
---------------------------------

A gyroscope or a magnetometer in the same device can use the same vertical direction. For a gyroscope, ``vertical`` is the speed of turning around the vertical axis, as when a person turns a corner.

.. code:: python

    triads = {
        "acc": ["acc_x", "acc_y", "acc_z"],  # first, because it gives the vertical
        "gyr": ["gyr_x", "gyr_y", "gyr_z"],
    }

The first sensor in ``triads`` must be an accelerometer whose signal includes gravity. Many phones also offer a *linear* or *user* acceleration, from which gravity has been removed. That signal has no vertical direction, and TSFEL warns if the first sensor looks like one. It can come later in ``triads``.

Limits
------

- **Only the angle is corrected.** A sensor that moves from the wrist to the ankle records another movement, and stays a hard case.
- **Forward and sideways look the same.** The horizontal signal has a size and no direction.
- **Posture is lost.** The angle of the sensor also tells standing from lying down. Only the features of the axes keep that, so keep ``"raw"`` unless the angle is unknown or arbitrary.
- **Gravity is an estimate.** It is less exact in short windows, with strong uneven movement, and in a vehicle that brakes or takes a long bend.
- **The angle must hold during a window.** If the sensor turns within the window, as on a swinging arm, the mean gives one average direction.
- **All sensors must turn together.** They have to be fixed to the first one, with their axes in the same directions.
- **Noise weighs more.** Without the axes, accuracy fell clearly when the test data were noisy.
- **Missing values spread.** One missing value on one axis of the first sensor leaves no vertical direction for that window. The vertical and horizontal features of all sensors are then ``NaN``.

When to use it
--------------

Use it if the sensor may be worn at another angle than in the training data. We trained tree models on activity datasets and turned the sensor by 30 and 90 degrees in the test data only. The accuracy, as a mean over USC-HAD and WISDM2:

.. list-table::
   :header-rows: 1

   * - ``representations``
     - Same angle
     - Turned
     - Same angle, with noise
   * - ``"raw"`` (default)
     - 73.7%
     - 56.8%
     - 60.7%
   * - ``("raw", "direction_free")``
     - 75.8%
     - 61.8%
     - 60.0%
   * - ``"direction_free"``
     - 69.6%
     - 70.0%
     - 49.0%

The turns were simulated. On two other datasets, adding the signals to the axes cost 4 points with noise. tsfresh and catch22 gained as much from the same signals, so the gain comes from the signals and not from TSFEL's features. They double the number of features and the time to extract them. Training on turned copies of the data is an alternative that needs no new features. ``benchmarks/ORIENTATION.md`` has all the results.
