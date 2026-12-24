"""Features that an AI invented, and that a search on 56 UCR datasets selected and 56 others confirmed. See PLAN.md.

Each function takes windows of shape (windows, samples), scaled to mean 0 and standard deviation 1, and returns one row
of values per window. Its docstring starts with the one sentence that explains it. "Gaps" are lengths in samples. They are
evenly spaced on a log scale between one sample and a fraction of the window, so they adapt to its length.
"""

import numpy as np

TINY = 1e-9


def standardise(X):
    spread = X.std(axis=1, keepdims=True)
    return np.where(spread > 1e-10, (X - X.mean(axis=1, keepdims=True)) / np.maximum(spread, 1e-10), 0.0)


def gaps(length, number, fraction):
    """Lengths from 1 sample to 1/fraction of the window."""
    return np.maximum(1, np.round(np.geomspace(1, max(1, (length - 1) // fraction), number)).astype(int))


def stretch_means(Z, width):
    """The mean of every stretch of this width."""
    total = np.cumsum(np.pad(Z, ((0, 0), (1, 0))), axis=1)
    return (total[:, width:] - total[:, :-width]) / width


def parts(Z, number):
    """The window cut into this many parts of about equal length."""
    edges = np.round(np.linspace(0, Z.shape[1], number + 1)).astype(int)
    return [Z[:, a : max(b, a + 1)] for a, b in zip(edges[:-1], edges[1:], strict=True)]


def three_classes(values, limit):
    """0 below -limit, 1 in between, 2 above limit."""
    return (values > -limit).astype(int) + (values > limit)


def shares(codes, number):
    return [(codes == code).mean(axis=1) for code in range(number)]


def table(columns):
    return np.nan_to_num(np.stack(columns, axis=1))


def bump(Z, gap):
    """How far each value is above the mean of the values this gap before and after it."""
    return Z[:, gap:-gap] - (Z[:, 2 * gap :] + Z[:, : -2 * gap]) / 2


def pitch_energy(Z):
    """The share of the energy at each frequency above zero."""
    power = np.abs(np.fft.rfft(Z * np.hanning(Z.shape[1] + 2)[1:-1], axis=1))[:, 1:] ** 2
    return power / (power.sum(axis=1, keepdims=True) + TINY)


def band_edges(power, number):
    return np.round(np.geomspace(1, power.shape[1] + 1, number + 1)).astype(int) - 1


def move_pairs(Z):
    """How often a fall, a standstill or a rise is followed by each of these three.

    A move is the difference between the means of two neighbouring stretches, and a standstill is one below a quarter of
    the standard deviation. Nine shares for each of four stretch lengths.
    """
    columns = []
    for gap in gaps(Z.shape[1], 4, 6):
        means = stretch_means(Z, gap)
        moves = three_classes(means[:, gap:] - means[:, :-gap], 0.25)
        if moves.shape[1] > gap:
            columns += shares(moves[:, :-gap] * 3 + moves[:, gap:], 9)
        else:
            columns += [np.zeros(len(Z))] * 9
    return table(columns)


def level_then_move(Z):
    """How often the signal falls, stands still or rises next while it is low, middling or high."""
    columns = []
    for gap in gaps(Z.shape[1], 4, 6):
        means = stretch_means(Z, gap)
        now, later = means[:, :-gap], means[:, gap:]
        columns += shares(three_classes(now, 0.43) * 3 + three_classes(later - now, 0.25), 9)
    return table(columns)


def stand_out_share(Z):
    """How often a stretch stands clearly above, or clearly below, the stretches on both sides."""
    columns = []
    for gap in gaps(Z.shape[1], 6, 5):
        means = stretch_means(Z, gap)
        height = bump(means, gap) if means.shape[1] > 2 * gap else np.zeros((len(Z), 1))
        columns += [(height > 0.4).mean(axis=1), (height < -0.4).mean(axis=1)]
    return table(columns)


def double_bumps(Z):
    """How often the signal forms an M or a W: it sticks out from its near neighbours, which stick out from the far ones.

    Two shares, for upwards and downwards, for each of five gaps.
    """
    columns = []
    for gap in gaps(Z.shape[1], 5, 8):
        centre = Z[:, 2 * gap : -2 * gap]
        near = (Z[:, gap : -3 * gap] + Z[:, 3 * gap : -gap]) / 2
        far = (Z[:, : -4 * gap] + Z[:, 4 * gap :]) / 2
        columns += [((centre > near) & (far > near)).mean(axis=1), ((centre < near) & (far < near)).mean(axis=1)]
    return table(columns)


def pitch_bands(Z):
    """How the energy is divided over eight pitch bands, from the slowest to the fastest movements."""
    power = pitch_energy(Z)
    edges, total = band_edges(power, 8), np.pad(np.cumsum(power, axis=1), ((0, 0), (1, 0)))
    return np.log(table([total[:, b] - total[:, a] for a, b in zip(edges[:-1], edges[1:], strict=True)]) + 1e-6)


def pitch_when(Z):
    """How the energy is divided over four pitch bands in each third of the window."""
    columns = []
    for part in parts(Z, 3):
        power = pitch_energy(part - part.mean(axis=1, keepdims=True))
        edges = band_edges(power, 4)
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            columns.append(np.log(power[:, a : max(b, a + 1)].sum(axis=1) + 1e-4))
    return table(columns)


def movement_waves(Z):
    """How the size of the movements waxes and wanes over the window, as eight slow waves."""
    from scipy.fft import dct

    size = stretch_means(np.abs(np.diff(Z, axis=1)), max(1, Z.shape[1] // 32))
    if size.shape[1] <= 8:
        return np.zeros((len(Z), 8))
    return dct(standardise(np.log(size + 0.01)), norm="ortho", axis=1)[:, 1:9] / np.sqrt(size.shape[1])


def restless_when_high(Z):
    """Whether the signal is more restless when it is high than when it is low."""

    def correlation(a, b):
        a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
        scale = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        return np.where(scale > TINY, (a * b).sum(axis=1) / np.maximum(scale, TINY), 0)

    columns = []
    for number in (8, 32):
        width = max(2, Z.shape[1] // number)
        means = stretch_means(Z, width)
        columns.append(correlation(means, np.sqrt(np.maximum(stretch_means(Z * Z, width) - means**2, 0))))
    return table([*columns, correlation(Z[:, 1:], np.abs(np.diff(Z, axis=1)))])


INVENTED = [
    move_pairs,
    level_then_move,
    stand_out_share,
    double_bumps,
    pitch_bands,
    pitch_when,
    movement_waves,
    restless_when_high,
]


def invented(X, functions=None):
    """The invented features of windows of shape (windows, 1, samples), by function."""
    Z = standardise(X[:, 0])
    return {f.__name__: np.clip(np.nan_to_num(f(Z)), -1e6, 1e6) for f in functions or INVENTED}
