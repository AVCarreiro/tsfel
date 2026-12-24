"""Features for how channels move together. See PLAN_CHANNELS.md.

Each function takes windows of shape (windows, channels, samples), every channel scaled to mean 0 and standard deviation
1, and returns one row of values per window. Its docstring starts with the one sentence that explains it. Pairs of
channels are summarised by their mean, highest and lowest value, so the number of values does not grow with the pairs.
"""

import numpy as np
from features import three_classes

TINY = 1e-9
POINTS = 256  # longer windows are averaged down to this many points
PART = 25  # windows at a time, to save memory


def standardise(X):
    spread = X.std(axis=-1, keepdims=True)
    return np.where(spread > 1e-10, (X - X.mean(axis=-1, keepdims=True)) / np.maximum(spread, 1e-10), 0.0)


def shorten(X, points=POINTS):
    """Means over about equal stretches, if the window is longer than this many points."""
    if X.shape[-1] <= points:
        return X
    edges = np.round(np.linspace(0, X.shape[-1], points + 1)).astype(int)
    total = np.cumsum(np.pad(X, ((0, 0), (0, 0), (1, 0))), axis=-1)
    return np.diff(total[..., edges], axis=-1) / np.diff(edges)


def pairs(matrix):
    """The mean, highest and lowest value over the pairs of channels, in both directions."""
    values = matrix[:, ~np.eye(matrix.shape[1], dtype=bool)]
    return [values.mean(axis=1), values.max(axis=1), values.min(axis=1)]


def with_the_rest(matrix):
    """For each channel, the mean over the other channels."""
    number = matrix.shape[1]
    return (matrix.sum(axis=2) - np.diagonal(matrix, axis1=1, axis2=2)) / (number - 1)


def correlations(Z):
    Z = standardise(Z)
    return Z @ Z.transpose(0, 2, 1) / Z.shape[-1]


def moves(Z, gap):
    """0 for a fall, 1 for a standstill and 2 for a rise between the means of neighbouring stretches of this length."""
    total = np.cumsum(np.pad(Z, ((0, 0), (0, 0), (1, 0))), axis=-1)
    means = (total[..., gap:] - total[..., :-gap]) / gap
    return three_classes(means[..., gap:] - means[..., :-gap], 0.25)


def move_gaps(length):
    """Two stretch lengths: about 1/50 and 1/10 of the window."""
    return max(1, round(length / 50)), max(1, min(round(length / 10), (length - 1) // 4))


def together(a, b):
    """The share of the time that both are true, for each pair of channels."""
    return a.astype(float) @ b.astype(float).transpose(0, 2, 1) / a.shape[-1]


def shared_moves(Z):
    """How often channels move the same way, move in opposite ways, or one moves while the other stands still."""
    columns, each = [], []
    for gap in move_gaps(Z.shape[-1]):
        move = moves(Z, gap)
        fall, still, rise = move == 0, move == 1, move == 2
        same = together(rise, rise) + together(fall, fall)
        columns += pairs(same)
        columns += pairs(together(rise, fall) + together(fall, rise))
        columns += pairs(together(~still, still))
        each.append(with_the_rest(same))
    return np.column_stack([*columns, each[-1]])


def passing_on(Z):
    """How often a move in one channel is followed by the same move, or by the opposite one, in another."""
    columns = []
    for gap in move_gaps(Z.shape[-1]):
        move = moves(Z, gap)
        before, after = move[..., :-gap], move[..., gap:]
        same = together(before == 2, after == 2) + together(before == 0, after == 0)
        columns += pairs(same)
        columns += pairs(together(before == 2, after == 0) + together(before == 0, after == 2))
        columns.append(np.abs(same - same.transpose(0, 2, 1)).max(axis=(1, 2)))
    return np.column_stack(columns)


def who_goes_first(Z):
    """How far each channel runs ahead of, or behind, the others, as a share of the window.

    The delay of a pair is the one, up to a quarter of the window, at which the two are most alike or most opposite.
    A channel's lead is its mean delay to the others, weighted by how alike they are at that delay.
    """
    length, number = Z.shape[-1], Z.shape[1]
    reach = max(1, length // 4)
    rows = []
    for start in range(0, len(Z), PART):
        spectrum = np.fft.rfft(Z[start : start + PART], 2 * length, axis=-1)
        alike = np.fft.irfft(np.conj(spectrum)[:, :, None] * spectrum[:, None], axis=-1) / length
        alike = np.concatenate([alike[..., -reach:], alike[..., : reach + 1]], axis=-1)  # delays from -reach to reach
        size = np.abs(alike)
        best = size.argmax(axis=-1)
        peak = np.take_along_axis(size, best[..., None], axis=-1)[..., 0]
        weight = peak**2 * ~np.eye(number, dtype=bool)
        lead = (weight * (best - reach)).sum(axis=2) / np.maximum(weight.sum(axis=2), TINY) / length
        gain = peak - size[..., reach]
        rows.append(np.column_stack([lead.std(axis=1), np.abs(lead).max(axis=1), *pairs(peak), *pairs(gain)[:2], lead]))
    return np.vstack(rows)


def one_shared_motion(Z):
    """How much of all the movement follows a single common pattern, and how evenly the rest is spread."""
    columns = []
    for series in (Z, np.diff(Z, axis=-1)):
        values = np.clip(np.linalg.eigvalsh(correlations(series)), 0, None)
        share = values / np.maximum(values.sum(axis=1, keepdims=True), TINY)
        mix = -(share * np.log(share + 1e-12)).sum(axis=1) / np.log(Z.shape[1])
        columns += [share[:, -1], mix]
    return np.column_stack(columns)


def restless_together(size):
    """Whether channels get busy at the same time, even if they move differently.

    It takes the size of the change from each sample to the next, and compares its logarithm between channels.
    """
    columns, each = [], []
    for points in (16, 64):
        matrix = correlations(np.log(shorten(size, points) + 0.01))
        columns += pairs(matrix)
        each.append(with_the_rest(matrix))
    return np.column_stack([*columns, each[0]])


def together_then_apart(Z):
    """Whether the link between channels changes from the start to the end of the window."""
    edges = np.round(np.linspace(0, Z.shape[-1], 4)).astype(int)
    links = np.stack([correlations(Z[..., a:b]) for a, b in zip(edges[:-1], edges[1:], strict=True)])
    strength = [pairs(np.abs(link))[0] for link in links]
    change = links[2] - links[0]
    return np.column_stack([*strength, *pairs(change), pairs(links.std(axis=0))[0]])


IDEAS = [shared_moves, passing_on, who_goes_first, one_shared_motion, restless_together, together_then_apart]


def channel_features(X, ideas=IDEAS):
    """The values of each idea for windows of shape (windows, channels, samples)."""
    full = standardise(X)
    Z, size = standardise(shorten(full)), np.abs(np.diff(full, axis=-1))
    values = {idea.__name__: idea(size if idea is restless_together else Z) for idea in ideas}
    return {name: np.clip(np.nan_to_num(value), -1e6, 1e6) for name, value in values.items()}


def plain_correlation(X):
    """The control: the correlation between channels, of the signals and of their changes, with the same summaries."""
    Z = standardise(X)
    columns = []
    for matrix in (correlations(Z), correlations(np.diff(Z, axis=-1))):
        columns += [*pairs(matrix), pairs(np.abs(matrix))[0], with_the_rest(matrix)]
    return np.nan_to_num(np.column_stack(columns))
