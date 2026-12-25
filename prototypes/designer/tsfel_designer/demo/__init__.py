"""Made-up signals and prepared answers, to try the designer without a model, a key or data."""

import re
from pathlib import Path

import numpy as np

FS = 100


def make_data(people, seed=0):
    """Pulse waves of eight seconds from made-up people with elastic or stiff arteries, two windows each.

    The echo of the pulse comes back earlier in stiff arteries. Size, heart rate and noise differ between people and tell nothing.

    Parameters
    ----------
    people : int
        The number of people.
    seed : int, default=0
        The seed. Another seed gives other people.

    Returns
    -------
    tuple of np.ndarray
        The windows of shape (windows, samples, 1), the class of each window, and the person of each window.
    """
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    for person in range(people):
        stiff = person % 2
        size, rate, noise = rng.uniform(0.5, 2), rng.uniform(0.9, 1.5), rng.uniform(0.03, 0.12)
        delay = rng.normal(0.24 if stiff else 0.30, 0.025)
        height, width = rng.uniform(0.25, 0.6), rng.uniform(0.05, 0.075)
        for _ in range(2):
            time = np.arange(8 * FS) / FS
            signal = np.zeros(len(time))
            beat = -rng.uniform(0, 1)
            while beat < time[-1] + 1:
                first = np.exp(-0.5 * ((time - beat - 0.1) / width) ** 2)
                echo = np.exp(-0.5 * ((time - beat - 0.1 - delay) / 0.07) ** 2)
                signal += size * (first + height * echo)
                beat += rng.normal(1 / rate, 0.03)
            signal += size * 0.3 * np.sin(
                2 * np.pi * (0.25 * time + rng.uniform())
            ) + size * noise * rng.standard_normal(len(time))
            X.append(signal[:, None])
            y.append("stiff" if stiff else "elastic")
            groups.append(f"person {seed}-{person}")
    return np.array(X), np.array(y), np.array(groups)


def model(messages):
    """Stands in for an AI model. It gives the prepared answer for each round, and makes one mistake to show a repair."""
    asked = [message["content"] for message in messages if message["role"] == "user"]
    texts = [content if isinstance(content, str) else content[0]["text"] for content in asked]
    rounds = [int(number) for text in texts for number in re.findall(r"^Now write round_(\d+)", text)]
    number = rounds[-1] if rounds else 1
    if number > 2:
        raise ValueError("The demo has answers for two rounds. Use a real model for more.")
    broken = number == 2 and not texts[-1].startswith("The code did not work")
    return (Path(__file__).parent / f"round_{number}{'_broken' if broken else ''}.md").read_text(encoding="utf-8")
