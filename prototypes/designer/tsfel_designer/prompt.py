"""The text that the model gets. It has four layers: rules, template, task, and the second look or feedback."""

import re
from dataclasses import dataclass, field
from pathlib import Path

TEMPLATES = Path(__file__).parent / "templates"

RULES = """You write features for time series: numbers that help a classical machine learning model to solve one task.

Answer with one Python code block and nothing after it. The code is run and checked by a program, with these rules:

- Write one function called {function}, with the arguments (signal, fs). `signal` is one channel of one window, a one-dimensional NumPy array of
  floats. `fs` is the sampling frequency in Hz. The same function is used for every channel.
- Return a dictionary with at most {number} entries, from a short name in lower_case to one number. Every window must give the same names.
- After each entry, write a comment that says in one plain sentence what the number means and why it should help.
- Use only math, NumPy and SciPy (signal, stats, fft, ndimage, interpolate, linalg, special). No files, classes, decorators, `with` or `global`.
- Helper functions are allowed. Their names start with an underscore.
- A window can be flat, noisy or without the expected events. Always return a finite number then, and avoid divisions by zero.
- Each window must take less than about 20 ms.
- TSFEL already computes general features: statistics, the spectrum, wavelets, autocorrelation and entropy. Do not repeat them. Use knowledge
  about this signal and this task, and compare parts of the signal with each other where the scale may differ between people.
"""
SECOND_LOOK = """Take a critical second look at the code of your earlier rounds. No results are available.

Write {number} more features that add what is missing. Think about which ideas are likely to work and could be refined, what could still tell the
classes or targets apart, and which ideas are weak. Your earlier helpers and constants still exist, so use them without defining them again."""


@dataclass
class Task:
    """What the features are for. Everything here is sent to the model.

    Parameters
    ----------
    goal : str
        What the model should tell apart or predict.
    signal : str, default="generic"
        The template with hints for a type of signal: "ecg", "eeg", "emg", "ppg", "motion" or "generic".
    channels : list of str or None, default=None
        Names of the channels.
    classes : dict or None, default=None
        What each class means.
    knowledge : str, default=""
        Anything else that is known about the signal, such as the device, the unit, how windows were cut, and what experts look at.
    template : str, Path or None, default=None
        A text file to use instead of the template of ``signal``.
    """

    goal: str
    signal: str = "generic"
    channels: list | None = None
    classes: dict | None = None
    knowledge: str = ""
    template: str | Path | None = None
    hints: str = field(init=False, repr=False)

    def __post_init__(self):
        path = Path(self.template) if self.template else TEMPLATES / f"{self.signal}.md"
        if not path.exists():
            known = sorted(file.stem for file in TEMPLATES.glob("*.md"))
            raise ValueError(f"There is no template {str(path)!r}. The included ones are {known}.")
        self.hints = path.read_text(encoding="utf-8").strip()

    def text(self, X, y, fs, names, is_classification):
        """The task, with the facts that follow from the data."""
        lines = [f"Goal: {self.goal}"]
        lines.append(f"Windows: {X.shape[1]} samples at {fs:g} Hz, which is {X.shape[1] / fs:g} seconds.")
        lines.append(f"Channels: {', '.join(map(str, names))}.")
        if is_classification:
            for label in sorted(set(y), key=str):
                meaning = (self.classes or {}).get(label)
                lines.append(f"Class {label}: {sum(y == label)} training windows{'. ' + meaning if meaning else ''}")
        else:
            lines.append("The target is a number.")
        if self.knowledge:
            lines.append(f"What the user knows: {self.knowledge}")
        return "\n".join(lines)


def read_code(answer):
    """The code in the answer of a model: the longest code block, or everything if there is none."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", answer, flags=re.DOTALL)
    return (max(blocks, key=len) if blocks else answer).strip() + "\n"
