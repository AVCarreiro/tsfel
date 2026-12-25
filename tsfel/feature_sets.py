"""Custom features that can be saved, shared and used like TSFEL's own."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tsfel.utils.signal_processing import _as_pandas

_FORMAT = 1


class FeatureSet:
    """A set of custom features, written as Python functions.

    Each public function at the top level of the code is a feature. It receives one channel of one window, as a
    one-dimensional array, and also the sampling frequency if it has an argument called ``fs``. It returns a number, or a
    dictionary with a name for each of its numbers. Functions whose name starts with an underscore are helpers.

    .. warning::
        Extracting features runs the code. Read the code of a set that somebody else wrote before you use it. Creating,
        loading and saving a set do not run it.

    Parameters
    ----------
    code : str
        The Python code of the features.
    name : str, default="custom"
        The name of the set.
    fs : float or None, default=None
        The sampling frequency to use when none is given.
    card : str, default=""
        A description in Markdown: what the features are for, who wrote them and how well they work.

    Attributes
    ----------
    functions : dict
        The name of each feature function, and the first line of its docstring.

    Examples
    --------
    >>> import numpy as np
    >>> import tsfel
    >>> code = '''
    ... import numpy as np
    ...
    ... def crest(signal):
    ...     "The peak compared with the usual size."
    ...     return np.abs(signal).max() / np.sqrt(np.mean(signal**2))
    ... '''
    >>> features = tsfel.FeatureSet(code, name="peaks")
    >>> print(features.extract(np.array([[0, 0, 0, 2.0], [1, 1, 1, 1]])))
       0_crest
    0      2.0
    1      1.0
    """

    def __init__(self, code, *, name="custom", fs=None, card=""):
        self.code = code
        self.name = name
        self.fs = fs
        self.card = card
        self._selected = None
        self._compiled = None
        self.functions, self._needs_fs = _read_functions(code)

    def __repr__(self):
        return f"FeatureSet({self.name!r}, functions={list(self.functions)})"

    def __getstate__(self):
        # Functions made from text cannot be pickled, so that every process compiles the code again
        return {**self.__dict__, "_compiled": None}

    @classmethod
    def from_file(cls, path, *, name=None, fs=None, card=""):
        """Read the features of a Python file.

        Parameters
        ----------
        path : str or Path
            The file.
        name : str or None, default=None
            The name of the set. None means the name of the file.
        fs : float or None, default=None
            The sampling frequency to use when none is given.
        card : str, default=""
            A description in Markdown.

        Returns
        -------
        FeatureSet
            The features.
        """
        path = Path(path)
        return cls(path.read_text(encoding="utf-8"), name=name or path.stem, fs=fs, card=card)

    @classmethod
    def load(cls, folder):
        """Load a set that was saved with :meth:`save`.

        Parameters
        ----------
        folder : str or Path
            The folder of the set.

        Returns
        -------
        FeatureSet
            The features.
        """
        folder = Path(folder)
        settings = json.loads((folder / "feature_set.json").read_text(encoding="utf-8"))
        if settings["format"] > _FORMAT:
            raise ValueError(f"{folder} was saved by a newer version of TSFEL.")
        card = folder / "card.md"
        features = cls(
            (folder / "features.py").read_text(encoding="utf-8"),
            name=settings["name"],
            fs=settings["fs"],
            card=card.read_text(encoding="utf-8") if card.exists() else "",
        )
        features._selected = settings["selected"]
        return features

    def save(self, folder, *, overwrite=False):
        """Save the set as a folder with ``features.py``, ``feature_set.json`` and ``card.md``.

        Parameters
        ----------
        folder : str or Path
            The new folder.
        overwrite : bool, default=False
            Whether to replace the files of a set that is already there.
        """
        folder = Path(folder)
        if (folder / "features.py").exists() and not overwrite:
            raise FileExistsError(f"{folder} already has a feature set. Use overwrite=True to replace it.")
        folder.mkdir(parents=True, exist_ok=True)
        settings = {"format": _FORMAT, "name": self.name, "fs": self.fs, "selected": self._selected}
        for file, text in (
            ("features.py", self.code),
            ("feature_set.json", json.dumps(settings, indent=4) + "\n"),
            ("card.md", self.card),
        ):
            (folder / file).write_text(text, encoding="utf-8")

    def select(self, names):
        """Keep some of the features.

        Parameters
        ----------
        names : list of str
            The features to keep, without the name of the channel, such as ``"crest"``.

        Returns
        -------
        FeatureSet
            A new set, which gives only these features.
        """
        if isinstance(names, str):
            names = [names]
        selected = FeatureSet(self.code, name=self.name, fs=self.fs, card=self.card)
        selected._selected = list(names)
        return selected

    def extract(self, X, fs=None, *, channel_names=None, n_jobs=None):
        """Extract the features.

        Parameters
        ----------
        X : array-like or list
            The windows: an array of shape (windows, samples) or (windows, samples, channels), or a list of windows of shape
            (samples,) or (samples, channels).
        fs : float or None, default=None
            Sampling frequency of the signals. None means the one of the set.
        channel_names : list of str or None, default=None
            Names of the channels. None means the columns of the windows if they are DataFrames, and otherwise the position
            of the channel.
        n_jobs : int or None, default=None
            The number of worker processes. None means 1, and -1 means all processors.

        Returns
        -------
        pd.DataFrame
            One row per window. The columns are the channel and the name of the feature, such as ``0_crest``.
        """
        fs = self.fs if fs is None else fs
        if fs is None and any(self._needs_fs.values()):
            raise ValueError(f"The feature set {self.name!r} needs the sampling frequency fs.")
        windows = [_as_pandas(window) for window in X] if isinstance(X, (list, tuple)) else _as_pandas(X)
        if isinstance(windows, pd.DataFrame):
            windows = windows.to_numpy()
        if len(windows) == 0:
            raise ValueError("X has no windows.")
        if channel_names is None and isinstance(windows[0], pd.DataFrame):
            channel_names = list(windows[0].columns)
        windows = [np.asarray(window, dtype=float) for window in windows]
        if any(window.ndim not in (1, 2) for window in windows):
            raise ValueError("Each window needs shape (samples,) or (samples, channels).")
        windows = [window[:, None] if window.ndim == 1 else window for window in windows]
        channels = list(range(windows[0].shape[1])) if channel_names is None else list(channel_names)
        if any(window.shape[1] != len(channels) for window in windows):
            raise ValueError(f"Every window needs {len(channels)} channels.")

        if n_jobs in (None, 1):
            rows = [self._window(window, fs, channels) for window in windows]
        else:
            rows = Parallel(n_jobs)(delayed(self._window)(window, fs, channels) for window in windows)
        return pd.DataFrame(rows).astype(float)

    def _window(self, window, fs, channels):
        """The features of one window, as a dictionary."""
        if self._compiled is None:
            namespace = {"__name__": f"tsfel_feature_set_{self.name}"}
            exec(compile(self.code, f"<feature set {self.name}>", "exec"), namespace)
            self._compiled = {function: namespace[function] for function in self.functions}
        row = {}
        for j, channel in enumerate(channels):
            for name, value in self._channel(window[:, j], fs).items():
                row[f"{channel}_{name}"] = value
        return row

    def _channel(self, signal, fs):
        values = {}
        for function, compute in self._compiled.items():
            # Each function gets its own copy, so that none can change the signal of the next one
            result = compute(signal.copy(), fs=fs) if self._needs_fs[function] else compute(signal.copy())
            for name, value in result.items() if isinstance(result, dict) else [(function, result)]:
                if name in values:
                    raise ValueError(f"The feature set {self.name!r} gives two features with the name {name!r}.")
                values[name] = value
        if self._selected is None:
            return values
        unknown = [name for name in self._selected if name not in values]
        if unknown:
            raise ValueError(f"The feature set {self.name!r} has no features {unknown}. It has {list(values)}.")
        return {name: values[name] for name in self._selected}


def _read_functions(code):
    """The first line of the docstring of each feature function, and whether it needs fs, without running the code."""
    functions, needs_fs = {}, {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            functions[node.name] = (ast.get_docstring(node) or "").split("\n")[0]
            arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            needs_fs[node.name] = "fs" in [argument.arg for argument in arguments]
    if not functions:
        raise ValueError("The code has no feature functions. Their names must not start with an underscore.")
    return functions, needs_fs


def _join(tables):
    """Put the tables of several feature sets side by side."""
    table = pd.concat(tables, axis=1)
    twice = table.columns[table.columns.duplicated()]
    if len(twice):
        raise ValueError(f"Several features have the same name: {list(twice)}. Rename them in one of the feature sets.")
    return table
