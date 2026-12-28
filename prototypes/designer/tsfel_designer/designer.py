"""Design features for one task with an AI model, and test whether they help."""

import ast
import hashlib
import re
import warnings
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.utils.multiclass import type_of_target

import tsfel

from . import comparison, signals
from .check import problems
from .models import count_tokens, make_model
from .prompt import RULES, SECOND_LOOK, Task, read_code
from .sandbox import CodeError, make_sandbox


@dataclass
class Round:
    """One round of the loop."""

    code: str  # what the model wrote in this round
    names: list  # the features it added
    score: float  # in cross-validation, with all features so far
    seconds: float  # for each window


class FeatureDesigner:
    """Write features for one task with an AI model, in several rounds.

    After the first round, the model takes a critical second look at its own code and adds what is missing. In our tests on 18 tasks this
    helped as much as showing it the scores (``feedback=True``), and it is simpler and sends less.

    Parameters
    ----------
    task : Task
        What the features are for.
    share : {"scores", "signals"}
        What the model may see besides the task. There is no default, because only you know whether the signals may leave your computer.
        ``"scores"`` sends no signals, only the number of training windows for each class and, with ``feedback=True``, the results.
        ``"signals"`` also sends a few training windows before each round, as pictures and numbers. Signals of the test people are never
        sent.
    fs : float
        Sampling frequency of the signals.
    target : {"auto", "classification", "regression"}, default="auto"
        What ``y`` is. ``"auto"`` means regression if ``y`` holds numbers with decimals, and classification otherwise. It raises an error
        for more than 10 different whole numbers, such as ages, because they can be either.
    model : str, callable or None, default=None
        ``"openai:MODEL"``, ``"anthropic:MODEL"``, ``"local:MODEL"`` for a server at the address in ``LOCAL_MODEL_URL``, or a function that
        gets a list of chat messages and returns text. The key comes from the environment variable of the provider. None means that you
        carry the text yourself, with :meth:`start`, :meth:`prompt` and :meth:`submit`.
    model_options : dict or None, default=None
        More arguments for the provider, such as ``{"reasoning_effort": "high"}`` or ``{"timeout": 1800}``.
    rounds : int, default=3
        The number of rounds. 1 means no second look.
    feedback : bool, default=False
        Whether the model sees the results after each round: the scores in cross-validation, the confused classes and the most used features.
        With ``share="signals"`` it then also gets the training windows that are hardest to predict, instead of random ones.
    features_per_round : int, default=8
        The most features for each channel in one round.
    baseline : str, list or dict, default=None
        The TSFEL features that the new ones must improve, as for :class:`tsfel.TSFELTransformer`.
    estimator : scikit-learn estimator or None, default=None
        The model that uses the features. None means extra trees.
    metric : callable or None, default=None
        A function of the truth and the predictions, where higher is better. Classifiers give probabilities, with a column for each class
        in sorted order. None means the area under the ROC curve, or R² for numbers.
    cv : int or splitter, default=5
        The cross-validation on the training data. An integer keeps the windows of a group together.
    sandbox : {"docker", "process"} or object, default="docker"
        Where the code of the model runs. ``"process"`` is not secure.
    review : bool or callable, default=False
        Whether to show the code and ask before it runs. A function gets the code and returns whether it may run.
    max_calls : int, default=10
        The most calls to the model, with repairs.
    examples : int, default=3
        The number of windows for each class that are shown with ``share="signals"``.
    pictures : bool, default=True
        Whether to send pictures too. Set it to False for models that only read text.
    random_state : int, default=0
        The seed.

    Attributes
    ----------
    feature_set_ : tsfel.FeatureSet
        The features of all rounds.
    history_ : list of Round
        The code and the score of each round.
    messages_ : list of dict
        Everything that was sent and received.
    baseline_score_ : float
        The cross-validated score without the new features.
    """

    def __init__(
        self,
        task,
        *,
        share,
        fs,
        target="auto",
        model=None,
        model_options=None,
        rounds=3,
        feedback=False,
        features_per_round=8,
        baseline=None,
        estimator=None,
        metric=None,
        cv=5,
        sandbox="docker",
        review=False,
        max_calls=10,
        examples=3,
        pictures=True,
        random_state=0,
    ):
        if share not in ("scores", "signals"):
            raise ValueError(f"share must be 'scores' or 'signals'. Got {share!r}.")
        if target not in ("auto", "classification", "regression"):
            raise ValueError(f"target must be 'auto', 'classification' or 'regression'. Got {target!r}.")
        self.task = Task(task) if isinstance(task, str) else task
        self.share = share
        self.fs = fs
        self.target = target
        self.model = model
        self.model_options = model_options
        self.rounds = rounds
        self.feedback = feedback
        self.features_per_round = features_per_round
        self.baseline = baseline
        self.estimator = estimator
        self.metric = metric
        self.cv = cv
        self.sandbox = sandbox
        self.review = review
        self.max_calls = max_calls
        self.examples = examples
        self.pictures = pictures
        self.random_state = random_state
        self._compared = {}  # kept by a new fit, which may use the same test data

    # The loop

    def fit(self, X, y, groups=None):
        """Run all rounds with the model.

        Parameters
        ----------
        X : array-like of shape (windows, samples) or (windows, samples, channels)
            The training windows.
        y : array-like
            The class or number of each window.
        groups : array-like or None, default=None
            Who each window comes from. Without it, windows of one person end up on both sides of the cross-validation.

        Returns
        -------
        FeatureDesigner
            The designer.
        """
        self._ask = make_model(self.model, self.model_options)
        if self._ask is None:
            raise ValueError("fit needs a model. Without one, use start, prompt and submit.")
        self.start(X, y, groups)
        try:
            for _ in range(self.rounds):
                self._round()
        finally:  # a run that stops early costs tokens too
            self._say_tokens()
        return self

    def refine(self, hint=""):
        """Run one more round, with a hint in your own words.

        Parameters
        ----------
        hint : str, default=""
            What the model should look at.

        Returns
        -------
        FeatureDesigner
            The designer.
        """
        if getattr(self, "_ask", None) is None:
            raise ValueError("refine needs fit with a model. Without one, use prompt(hint) and submit.")
        try:
            self._round(hint)
        finally:
            self._say_tokens()
        return self

    def start(self, X, y, groups=None):
        """Prepare the data and score TSFEL alone. Only needed without a model, before :meth:`prompt` and :meth:`submit`.

        Parameters
        ----------
        X, y, groups
            As for :meth:`fit`.

        Returns
        -------
        FeatureDesigner
            The designer.
        """
        X, y = self._windows(X), np.asarray(y)
        if groups is None:
            warnings.warn(
                "Without groups, the scores are too good if a person has several windows. Pass who each window comes from.",
                stacklevel=2,
            )
            groups = np.arange(len(y))
        groups = np.asarray(groups)
        if not len(X) == len(y) == len(groups):
            raise ValueError("X, y and groups need the same length.")
        bad = np.flatnonzero(~np.isfinite(X).all(axis=(1, 2)))
        if len(bad):
            raise ValueError(
                f"{len(bad)} windows have missing or infinite values, such as {bad[:10].tolist()}. Interpolate or drop them first."
            )
        classifies = self.target == "classification"
        if self.target == "auto":
            classifies = not type_of_target(y).startswith("continuous")
            if classifies and np.issubdtype(y.dtype, np.number) and len(np.unique(y)) > 10:
                raise ValueError(
                    f"y has {len(np.unique(y))} different whole numbers. Pass target='regression' to predict the number, "
                    "or target='classification' if each one is a class."
                )
        self._X, self._y, self._groups = X, y, groups
        self._classifies = classifies
        self._classes = np.unique(y) if self._classifies else None
        self._sandbox = make_sandbox(self.sandbox)
        self._names = list(range(X.shape[2]) if self.task.channels is None else self.task.channels)
        if len(self._names) != X.shape[2]:
            raise ValueError(f"The task has {len(self._names)} channels, but the windows have {X.shape[2]}.")
        self._extractor = tsfel.TSFELTransformer(self.baseline, fs=self.fs, channel_names=self._names, n_jobs=-1)
        self._tables = [self._baseline_table(X, fit=True)]
        self._splits = self._split()
        self.baseline_score_, self._predicted = self._cross_validate()
        self.history_, self.messages_, self.feature_set_ = [], [], None
        self._calls = 0
        vars(self).pop("report_", None)
        self._say("TSFEL alone", self.baseline_score_)
        return self

    def prompt(self, hint=""):
        """The next text for the model, to read or to paste into a chat. Pictures are not part of it.

        Parameters
        ----------
        hint : str, default=""
            What the model should look at.

        Returns
        -------
        str
            The text.
        """
        text, _ = self._message(hint)
        return f"{self._rules()}\n{text}"

    def submit(self, answer):
        """Check, run and score an answer of a model.

        Parameters
        ----------
        answer : str
            The answer, or only its code.

        Returns
        -------
        Round
            The round, with its score. Code that fails raises a CodeError that says why, and leaves the designer as it was.
        """
        number = len(self.history_) + 1
        function, new = f"round_{number}", read_code(answer)
        old = self.feature_set_.code if self.feature_set_ else ""
        found = problems(new if not old else merge(old, new)) if _parses(new) else problems(new)
        if found:
            raise CodeError("\n".join(found[:10]))
        defined, before = _definitions(new), _definitions(old)
        if function not in defined:
            raise CodeError(f"There is no function called {function}.")
        extra = [name for name in defined if name != function and not name.startswith("_")]
        if extra:
            raise CodeError(f"Names of helpers and constants must start with an underscore: {extra}.")
        if set(defined) & set(before):
            raise CodeError(f"These names are already used in earlier rounds: {sorted(set(defined) & set(before))}.")
        if self.review and not (self.review(new) if callable(self.review) else _ask_user(new)):
            raise PermissionError("The code was not approved, so it did not run.")

        features = tsfel.FeatureSet(merge(old, new), name=_slug(self.task.goal), fs=self.fs)
        features_now = tsfel.FeatureSet(features.code, fs=self.fs)
        features_now.functions = {function: features.functions[function]}
        features_now._needs_fs = {function: features._needs_fs[function]}
        trial = np.unique(np.linspace(0, len(self._X) - 1, 20).astype(int))
        table, seconds = self._sandbox.extract(features_now, self._X[trial], self.fs, self._names)
        self._check_values(table)
        table, seconds = self._sandbox.extract(features_now, self._X, self.fs, self._names)
        names = self._check_values(table)
        taken = [name for entry in self.history_ for name in entry.names]
        if set(names) & set(taken):
            raise CodeError(f"These features exist already: {sorted(set(names) & set(taken))}. Use other names.")

        self._tables.append(table)
        try:
            score, self._predicted = self._cross_validate()
        except BaseException:  # also when the user stops it
            self._tables.pop()
            raise
        self.feature_set_ = features
        vars(self).pop("report_", None)  # it tested the features without this round
        self.history_.append(Round(new, names, score, seconds))
        self._say(f"Round {number}", score)
        return self.history_[-1]

    def _round(self, hint=""):
        text, image = self._message(hint)
        if not self.messages_:
            self.messages_.append({"role": "system", "content": self._rules()})
        else:
            text = f"Now write round_{len(self.history_) + 1}.\n\n{text}"
        self._send(text, image)
        while True:
            try:
                return self.submit(self.messages_[-1]["content"])
            except CodeError as error:
                self._say(f"The code needs a repair: {str(error).splitlines()[0]}")
                text = str(error)
                if self.share == "scores":  # the code writes its own messages, which could hold values of the signal
                    text = re.sub(r"([Ll]ine \d+)|\d", lambda found: found[1] or "#", text)
                self._send(f"The code did not work. Send all of it again, corrected.\n\n{text}")

    def _say_tokens(self):
        """Print the tokens since the start of fit. A model that is a function of the user reports none."""
        if not callable(self.model) and self._ask.usage:
            self._say(count_tokens(self._ask.usage))

    def _send(self, text, image=None):
        if self._calls >= self.max_calls:
            raise RuntimeError(
                f"The limit of {self.max_calls} calls was reached. The rounds so far are kept in feature_set_. Raise max_calls to go on."
            )
        self._calls += 1
        self.messages_.append({"role": "user", "content": signals.as_content(text, image)})
        try:
            answer = self._ask(self.messages_)
        except BaseException:
            self.messages_.pop()
            raise
        self.messages_.append({"role": "assistant", "content": answer})

    # What the model gets

    def _rules(self):
        return RULES.format(function=f"round_{len(self.history_) + 1}", number=self.features_per_round)

    def _message(self, hint):
        """The text and the picture of the next round."""
        if not self.history_:
            parts = [self.task.hints, self.task.text(self._X, self._y, self.fs, self._names, self._classifies)]
        else:
            parts = [self._feedback() if self.feedback else SECOND_LOOK.format(number=self.features_per_round)]
        image = None
        if self.share == "signals":
            title, chosen, labels = self._choose_examples()
            # Numbers of one window for each class are enough next to a picture
            draw = self.pictures and _can_draw()
            image = signals.picture(self._X, chosen, labels, self._names, self.fs) if draw else None
            first = [labels.index(label) for label in dict.fromkeys(labels)] if draw else range(len(chosen))
            values = signals.text(self._X, chosen[list(first)], [labels[i] for i in first], self._names, self.fs)
            parts.append(f"{title}\n{values}")
        if hint:
            parts.append(f"The user asks: {hint}")
        return "\n\n".join(parts) + "\n", image

    def _feedback(self):
        lines = [
            f"Score in cross-validation ({self._metric_name()}, higher is better):",
            f"- TSFEL alone: {self.baseline_score_:.3f}",
        ]
        lines += [f"- with round {i}: {entry.score:.3f}" for i, entry in enumerate(self.history_, 1)]
        if self._classifies:
            y, values = self._by_group(self._y, self._predicted, self._groups)
            table = pd.DataFrame(
                confusion_matrix(y, self._classes[values.argmax(axis=1)]), self._classes, self._classes
            )
            lines.append(f"\nPredicted classes (columns) for each true class (rows):\n{table.to_string()}")
        use = self._use()
        if use is not None:
            lines.append(
                "\nHow much the model uses your features, where 1 is the average of all features, those of TSFEL included:"
            )
            lines += [f"- {name}: {value:.1f}" for name, value in use.items()]
        seconds = sum(entry.seconds for entry in self.history_)
        lines.append(f"\nAll rounds together take {1000 * seconds:.0f} ms for each window.")
        lines.append(
            f"\nWrite {self.features_per_round} more features that add what is missing. Build on what is used, look for what tells the confused "
            "classes apart, and leave out ideas that did not help. Your earlier helpers and constants still exist, so use them without "
            "defining them again."
        )
        return "\n".join(lines)

    def _choose_examples(self):
        rng = np.random.default_rng([self.random_state, len(self.history_)])
        order = rng.permutation(len(self._y))
        hardest = self.feedback and bool(self.history_)
        if not self._classifies:
            if hardest:
                order = np.argsort(-np.abs(self._predicted - self._y))
                title = "Training windows with the largest errors:"
            else:
                order = np.argsort(self._y)[np.linspace(0, len(self._y) - 1, 2 * self.examples).astype(int)]
                title = "Training windows from the lowest to the highest target:"
            chosen = _spread(order, self._groups, 2 * self.examples)
            return title, chosen, [f"Target {self._y[i]:.4g}" for i in chosen]
        chosen, labels = [], []
        for column, label in enumerate(self._classes):
            members = order[self._y[order] == label]
            if hardest:  # the ones that are furthest from their class
                members = members[np.argsort(self._predicted[members, column], kind="stable")]
            some = _spread(members, self._groups, self.examples)
            chosen.extend(some)
            labels.extend([f"Class {label}"] * len(some))
        title = (
            "Training windows that are hardest to predict, for each class:"
            if hardest
            else "Some training windows of each class:"
        )
        return title, np.array(chosen), labels

    # Scores

    def _windows(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim not in (2, 3):
            raise ValueError("X needs shape (windows, samples) or (windows, samples, channels).")
        return X[:, :, None] if X.ndim == 2 else X

    def _baseline_table(self, X, fit=False):
        values = self._extractor.fit_transform(X) if fit else self._extractor.transform(X)
        return pd.DataFrame(values, columns=self._extractor.get_feature_names_out())

    def _model(self):
        if self.estimator is not None:
            return clone(self.estimator)
        forest = ExtraTreesClassifier if self._classifies else ExtraTreesRegressor
        trees = forest(500, random_state=self.random_state, n_jobs=-1)
        return make_pipeline(SimpleImputer(keep_empty_features=True), tsfel.DropCorrelated(), trees)

    def _split(self):
        cv, groups = self.cv, self._groups
        if isinstance(cv, int):
            grouped = len(np.unique(groups)) < len(groups)
            groups = groups if grouped else None
            if self._classifies:
                splitter = StratifiedGroupKFold if grouped else StratifiedKFold
                cv = splitter(cv, shuffle=True, random_state=self.random_state)
            else:
                cv = GroupKFold(cv) if grouped else KFold(cv, shuffle=True, random_state=self.random_state)
        return list(cv.split(self._X, self._y, groups))

    def _predict(self, model, table):
        if not self._classifies:
            return model.predict(table)
        if not is_classifier(model) or not hasattr(model, "predict_proba"):
            raise ValueError("The estimator must be a classifier with predict_proba.")
        values = np.zeros((len(table), len(self._classes)))
        values[:, np.searchsorted(self._classes, model.classes_)] = model.predict_proba(table)
        return values

    def _cross_validate(self):
        table = _clean(pd.concat(self._tables, axis=1))
        values = np.zeros((len(self._y), len(self._classes))) if self._classifies else np.zeros(len(self._y))
        for train, test in self._splits:
            model = self._model().fit(table.iloc[train], self._y[train])
            values[test] = self._predict(model, table.iloc[test])
        return self._score(self._y, values, self._groups), values

    def _by_group(self, y, values, groups):
        """One prediction for each group, if all its windows have the same target."""
        if pd.Series(y).groupby(groups).nunique().max() > 1:
            return y, values
        _, first, index = np.unique(groups, return_index=True, return_inverse=True)
        values = pd.DataFrame(values).groupby(index).mean().to_numpy()
        return y[first], values if self._classifies else values[:, 0]

    def _score(self, y, values, groups):
        return float(self._metric(*self._by_group(y, values, groups)))

    def _metric(self, y, values):
        if self.metric is not None:
            return self.metric(y, values)
        if not self._classifies:
            return r2_score(y, values)
        return np.mean([roc_auc_score(y == label, values[:, i]) for i, label in enumerate(self._classes)])

    def _metric_name(self):
        if self.metric is not None:
            return getattr(self.metric, "__name__", "the metric of the user")
        return "area under the ROC curve" if self._classifies else "R²"

    def _use(self):
        """How much a model on all training data uses each new feature, averaged over the channels."""
        table = _clean(pd.concat(self._tables, axis=1))
        model = self._model().fit(table, self._y)
        try:
            names = model[:-1].get_feature_names_out(table.columns)
            values = (
                pd.Series(model[-1].feature_importances_, names).reindex(table.columns, fill_value=0) * table.shape[1]
            )
        except (AttributeError, TypeError):  # the estimator of the user does not tell
            return None
        use = {}
        for entry in self.history_:
            for name in entry.names:
                use[name] = np.mean([values[f"{channel}_{name}"] for channel in self._names])
        return pd.Series(use).sort_values(ascending=False)

    def _check_values(self, table):
        """The names of the features, if their number, names and values are fine."""
        first = f"{self._names[0]}_"
        names = [column.removeprefix(first) for column in table.columns[: table.shape[1] // len(self._names)]]
        if len(names) > self.features_per_round:
            raise CodeError(f"There are {len(names)} features, but at most {self.features_per_round} are allowed.")
        wrong = [name for name in names if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name)]
        if wrong or not names:
            raise CodeError(f"Names must be short, in lower_case and without spaces: {[name[:50] for name in wrong]}.")
        bad = table.columns[~np.isfinite(table).all()]
        if len(bad):
            share = (~np.isfinite(table[bad])).to_numpy().any(axis=1).mean()
            raise CodeError(
                f"{list(bad)} are missing or infinite in {100 * share:.0f}% of the windows. Always return a finite number."
            )
        same = [name for name in names if (table[[f"{c}_{name}" for c in self._names]].nunique() <= 1).all()]
        if same and len(table) > 5:
            raise CodeError(f"{same} have the same value in every window that was tried.")
        return names

    # Results

    def compare(self, X, y, groups=None, *, against=None, draws=1000):
        """Test the features once on people that were held back.

        The table has TSFEL alone, the features of round one alone, and all features.

        Parameters
        ----------
        X, y, groups
            The test windows, as for :meth:`fit`. No group may also be in the training data.
        against : dict or None, default=None
            Other features to compare with, as a name and a pair of tables for the training and the test windows, such as
            ``{"catch22": (train_table, test_table)}``. They are added to TSFEL, as the new features are.
        draws : int, default=1000
            How often the groups are drawn again for the intervals.

        Returns
        -------
        Report
            The scores, the differences with 95% intervals, and a verdict.
        """
        if not self.history_:
            raise ValueError("There are no features to compare yet.")
        X, y = self._windows(X), np.asarray(y)
        if groups is None:
            warnings.warn("Without groups, the intervals are too narrow if a person has several windows.", stacklevel=2)
            groups = np.arange(len(y))
        elif np.isin(np.unique(groups), self._groups).any():
            raise ValueError("Some groups are in the training data too, so the test would be too good.")
        groups = np.asarray(groups)
        if self._classifies and set(y) - set(self._classes):
            raise ValueError("The test data has classes that the training data does not have.")
        if self._classifies and self.metric is None and (missing := set(self._classes) - set(y)):
            raise ValueError(f"The test data has no windows of {sorted(map(str, missing))}, so there is no score.")
        key = hashlib.sha256(X.tobytes()).hexdigest()
        design = hashlib.sha256(self.feature_set_.code.encode()).hexdigest()
        if self._compared.setdefault(key, design) != design:
            warnings.warn(
                "This test data was already used for an earlier design. If you choose between designs with it, the result is too good. "
                "Use other people for the final test.",
                stacklevel=2,
            )
        everything, _ = self._sandbox.extract(self.feature_set_, X, self.fs, self._names)
        test = [self._baseline_table(X)]
        test += [everything[table.columns] for table in self._tables[1:]]
        sets = {"TSFEL": (self._tables[:1], test[:1])}
        if len(self.history_) > 1:
            sets["round 1"] = (self._tables[:2], test[:2])
        for name, (table_train, table_test) in (against or {}).items():
            sets[name] = tuple(
                [base, pd.DataFrame(np.asarray(other)).add_prefix(f"{name} ")]
                for base, other in ((self._tables[0], table_train), (test[0], table_test))
            )
        sets["final"] = (self._tables, test)
        predictions = {}
        for name, (train, parts) in sets.items():
            model = self._model().fit(_clean(pd.concat(train, axis=1)), self._y)
            predictions[name] = self._predict(model, _clean(pd.concat(parts, axis=1)))
        one_target = pd.Series(y).groupby(groups).nunique().max() == 1
        if one_target:
            found = {name: self._by_group(y, values, groups) for name, values in predictions.items()}
            truth, predictions = found["final"][0], {name: values for name, (_, values) in found.items()}
            people = np.arange(len(truth))
        else:
            truth, people = y, groups
        by_class = (True if one_target else None) if self._classifies else False
        self.report_ = comparison.compare(predictions, truth, people, self._metric, by_class, draws)
        return self.report_

    def card(self):
        """The description that is saved with the features, in Markdown. It holds no signals.

        Returns
        -------
        str
            The text.
        """
        lines = [f"# {self.task.goal}", ""]
        lines.append(
            f"Features written by {self._model_name()} on {date.today()} with the TSFEL designer. Read the code before you use it."
        )
        lines += ["", f"- Sampling frequency: {self.fs:g} Hz, windows of {self._X.shape[1]} samples"]
        lines.append(f"- Channels: {', '.join(map(str, self._names))}")
        lines.append(f"- Training data: {len(self._y)} windows of {len(np.unique(self._groups))} people or groups")
        lines.append(
            f"- The model saw: the task, the numbers of windows{', the scores' if self.feedback else ''}"
            f"{' and some training signals' if self.share == 'signals' else ''}"
        )
        if self.task.knowledge:
            lines.append(f"- What the user knew: {self.task.knowledge}")
        lines += [
            "",
            f"## Cross-validation on the training data ({self._metric_name()})",
            "",
            "| Features | Score |",
            "| --- | --- |",
        ]
        lines.append(f"| TSFEL | {self.baseline_score_:.3f} |")
        lines += [f"| + round {i} | {entry.score:.3f} |" for i, entry in enumerate(self.history_, 1)]
        lines += [
            "",
            "The model saw scores or signals of these people, so the scores are too good. Only the test below is fair."
            if self.feedback or self.share == "signals"
            else "The model did not see these scores. The test below is still the one to trust, with people that were held back.",
            "",
            "## Test",
            "",
        ]
        lines.append(
            f"```\n{self.report_}\n```"
            if hasattr(self, "report_")
            else "The features have not been tested on other people."
        )
        return "\n".join(lines) + "\n"

    def save(self, folder, *, overwrite=False):
        """Save the features and their card. ``tsfel.FeatureSet.load(folder)`` reads them, without a model or a key.

        Parameters
        ----------
        folder : str or Path
            The new folder.
        overwrite : bool, default=False
            Whether to replace a set that is already there.
        """
        if self.feature_set_ is None:
            raise ValueError("There are no features to save yet.")
        self.feature_set_.card = self.card()
        self.feature_set_.save(folder, overwrite=overwrite)

    def _model_name(self):
        return self.model if isinstance(self.model, str) else "an AI model"

    def _say(self, text, score=None):
        print(text if score is None else f"{text}: {score:.3f}", flush=True)


def merge(old, new):
    """The code of two rounds in one file, with all imports at the top."""
    imports, rest = [], []
    for code in (old, new):
        lines = code.splitlines()
        for node in ast.parse(code).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                text = ast.unparse(node)
                if text not in imports:
                    imports.append(text)
                for number in range(node.lineno - 1, node.end_lineno):
                    lines[number] = None
        rest.append("\n".join(line for line in lines if line is not None).strip("\n"))
    return "\n".join(imports) + "\n\n\n" + "\n\n\n".join(text for text in rest if text) + "\n"


def _parses(code):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def _definitions(code):
    """The names of functions and constants at the top level."""
    names = []
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef):
            names.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names += [part.id for target in targets for part in ast.walk(target) if isinstance(part, ast.Name)]
    return names


def _spread(order, groups, number):
    """The first windows of the order, each from another group if there are enough groups."""
    _, first = np.unique(groups[order], return_index=True)
    first = np.sort(first)[:number]
    others = np.setdiff1d(np.arange(len(order)), first)[: number - len(first)]
    return order[np.concatenate([first, others]).astype(int)]


def _clean(table):
    return table.clip(-1e12, 1e12)


def _can_draw():
    try:
        import matplotlib  # noqa: F401

        return True
    except ImportError:
        warnings.warn("Pictures of the signals need matplotlib. Only numbers are sent.", stacklevel=2)
        return False


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "features"


def _ask_user(code):
    print(code)
    return input("Run this code in the sandbox? [y/N] ").strip().lower() in ("y", "yes")
