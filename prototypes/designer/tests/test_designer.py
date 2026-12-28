import json
import warnings

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from tsfel_designer import CodeError, FeatureDesigner, ProcessSandbox, Task

import tsfel

FIRST = """Here is the code.
```python
import numpy as np

_START = 0.5

def _part(signal, fs):
    return signal[int(_START * fs):]

def round_1(signal, fs):
    return {
        "late_mean": _part(signal, fs).mean(),  # The level of the second part.
    }
```
"""
SECOND = """```python
import numpy as np
from scipy.signal import find_peaks

def round_2(signal, fs):
    late = _part(signal, fs)
    return {
        "late_minus_early": late.mean() - signal[: int(_START * fs)].mean(),  # The step in the middle.
        "peaks": len(find_peaks(late)[0]),  # The number of peaks.
    }
```"""


class Scripted:
    """A model that gives prepared answers and remembers what it was asked."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def __call__(self, messages):
        self.asked.append(json.dumps(messages))
        return self.answers.pop(0)


def data(people, seed=0, numbers=False):
    """Two channels of noise, where the second has a step in the middle in half of the people."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"{seed}-{i}" for i in range(people)], 3)
    y = np.repeat(np.arange(people) % 2, 3)
    X = rng.standard_normal((len(y), 100, 2)) + rng.standard_normal((len(y), 1, 2)) * 3
    size = rng.uniform(0, 2, people).repeat(3) if numbers else y * 0.7
    X[:, 50:, 1] += size[:, None]
    return X, size if numbers else np.array(["flat", "step"])[y], groups


def small_forest(numbers=False):
    """Like the default, but quick."""
    trees = (ExtraTreesRegressor if numbers else ExtraTreesClassifier)(30, random_state=0)
    return make_pipeline(SimpleImputer(keep_empty_features=True), tsfel.DropCorrelated(), trees)


def designer(*answers, **options):
    defaults = {
        "share": "scores",
        "fs": 100,
        "rounds": 2,
        "sandbox": ProcessSandbox(timeout=30),
        "baseline": "temporal",
        "cv": 3,
    }
    options = defaults | {"estimator": small_forest()} | options
    task = Task(
        "Find windows with a step", channels=["a", "b"], classes={"step": "The level changes."}, knowledge="KNOWN FACT"
    )
    return FeatureDesigner(task, model=Scripted(*answers) if answers else None, **options)


def test_whole_pipeline(tmp_path, capsys):
    d = designer(FIRST, SECOND, feedback=True).fit(*data(24))
    assert [entry.names for entry in d.history_] == [["late_mean"], ["late_minus_early", "peaks"]]
    first, second = d.model.asked
    for text in (
        "KNOWN FACT",
        "step: 36 training windows. The level changes.",
        "round_1",
        "Hints for a signal of unknown type",
    ):
        assert text in first
    for text in ("TSFEL alone", "with round 1", "late_mean", "Predicted classes", "round_2"):
        assert text in second
    X, y, groups = data(30, seed=1)
    report = d.compare(X, y, groups, draws=100, against={"noise": (np.zeros((72, 1)), np.zeros((90, 1)))})
    assert list(report.scores.index) == ["TSFEL", "round 1", "noise", "final"]
    assert list(report.differences.index) == ["final - TSFEL", "final - round 1", "final - noise"]
    assert report.groups == 30
    assert "Test on 30" in str(report)

    d.save(tmp_path / "steps")
    loaded = tsfel.FeatureSet.load(tmp_path / "steps")
    inside, _ = d._sandbox.extract(d.feature_set_, X, 100, ["a", "b"])
    np.testing.assert_allclose(loaded.extract(X, channel_names=["a", "b"]), inside)
    assert "Test on 30" in loaded.card
    assert "import numpy as np" in loaded.code and loaded.code.count("import numpy") == 1
    assert "# The number of peaks." in loaded.code


def test_repair_and_limit_of_calls():
    broken = FIRST.replace("signal[int(", "signal[1.5 * int(")
    d = designer(broken, FIRST, "no code at all", SECOND, max_calls=4).fit(*data(12))
    assert "IndexError" in d.model.asked[1] or "TypeError" in d.model.asked[1]
    assert len(d.history_) == 2
    with pytest.raises(RuntimeError, match="limit of 4 calls"):
        d.refine("Look at the end")
    assert len(d.history_) == 2


def test_second_look_sends_no_results():
    d = designer(FIRST, SECOND).fit(*data(12))
    second = json.loads(d.model.asked[1])[-1]["content"]
    second = second if isinstance(second, str) else second[0]["text"]
    assert "Now write round_2" in second and "critical second look" in second
    # Nothing that was measured, in any message
    for text in ("TSFEL alone", "ROC", "Predicted classes", "How much the model uses", "ms for each window"):
        assert not any(text in asked for asked in d.model.asked)
    assert len(d.history_) == 2 and "did not see these scores" in d.card()


def test_refine_sends_the_hint():
    d = designer(FIRST, SECOND, rounds=1).fit(*data(12))
    d.refine("LOOK AT THE END")
    assert "LOOK AT THE END" in d.model.asked[1] and len(d.history_) == 2


def test_signals_are_only_sent_when_asked():
    X, y, groups = data(12)
    X[:, 0] = 1234.5
    d = designer(FIRST, SECOND).fit(X, y, groups)
    assert not any("image_url" in text or "e+03" in text or "123" in text for text in d.model.asked)
    for feedback in (False, True):
        d = designer(FIRST, SECOND, share="signals", feedback=feedback).fit(X, y, groups)
        assert all("image_url" in text and "1.23e+03" in text for text in d.model.asked)
        assert ("hardest to predict" in d.model.asked[1]) == feedback
    assert "1234" not in d.card()
    d = designer(FIRST, share="signals", rounds=1, pictures=False).fit(X, y, groups)
    assert "image_url" not in d.model.asked[0] and "1.23e+03" in d.model.asked[0]


def test_without_a_model():
    d = designer().start(*data(12))
    assert "round_1" in d.prompt()
    with pytest.raises(CodeError, match="no function called round_1"):
        d.submit("def other(signal, fs):\n    return {'a': 1}\n")
    assert d.submit(FIRST).names == ["late_mean"]
    assert "round_2" in d.prompt("a hint") and "a hint" in d.prompt("a hint")
    with pytest.raises(ValueError, match="needs a model"):
        designer().fit(*data(12))


@pytest.mark.parametrize(
    "body, message",
    [
        ("{f'x{i}': signal[i] for i in range(9)}", "at most 8"),
        ("{'a': 1}", "same value"),
        ("{'Bad name': signal[0]}", "lower_case"),
        ("{'a': np.log(-1 - abs(signal[0]))}", "missing or infinite"),
        ("{'a': signal[0], ('b' if signal[0] > 0 else 'c'): 1}", "same names"),
        ("open('x')", "not defined or not allowed"),
    ],
)
def test_bad_features_are_rejected(body, message):
    d = designer().start(*data(12))
    with pytest.raises(CodeError, match=message):
        d.submit(f"import numpy as np\n\ndef round_1(signal, fs):\n    return {body}\n")
    assert d.history_ == [] and len(d._tables) == 1


def test_names_of_earlier_rounds_are_protected():
    d = designer().start(*data(12))
    d.submit(FIRST)
    with pytest.raises(CodeError, match="already used"):
        d.submit("_START = 1\n\ndef round_2(signal, fs):\n    return {'b': signal[0]}\n")
    with pytest.raises(CodeError, match="exist already"):
        d.submit("def round_2(signal, fs):\n    return {'late_mean': signal[0]}\n")


def test_review():
    shown = []
    d = designer(FIRST, rounds=1, review=lambda code: shown.append(code))
    with pytest.raises(PermissionError):
        d.fit(*data(12))
    assert "late_mean" in shown[0]


def test_regression():
    d = designer(FIRST, SECOND, share="signals", feedback=True, estimator=small_forest(numbers=True)).fit(
        *data(24, numbers=True)
    )
    assert "largest errors" in d.model.asked[1] and "R" in d._metric_name()
    report = d.compare(*data(24, seed=1, numbers=True), draws=50)
    assert report.scores["final"] > report.scores["TSFEL"]


def test_whole_number_targets():
    X, size, groups = data(24, numbers=True)
    ages = np.repeat(np.arange(40, 64), 3)
    with pytest.raises(ValueError, match="24 different whole numbers"):
        designer().start(X, ages, groups)
    d = designer(target="regression", estimator=small_forest(numbers=True)).start(X, ages, groups)
    assert "The target is a number." in d.prompt()
    d = designer(target="classification").start(X, ages % 12, np.arange(len(X)))
    assert "Class 11:" in d.prompt()


def test_missing_values_stop_before_the_model_is_asked():
    d = designer(FIRST)
    X, y, groups = data(12)
    X[4, 7, 1] = np.nan
    with pytest.raises(ValueError, match=r"missing or infinite values, such as \[4\]"):
        d.fit(X, y, groups)
    assert not d.model.asked


def test_own_estimator_and_metric():
    def accuracy(y, values):
        return accuracy_score(y, np.array(["flat", "step"])[values.argmax(axis=1)])

    d = designer(FIRST, SECOND, estimator=None, metric=accuracy, feedback=True).fit(*data(12))
    assert "accuracy" in d.model.asked[1]


def test_test_data_is_protected():
    d = designer(FIRST, SECOND, rounds=1)
    X, y, groups = data(12)
    d.fit(X, y, groups)
    with pytest.raises(ValueError, match="in the training data"):
        d.compare(X, y, groups)
    test = data(12, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d.compare(*test, draws=20)
        d.compare(*test, draws=20)
    d.refine()
    with pytest.warns(UserWarning, match="already used"):
        d.compare(*test, draws=20)


def test_new_features_need_a_new_test():
    d = designer(FIRST, SECOND, FIRST, rounds=1).fit(*data(12))
    test = data(12, seed=1)
    d.compare(*test, draws=20)
    assert "Test on 12 people" in d.card()
    d.refine()
    assert "have not been tested" in d.card()
    with pytest.warns(UserWarning, match="already used"):
        d.compare(*test, draws=20)
    d.fit(*data(12))
    assert "have not been tested" in d.card()
    d.model.answers.append(SECOND)
    d.refine("Something else")
    d.feature_set_.code += "\n_OTHER = 1\n"
    with pytest.warns(UserWarning, match="already used"):  # a new fit does not forget the test data
        d.compare(*test, draws=20)


def test_stopping_during_the_scores(monkeypatch):
    d = designer(FIRST, SECOND, SECOND, rounds=1).fit(*data(12))

    def stop():
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(d, "_cross_validate", stop)
        with pytest.raises(KeyboardInterrupt):
            d.refine()
    assert len(d.history_) == 1
    d.refine()
    assert len(d.history_) == 2
    d.compare(*data(12, seed=1), draws=20)


@pytest.mark.parametrize("share", ["scores", "signals"])
def test_errors_with_values_of_the_signal(share):
    broken = FIRST.replace("    return {", "    raise ValueError(f'got {signal.max()}')\n    return {")
    X, y, groups = data(12)
    X[0, 0, 0] = 98765.0
    d = designer(broken, FIRST, rounds=1, share=share, pictures=False).fit(X, y, groups)
    repair = json.loads(d.model.asked[1])[-1]["content"]
    assert "ValueError in line " in repair and "raise ValueError" in repair
    assert ("got #####.#" if share == "scores" else "got 98765.0") in repair


def test_test_data_needs_every_class():
    d = designer(FIRST, rounds=1).fit(*data(12))
    X, y, groups = data(12, seed=1)
    some = y == "step"
    with pytest.raises(ValueError, match=r"no windows of \['flat'\]"):
        d.compare(X[some], y[some], groups[some])
    d.metric = lambda y, values: values.mean()  # a metric of the user may not need them all
    d.compare(X[some], y[some], groups[some], draws=20)


def test_windows_with_their_own_class():
    X, y, _ = data(12)
    groups = np.tile(np.arange(12), 3)
    d = designer(FIRST, rounds=1).fit(X, y, groups)
    report = d.compare(*data(12, seed=1)[:2], groups + 100, draws=50)
    assert report.groups == 12


def test_settings():
    with pytest.raises(TypeError, match="share"):
        FeatureDesigner("goal", fs=100)
    with pytest.raises(ValueError, match="share must be"):
        FeatureDesigner("goal", fs=100, share="all")
    with pytest.raises(ValueError, match="no template"):
        Task("goal", signal="unknown")
    with pytest.raises(ValueError, match="provider:model"):
        FeatureDesigner("goal", fs=100, share="scores", model="name").fit(*data(12))


def test_own_template(tmp_path):
    (tmp_path / "ours.md").write_text("OUR HINTS")
    task = Task("goal", template=tmp_path / "ours.md")
    assert task.hints == "OUR HINTS"


def test_tokens(server, capsys):
    """The tokens that the provider reports are printed after each run, also after one that stops early."""
    pytest.importorskip("any_llm")
    server.answer = FIRST
    server.usage = {"prompt_tokens": 1000, "completion_tokens": 300, "total_tokens": 1300}
    d = designer(rounds=1)
    d.model, d.model_options = "openai:m", {"api_base": f"{server.url}/v1", "api_key": "MY-KEY"}
    d.fit(*data(12))
    assert "Tokens used in 1 call: 1,000 in, 300 out\n" in capsys.readouterr().out

    server.usage["prompt_tokens_details"] = {"cached_tokens": 400}
    server.usage["completion_tokens_details"] = {"reasoning_tokens": 250}
    d.max_calls = 2
    with pytest.raises(RuntimeError, match="limit"):  # the same answer again needs repairs until the limit
        d.refine()
    expected = "Tokens used in 2 calls: 2,000 in (400 of them cached), 600 out (250 of them hidden reasoning)"
    assert expected in capsys.readouterr().out

    server.usage = None
    d.max_calls = 3
    with pytest.raises(RuntimeError, match="limit"):
        d.refine()
    assert "Tokens used in 3 calls" in (text := capsys.readouterr().out) and "Calls without a report: 1" in text
    d.max_calls = 10
    d.fit(*data(12))
    assert "did not report" in capsys.readouterr().out

    d.model, d.model_options = "anthropic:m", {"api_base": server.url, "api_key": "MY-KEY"}
    d.fit(*data(12))
    assert "Tokens used in 1 call: 1,000 in, 200 out" in capsys.readouterr().out


@pytest.mark.parametrize("model", ["openai:some-model", "local:some-model"])
def test_a_provider_by_name(server, model):
    """any-llm sends the text, the picture and the key to a server that speaks the protocol of OpenAI."""
    pytest.importorskip("any_llm")
    server.answer = FIRST
    d = designer(rounds=1, share="signals")
    d.model = model
    d.model_options = {"api_base": f"{server.url}/v1", "api_key": "MY-KEY"}
    d.fit(*data(12))
    _, headers, body = server.received[0]
    key = headers["authorization"]
    assert "MY-KEY" in key and "image_url" in body and "some-model" in body
    assert len(d.history_) == 1
    assert "MY-KEY" not in d.card() and "MY-KEY" not in json.dumps(d.messages_)
