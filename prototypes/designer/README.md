# TSFEL designer (prototype)

An AI model writes a few features for your task and takes a critical second look at them. TSFEL runs, scores and compares them. You bring your own model and key.
The interface may still change, and nothing here is part of the `tsfel` package.

```
pip install "tsfel @ git+https://github.com/avcarreiro/tsfel@integration"
pip install "tsfel-designer[ai,plots] @ git+https://github.com/avcarreiro/tsfel@integration#subdirectory=prototypes/designer"
```

**Start with [first_run.ipynb](first_run.ipynb).** It goes from signals to a saved feature set in about a minute, with made-up data and prepared answers, so it needs no model,
key or Docker. Then check what your own run needs:

```
python -m tsfel_designer openai:gpt-6.2-sol
```

This tells whether the packages, the key and Docker are ready, and how to get what is missing. It sends nothing, unless you add `--call` to try the key with one short
message. `--build` prepares the Docker image. In Python, use `check_setup("openai:gpt-6.2-sol")`.

## Use it

```python
from tsfel_designer import FeatureDesigner, Task

task = Task(
    goal="Tell people with Brugada syndrome from people without it",
    signal="ecg",  # a template with hints: ecg, eeg, emg, ppg, motion or generic
    channels=["V1", "V2", "V3"],
    classes={"brugada": "Brugada syndrome", "none": "no Brugada syndrome"},
    knowledge="Resting ECG in mV.",
)
designer = FeatureDesigner(
    task,
    model="openai:gpt-6.2-sol",  # the key comes from OPENAI_API_KEY, see "Choose a model"
    share="scores",  # or "signals", see below
    fs=100,
    target="classification",  # or "regression", for whole numbers such as ages
    rounds=3,  # the first round and two critical second looks
)
designer.fit(X_train, y_train, groups=person_train)  # windows of shape (windows, samples, channels)
designer.refine("Look at how the signal falls after the QRS complex")  # optional, one more round

print(designer.compare(X_test, y_test, groups=person_test))
designer.save("brugada_v1")
```

Later, without a model, a key or this package:

```python
features = tsfel.FeatureSet.load("brugada_v1")
transformer = tsfel.TSFELTransformer(["statistical", "temporal", "spectral", features], fs=100)
```

## Choose a model

The same name works in `FeatureDesigner(model=...)`, in `check_setup` and after `python -m tsfel_designer`. The `ai` extra has the packages for all three.

| | `model` | Environment variables |
| --- | --- | --- |
| OpenAI | `"openai:gpt-6.2-sol"` | `OPENAI_API_KEY` |
| Anthropic | `"anthropic:claude-opus-5-6"` | `ANTHROPIC_API_KEY` |
| Your own server (Ollama, LM Studio, vLLM and others that speak the protocol of OpenAI) | `"local:NAME"`, with the name that the server uses | `LOCAL_MODEL_URL`, such as `http://localhost:11434/v1` for Ollama, and `LOCAL_MODEL_KEY` if it needs one |

- [OpenAI](https://developers.openai.com/api/docs/models) also has `gpt-6.3-astra`, which is stronger and costs four times as much.
- A local model never gets the key of OpenAI or Anthropic. With `share="signals"`, use `pictures=False` if it only reads text. Give it room for at least 16,000 tokens
  of context, because some servers cut longer prompts without an error. For [Ollama](https://docs.ollama.com/context-length), set `OLLAMA_CONTEXT_LENGTH`.
- After `fit` and `refine`, the designer prints the tokens used since the start of `fit`, as the provider reports them. Hidden reasoning is part of the output, and is
  billed. OpenAI also reports it separately. Calls that fail, and functions of your own, are not counted.
- `model_options` goes to the provider, such as `{"reasoning_effort": "high"}`, or `{"timeout": 1800}` for a slow local model.
- Other providers of [any-llm](https://pypi.org/project/any-llm-sdk/) work as `"provider:model"`, and so does any function that takes a list of chat messages and returns
  text.
- Without a key, call `designer.start(X, y, groups)`, paste `designer.prompt()` into a chat, and give the answer to `designer.submit(answer)`.

## What the model sees

`fit` always uses the signals on your computer, to run and score the features. What leaves it depends on `share`, which has no default:

| | `share="scores"` | `share="signals"` |
| --- | --- | --- |
| The task, class names and number of windows | yes | yes |
| Error messages of code that fails | yes, with `#` for digits | yes |
| With `feedback=True`: scores, confused classes and most used features | yes | yes |
| Before each round, a few training windows of each class, as pictures and numbers | no | yes |
| With `feedback=True`: the training windows that are hardest to predict | no | yes |
| Anything from the test people | no | no |

The code of the model writes its own error messages, so they can contain values of a signal. With `share="scores"`, `#` replaces the digits in them. Hostile
code could still hide values in letters, so use `review=True` if that matters. `designer.messages_` keeps everything that was sent.

**We advise `share="scores"` unless your signals are unusual.** On 18 public tasks, features written with signals were not better than those without
([results](../../benchmarks/taskfeatures/README.md#fourth-test-does-it-help-to-show-the-signals)). Signals may still help with data that the model cannot know. That is
not tested.

**Feedback is off by default.** On 18 tasks, two more rounds helped as much without scores as with them
([results](../../benchmarks/taskfeatures/README.md#third-test-is-it-really-the-feedback)). `feedback=True` turns it on. It was not tested together with
`share="signals"`.

## Where the code of the model runs

Code from a model can be wrong, or hostile if someone managed to influence the model. Every piece of code first passes a check that allows only `math`, NumPy and
SciPy, without files, classes or hidden attributes. The check finds mistakes, but Python has too many ways around such a list to rely on it. The sandbox is the wall.

| `sandbox` | What it stops | What it needs |
| --- | --- | --- |
| `"docker"` (default) | Network, your files, writing, more rights, endless loops, too much memory | Docker. On Windows and macOS it runs in a virtual machine, which is a second wall |
| `DockerSandbox(runtime="runsc")` | The same, and most errors in the Linux kernel, with gVisor | Linux with gVisor. Not tried here |
| `"process"` | Endless loops, and reading keys from the environment. On Linux and macOS also some memory and file writing | Nothing. **Not secure** |
| Any object with `extract(features, X, fs, channel_names)` | Up to you, such as a virtual machine or a hosted service | A hosted service gets your signals |

The container gets no folder. The code and the windows go in as a stream, and only names and numbers come out, which are read without pickle.
`tests/test_sandbox.py` skips the check and attacks the container directly: reading files, writing, the local network, the internet, becoming root, mounting, a
fork bomb, and filling the output. A container shares the kernel with the host on Linux, so this is much closer to secure than a process, but not absolute.

We did not use WebAssembly (Pyodide), although it needs no Docker. In 2026 researchers
[escaped from it in seven products](https://www.cyera.com/research/sandcastles-not-sandboxes-how-one-architectural-flaw-exposed-seven-products), and they
recommend a container or a similar wall around it.

**The sandbox covers `fit` and `compare`. A saved set runs as normal Python**, as any package does. Read `features.py` before you use it, or keep it in the
sandbox with `DockerSandbox().extract(features, X, fs)`. `review=True` shows the code before every run.

## If something goes wrong

- **The key is not found.** Set the environment variable, then start Python or Jupyter again. `check_setup` names the variable.
- **Docker is not running.** Start Docker Desktop and wait until it says that it runs. The first use builds an image of about 200 MB, which needs the network.
- **"The code needs a repair" several times.** The model gets the error each time, until `max_calls` is reached. The finished rounds stay in `designer.feature_set_`.
- **A run stopped in the middle.** `designer.refine()` goes on with one more round.

## Limits

- The loop has not been tried with a real key. It ran from start to end on 18 datasets with Claude helpers in place of the model, and with a local server that imitates
  a provider.
- Windows must have the same length, and training windows may not have missing values.
- The model may see signals or scores of the training people, so the cross-validated scores can be too good. Only `compare` is fair, and only once.

## Tests

```
pytest prototypes/designer/tests
```

They also run with the tests of TSFEL, with `pytest` alone.
