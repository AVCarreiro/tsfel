"""Tell what is ready for the designer, and how to get what is missing."""

import importlib.util
import os
import platform
import sys
from dataclasses import dataclass

import numpy as np

from .models import find_model, make_model
from .sandbox import CodeError, DockerSandbox, ProcessSandbox, SandboxError, _docker

INSTALL = "pip install tsfel-designer[ai,plots], from the address in the README"


@dataclass
class Item:
    """One thing that was checked."""

    name: str
    state: str  # "ready", "missing" or "optional"
    note: str


class Setup(list):
    """The result of :func:`check_setup`: a list of items that prints as a table."""

    @property
    def ready(self):
        """Whether nothing that is needed is missing."""
        return all(item.state != "missing" for item in self)

    def __str__(self):
        marks = {"ready": "[ok]     ", "missing": "[missing]", "optional": "[later]  "}
        lines = [f"{marks[item.state]} {item.name}: {item.note}" for item in self]
        end = "Everything needed is ready." if self.ready else "Fix what is missing, and run the check again."
        return "\n".join([*lines, "", end])

    __repr__ = __str__


def check_setup(model=None, *, sandbox="docker", model_options=None, call=False, build=False):
    """Check the packages, the key and the sandbox, without sending any data.

    Parameters
    ----------
    model : str, callable or None, default=None
        The model that you want to use, as for :class:`FeatureDesigner`. None skips its checks.
    sandbox : {"docker", "process"}, default="docker"
        The sandbox that you want to use.
    model_options : dict or None, default=None
        More arguments for the provider, as for :class:`FeatureDesigner`.
    call : bool, default=False
        Whether to send one short message to the model, to see if the key works. It costs very little, but not nothing.
    build : bool, default=False
        Whether to build the Docker image if it is not there yet. This downloads about 200 MB once.

    Returns
    -------
    Setup
        What is ready and what is missing. Print it to read it.
    """
    items = Setup()

    def add(name, state, note):
        items.append(Item(name, state, note))

    import tsfel

    version = platform.python_version()
    if "FeatureSet" in dir(tsfel):
        add("Python and TSFEL", "ready", f"Python {version}, TSFEL {tsfel.__version__}")
    else:
        add("Python and TSFEL", "missing", "this TSFEL has no FeatureSet. Install it from the branch, see the README")
    if importlib.util.find_spec("matplotlib"):
        add("Pictures", "ready", "matplotlib is installed")
    else:
        add("Pictures", "optional", 'only needed for pictures with share="signals": pip install matplotlib')
    _check_model(add, model, model_options or {}, call)
    _check_sandbox(add, sandbox, build)
    return items


def _check_model(add, model, options, call):
    if model is None:
        add(
            "Model",
            "optional",
            "none was given. Try check_setup('openai:MODEL'), or start with the demo, which needs none",
        )
        return
    if not callable(model):
        local = model.startswith("local:")
        try:
            provider, _, options = find_model(model, options)
        except ValueError as error:
            add("Model", "missing", str(error))
            return
        if not importlib.util.find_spec("any_llm"):
            add("Model", "missing", f"any-llm is not installed: {INSTALL}")
            return
        from any_llm import AnyLLM

        try:
            about = AnyLLM.get_provider_class(provider)
        except Exception:  # any-llm has its own errors, which differ between versions
            add("Model", "missing", f"any-llm does not know the provider {provider!r}")
            return
        if getattr(about, "MISSING_PACKAGES_ERROR", None):
            add(
                "Model",
                "missing",
                f'the package of the provider is not installed: pip install "any-llm-sdk[{provider}]"',
            )
            return
        variable = about.ENV_API_KEY_NAME
        # Some providers accept several variables, separated by a slash
        names = [part.strip() for part in str(variable or "").split("/") if part.strip() not in ("", "None")]
        if local:
            add("Address", "ready", options["api_base"])
            key = "none is set. If your server needs one, set LOCAL_MODEL_KEY"
            add("Key", "ready", key if options["api_key"] == "none" else "found for the local model")
        elif "api_key" in options or not names:
            add("Key", "ready", "given in model_options" if "api_key" in options else f"{provider} needs none")
        elif any(os.environ.get(name) for name in names):
            add("Key", "ready", f"found in {next(name for name in names if os.environ.get(name))}")
        else:
            add(
                "Key",
                "missing",
                f"set the environment variable {names[0]}, and start Python again. {_how_to_set(names[0])}",
            )
            return
    if not call:
        add("Model", "optional", "not contacted. Use call=True, or --call, to send one short message")
        return
    try:
        make_model(model, options)([{"role": "user", "content": "Answer with the word ready."}])
        add("Model", "ready", "it answered")
    except Exception as error:  # every provider has its own errors
        add("Model", "missing", f"the call failed. {type(error).__name__}: {_hide(str(error), options)[:300]}")


def _hide(text, options):
    """The text without any key that is known."""
    keys = [value for name, value in os.environ.items() if name.endswith(("_KEY", "_TOKEN"))] + [options.get("api_key")]
    for key in keys:
        if key and len(key) > 5:
            text = text.replace(key, "***")
    return text


def _how_to_set(name):
    if sys.platform == "win32":
        return f'In PowerShell: [Environment]::SetEnvironmentVariable("{name}", "YOUR KEY", "User")'
    return f"In the terminal: export {name}=YOUR_KEY"


def _check_sandbox(add, sandbox, build):
    if sandbox == "docker":
        box = DockerSandbox(timeout=60)
        try:
            _docker("version")
            tag = box.tag()
            if _docker("image", "inspect", tag).returncode and not build:
                add("Docker", "ready", "it is running")
                add("Sandbox", "optional", "its image is built on first use. Use build=True, or --build, to do it now")
                return
        except SandboxError:
            start = (
                "Install and start Docker Desktop"
                if sys.platform in ("win32", "darwin")
                else "Install Docker and start its service"
            )
            add("Docker", "missing", f'it is not running. {start}, or use sandbox="process", which is not secure')
            return
        add("Docker", "ready", "it is running")
    elif sandbox == "process":
        box = ProcessSandbox(timeout=60)
    else:
        raise ValueError(f"sandbox must be 'docker' or 'process'. Got {sandbox!r}.")

    from tsfel import FeatureSet

    try:
        table, _ = box.extract(FeatureSet("def mean(signal):\n    return signal.mean()\n"), np.ones((2, 50)), 100)
        assert table.to_numpy().tolist() == [[1.0], [1.0]]
        note = "a small feature ran" + (
            "" if sandbox == "docker" else ". It is not secure: read the code with review=True"
        )
        add("Sandbox", "ready", note)
    except (SandboxError, CodeError) as error:
        add("Sandbox", "missing", f"a small feature did not run. {error}")
