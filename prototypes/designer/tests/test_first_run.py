"""The setup check, the demo and the notebook."""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest
from tsfel_designer import SandboxError, check_setup, demo
from tsfel_designer import setup_check as module

NOTEBOOK = Path(__file__).parent.parent / "first_run.ipynb"


def states(setup):
    return {item.name: item.state for item in setup}


def test_notebook(tmp_path, monkeypatch, capsys):
    """All cells run, without Docker too."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "_docker", no_docker)
    matplotlib.use("agg")
    namespace = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), namespace)
    assert namespace["sandbox"] == "process"
    assert (tmp_path / "stiff_arteries" / "features.py").exists()
    text = capsys.readouterr().out
    assert "The code needs a repair" in text and "Use the new features" in text


def no_docker(*arguments, **options):
    raise SandboxError("no")


def test_missing_docker(monkeypatch):
    monkeypatch.setattr(module, "_docker", no_docker)
    setup = check_setup()
    assert states(setup)["Docker"] == "missing" and not setup.ready
    assert 'sandbox="process"' in str(setup)
    assert check_setup(sandbox="process").ready


def test_key(monkeypatch):
    pytest.importorskip("any_llm")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    setup = check_setup("openai:m", sandbox="process")
    assert states(setup)["Key"] == "missing" and "OPENAI_API_KEY" in str(setup)
    monkeypatch.setenv("OPENAI_API_KEY", "my-secret-key")
    setup = check_setup("openai:m", sandbox="process")
    assert setup.ready and "my-secret-key" not in str(setup)


@pytest.mark.parametrize("model", ["name", "unknown_provider:m"])
def test_wrong_model(model):
    assert states(check_setup(model, sandbox="process"))["Model"] == "missing"


def test_call():
    asked = []
    assert states(check_setup(asked.append, sandbox="process"))["Model"] == "optional"
    assert not asked
    assert states(check_setup(asked.append, sandbox="process", call=True))["Model"] == "ready"
    assert len(asked) == 1

    def fails(messages):
        raise RuntimeError("the key abcdefgh is wrong")

    setup = check_setup(fails, sandbox="process", call=True, model_options={"api_key": "abcdefgh"})
    assert "abcdefgh" not in str(setup) and "***" in str(setup) and not setup.ready


def test_command():
    command = [sys.executable, "-m", "tsfel_designer", "--sandbox", "process"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0 and "Everything needed is ready." in result.stdout


def test_demo_people_differ():
    first, second = demo.make_data(4, seed=0), demo.make_data(4, seed=1)
    assert not set(first[2]) & set(second[2])
    assert first[0].shape == (8, 800, 1)
