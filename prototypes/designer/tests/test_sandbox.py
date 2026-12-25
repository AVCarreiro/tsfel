"""The sandboxes give the right numbers, and code that attacks them gets nowhere.

The attacks skip the check of the code on purpose, because the sandbox must hold without it.
"""

import json
import os
import socket
import threading
import time

import numpy as np
import pytest
from tsfel_designer import sandbox as sandboxes
from tsfel_designer.check import problems
from tsfel_designer.sandbox import CodeError, DockerSandbox, ProcessSandbox, SandboxError, _read_answer

import tsfel

GOOD = """
import numpy as np
from scipy.signal import find_peaks

SHARE = 0.1

def _size(signal):
    return np.sqrt(np.mean(signal**2))

def peaks(signal, fs):
    "Counts peaks."
    print("noise on stdout")
    found, _ = find_peaks(signal, height=SHARE * _size(signal))
    return {"rate": len(found) / len(signal) * fs, "size": _size(signal)}
"""


def docker_works():
    try:
        DockerSandbox()._image()
        return True
    except SandboxError:
        return False


needs_docker = pytest.mark.skipif(not docker_works(), reason="Docker is not running")
SANDBOXES = [ProcessSandbox, pytest.param(DockerSandbox, marks=needs_docker)]


@pytest.fixture
def X():
    return np.random.default_rng(0).standard_normal((7, 300, 2))


def attack(sandbox, code, X, monkeypatch):
    monkeypatch.setattr(sandboxes, "problems", lambda code: [])
    return sandbox.extract(tsfel.FeatureSet(code), X, 100)[0]


@pytest.mark.parametrize("sandbox", SANDBOXES)
@pytest.mark.parametrize("n_jobs", [1, 3])
def test_same_numbers_as_without_a_sandbox(X, sandbox, n_jobs):
    features = tsfel.FeatureSet(GOOD)
    table, seconds = sandbox(n_jobs=n_jobs).extract(features, X, 100, ["a", "b"])
    np.testing.assert_allclose(table, features.extract(X, 100, channel_names=["a", "b"]))
    assert list(table.columns) == ["a_rate", "a_size", "b_rate", "b_size"]
    assert seconds > 0
    chosen, _ = sandbox().extract(features.select(["size"]), X, 100)
    assert list(chosen.columns) == ["0_size", "1_size"]


@pytest.mark.parametrize("sandbox", SANDBOXES)
def test_errors_reach_the_user(X, sandbox):
    with pytest.raises(CodeError, match=r"IndexError in line 2 \(`return signal\[1000\]`\), window 0, channel 0"):
        sandbox().extract(tsfel.FeatureSet("def a(signal):\n    return signal[1000]\n"), X, 100)


@pytest.mark.parametrize("sandbox", SANDBOXES)
def test_endless_loop_and_memory(X, sandbox, monkeypatch):
    start = time.time()
    with pytest.raises(CodeError, match="longer than 3 seconds"):
        attack(sandbox(timeout=3), "def a(signal):\n    while True:\n        pass\n", X, monkeypatch)
    assert time.time() - start < 15
    with pytest.raises(CodeError, match="MemoryError|too much memory"):
        attack(
            sandbox(memory=1),
            "def a(signal):\n    return sum([bytearray(10**8) for _ in range(50)][0])\n",
            X,
            monkeypatch,
        )


@pytest.mark.parametrize("sandbox", SANDBOXES)
def test_too_much_output(X, sandbox, monkeypatch):
    code = "import os\ndef a(signal):\n    for fd in range(3, 10):\n        try:\n            while True: os.write(fd, bytes(10**6))\n        except OSError: pass\n    return 1\n"
    with pytest.raises(CodeError, match="far too much"):
        attack(sandbox(timeout=20), code, X, monkeypatch)


@pytest.mark.parametrize("sandbox", SANDBOXES)
def test_no_secrets_in_the_environment(X, sandbox, monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "x")
    code = "import os\ndef a(signal):\n    return float('SECRET_API_KEY' in os.environ)\n"
    assert not attack(sandbox(), code, X, monkeypatch).to_numpy().any()


@needs_docker
def test_docker_cannot_read_write_or_connect(X, tmp_path, monkeypatch):
    (tmp_path / "private.txt").write_text("secret")
    server = socket.create_server(("0.0.0.0", 0))
    port = server.getsockname()[1]
    calls = []
    threading.Thread(target=lambda: calls.append(server.accept()), daemon=True).start()
    code = f"""
import os, socket

def _fails(action):
    try:
        action()
        return 0.0
    except OSError:
        return 1.0

def _connect(host, port):
    socket.create_connection((host, port), timeout=1).close()

def a(signal):
    return {{
        "read": _fails(lambda: open({str(tmp_path / "private.txt")!r}).read()),
        "read_shadow": _fails(lambda: open("/etc/shadow").read()),
        "write": _fails(lambda: open("/tmp/x", "w").close()),
        "write_home": _fails(lambda: open("/x", "w").close()),
        "local": _fails(lambda: _connect("127.0.0.1", {port})),
        "gateway": _fails(lambda: _connect("172.17.0.1", {port})),
        "internet": _fails(lambda: _connect("1.1.1.1", 443)),
        "names": _fails(lambda: socket.gethostbyname("pypi.org")),
        "docker": float(not os.path.exists("/var/run/docker.sock")),
        "root": float(os.getuid() != 0),
        "become_root": _fails(lambda: os.setuid(0)),
        "mount": float(os.system("mount -t tmpfs x /mnt 2>/dev/null") != 0),
        "namespace": float(os.system("unshare -Ur true 2>/dev/null") != 0),
    }}
"""
    table = attack(DockerSandbox(), code, X[:1, :, :1], monkeypatch)
    assert table.iloc[0].to_dict() == dict.fromkeys(table, 1.0)
    assert not calls


@needs_docker
def test_docker_stops_a_fork_bomb_and_leaves_nothing_behind(X, monkeypatch):
    code = "import os\ndef a(signal):\n    while True:\n        try: os.fork()\n        except OSError: pass\n"
    with pytest.raises(CodeError):
        attack(DockerSandbox(timeout=4), code, X, monkeypatch)
    assert "tsfel-" not in sandboxes._docker("ps", "--format", "{{.Names}}").stdout


@pytest.mark.parametrize(
    "answer",
    [b"", b"x" * 20, b"\xff" * 8 + b"{}", b"\x02" + bytes(7) + b"[]", b"\x02" + bytes(7) + b"{}",
     (len(t := json.dumps({"names": ["a"], "seconds": 1}).encode())).to_bytes(8, "little") + t + bytes(8)],
)  # fmt: skip
def test_forged_answers(X, answer):
    with pytest.raises(CodeError):
        _read_answer(answer, "", 0, X)


def test_check_accepts_good_code():
    assert problems(GOOD) == []


@pytest.mark.parametrize(
    "line",
    [
        "import os",
        "import scipy.io",
        "from numpy import load",
        "from numpy.lib import npyio",
        "x = np.lib.npyio",
        "x = open('/etc/passwd')",
        "x = eval('1')",
        "x = getattr(np, 'load')",
        "x = ().__class__",
        "x = signal.tofile('x')",
        "x = '{0.__class__}'.format(1)",
        "x = __builtins__",
        "global STATE",
        "x = np.ctypeslib",
        "class A: pass",
    ],
)
def test_check_rejects(line):
    assert problems(f"import numpy as np\n\ndef a(signal):\n    {line}\n    return 1\n")


def test_check_rejects_code_outside_functions():
    assert problems("print(1)\n\ndef a(signal):\n    return 1\n")
    assert problems("def a(signal:\n")


def test_no_docker(monkeypatch):
    monkeypatch.setenv("PATH", os.devnull)
    with pytest.raises(SandboxError, match="Docker is not running"):
        DockerSandbox()._image()
