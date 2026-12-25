"""Places to run code that an AI wrote."""

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from tsfel.feature_sets import FeatureSet

from .check import problems

WORKER = (Path(__file__).parent / "_worker.py").read_text(encoding="utf-8")


class CodeError(ValueError):
    """The code of the features failed. The message can be shown to the model."""


class SandboxError(RuntimeError):
    """The sandbox itself does not work."""


class _Sandbox:
    """What the sandboxes share. The code and the windows go in through stdin, and only numbers and names come out.

    Parameters
    ----------
    timeout : float, default=300
        The longest time for one call, in seconds.
    memory : int, default=2
        The most memory for each process, in GB.
    n_jobs : int, default=1
        The number of processes that share the windows.
    """

    def __init__(self, *, timeout=300, memory=2, n_jobs=1):
        self.timeout = timeout
        self.memory = memory
        self.n_jobs = n_jobs

    def extract(self, features, X, fs, channel_names=None):
        """The table of a FeatureSet, as from ``features.extract``, and the seconds for each window."""
        found = problems(features.code)
        if found:
            raise CodeError("\n".join(found))
        X = np.asarray(X, dtype=float)
        X = X[:, :, None] if X.ndim == 2 else X
        parts = [part for part in np.array_split(X, self.n_jobs) if len(part)]
        with ThreadPoolExecutor(self.n_jobs) as pool:
            answers = list(pool.map(lambda part: self._run(features, part, fs), parts))
        names = answers[0][0]
        if any(answer[0] != names for answer in answers):
            raise CodeError("Every window must give the same names.")
        values = np.concatenate([answer[1] for answer in answers])
        channels = range(X.shape[2]) if channel_names is None else channel_names
        columns = [f"{channel}_{name}" for channel in channels for name in names]
        table = pd.DataFrame(values.reshape(len(X), -1), columns=columns)
        if features._selected is not None:
            table = table[[f"{channel}_{name}" for channel in channels for name in features._selected]]
        return table, sum(answer[2] for answer in answers) / len(X)

    def _run(self, features, X, fs):
        header = {
            "code": features.code,
            "functions": features._needs_fs,
            "fs": fs,
            "timeout": self.timeout,
            "memory": int(self.memory * 2**30),
        }
        text, windows = json.dumps(header).encode(), io.BytesIO()
        np.save(windows, X, allow_pickle=False)
        message = struct.pack("<Q", len(text)) + text + windows.getvalue()
        # Names are short, and there are at most 1000 numbers for each channel
        output, errors, code = self._communicate(message, 10**6 + 8000 * X.shape[0] * X.shape[2])
        return _read_answer(output, errors, code, X)

    def _communicate(self, message, most):
        """Send the message, and read at most `most` bytes within the time limit."""
        with tempfile.TemporaryDirectory() as folder:
            command, options, stop = self._command(folder)
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=folder,
                    **options,
                )
            except OSError as error:
                raise SandboxError(f"{command[0]} cannot be started: {error}") from error
            late = threading.Event()

            def end():
                late.set()
                stop(process)

            timer = threading.Timer(self.timeout, end)
            timer.start()
            errors = []
            threads = [
                threading.Thread(target=_send, args=(process, message)),
                threading.Thread(target=_drain, args=(process.stderr, errors)),
            ]
            try:
                for thread in threads:
                    thread.start()
                output = process.stdout.read(most + 1)
                if len(output) > most:
                    stop(process)
                    raise CodeError("The features returned far too much.")
                code = process.wait()
            finally:
                timer.cancel()
                timer.join()  # it may still be ending the container
                stop(process)
                process.wait()
                for thread in threads:
                    thread.join()
                process.stdout.close()
                process.stderr.close()
        if late.is_set():
            raise CodeError(f"The features took longer than {self.timeout:g} seconds.")
        return output, b"".join(errors)[:2000].decode(errors="replace"), code


def _send(process, message):
    try:
        with process.stdin:
            process.stdin.write(message)
    except OSError:  # the process ended before it read everything
        pass


def _drain(stream, kept):
    while part := stream.read1(65536):
        if len(kept) < 10:
            kept.append(part)


def _read_answer(output, errors, code, X):
    """Check the answer, which may come from hostile code: it holds text and numbers, and nothing is unpickled."""
    try:
        size = struct.unpack("<Q", output[:8])[0]
        answer = json.loads(output[8 : 8 + size])
        error = answer.get("error")
        if error is None:
            names, shape = [str(name) for name in answer["names"]], (len(X), X.shape[2], len(answer["names"]))
            values = np.frombuffer(output[8 + size :], "<f8").reshape(shape)
            return names, values, float(answer["seconds"])
    except (struct.error, ValueError, KeyError, TypeError, AttributeError) as problem:
        if code == 125:  # Docker itself failed
            raise SandboxError(errors) from problem
        reason = "They probably used too much memory." if code in (-9, 137, -11, 139) else errors[-500:]
        raise CodeError(f"The features stopped without an answer (code {code}). {reason}") from problem
    raise CodeError(str(error)[:600])


class ProcessSandbox(_Sandbox):
    """A separate Python process with limits on time and memory, and without the environment variables of the user.

    It protects against accidents, such as endless loops. It is **not** secure: the process has the rights of the user, so hostile code
    that passes the check could read files or use the network. Use it for code that you have read, or for a model that you trust.
    """

    def _command(self, folder):
        keep = {name: os.environ[name] for name in ("SYSTEMROOT", "PATH") if name in os.environ}
        environment = {**keep, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "HOME": folder}
        return [sys.executable, "-I", "-B", "-c", WORKER], {"env": environment}, lambda process: process.kill()


class DockerSandbox(_Sandbox):
    """A new container for each call, without network, files of the user, or rights.

    No folder is shared with the container. It can only be left through an error in Docker or in the Linux kernel. On Windows and macOS Docker
    runs inside a virtual machine, which adds another wall. On Linux, ``runtime="runsc"`` adds one with gVisor.

    Parameters
    ----------
    image : str or None, default=None
        An image with Python, NumPy and SciPy. None builds one on first use, which needs the network once.
    runtime : str or None, default=None
        The container runtime, such as ``"runsc"`` for gVisor. None means the default of Docker.
    timeout, memory, n_jobs
        As for the other sandbox.
    """

    def __init__(self, *, image=None, runtime=None, timeout=300, memory=2, n_jobs=1):
        super().__init__(timeout=timeout, memory=memory, n_jobs=n_jobs)
        self.image = image
        self.runtime = runtime

    def _command(self, folder):
        name = f"tsfel-{uuid.uuid4().hex}"
        command = [
            "docker", "run", "--rm", "--interactive", "--name", name, "--pull", "never",
            "--network", "none",  # no internet and no local network
            "--read-only",  # nothing can be written, not even inside the container
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--pids-limit", "32", "--memory", f"{self.memory}g", "--memory-swap", f"{self.memory}g", "--cpus", "1",
            "--ulimit", "core=0", "--env", "OPENBLAS_NUM_THREADS=1", "--env", "PYTHONDONTWRITEBYTECODE=1", "--log-driver", "none",
        ]  # fmt: skip
        if self.runtime:
            command += ["--runtime", self.runtime]
        command += [self._image(), "python", "-I", "-c", WORKER]

        def stop(process):
            if process.poll() is None:
                # The client goes first, because Docker waits for it to read all output. The container would go on without it
                process.kill()
                subprocess.run(["docker", "kill", name], capture_output=True, timeout=60)

        return command, {}, stop

    def _run(self, features, X, fs):
        self._image()
        return super()._run(features, X, fs)

    def extract(self, features, X, fs, channel_names=None):
        self._image()  # once, before several threads need it
        return super().extract(features, X, fs, channel_names)

    def tag(self):
        """The name of the image for the installed versions of Python, NumPy and SciPy."""
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        return self.image or f"tsfel-sandbox:py{python}-np{np.__version__}-sp{scipy.__version__}"

    def _image(self):
        if self.image is None:
            tag = self.tag()
            if _docker("image", "inspect", tag).returncode:
                python = f"{sys.version_info.major}.{sys.version_info.minor}"
                recipe = (
                    f"FROM python:{python}-slim\n"
                    f"RUN pip install --no-cache-dir numpy=={np.__version__} scipy=={scipy.__version__}\n"
                )
                print(f"Building the Docker image {tag}, which is needed once.")
                built = _docker("build", "--tag", tag, "-", input=recipe)
                if built.returncode:
                    raise SandboxError(f"The Docker image could not be built.\n{built.stderr[-1000:]}")
            self.image = tag
        return self.image


def _docker(*arguments, **options):
    try:
        result = subprocess.run(["docker", *arguments], capture_output=True, text=True, **options)
    except OSError as error:
        raise SandboxError(NO_DOCKER) from error
    if "docker API" in result.stderr or "Docker daemon" in result.stderr or "docker daemon" in result.stderr:
        raise SandboxError(NO_DOCKER)
    return result


NO_DOCKER = (
    "Docker is not running. Start Docker Desktop, or use sandbox='process', which is not secure: it only protects against accidents. "
    "Then set review=True to read the code before it runs."
)


def make_sandbox(sandbox):
    """A sandbox from its name. Any object with the method ``extract`` is accepted too."""
    if sandbox == "docker":
        return DockerSandbox()
    if sandbox == "process":
        return ProcessSandbox()
    if hasattr(sandbox, "extract") and not isinstance(sandbox, FeatureSet):
        return sandbox
    raise ValueError(f"sandbox must be 'docker', 'process' or an object with a method extract. Got {sandbox!r}.")
