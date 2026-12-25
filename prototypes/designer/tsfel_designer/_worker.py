"""Runs inside the sandbox, with NumPy and SciPy only. Reads the code and the windows from stdin, and writes the values to stdout."""

import io
import json
import os
import struct
import sys
import time
import traceback


def main():
    # Keep the real output for the answer, so that a print in the code cannot damage it
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    source = sys.stdin.buffer
    header = json.loads(source.read(struct.unpack("<Q", source.read(8))[0]))
    limits(header)

    import numpy as np

    X = np.load(io.BytesIO(source.read()), allow_pickle=False)
    np.seterr(all="ignore")
    import warnings

    warnings.simplefilter("ignore")
    answer, values = {}, np.zeros((0, 0))
    start = time.perf_counter()
    window = channel = None
    try:
        namespace = {"__name__": "features"}
        exec(compile(header["code"], "features.py", "exec"), namespace)
        names, rows = None, []
        for window in range(len(X)):
            row = []
            for channel in range(X.shape[2]):
                found = {}
                for function, needs_fs in header["functions"].items():
                    signal = X[window, :, channel].copy()
                    result = namespace[function](signal, **({"fs": header["fs"]} if needs_fs else {}))
                    found.update(result if isinstance(result, dict) else {function: result})
                if names is None:
                    names = [str(name) for name in found]
                if [str(name) for name in found] != names:
                    raise ValueError(f"every window must give the same names. Expected {names}, got {list(found)}")
                row.append([float(value) for value in found.values()])
            rows.append(row)
        values = np.array(rows, dtype=float)
        answer["names"] = names
    except Exception as error:
        lines = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == "features.py"]
        # The text of the line helps more than its number, because the code of earlier rounds stands before it
        source = header["code"].splitlines()
        place = f" in line {lines[-1].lineno} (`{source[lines[-1].lineno - 1].strip()}`)" if lines else ""
        answer["error"] = f"{type(error).__name__}{place}, window {window}, channel {channel}: {error}"[:500]
    answer["seconds"] = time.perf_counter() - start
    answer["shape"] = values.shape
    text = json.dumps(answer).encode()
    output.write(struct.pack("<Q", len(text)) + text + values.astype("<f8").tobytes())
    output.flush()


def limits(header):
    """Limits of the operating system. Windows has none of these."""
    try:
        import resource
    except ImportError:
        return
    memory, seconds = header["memory"], header["timeout"]
    for limit, value in (
        (resource.RLIMIT_AS, memory),
        (resource.RLIMIT_CPU, int(seconds) + 1),
        (resource.RLIMIT_FSIZE, 0),  # no file can be written
        (resource.RLIMIT_CORE, 0),
    ):
        try:
            resource.setrlimit(limit, (value, value))
        except (ValueError, OSError):
            pass


main()
