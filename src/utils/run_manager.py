"""
Run directories and logging.

Every training run gets its own directory holding everything needed to
understand and reproduce it later:

    output/<name>/IDX_YYYY-MM-DD_HH-MM/
        <config>.yaml    the config exactly as written
        config.json      the merged config the run actually used
        src/             a snapshot of the code
        train.log        everything printed to the console
        ...              model, embeddings and plots, written by train.py

Author: Mate Madarasz
"""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path


def new_run_dir(parent, name):
    """Create the next indexed run directory under parent/name.

    Indices count up from the existing ones, so repeated runs of the same
    experiment sit side by side in the order they were started.

    Returns
    -------
    Path
        parent/name/NNN_YYYY-MM-DD_HH-MM, created.
    """
    exp_dir = Path(parent) / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    indices = []
    for d in exp_dir.iterdir():
        if d.is_dir():
            try:
                indices.append(int(d.name.split("_")[0]))
            except ValueError:
                pass

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    run_dir = exp_dir / f"{max(indices, default=0) + 1:03d}_{stamp}"
    run_dir.mkdir()
    return run_dir


def snapshot(run_dir, project_root, config_path=None):
    """Copy the config and the source code into the run directory.

    The code snapshot is what makes a run reproducible after the repository
    has moved on: it records exactly which version produced these results.
    """
    run_dir = Path(run_dir)

    if config_path is not None:
        shutil.copy2(config_path, run_dir / Path(config_path).name)

    src_dir = Path(project_root) / "src"
    for path in src_dir.rglob("*.py"):
        target = run_dir / "src" / path.relative_to(src_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def save_json(path, data):
    """Write a dict as indented JSON."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


class TeeLog:
    """Copy everything printed to the console into a log file as well.

    Used as a context manager around a run. Progress bars redraw a single line
    with carriage returns, which would fill the file with hundreds of partial
    copies, so only the final state of each line is written to the file. The
    console itself is unaffected.

    Parameters
    ----------
    path : str or Path
        Log file, appended to if it exists.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._file = None
        self._line = ""
        self._stdout = self._stderr = None

    def __enter__(self):
        self._file = open(self.path, "a", buffering=1)
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = _Tee(self._stdout, self)
        sys.stderr = _Tee(self._stderr, self)
        return self

    def __exit__(self, *exc):
        if self._line:
            self._file.write(self._line + "\n")
            self._line = ""
        sys.stdout, sys.stderr = self._stdout, self._stderr
        self._file.close()
        return False

    def _write_file(self, text):
        """Buffer to the end of each line, keeping only what follows the
        last carriage return."""
        for char in text:
            if char == "\n":
                self._file.write(self._line + "\n")
                self._line = ""
            elif char == "\r":
                self._line = ""
            else:
                self._line += char


class _Tee:
    """A stream that writes to the console and to a TeeLog."""

    def __init__(self, stream, log):
        self._stream = stream
        self._log = log

    def write(self, text):
        self._stream.write(text)
        self._log._write_file(text)
        return len(text)

    def flush(self):
        self._stream.flush()

    def isatty(self):
        # Lets progress bars keep drawing interactively on the console.
        return getattr(self._stream, "isatty", lambda: False)()

    def __getattr__(self, name):
        return getattr(self._stream, name)
