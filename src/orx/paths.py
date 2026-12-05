"""Project paths.

Data and runs default to `<repo>/data` and `<repo>/runs`. Set `ORX_DATA_DIR` and `ORX_RUNS_DIR`
to place them on another drive.
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the repository root, the first parent of this file that holds pyproject.toml."""
    env = os.environ.get("ORX_ROOT")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def data_dir() -> Path:
    return Path(os.environ.get("ORX_DATA_DIR", repo_root() / "data")).resolve()


def runs_dir() -> Path:
    return Path(os.environ.get("ORX_RUNS_DIR", repo_root() / "runs")).resolve()


def results_dir() -> Path:
    return repo_root() / "results"


def configs_dir() -> Path:
    return repo_root() / "configs"
