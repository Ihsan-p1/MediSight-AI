"""
Where things live, anchored to the repository rather than to the current directory.

Every script here used to define `RESULTS_DIR = "results"`, which is a path relative to
wherever the process happened to start. That worked only because everything was run from
the repository root, and it failed silently otherwise -- a run started from `scripts/`
would create a second `results/` directory next to it and write real measurements into a
place no reader would look. Anchoring to `__file__` removes the assumption instead of
documenting it.

`DATA_ROOT` is deliberately *not* here. It is a command-line argument on every script that
takes one, because the datasets are large enough that people keep them on another disk.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS_DIR = os.path.join(ROOT, "results")
# Figures are separated from the JSON they illustrate: `results/` holds ~50 result files
# that a reader opens to check a number, and mixing 40 PNGs in among them buries those.
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
CHECKPOINTS_DIR = os.path.join(ROOT, "checkpoints")
DOCS_DIR = os.path.join(ROOT, "docs")


def results(*parts):
    """Path inside results/, creating the directory on first use."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, *parts)


def figure(*parts):
    """Path inside results/figures/, creating the directory on first use."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    return os.path.join(FIGURES_DIR, *parts)
