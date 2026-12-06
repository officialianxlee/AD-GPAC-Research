"""Paths, cohort definition and fixed constants shared by every analysis.

Paths resolve relative to the repository root (the parent of the ``gpac/`` package). Each data folder can be
overridden with an environment variable, so the code never contains machine-specific paths:

=====================  ==============================  =========================================================
variable               default (relative to repo root)  content
=====================  ==============================  =========================================================
``GPAC_RAW_DIR``       ``ONraw``                        OpenNeuro ds004504 BIDS tree (``sub-XXX/eeg/*.set``)
``GPAC_FIF_DIR``       ``ONpreprocessed_eeg``           preprocessed, average-referenced ``.fif`` files
``GPAC_FEATURE_DIR``   ``gpac_features``                submitted GPAC features, one CSV per subject
``GPAC_MB_DIR``        ``matched_bandwidth``            matched-bandwidth features (``mi/``, ``z/``, ``variants/``)
``GPAC_RESULTS_DIR``   ``results``                      JSON outputs of ``scripts/``
=====================  ==============================  =========================================================
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _dir(env: str, default: str) -> Path:
    value = os.environ.get(env)
    return Path(value) if value else REPO_ROOT / default


RAW_DIR = _dir("GPAC_RAW_DIR", "ONraw")
FIF_DIR = _dir("GPAC_FIF_DIR", "ONpreprocessed_eeg")
FEATURE_DIR = _dir("GPAC_FEATURE_DIR", "gpac_features")
MB_DIR = _dir("GPAC_MB_DIR", "matched_bandwidth")
RESULTS_DIR = _dir("GPAC_RESULTS_DIR", "results")
FIGURES_DIR = REPO_ROOT / "figures"


def participants_tsv(raw_dir: Path | None = None) -> Path:
    """The BIDS ``participants.tsv`` (the local copy is stored as ``participants.tsv.txt``)."""
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DIR
    for name in ("participants.tsv", "participants.tsv.txt"):
        if (raw_dir / name).exists():
            return raw_dir / name
    return raw_dir / "participants.tsv"


# ------------------------------------------------------------------------------------------------ cohort
SEED = 42
HOLD_OUT = ("sub-014", "sub-038")          # kept out of every development analysis (63-subject cohort)
N_JOBS = 4                                 # default joblib workers for the outer CV loops

# ------------------------------------------------------------------------------------------------ features
BANDS: dict[str, tuple[float, float]] = {
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 12.0),
    "Beta": (12.0, 30.0),
    "Gamma": (30.0, 45.0),
}
# (phase band, amplitude band); this order is the CSV column order and drives stable-argsort tie-breaking.
PA_PAIRS: list[tuple[str, str]] = [
    ("Delta", "Theta"), ("Delta", "Alpha"), ("Delta", "Beta"), ("Delta", "Gamma"),
    ("Theta", "Alpha"), ("Theta", "Beta"), ("Theta", "Gamma"),
    ("Alpha", "Beta"), ("Alpha", "Gamma"),
]
PAIRS: list[str] = [f"{p}_{a}" for p, a in PA_PAIRS]

# Window meta columns written by the extraction, plus names that never count as features.
WINDOW_META = ["Subject", "Label", "File", "FS_Hz", "WinIdx", "StartSec", "EndSec"]
META_COLS = {"Binary_Label", "Label", "Group", "Group_Str", "Subject", "Session", "Run",
             "WinIdx", "StartSec", "EndSec", "Time", "FS_Hz", "File"}

# ------------------------------------------------------------------------------------------------ models
# Fixed-depth nested pipeline: candidate numbers of top-ranked features.
K_GRID = [4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 648]
# 77-configuration search (k features x RF depth), as in the submitted grid search.
SEARCH_K_GRID = list(range(20, 31))
SEARCH_D_GRID = list(range(2, 9))
SEARCH_RANKER_DEPTH = 2
N_BOOT = 2000
