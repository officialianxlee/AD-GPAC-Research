"""Window-level feature loading, subject-level aggregation and the hold-out split.

Row order matters downstream: files are read in sorted order and ``groupby("Subject")`` sorts subjects, so the
subject matrix is in ``sub-001 ... sub-065`` order. LOSO folds and the inner ``StratifiedKFold`` splits are
positional, and feature ranking breaks ties by CSV column order (stable argsort), so neither order may change.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def load_windows(feature_dir: Path | str | None = None, include_ftd: bool = False) -> pd.DataFrame:
    """Concatenate ``sub-*_gpac_features.csv`` (sorted) and add ``Binary_Label``.

    By default only AD (1) and HC (0) windows are kept; ``include_ftd=True`` also keeps FTD (-1).
    """
    feature_dir = Path(feature_dir) if feature_dir is not None else config.FEATURE_DIR
    files = sorted(Path(feature_dir).glob("sub-*_gpac_features.csv"))
    if not files:
        raise FileNotFoundError(f"no sub-*_gpac_features.csv files in {feature_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["Binary_Label"] = pd.to_numeric(df["Label"], errors="coerce")
    keep = [0, 1, -1] if include_ftd else [0, 1]
    df = df[df["Binary_Label"].isin(keep)].copy()
    df["Binary_Label"] = df["Binary_Label"].astype(int)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric non-meta columns, in CSV order."""
    return [c for c in df.columns if c not in config.META_COLS and np.issubdtype(df[c].dtype, np.number)]


def aggregate(df: pd.DataFrame, how: str = "median") -> tuple[pd.DataFrame, pd.Series]:
    """Subject-level features: ``median``, ``mean`` or ``trimNN`` (scipy ``trim_mean``, proportion NN/100).

    Returns ``X`` (subjects x features, index = sorted Subject) and ``y`` (first ``Binary_Label`` per subject).
    """
    cols = feature_columns(df)
    g = df.groupby("Subject")
    if how == "median":
        X = g[cols].median()
    elif how == "mean":
        X = g[cols].mean()
    elif how.startswith("trim"):
        from scipy.stats import trim_mean
        prop = float(how[4:]) / 100
        X = g[cols].agg(lambda s: trim_mean(s, prop))
    else:
        raise ValueError(how)
    y = g["Binary_Label"].first().astype(int)
    return X, y


def drop_nan_blocks(W: pd.DataFrame) -> pd.DataFrame:
    """Keep only feature columns with no NaN in any window (matched-bandwidth features have empty blocks).

    Returns the ``Subject``/``Binary_Label``/``Label`` columns plus the kept features, ready for :func:`aggregate`.
    For the submitted features nothing is dropped.
    """
    feats = [c for c in feature_columns(W) if W[c].notna().all()]
    return W[["Subject", "Binary_Label", "Label"] + feats]


def load_subjects(feature_dir: Path | str | None = None, how: str = "median",
                  drop_nan: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Windows plus subject matrix, all labelled subjects (65 for ds004504 AD + HC).

    With ``drop_nan=True`` this is the loader used for the matched-bandwidth and classifier analyses (feature blocks
    containing any NaN are dropped before aggregation); with ``drop_nan=False`` all numeric features are aggregated.
    Returns ``(W, X, y)``.
    """
    W = load_windows(feature_dir)
    X, y = aggregate(drop_nan_blocks(W) if drop_nan else W, how)
    return W, X, y


def split_holdout(X: pd.DataFrame, y: pd.Series, hold_out=config.HOLD_OUT):
    """``(X_dev, y_dev, X_hold, y_hold)``; the split is by subject ID, never by position."""
    tr = ~X.index.isin(list(hold_out))
    return X[tr], y[tr], X[~tr], y[~tr]


def cohort63(X: pd.DataFrame, y: pd.Series, check: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """The 63-subject development cohort (35 AD, 28 HC): everything except the two hold-out subjects."""
    X63, y63, _, _ = split_holdout(X, y)
    if check:
        assert len(y63) == 63 and int(y63.sum()) == 35, (len(y63), int(y63.sum()))
    return X63, y63


def windows63(W: pd.DataFrame) -> pd.DataFrame:
    """Window rows of the 63-subject cohort."""
    return W[~W["Subject"].isin(list(config.HOLD_OUT))]
