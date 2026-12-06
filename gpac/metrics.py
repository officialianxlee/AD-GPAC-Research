"""Performance metrics: AUC confidence intervals, Youden threshold, threshold metrics, paired bootstrap.

All bootstraps are stratified (AD and HC indices resampled separately, AD first) with
``numpy.random.default_rng(seed)``, 2000 resamples and 2.5 / 97.5 percentiles.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from .config import N_BOOT, SEED


def youden_threshold(y, p) -> float:
    """Threshold maximising TPR - FPR on the ROC curve (first maximum)."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def threshold_metrics(y, p, thr) -> dict:
    """Accuracy, F1, sensitivity, specificity and confusion counts with ``pred = p >= thr``."""
    pred = (np.asarray(p) >= thr).astype(int)
    y = np.asarray(y)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred, zero_division=0),
                sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), tp=tp, tn=tn, fp=fp, fn=fn)


def nested_threshold_metrics(y, oof, thresholds) -> dict:
    """Each subject is classified with the threshold learned in its own outer training set.

    ``thresholds`` is one threshold per subject (aligned with ``oof``). The 0/1 predictions are then scored with
    :func:`threshold_metrics` at 0.5, as in the original analyses.
    """
    pred = (np.asarray(oof) >= np.asarray(thresholds)).astype(int)
    return threshold_metrics(y, pred.astype(float), 0.5)


def bootstrap_auc_ci(y, p, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """Stratified bootstrap 95% CI of the AUC."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    aucs = []
    for _ in range(n_boot):  # stratified bootstrap keeps both classes present
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def paired_boot_delta(y, p_a, p_b, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """AUC(a) - AUC(b) with a paired stratified bootstrap CI (same resampled subjects for both)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        d.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    return float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)), \
        float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def per_fold_auc(y, oof, fold_of) -> list[float]:
    """AUC within each outer fold (only meaningful for k-fold outer CV, not LOSO)."""
    y = np.asarray(y); oof = np.asarray(oof); fold_of = np.asarray(fold_of)
    return [roc_auc_score(y[fold_of == f], oof[fold_of == f]) for f in np.unique(fold_of)]
