"""Metrics for the ADR screening classifiers (Phase 11, decisions D14, D35).

Every score on a finite sample comes with a 95% bootstrap interval, because a number without its uncertainty
is easy to over-read. Thresholds are chosen on out-of-fold training scores, never on test or gold data.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from adr import config


def evaluate(y_true, y_pred, y_score=None) -> dict:
    """Precision, recall, F1, accuracy, confusion matrix [[tn, fp], [fn, tp]] and, with scores, ROC-AUC / average precision."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)), "positives": int(y_true.sum()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "confusion_rows_true_0_1_cols_pred_0_1": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    if y_score is not None and len(set(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["average_precision"] = float(average_precision_score(y_true, y_score))
    return out


def bootstrap_ci(y_true, y_pred, n_boot: int = 1000, seed: int = config.RANDOM_STATE) -> dict:
    """95% percentile bootstrap intervals for precision, recall and F1 (resampling reviews)."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    p, r, f = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yt, yp = y_true[i], y_pred[i]
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        p.append(tp / (tp + fp) if tp + fp else np.nan)
        r.append(tp / (tp + fn) if tp + fn else np.nan)
        f.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan)
    ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]  # noqa: E731
    return {"precision_ci95": ci(p), "recall_ci95": ci(r), "f1_ci95": ci(f), "n_boot": n_boot}


def recall_oriented_threshold(y_true, y_score, min_recall: float = 0.9) -> float:
    """The highest score threshold whose recall is at least ``min_recall`` (use out-of-fold TRAINING scores)."""
    prec, rec, thr = precision_recall_curve(np.asarray(y_true).astype(int), y_score)
    ok = np.where(rec[:-1] >= min_recall)[0]
    if not len(ok):
        return float(np.min(y_score))
    return float(thr[ok[-1]])
