"""Metric definitions (these definitions go verbatim into the paper)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


def _safe(f, *a):
    try:
        return float(f(*a))
    except ValueError:
        return float("nan")


def binary_metrics(y, score, thr):
    """Binary metrics at the operating point `score > thr`."""
    y = np.asarray(y).astype(int)
    pred = (score > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {
        "accuracy": (tp + tn) / len(y),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "mcc": _safe(matthews_corrcoef, y, pred),
        "auc": _safe(roc_auc_score, y, score),
        "pr_auc": _safe(average_precision_score, y, score),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def zero_day_metrics(y, score, held_mask, t):
    """Zero-day metrics on a test set = held-out family flows + benign test flows.

    ZD Accuracy  = (TP + TN) / N over held-out attacks + benign, at score > tau_a
    ZD Recall    = fraction of held-out attack flows with score > tau_a (Alert or Block)
    ZD Detection = fraction of held-out attack flows with score > tau_m (any non-Normal
                   action: Monitor, Alert or Block)
    ZD FPR       = fraction of benign test flows with score > tau_a
    ZD AUC       = ROC AUC of the score, held-out attacks vs benign (threshold-free)
    """
    m = binary_metrics(y, score, t["alert"])
    return {
        "zd_accuracy": m["accuracy"],
        "zd_recall": float((score[held_mask] > t["alert"]).mean()),
        "zd_detection": float((score[held_mask] > t["monitor"]).mean()),
        "zd_fpr": m["fpr"],
        "zd_auc": m["auc"],
        "zd_precision": m["precision"],
    }


def family_detection(family, score, thr):
    """Per-family fraction flagged (score > thr). For 'Benign' this is the FPR."""
    out = {}
    for f in np.unique(family):
        m = family == f
        out[f] = (float((score[m] > thr).mean()), int(m.sum()))
    return out
