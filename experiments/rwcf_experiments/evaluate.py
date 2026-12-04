"""Metrics for the fusion model.

- accuracy, macro-F1, per-class precision / recall / F1 and support over the 11 formats
- 3-class view (Map, Infographic, Other): the image matters most there
- bootstrap intervals for macro-F1 and per-class F1 (rare classes have few test rows)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from rw_content_format_classifier.config import CLASS_NAMES

LABEL3 = ["Map", "Infographic", "Other"]
N_BOOT = 500


def accuracy(y, pred, w):
    """Weighted accuracy."""
    return accuracy_score(y, pred, sample_weight=w)


def macro_f1(y, pred, w):
    """Weighted macro-F1."""
    return f1_score(y, pred, average="macro", sample_weight=w, zero_division=0)


def paired_ci(metric, y, pred_a, pred_b, w, seed: int = 0) -> dict:
    """Difference metric(a) - metric(b) with a 95% bootstrap interval over reports."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(metric(y[idx], pred_a[idx], w[idx]) - metric(y[idx], pred_b[idx], w[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = metric(y, pred_a, w) - metric(y, pred_b, w)
    return {"diff": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def to_label3(label_index: np.ndarray) -> np.ndarray:
    """Collapse the 11 formats to Map (0), Infographic (1), Other (2)."""
    names = np.array([CLASS_NAMES[i] for i in label_index])
    return np.array([{"Map": 0, "Infographic": 1}.get(n, 2) for n in names])


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(CLASS_NAMES)))
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    t3, p3 = to_label3(y_true), to_label3(y_pred)
    p3r, r3r, f3r, _ = precision_recall_fscore_support(t3, p3, labels=[0, 1, 2], zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": round(float(p[i]), 3),
                "recall": round(float(r[i]), 3),
                "f1": round(float(f[i]), 3),
                "support": int(support[i]),
            }
            for i in labels
        },
        "three_class": {
            LABEL3[i]: {"precision": round(float(p3r[i]), 3), "recall": round(float(r3r[i]), 3), "f1": round(float(f3r[i]), 3)}
            for i in range(3)
        },
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 300, seed: int = 0) -> dict:
    """95% percentile intervals for accuracy, macro-F1 and each class's F1 (resampling reports)."""
    rng = np.random.default_rng(seed)
    labels = list(range(len(CLASS_NAMES)))
    n = len(y_true)
    acc, mf1, per_f1 = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        acc.append(accuracy_score(yt, yp))
        mf1.append(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
        per_f1.append(f1_score(yt, yp, labels=labels, average=None, zero_division=0))
    per_f1 = np.array(per_f1)
    ci = lambda a: [round(float(x), 4) for x in np.percentile(a, [2.5, 97.5])]  # noqa: E731
    return {
        "accuracy_95ci": ci(acc),
        "macro_f1_95ci": ci(mf1),
        "per_class_f1_95ci": {CLASS_NAMES[i]: ci(per_f1[:, i]) for i in labels},
    }
