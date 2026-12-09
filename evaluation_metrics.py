"""Metrics calculated exclusively from real per-image predictions."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


def select_threshold(y_true, probabilities):
    """Choose cutoff using validation samples only, maximizing F1 then recall."""
    actual = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if (actual.ndim != 1 or scores.ndim != 1 or len(actual) != len(scores)
            or len(actual) == 0 or set(actual) != {0, 1}
            or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Invalid validation predictions")
    candidates = np.unique(np.r_[.5, np.linspace(.05, .95, 181), scores])
    candidates = candidates[(candidates > 0) & (candidates < 1)]
    return float(max(candidates, key=lambda t: (
        f1_score(actual, scores >= t, zero_division=0),
        recall_score(actual, scores >= t, zero_division=0),
    )))


def metric_values(y_true, probabilities, threshold):
    actual = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if (actual.ndim != 1 or scores.ndim != 1 or len(actual) == 0
            or len(actual) != len(scores)):
        raise ValueError("Missing/misaligned predictions")
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")
    if not set(actual).issubset({0, 1}):
        raise ValueError("Expected binary ground truth")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Probability outside [0,1]")
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    metrics = {
        "n": len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, scores)) if len(np.unique(actual)) == 2 else None,
        "pr_auc": float(average_precision_score(actual, scores)) if len(np.unique(actual)) == 2 else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return metrics


def bootstrap_intervals(y_true, scores, threshold, *, seed=42, draws=500):
    if draws < 1:
        raise ValueError("Bootstrap requires at least one draw")
    rng = np.random.default_rng(seed)
    actual = np.asarray(y_true)
    prob = np.asarray(scores)
    intervals = {}
    buckets = {k: [] for k in ("accuracy", "recall", "f1", "roc_auc", "pr_auc")}
    for _ in range(draws):
        sampled = rng.integers(0, len(actual), len(actual))
        metrics = metric_values(actual[sampled], prob[sampled], threshold)
        for key in buckets:
            if metrics[key] is not None:
                buckets[key].append(metrics[key])
    for key, values in buckets.items():
        intervals[key] = [float(v) for v in np.percentile(values, [2.5, 97.5])] if values else None
    return intervals
