"""Evaluation metrics for ASTROTRANSIT CNN predictions.

No training. No threshold tuning on test labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return float(num / den)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # Mann-Whitney U formulation; handles ties via average ranks.
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score).astype(float)
    pos = s[y == 1]
    neg = s[y == 0]
    n_pos = len(pos)
    n_neg = len(neg)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC undefined for single-class data")
    # rank all scores (average ranks for ties)
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    i = 0
    r = 1
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = (r + (r + (j - i))) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        r += (j - i + 1)
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score).astype(float)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        raise ValueError("Average precision undefined without positive samples")
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    for label in y_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / n_pos
        ap += precision * (recall - prev_recall)
        prev_recall = recall
    return float(ap)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary classification metrics.

    For single-class datasets, ROC-AUC and PR-AUC are undefined and returned as None
    with explicit reasons (no fabricated values).
    """
    y = np.asarray(y_true).astype(int).reshape(-1)
    p = np.asarray(y_prob).astype(float).reshape(-1)
    if y.shape != p.shape:
        raise ValueError(f"y_true and y_prob shape mismatch: {y.shape} vs {p.shape}")
    if y.size == 0:
        raise ValueError("Empty evaluation set.")
    if not np.all(np.isfinite(p)):
        raise ValueError("Predictions contain non-finite values.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Predictions must be probabilities in [0,1].")
    labels = set(np.unique(y).tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"y_true must contain only 0/1 labels, got {sorted(labels)}")
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError("threshold must be in [0,1]")

    pred = (p >= float(threshold)).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = float(2 * precision * recall / (precision + recall))
    balanced_accuracy = None
    if recall is not None and specificity is not None:
        balanced_accuracy = float((recall + specificity) / 2.0)
    brier = float(np.mean((p - y) ** 2))

    roc_auc = None
    roc_auc_reason = None
    average_precision = None
    average_precision_reason = None
    if len(labels) < 2:
        roc_auc_reason = "undefined_single_class"
        average_precision_reason = "undefined_single_class"
    else:
        roc_auc = _roc_auc(y, p)
        average_precision = _average_precision(y, p)

    return {
        "n_samples": int(y.size),
        "n_positive": int(np.sum(y == 1)),
        "n_negative": int(np.sum(y == 0)),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
        "roc_auc_reason": roc_auc_reason,
        "average_precision": average_precision,
        "average_precision_reason": average_precision_reason,
        "average_precision_method": "stepwise_precision_recall_integral",
        # Backward-compatible alias; this is Average Precision (AP), not trapezoidal PR-AUC.
        "pr_auc": average_precision,
        "pr_auc_reason": average_precision_reason,
        "brier_score": brier,
        "per_class_support": {"0": int(np.sum(y == 0)), "1": int(np.sum(y == 1))},
    }


def aggregate_by_kepid(
    sample_rows: list[dict[str, Any]],
    *,
    method: str = "mean_probability",
) -> list[dict[str, Any]]:
    """Aggregate sample-level predictions to KEPID level.

    method="mean_probability": mean predicted probability per KEPID; label is the
    unique sample label for that KEPID (must be consistent).
    """
    if method != "mean_probability":
        raise ValueError(f"Unsupported aggregation method: {method}")
    by_kepid: dict[int, list[dict[str, Any]]] = {}
    for row in sample_rows:
        if "kepid" not in row:
            raise ValueError("sample row missing kepid for KEPID-level aggregation")
        kepid = int(row["kepid"])
        by_kepid.setdefault(kepid, []).append(row)

    out = []
    for kepid in sorted(by_kepid):
        rows = by_kepid[kepid]
        probs = [float(r["y_prob"]) for r in rows]
        labels = {int(r["y_true"]) for r in rows}
        if len(labels) != 1:
            raise ValueError(f"Inconsistent labels for kepid={kepid}: {sorted(labels)}")
        label = next(iter(labels))
        out.append(
            {
                "kepid": kepid,
                "n_samples": len(rows),
                "sample_ids": [str(r["sample_id"]) for r in rows],
                "y_true": label,
                "y_prob": float(np.mean(probs)),
                "aggregation_method": method,
            }
        )
    return out
