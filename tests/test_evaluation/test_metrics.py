from __future__ import annotations

import numpy as np
import pytest

from astrotransit.evaluation.metrics import aggregate_by_kepid, compute_binary_metrics


def test_compute_binary_metrics_basic():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    m = compute_binary_metrics(y, p, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["specificity"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["average_precision"] == 1.0
    assert m["pr_auc"] == 1.0  # backward-compatible alias = AP
    assert m["average_precision_method"] == "stepwise_precision_recall_integral"
    assert m["n_samples"] == 4


def test_single_class_roc_auc_undefined():
    y = np.array([1, 1, 1])
    p = np.array([0.2, 0.8, 0.9])
    m = compute_binary_metrics(y, p, threshold=0.5)
    assert m["roc_auc"] is None
    assert m["roc_auc_reason"] == "undefined_single_class"
    assert m["average_precision"] is None
    assert m["average_precision_reason"] == "undefined_single_class"
    assert m["pr_auc"] is None
    assert m["confusion_matrix"]["tp"] == 2
    assert m["confusion_matrix"]["fn"] == 1


def test_aggregate_by_kepid_mean_probability():
    rows = [
        {"sample_id": "a", "kepid": 10, "y_true": 1, "y_prob": 0.8},
        {"sample_id": "b", "kepid": 10, "y_true": 1, "y_prob": 0.6},
        {"sample_id": "c", "kepid": 20, "y_true": 0, "y_prob": 0.2},
    ]
    out = aggregate_by_kepid(rows)
    assert len(out) == 2
    assert out[0]["kepid"] == 10
    assert out[0]["n_samples"] == 2
    assert out[0]["y_prob"] == pytest.approx(0.7)
    assert out[0]["y_true"] == 1


def test_aggregate_by_kepid_rejects_inconsistent_labels():
    rows = [
        {"sample_id": "a", "kepid": 10, "y_true": 1, "y_prob": 0.8},
        {"sample_id": "b", "kepid": 10, "y_true": 0, "y_prob": 0.6},
    ]
    with pytest.raises(ValueError, match="Inconsistent labels"):
        aggregate_by_kepid(rows)
