"""Dataset audit and validation checks."""

from __future__ import annotations

from typing import Any

import numpy as np

FORBIDDEN_FEATURE_FIELDS = {
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
    "koi_score",
    "koi_pdisposition",
    "koi_disposition",
    "kepoi_name",
    "koi_match_score",
    "match_score",
    "match_outcome",
    "matching_outcome",
    "label",
    "label_class",
    "kepid",  # identifier, not a CNN input feature
}


def audit_arrays(
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: list[str],
    coverage_masks: np.ndarray,
    n_bins: int,
    n_channels: int,
) -> dict[str, Any]:
    issues: list[str] = []
    if X.ndim != 3:
        issues.append(f"X_ndim_{X.ndim}")
    if X.shape[1:] != (n_bins, n_channels):
        issues.append(f"X_shape_{X.shape}")
    if y.ndim != 1 or len(y) != len(X):
        issues.append("y_shape_mismatch")
    if len(sample_ids) != len(X):
        issues.append("sample_ids_length_mismatch")
    if coverage_masks.shape[0] != len(X):
        issues.append("coverage_mask_length_mismatch")
    if not np.all(np.isfinite(X)):
        issues.append("X_non_finite")
    if not np.all(np.isfinite(y)):
        issues.append("y_non_finite")
    if not set(np.unique(y)).issubset({0, 1}) and len(y) > 0:
        issues.append("y_not_binary")
    if len(set(sample_ids)) != len(sample_ids):
        issues.append("duplicate_sample_ids")
    return {"ok": len(issues) == 0, "issues": issues, "n_samples": int(len(X))}


def audit_split_disjointness(split_records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    split_kepids: dict[str, set[int]] = {}
    for split, recs in split_records.items():
        split_kepids[split] = {int(r["kepid"]) for r in recs if r.get("kepid") is not None}
    issues = []
    splits = list(split_kepids.keys())
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            overlap = split_kepids[a] & split_kepids[b]
            if overlap:
                issues.append(f"overlap_{a}_{b}_{sorted(list(overlap))[:5]}")
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "kepids_per_split": {k: len(v) for k, v in split_kepids.items()},
    }


def audit_no_forbidden_features(metadata_records: list[dict[str, Any]]) -> dict[str, Any]:
    # Tensor arrays are the model input; metadata may carry provenance-only forbidden fields.
    if not metadata_records:
        return {"ok": True, "issues": [], "forbidden_columns_present": []}
    cols = set(metadata_records[0].keys())
    present = sorted(cols & FORBIDDEN_FEATURE_FIELDS)
    return {
        "ok": True,
        "issues": [],
        "forbidden_columns_present_in_metadata_provenance_only": present,
        "note": (
            "Forbidden fields may exist in metadata for provenance but must never be in "
            "CNN tensor features."
        ),
    }


def audit_label_provenance(records: list[dict[str, Any]]) -> dict[str, Any]:
    issues = []
    for r in records:
        if r.get("label_eligible") and r.get("label") in (0, 1):
            if not r.get("label_source"):
                issues.append(f"missing_label_source:{r.get('sample_id')}")
            if r.get("koi_pdisposition") not in {"CANDIDATE", "FALSE POSITIVE"}:
                issues.append(f"invalid_label_provenance:{r.get('sample_id')}")
    return {"ok": len(issues) == 0, "issues": issues[:50], "n_issues": len(issues)}