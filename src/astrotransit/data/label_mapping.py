"""Deterministic KOI disposition label mapping (D-001).

Policy: config/label_mapping.yaml (approved 2026-11-27).
- Primary source: koi_pdisposition only.
- CANDIDATE -> candidate_like (1)
- FALSE POSITIVE -> false_positive_like (0)
- NOT DISPOSITIONED -> excluded
- Unknown/missing -> fail closed (error) by default
- koi_disposition must not determine labels
- koi_score excluded from model input features
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from astrotransit.config import load_config


class LabelMappingError(ValueError):
    """Raised when a disposition value cannot be mapped under the active policy."""


@dataclass(frozen=True)
class MappingResult:
    status: str  # mapped | excluded | error
    label: int | None
    class_name: str | None
    source_field: str
    source_value: Any
    reason: str


def load_label_mapping_policy(name_or_path: str | Path = "label_mapping") -> dict[str, Any]:
    """Load the label mapping policy from config/ or an explicit path."""
    is_path = isinstance(name_or_path, Path) or (
        isinstance(name_or_path, str)
        and (
            name_or_path.endswith((".yaml", ".yml"))
            or "/" in name_or_path
            or "\\" in name_or_path
        )
    )
    if is_path:
        from astrotransit.config import load_yaml

        return load_yaml(Path(name_or_path))
    return load_config(str(name_or_path))


def _normalize_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value)


def map_disposition(value: Any, policy: dict[str, Any]) -> MappingResult:
    """Map a single koi_pdisposition value according to D-001 policy.

    Never uses koi_disposition. Preserves the original value in the result.
    Unknown/missing handling follows policy (default fail closed).
    """
    source_field = str(policy.get("source_field", "koi_pdisposition"))
    if source_field != "koi_pdisposition":
        raise LabelMappingError(
            f"D-001 requires source_field='koi_pdisposition', got {source_field!r}"
        )

    if _normalize_missing(value):
        handling = str(policy.get("missing_handling", "error")).lower()
        if handling == "error":
            raise LabelMappingError(f"Missing {source_field} value; fail closed per policy")
        return MappingResult("excluded", None, None, source_field, value, "missing")

    raw = value  # preserve original
    raw_str = str(raw)

    classes = policy.get("classes", [])
    if isinstance(classes, dict):
        classes = list(classes.values())
    for cls in classes:
        if raw_str in set(cls.get("source_values", [])):
            return MappingResult(
                "mapped",
                int(cls["label"]),
                str(cls["name"]),
                source_field,
                raw,
                "mapped",
            )

    for ex in policy.get("excluded_values", []):
        if raw_str == str(ex):
            return MappingResult("excluded", None, None, source_field, raw, f"excluded:{raw_str}")

    handling = str(policy.get("unknown_handling", "error")).lower()
    if handling == "error":
        raise LabelMappingError(f"Unknown {source_field} value {raw!r}; fail closed per policy")
    return MappingResult("excluded", None, None, source_field, raw, f"unknown:{raw_str}")


def apply_label_mapping(
    df: pd.DataFrame,
    policy: dict[str, Any] | None = None,
    *,
    strict: bool = True,
    label_col: str = "label",
    class_col: str = "label_class",
    status_col: str = "label_status",
    reason_col: str = "label_reason",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply D-001 label mapping to a dataframe.

    Returns (labeled_df, report). The input dataframe is not modified.
    In strict mode, unknown/missing values raise LabelMappingError.
    Excluded rows are retained in output with label/status markers; callers may filter.
    """
    policy = policy or load_label_mapping_policy()
    source_field = str(policy.get("source_field", "koi_pdisposition"))
    if source_field not in df.columns:
        raise LabelMappingError(f"Source field {source_field!r} not in dataframe")

    out = df.copy()
    labels: list[int | None] = []
    classes: list[str | None] = []
    statuses: list[str] = []
    reasons: list[str] = []

    for value in out[source_field].tolist():
        try:
            res = map_disposition(value, policy)
        except LabelMappingError:
            if strict:
                raise
            res = MappingResult("error", None, None, source_field, value, "error")
        labels.append(res.label)
        classes.append(res.class_name)
        statuses.append(res.status)
        reasons.append(res.reason)

    out[label_col] = labels
    out[class_col] = classes
    out[status_col] = statuses
    out[reason_col] = reasons

    report = {
        "decision_id": policy.get("decision_id"),
        "source_field": source_field,
        "total_rows": int(len(out)),
        "mapped_rows": int((out[status_col] == "mapped").sum()),
        "excluded_rows": int((out[status_col] == "excluded").sum()),
        "error_rows": int((out[status_col] == "error").sum()),
        "class_counts": out.loc[out[status_col] == "mapped", class_col].value_counts().to_dict(),
        "exclusion_reasons": (
            out.loc[out[status_col] != "mapped", reason_col].value_counts().to_dict()
        ),
    }
    return out, report


# Columns that must never be returned as model input features.
# Policy may add more, but these are mandatory regardless of config.
# Catalogue ephemeris/label fields are excluded to prevent leakage and to enforce
# D-001/D-002/D-003 separation (discovery/matching labels are not CNN features).
MANDATORY_NON_FEATURE_COLUMNS: tuple[str, ...] = (
    "koi_score",
    "koi_pdisposition",
    "koi_disposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
    "kepid",
    "kepoi_name",
    "label",
    "label_class",
    "label_status",
    "label_reason",
)


def get_model_feature_columns(
    columns: Iterable[str], policy: dict[str, Any] | None = None
) -> list[str]:
    """Return columns allowed as model input features.

    Exclusions are explicit and policy-driven (model_input_exclude_columns), with a mandatory
    safety set that is always enforced: leakage-prone dispositions/scores, identifiers, and
    derived target/label columns. Final model features must be explicitly selected from
    validated light-curve-derived data; remaining KOI catalogue columns are not automatically
    valid CNN inputs.
    """
    policy = policy or load_label_mapping_policy()
    excluded = {str(c) for c in policy.get("model_input_exclude_columns", [])}
    excluded.update(MANDATORY_NON_FEATURE_COLUMNS)
    excluded.add(str(policy.get("source_field", "koi_pdisposition")))
    return [c for c in columns if c not in excluded]