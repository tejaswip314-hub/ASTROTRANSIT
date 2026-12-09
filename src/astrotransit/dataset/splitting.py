"""Leakage-controlled KEPID-grouped splitting (D-001, DS-003, DS-004)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from astrotransit.dataset.models import DatasetConfig


class SplitError(ValueError):
    """Raised when a reliable split cannot be produced."""


@dataclass
class SplitResult:
    assignments: dict[str, str]  # sample_id -> train/val/test/excluded
    target_assignments: dict[int, str]  # kepid -> train/val/test/excluded
    report: dict[str, Any]


def _target_label(sample_records: list[dict[str, Any]]) -> tuple[int | None, str]:
    labels = {int(r["label"]) for r in sample_records if r.get("label") in (0, 1)}
    if not labels:
        return None, "unlabeled"
    if len(labels) > 1:
        return None, "mixed"
    lab = next(iter(labels))
    return lab, "positive" if lab == 1 else "negative"


def split_samples(
    records: list[dict[str, Any]],
    cfg: DatasetConfig,
) -> SplitResult:
    """Assign samples to train/val/test by KEPID.

    Records must include: sample_id, kepid, label (0/1/None), label_eligible (bool).
    All samples from same KEPID get same assignment.
    """
    if not records:
        return SplitResult(assignments={}, target_assignments={}, report={"status": "empty"})

    # Group by kepid
    by_kepid: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        kepid = r.get("kepid")
        if kepid is None:
            raise SplitError(f"sample missing kepid: {r.get('sample_id')}")
        by_kepid.setdefault(int(kepid), []).append(r)

    rng = np.random.default_rng(cfg.split_seed)
    target_assignments: dict[int, str] = {}
    excluded_targets: dict[int, str] = {}
    eligible_targets: dict[int, int] = {}  # kepid -> label

    for kepid, recs in by_kepid.items():
        eligible_recs = [r for r in recs if r.get("label_eligible") and r.get("label") in (0, 1)]
        label, status = _target_label(eligible_recs)
        if status == "mixed":
            if cfg.exclude_mixed_label_kepids:
                excluded_targets[kepid] = "mixed_label_kepid"
                target_assignments[kepid] = "excluded"
                continue
            excluded_targets[kepid] = "mixed_label_kepid_unresolved"
            target_assignments[kepid] = "excluded"
            continue
        if status == "unlabeled" or label is None:
            # Unlabeled/ambiguous/unmatched candidates preserved but not in supervised split
            target_assignments[kepid] = "excluded"
            excluded_targets[kepid] = "no_eligible_supervised_label"
            continue
        eligible_targets[kepid] = int(label)

    # Split eligible targets by class
    class_groups: dict[int, list[int]] = {0: [], 1: []}
    for kepid, label in eligible_targets.items():
        class_groups[label].append(kepid)

    for lab in [0, 1]:
        ids = class_groups[lab]
        ids = sorted(ids)
        perm = rng.permutation(len(ids))
        class_groups[lab] = [ids[i] for i in perm]

    n_pos = len(class_groups[1])
    n_neg = len(class_groups[0])
    n_total = n_pos + n_neg

    if n_total == 0:
        report = {
            "status": "insufficient_supervised_targets",
            "n_targets_total": len(by_kepid),
            "n_targets_eligible": 0,
            "n_pos_targets": 0,
            "n_neg_targets": 0,
            "excluded_targets": {str(k): v for k, v in excluded_targets.items()},
        }
        assignments = {r["sample_id"]: "excluded" for r in records}
        for kepid in by_kepid:
            target_assignments.setdefault(kepid, "excluded")
        return SplitResult(
            assignments=assignments,
            target_assignments=target_assignments,
            report=report,
        )

    # Check split feasibility: need enough targets per class for reliable train/val/test.
    small = n_pos < 3 or n_neg < 3
    if small and not cfg.allow_small_dataset:
        report = {
            "status": "insufficient_targets_for_reliable_split",
            "n_targets_total": len(by_kepid),
            "n_targets_eligible": n_total,
            "n_pos_targets": n_pos,
            "n_neg_targets": n_neg,
            "excluded_targets": {str(k): v for k, v in excluded_targets.items()},
            "message": (
                "Not enough independent targets per class for reliable train/val/test split."
            ),
        }
        assignments = {r["sample_id"]: "excluded" for r in records}
        return SplitResult(
            assignments=assignments,
            target_assignments=target_assignments,
            report=report,
        )

    # Allocate per class
    for _lab, ids in class_groups.items():
        n = len(ids)
        if n == 0:
            continue
        n_train = int(np.floor(n * cfg.train_frac))
        n_val = int(np.floor(n * cfg.val_frac))
        n_test = n - n_train - n_val
        # ensure non-empty splits when possible
        if n >= 3:
            if n_train < 1:
                n_train = 1
            if n_val < 1 and n - n_train >= 2:
                n_val = 1
            n_test = n - n_train - n_val
            if n_test < 1 and n - n_train - n_val < 1:
                # steal from train
                if n_train > 1:
                    n_train -= 1
                    n_test = 1
        split_ids = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)
        # if rounding produced mismatch, pad
        while len(split_ids) < n:
            split_ids.append("train")
        split_ids = split_ids[:n]
        for kepid, sp in zip(ids, split_ids, strict=True):
            target_assignments[kepid] = sp

    # Assign samples
    assignments: dict[str, str] = {}
    for kepid, recs in by_kepid.items():
        sp = target_assignments.get(kepid, "excluded")
        for r in recs:
            sid = r["sample_id"]
            if sp == "excluded":
                assignments[sid] = "excluded"
            else:
                # Only eligible labeled samples enter supervised splits; others excluded.
                if r.get("label_eligible") and r.get("label") in (0, 1):
                    assignments[sid] = sp
                else:
                    assignments[sid] = "excluded"

    # Build report
    def count_split(split_name: str) -> dict[str, int]:
        s_recs = [r for r in records if assignments.get(r["sample_id"]) == split_name]
        s_kepids = {int(r["kepid"]) for r in s_recs}
        pos_k = {int(r["kepid"]) for r in s_recs if r.get("label") == 1}
        neg_k = {int(r["kepid"]) for r in s_recs if r.get("label") == 0}
        return {
            "n_samples": len(s_recs),
            "n_targets": len(s_kepids),
            "n_pos_samples": sum(1 for r in s_recs if r.get("label") == 1),
            "n_neg_samples": sum(1 for r in s_recs if r.get("label") == 0),
            "n_pos_targets": len(pos_k),
            "n_neg_targets": len(neg_k),
        }

    report = {
        "status": "ok",
        "split_strategy": cfg.split_strategy,
        "seed": cfg.split_seed,
        "fractions": {"train": cfg.train_frac, "val": cfg.val_frac, "test": cfg.test_frac},
        "n_targets_total": len(by_kepid),
        "n_targets_eligible": n_total,
        "n_pos_targets": n_pos,
        "n_neg_targets": n_neg,
        "excluded_targets": {str(k): v for k, v in excluded_targets.items()},
        "splits": {
            "train": count_split("train"),
            "val": count_split("val"),
            "test": count_split("test"),
            "excluded": count_split("excluded"),
        },
    }
    return SplitResult(
        assignments=assignments,
        target_assignments=target_assignments,
        report=report,
    )