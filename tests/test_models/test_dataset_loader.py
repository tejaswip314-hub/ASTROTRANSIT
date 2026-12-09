from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from astrotransit.models.dataset_loader import (
    DatasetLoaderError,
    load_supervised_dataset,
)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _make_dataset(
    root: Path,
    *,
    representation: str = "flux_only",
    n_bins: int = 128,
    splits: dict[str, int] | None = None,
    start_kepid: int = 100,
) -> Path:
    if splits is None:
        splits = {"train": 4, "val": 2, "test": 2}
    n_channels = 1 if representation == "flux_only" else 2
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir(exist_ok=True)

    rows = []
    rng = np.random.default_rng(42)
    manifest_splits = {}
    for split, n in splits.items():
        X = rng.normal(size=(n, n_bins, n_channels)).astype(np.float32)
        y = np.array([i % 2 for i in range(n)], dtype=np.int64)
        ids = np.array([f"s-{split}-{i}" for i in range(n)], dtype=object)
        cov = np.ones((n, n_bins), dtype=np.float32)
        np.savez(
            root / "shards" / f"{split}_000000_{n:06d}.npz",
            X=X,
            y=y,
            sample_ids=ids,
            coverage_mask=cov,
        )
        manifest_splits[split] = {
            "n_samples": n,
            "n_targets": n,
            "n_pos_samples": int((y == 1).sum()),
            "n_neg_samples": int((y == 0).sum()),
            "n_pos_targets": int((y == 1).sum()),
            "n_neg_targets": int((y == 0).sum()),
        }
        for i in range(n):
            kepid = start_kepid + (0 if split == "train" else 1000 if split == "val" else 2000) + i
            rows.append(
                {
                    "sample_id": f"s-{split}-{i}",
                    "candidate_id": f"c-{split}-{i}",
                    "kepid": kepid,
                    "split": split,
                    "included_in_supervised_arrays": True,
                    "label": int(y[i]),
                    "representation": representation,
                    "n_bins": n_bins,
                    "extraction_status": "ok",
                }
            )

    pd.DataFrame(rows).to_csv(root / "supervised_samples_metadata.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "samples_metadata.csv", index=False)
    split_manifest = {
        "status": "ok",
        "split_strategy": "kepid_grouped_stratified",
        "seed": 42,
        "fractions": {"train": 0.7, "val": 0.15, "test": 0.15},
        "n_targets_total": len(rows),
        "n_targets_eligible": len(rows),
        "n_pos_targets": sum(1 for r in rows if r["label"] == 1),
        "n_neg_targets": sum(1 for r in rows if r["label"] == 0),
        "excluded_targets": {},
        "splits": {
            **manifest_splits,
            "excluded": {
                "n_samples": 0,
                "n_targets": 0,
                "n_pos_samples": 0,
                "n_neg_samples": 0,
                "n_pos_targets": 0,
                "n_neg_targets": 0,
            },
        },
    }
    _write_json(root / "split_manifest.json", split_manifest)
    _write_json(
        root / "audit_report.json",
        {
            "dataset_id": "ds-test",
            "config": {
                "dataset": {
                    "dataset_version": "v0.1.0",
                    "random_seed": 42,
                    "representation": representation,
                    "supported_representations": ["flux_only", "flux_plus_coverage"],
                    "n_bins": n_bins,
                    "supported_n_bins": [128, 256, 512],
                    "phase_window_k_duration": 3.0,
                    "min_half_phase": 0.05,
                    "max_half_phase": 0.25,
                    "transit_center_phase": 0.0,
                    "bin_aggregation": "median",
                    "empty_bin_fill": "nan",
                    "coverage_channel": "fraction",
                    "min_observations": 100,
                    "min_observed_transits": 2,
                    "min_in_transit_points": 10,
                    "min_occupied_bins": 32,
                    "max_empty_bin_fraction": 0.75,
                    "min_in_transit_bins": 4,
                    "require_complete_match_evidence": True,
                    "require_epoch_match": True,
                    "require_period_match": True,
                    "reject_duration_contradiction": True,
                    "ambiguous_outcomes_excluded": True,
                    "exclude_mixed_label_kepids": True,
                    "retain_distinct_candidates": True,
                    "split_seed": 42,
                    "split_strategy": "kepid_grouped_stratified",
                    "train_frac": 0.7,
                    "val_frac": 0.15,
                    "test_frac": 0.15,
                    "min_targets_per_class_per_split": 1,
                    "allow_small_dataset": False,
                    "storage_format": "npz_shards",
                    "shard_size": 1024,
                    "compression": "npz_compressed",
                    "write_checksums": True,
                    "config_hash_fields": ["dataset", "preprocessing", "search", "matching"],
                }
            },
        },
    )
    return root


def test_load_valid_flux_only_dataset(tmp_path: Path):
    ds = load_supervised_dataset(
        _make_dataset(tmp_path / "ds", representation="flux_only", n_bins=128),
        allow_legacy_object_sample_ids=True,
    )
    assert ds.representation == "flux_only"
    assert ds.n_bins == 128
    assert ds.n_channels == 1
    assert ds.train.X.shape == (4, 128, 1)
    assert ds.val.y.shape == (2,)
    assert set(np.unique(ds.train.y)).issubset({0, 1})


def test_load_valid_flux_plus_coverage_dataset(tmp_path: Path):
    ds = load_supervised_dataset(
        _make_dataset(tmp_path / "ds", representation="flux_plus_coverage", n_bins=256),
        allow_legacy_object_sample_ids=True,
    )
    assert ds.n_channels == 2
    assert ds.train.X.shape == (4, 256, 2)
    assert ds.train.coverage_mask.shape == (4, 256)


def test_invalid_tensor_shape_raises(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    shard = root / "shards" / "train_000000_000004.npz"
    with np.load(shard, allow_pickle=True) as z:
        bad = {k: z[k] for k in z.files}
    bad["X"] = bad["X"].reshape(4, 128)  # missing channel dim
    np.savez(shard, **bad)
    with pytest.raises(DatasetLoaderError, match="X must be 3D"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_invalid_channel_count_raises(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds", representation="flux_only", n_bins=128)
    shard = root / "shards" / "train_000000_000004.npz"
    with np.load(shard, allow_pickle=True) as z:
        bad = {k: z[k] for k in z.files}
    bad["X"] = np.zeros((4, 128, 2), dtype=np.float32)
    np.savez(shard, **bad)
    with pytest.raises(DatasetLoaderError, match="channels"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_non_finite_x_raises(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    shard = root / "shards" / "train_000000_000004.npz"
    with np.load(shard, allow_pickle=True) as z:
        bad = {k: z[k] for k in z.files}
    x = bad["X"].copy()
    x[0, 0, 0] = np.nan
    bad["X"] = x
    np.savez(shard, **bad)
    with pytest.raises(DatasetLoaderError, match="non-finite"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_invalid_labels_raise(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    shard = root / "shards" / "train_000000_000004.npz"
    with np.load(shard, allow_pickle=True) as z:
        bad = {k: z[k] for k in z.files}
    y = bad["y"].copy()
    y[0] = 2
    bad["y"] = y
    np.savez(shard, **bad)
    with pytest.raises(DatasetLoaderError, match="label mismatch|labels must be subset"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_sample_id_mismatch_raises(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    meta = pd.read_csv(root / "supervised_samples_metadata.csv")
    meta.loc[0, "sample_id"] = "wrong-id"
    meta.to_csv(root / "supervised_samples_metadata.csv", index=False)
    with pytest.raises(
        DatasetLoaderError,
        match="sample_id mismatch|sample count mismatch|Supervised metadata",
    ):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_split_mismatch_kepid_leakage_raises(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    meta = pd.read_csv(root / "supervised_samples_metadata.csv")
    # force same kepid in train and val
    val_kepid = int(meta.loc[meta["split"] == "val", "kepid"].iloc[0])
    meta.loc[meta["split"] == "train", "kepid"] = val_kepid
    meta.to_csv(root / "supervised_samples_metadata.csv", index=False)
    with pytest.raises(DatasetLoaderError, match="leakage"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_missing_supervised_metadata_raises(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    (root / "supervised_samples_metadata.csv").unlink()
    with pytest.raises(DatasetLoaderError, match="Missing required dataset file"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_forbidden_feature_leakage_not_loaded(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    meta = pd.read_csv(root / "supervised_samples_metadata.csv")
    meta["koi_period"] = 10.0
    meta["koi_pdisposition"] = "CANDIDATE"
    meta.to_csv(root / "supervised_samples_metadata.csv", index=False)
    ds = load_supervised_dataset(root, allow_legacy_object_sample_ids=True)
    # loader returns only X/y/sample_ids/coverage_mask; no metadata feature matrix
    assert not hasattr(ds.train, "features")
    assert ds.train.X.shape[-1] == 1
    assert "koi_period" not in ds.train.__dict__


def test_corrupted_npz_raises(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    shard = root / "shards" / "train_000000_000004.npz"
    shard.write_bytes(b"not a zip")
    with pytest.raises(
        DatasetLoaderError,
        match="Failed to read NPZ shard|invalid|corrupt|BadZipFile",
    ):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_no_silent_sample_dropping_on_extra_metadata_row(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    meta = pd.read_csv(root / "supervised_samples_metadata.csv")
    extra = meta.iloc[0].copy()
    extra["sample_id"] = "s-train-extra"
    extra["kepid"] = 999999
    meta = pd.concat([meta, pd.DataFrame([extra])], ignore_index=True)
    meta.to_csv(root / "supervised_samples_metadata.csv", index=False)
    with pytest.raises(DatasetLoaderError, match="sample count|does not match|mismatch"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_unknown_split_rejected(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    meta = pd.read_csv(root / "supervised_samples_metadata.csv")
    meta.loc[0, "split"] = "holdout"
    meta.to_csv(root / "supervised_samples_metadata.csv", index=False)
    with pytest.raises(DatasetLoaderError, match="Invalid or unsupported split"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)


def test_not_included_row_in_supervised_metadata_rejected(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    meta = pd.read_csv(root / "supervised_samples_metadata.csv")
    meta.loc[0, "included_in_supervised_arrays"] = False
    meta.to_csv(root / "supervised_samples_metadata.csv", index=False)
    with pytest.raises(DatasetLoaderError, match="included_in_supervised_arrays"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)

def test_legacy_object_sample_ids_require_explicit_opt_in(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    with pytest.raises(DatasetLoaderError, match="allow_legacy_object_sample_ids|pickle"):
        load_supervised_dataset(root)

def test_legacy_loader_rejects_object_arrays_for_numeric_fields(tmp_path: Path):
    root = _make_dataset(tmp_path / "ds")
    shard = root / "shards" / "train_000000_000004.npz"
    with np.load(shard, allow_pickle=True) as z:
        bad = {k: z[k] for k in z.files}
    bad["X"] = bad["X"].astype(object)
    np.savez(shard, **bad)
    with pytest.raises(DatasetLoaderError, match="only sample_ids may use object dtype|numeric"):
        load_supervised_dataset(root, allow_legacy_object_sample_ids=True)
