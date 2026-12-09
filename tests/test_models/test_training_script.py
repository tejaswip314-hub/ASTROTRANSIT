from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from astrotransit.dataset.storage import select_checksum_files, write_checksums


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _make_dataset(root: Path) -> Path:
    # synthetic, tiny, no real data
    splits = {"train": 8, "val": 4, "test": 4}
    n_bins = 128
    n_channels = 2
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir(exist_ok=True)
    rows = []
    rng = np.random.default_rng(0)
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
            kepid = ({"train": 100, "val": 200, "test": 300}[split]) + i
            rows.append(
                {
                    "sample_id": f"s-{split}-{i}",
                    "candidate_id": f"c-{split}-{i}",
                    "kepid": kepid,
                    "split": split,
                    "included_in_supervised_arrays": True,
                    "label": int(y[i]),
                    "representation": "flux_plus_coverage",
                    "n_bins": n_bins,
                    "extraction_status": "ok",
                }
            )
    pd.DataFrame(rows).to_csv(root / "supervised_samples_metadata.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "samples_metadata.csv", index=False)
    _write_json(
        root / "split_manifest.json",
        {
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
        },
    )
    _write_json(
        root / "audit_report.json",
        {
            "dataset_id": "ds-synth",
            "config": {
                "dataset": {
                    "dataset_version": "v0.1.0",
                    "random_seed": 42,
                    "representation": "flux_plus_coverage",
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
    generated = [p for p in root.rglob("*") if p.is_file()]
    write_checksums(root, generated)
    return root


def test_train_script_smoke_synthetic(tmp_path: Path):
    # Synthetic dataset only. No real ASTROTRANSIT dataset.
    ds_dir = _make_dataset(tmp_path / "ds")
    out_dir = tmp_path / "run"
    model_cfg = tmp_path / "model.yaml"
    model_cfg.write_text(
        """name: test
input_channels: 1
conv_blocks:
  - {filters: 4, kernel: 3, pool: 2}
  - {filters: 8, kernel: 3, pool: null}
head: {units: 8, dropout: 0.0}
output: {units: 1, activation: sigmoid}
""",
        encoding="utf-8",
    )
    training_cfg = tmp_path / "training.yaml"
    training_cfg.write_text(
        """seed: 42
optimizer: adam
learning_rate: 0.001
loss: binary_crossentropy
batch_size: 4
epochs: 1
early_stopping: {monitor: val_loss, patience: 1, restore_best_weights: true}
reduce_lr: {factor: 0.5, patience: 1, monitor: val_loss}
class_weight: balanced
threshold: 0.5
""",
        encoding="utf-8",
    )

    cmd = [
        sys.executable,
        "scripts/train_cnn.py",
        "--dataset-dir",
        str(ds_dir),
        "--dataset-config",
        "dataset",
        "--model-config",
        str(model_cfg),
        "--training-config",
        str(training_cfg),
        "--out-dir",
        str(out_dir),
        "--representation",
        "flux_plus_coverage",
        "--n-bins",
        "128",
        "--allow-legacy-object-sample-ids",
    ]
    proc = subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert (out_dir / "checksum_verification.json").exists()
    assert (out_dir / "training_summary.json").exists()
    assert (out_dir / "training_history.csv").exists()
    assert (out_dir / "model_metadata.json").exists()
    assert (out_dir / "resolved_config.json").exists()
    assert (out_dir / "best_model.keras").exists()
    assert (out_dir / "final_model.keras").exists()
    summary = json.loads((out_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["checksums_verified"]["ok"] is True
    assert "evaluation" not in summary  # test evaluation belongs to evaluate_cnn.py
    meta = json.loads((out_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["scientific_status"] == "UNVALIDATED_NOT_FOR_SCIENTIFIC_CONFIRMATION"
    assert meta["artifacts"]["best_model_sha256"]


def test_train_script_rejects_bad_checksum(tmp_path: Path):
    ds_dir = _make_dataset(tmp_path / "ds")
    # tamper after checksum generation
    (ds_dir / "split_manifest.json").write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "run"
    cmd = [
        sys.executable,
        "scripts/train_cnn.py",
        "--dataset-dir",
        str(ds_dir),
        "--dataset-config",
        "dataset",
        "--model-config",
        "model",
        "--training-config",
        "training",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Checksum verification failed" in (proc.stdout + proc.stderr)


def test_train_script_uses_external_checksum_manifest(tmp_path: Path):
    ds_dir = _make_dataset(tmp_path / "ds")
    external = tmp_path / "reports" / "persistent.sha256"
    write_checksums(ds_dir, select_checksum_files(ds_dir), manifest_path=external)
    # Remove the internal manifest so only --checksum-manifest can satisfy preflight.
    (ds_dir / "checksums.sha256").unlink()

    out_dir = tmp_path / "run_external"
    cmd = [
        sys.executable,
        "scripts/train_cnn.py",
        "--dataset-dir",
        str(ds_dir),
        "--checksum-manifest",
        str(external),
        "--dataset-config",
        "dataset",
        "--model-config",
        "model",
        "--training-config",
        "training",
        "--out-dir",
        str(out_dir),
        "--representation",
        "flux_only",
        "--n-bins",
        "128",
    ]
    proc = subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    combined = proc.stdout + proc.stderr
    # Preflight succeeds, then the deliberate representation mismatch stops the run
    # before model construction/training.
    assert proc.returncode != 0
    assert "Checksum manifest not found" not in combined
    assert "Checksum verification failed" not in combined

    report = json.loads((out_dir / "checksum_verification.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["manifest"] == str(external)
    assert report["n_entries"] > 0


def test_train_script_default_preflight_requires_internal_manifest(tmp_path: Path):
    ds_dir = _make_dataset(tmp_path / "ds")
    (ds_dir / "checksums.sha256").unlink()

    out_dir = tmp_path / "run_default"
    cmd = [
        sys.executable,
        "scripts/train_cnn.py",
        "--dataset-dir",
        str(ds_dir),
        "--dataset-config",
        "dataset",
        "--model-config",
        "model",
        "--training-config",
        "training",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Checksum manifest not found" in (proc.stdout + proc.stderr)
