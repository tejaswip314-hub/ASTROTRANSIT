from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from astrotransit.dataset.storage import sha256_file, write_checksums


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _make_dataset(root: Path) -> Path:
    splits = {"train": 4, "val": 4, "test": 4}
    n_bins = 128
    n_channels = 1
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir(exist_ok=True)
    rows = []
    rng = np.random.default_rng(0)
    manifest_splits = {}
    for split, n in splits.items():
        X = rng.normal(size=(n, n_bins, n_channels)).astype(np.float32)
        y = np.array([0, 1, 0, 1], dtype=np.int64)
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
            "n_pos_samples": 2,
            "n_neg_samples": 2,
            "n_pos_targets": 2,
            "n_neg_targets": 2,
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
                    "representation": "flux_only",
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
            "n_pos_targets": 6,
            "n_neg_targets": 6,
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
                    "representation": "flux_only",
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


def _make_model(model_dir: Path) -> Path:
    import tensorflow as tf

    model_dir.mkdir(parents=True, exist_ok=True)
    inp = tf.keras.Input(shape=(128, 1))
    x = tf.keras.layers.GlobalAveragePooling1D()(inp)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model_path = model_dir / "best_model.keras"
    model.save(model_path)
    meta = {
        "scientific_status": "UNVALIDATED_NOT_FOR_SCIENTIFIC_CONFIRMATION",
        "input_contract": {"n_bins": 128, "n_channels": 1, "representation": "flux_only"},
        "output_contract": {
            "threshold_default": 0.5,
            "label_mapping": {"0": "false_positive_like", "1": "candidate_like"},
        },
        "artifacts": {
            "best_model": "best_model.keras",
            "best_model_sha256": sha256_file(model_path),
        },
    }
    _write_json(model_dir / "model_metadata.json", meta)
    return model_dir


def test_evaluate_script_smoke(tmp_path: Path):
    ds = _make_dataset(tmp_path / "ds")
    model_dir = _make_model(tmp_path / "model")
    model_sha_before = sha256_file(model_dir / "best_model.keras")
    out = tmp_path / "eval"
    cmd = [
        sys.executable,
        "scripts/evaluate_cnn.py",
        "--model-dir",
        str(model_dir),
        "--dataset-dir",
        str(ds),
        "--out-dir",
        str(out),
        "--split",
        "test",
        "--representation",
        "flux_only",
        "--n-bins",
        "128",
        "--allow-legacy-object-sample-ids",
    ]
    proc = subprocess.run(
        cmd, cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert (out / "evaluation_metrics.json").exists()
    assert (out / "per_sample_predictions.csv").exists()
    assert (out / "kepid_level_metrics.json").exists()
    assert (out / "confusion_matrix.json").exists()
    assert (out / "evaluation_metadata.json").exists()
    preds = pd.read_csv(out / "per_sample_predictions.csv")
    assert list(preds.columns) == ["sample_id", "kepid", "split", "y_true", "y_prob", "y_pred"]
    assert len(preds) == 4
    meta = json.loads((out / "evaluation_metadata.json").read_text(encoding="utf-8"))
    assert meta["evaluated_split"] == "test"
    assert "UNVALIDATED" in meta["notes"][0]
    assert sha256_file(model_dir / "best_model.keras") == model_sha_before


def test_evaluate_rejects_model_checksum_mismatch(tmp_path: Path):
    ds = _make_dataset(tmp_path / "ds")
    model_dir = _make_model(tmp_path / "model")
    # tamper metadata checksum
    meta = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    meta["artifacts"]["best_model_sha256"] = "0" * 64
    (model_dir / "model_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    cmd = [
        sys.executable,
        "scripts/evaluate_cnn.py",
        "--model-dir",
        str(model_dir),
        "--dataset-dir",
        str(ds),
        "--out-dir",
        str(tmp_path / "eval"),
        "--representation",
        "flux_only",
        "--n-bins",
        "128",
        "--allow-legacy-object-sample-ids",
    ]
    proc = subprocess.run(
        cmd, cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True
    )
    assert proc.returncode != 0
    assert "checksum mismatch" in (proc.stdout + proc.stderr).lower()


def test_evaluate_rejects_threshold_from_test_report(tmp_path: Path):
    ds = _make_dataset(tmp_path / "ds")
    model_dir = _make_model(tmp_path / "model")
    bad_report = tmp_path / "test_report.json"
    _write_json(bad_report, {"evaluated_split": "test", "threshold": 0.4})
    cmd = [
        sys.executable,
        "scripts/evaluate_cnn.py",
        "--model-dir",
        str(model_dir),
        "--dataset-dir",
        str(ds),
        "--out-dir",
        str(tmp_path / "eval"),
        "--threshold-from-validation-report",
        str(bad_report),
        "--representation",
        "flux_only",
        "--n-bins",
        "128",
        "--allow-legacy-object-sample-ids",
    ]
    proc = subprocess.run(
        cmd, cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True
    )
    assert proc.returncode != 0
    msg = (proc.stdout + proc.stderr).lower()
    assert "forbidden" in msg or "validation" in msg



def test_validation_report_threshold_requires_provenance_binding(tmp_path: Path):
    ds = _make_dataset(tmp_path / "ds")
    model_dir = _make_model(tmp_path / "model")
    model_meta = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    manifest_sha = sha256_file(ds / "checksums.sha256")
    base = {
        "evaluated_split": "val",
        "threshold": 0.5,
        "threshold_selection_method": "fixed_validation_threshold",
        "model_sha256": model_meta["artifacts"]["best_model_sha256"],
        "dataset_id": "ds-synth",
        "dataset_checksum_manifest_sha256": manifest_sha,
        "input_contract_verified": {"n_bins": 128, "n_channels": 1, "representation": "flux_only"},
        "label_mapping": {"0": "false_positive_like", "1": "candidate_like"},
    }

    def run(report: dict, out_name: str) -> subprocess.CompletedProcess:
        rp = tmp_path / f"{out_name}.json"
        _write_json(rp, report)
        cmd = [
            sys.executable,
            "scripts/evaluate_cnn.py",
            "--model-dir",
            str(model_dir),
            "--dataset-dir",
            str(ds),
            "--out-dir",
            str(tmp_path / out_name),
            "--threshold-from-validation-report",
            str(rp),
            "--representation",
            "flux_only",
            "--n-bins",
            "128",
            "--allow-legacy-object-sample-ids",
        ]
        return subprocess.run(
            cmd,
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )

    ok = run(base, "ok")
    assert ok.returncode == 0, ok.stdout + ok.stderr

    bad_model = dict(base)
    bad_model["model_sha256"] = "0" * 64
    r = run(bad_model, "bad_model")
    assert r.returncode != 0
    assert "model_sha256" in (r.stdout + r.stderr).lower()

    bad_ds = dict(base)
    bad_ds["dataset_id"] = "other"
    r = run(bad_ds, "bad_ds")
    assert r.returncode != 0
    assert "dataset_id" in (r.stdout + r.stderr).lower()

    bad_manifest = dict(base)
    bad_manifest["dataset_checksum_manifest_sha256"] = "f" * 64
    r = run(bad_manifest, "bad_manifest")
    assert r.returncode != 0
    assert "manifest" in (r.stdout + r.stderr).lower()

    bad_contract = dict(base)
    bad_contract["input_contract_verified"] = {
        "n_bins": 256,
        "n_channels": 1,
        "representation": "flux_only",
    }
    r = run(bad_contract, "bad_contract")
    assert r.returncode != 0
    assert "input contract" in (r.stdout + r.stderr).lower()

    bad_label = dict(base)
    bad_label["label_mapping"] = {"0": "no", "1": "yes"}
    r = run(bad_label, "bad_label")
    assert r.returncode != 0
    assert "label mapping" in (r.stdout + r.stderr).lower()

    bad_method = dict(base)
    del bad_method["threshold_selection_method"]
    r = run(bad_method, "bad_method")
    assert r.returncode != 0
    assert "threshold_selection_method" in (r.stdout + r.stderr).lower()
