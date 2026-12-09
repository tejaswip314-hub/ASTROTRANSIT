"""Train ASTROTRANSIT 1D CNN on a verified supervised dataset.

This script does NOT build datasets, run BLS, preprocess FITS, or download data.
It consumes existing supervised dataset artifacts produced by the dataset builder.
Test-split evaluation belongs in scripts/evaluate_cnn.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _load_yaml_config(name_or_path: str) -> dict[str, Any]:
    from astrotransit.config import load_config, load_yaml

    if name_or_path.endswith((".yaml", ".yml")) or "/" in name_or_path or "\\" in name_or_path:
        return load_yaml(Path(name_or_path))
    return load_config(name_or_path)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable) + "\n", encoding="utf-8")


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=_jsonable).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _set_seeds(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def _compute_class_weight(y: np.ndarray, mode: str) -> dict[int, float] | None:
    if mode in {"none", "null", "", "None"}:
        return None
    if mode != "balanced":
        raise ValueError(f"Unsupported class_weight mode: {mode!r}")
    y = np.asarray(y).astype(int)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) == 0:
        raise ValueError("Cannot compute class weights for empty training set.")
    total = float(y.shape[0])
    n_classes = float(len(classes))
    weights = {}
    for cls, count in zip(classes.tolist(), counts.tolist(), strict=True):
        if count <= 0:
            raise ValueError(f"Invalid class count for class {cls}: {count}")
        weights[int(cls)] = total / (n_classes * float(count))
    return weights


def _runtime_details() -> dict[str, Any]:
    details: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
    }
    try:
        import tensorflow as tf

        details["tensorflow_version"] = tf.__version__
        devices = []
        for d in tf.config.list_physical_devices():
            devices.append({"type": d.device_type, "name": d.name})
        details["tensorflow_devices"] = devices
    except Exception as exc:
        details["tensorflow_version"] = None
        details["tensorflow_devices_error"] = str(exc)
    return details


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", required=True, help="Path to supervised dataset directory")
    p.add_argument("--dataset-config", default="dataset", help="Dataset config name or YAML path")
    p.add_argument("--model-config", default="model", help="Model config name or YAML path")
    p.add_argument(
        "--training-config", default="training", help="Training config name or YAML path"
    )
    p.add_argument(
        "--checksum-manifest",
        default=None,
        help=(
            "Optional external SHA-256 manifest (for example a sidecar under "
            "reports/). Entries are resolved relative to --dataset-dir. "
            "Default: <dataset-dir>/checksums.sha256."
        ),
    )
    p.add_argument("--out-dir", required=True, help="Output directory for model/artifacts")
    p.add_argument("--representation", choices=["flux_only", "flux_plus_coverage"], default=None)
    p.add_argument("--n-bins", type=int, choices=[128, 256, 512], default=None)
    p.add_argument(
        "--allow-legacy-object-sample-ids",
        action="store_true",
        help=(
            "Explicitly allow loading legacy NPZ shards whose sample_ids are object arrays "
            "requiring pickle. UNSAFE for untrusted datasets; disabled by default."
        ),
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        # Do not overwrite existing runs/artifacts.
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    training_cfg = _load_yaml_config(args.training_config)
    model_cfg = _load_yaml_config(args.model_config)

    seed = int(training_cfg.get("seed", 42))
    _set_seeds(seed)

    # Preflight: verify checksums before loading dataset.
    from astrotransit.dataset.storage import sha256_file, verify_checksums

    checksum_report = verify_checksums(
        dataset_dir, checksum_manifest=args.checksum_manifest
    )
    _write_json(out_dir / "checksum_verification.json", checksum_report)

    # Load supervised data through existing dataset loader.
    from astrotransit.models.dataset_loader import load_supervised_dataset

    ds = load_supervised_dataset(
        dataset_dir,
        dataset_config=args.dataset_config,
        expected_representation=args.representation,
        expected_n_bins=args.n_bins,
        allow_legacy_object_sample_ids=bool(args.allow_legacy_object_sample_ids),
    )

    from astrotransit.models.cnn import build_cnn_model

    learning_rate = float(training_cfg.get("learning_rate", 0.001))
    optimizer_name = str(training_cfg.get("optimizer", "adam"))
    loss = str(training_cfg.get("loss", "binary_crossentropy"))
    model = build_cnn_model(
        n_bins=ds.n_bins,
        n_channels=ds.n_channels,
        model_config=model_cfg,
        learning_rate=learning_rate,
        optimizer_name=optimizer_name,
        loss=loss,
    )

    class_weight = _compute_class_weight(
        ds.train.y, str(training_cfg.get("class_weight", "balanced"))
    )
    batch_size = int(training_cfg.get("batch_size", 64))
    epochs = int(training_cfg.get("epochs", 50))

    es_cfg = training_cfg.get("early_stopping", {}) or {}
    rlrop_cfg = training_cfg.get("reduce_lr", {}) or {}

    import tensorflow as tf

    callbacks = []
    callbacks.append(
        tf.keras.callbacks.EarlyStopping(
            monitor=str(es_cfg.get("monitor", "val_loss")),
            patience=int(es_cfg.get("patience", 8)),
            restore_best_weights=bool(es_cfg.get("restore_best_weights", True)),
        )
    )
    if rlrop_cfg:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=str(rlrop_cfg.get("monitor", "val_loss")),
                factor=float(rlrop_cfg.get("factor", 0.5)),
                patience=int(rlrop_cfg.get("patience", 4)),
            )
        )
    checkpoint_path = out_dir / "best_model.keras"
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=str(es_cfg.get("monitor", "val_loss")),
            save_best_only=True,
            save_weights_only=False,
        )
    )
    callbacks.append(tf.keras.callbacks.CSVLogger(str(out_dir / "training_history.csv")))

    # Train/validation only. Test split is never used for fit/callbacks/selection/weights.
    model.fit(
        ds.train.X,
        ds.train.y,
        validation_data=(ds.val.X, ds.val.y),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=2,
        shuffle=True,
    )

    model.save(out_dir / "final_model.keras")

    # Persist training config and resolved configs for reproducibility.
    resolved = {
        "dataset_config": {"name_or_path": args.dataset_config},
        "model_config": model_cfg,
        "training_config": training_cfg,
        "resolved_dataset": {
            "dataset_dir": str(dataset_dir),
            "dataset_id": ds.dataset_id,
            "representation": ds.representation,
            "n_bins": ds.n_bins,
            "n_channels": ds.n_channels,
            "split_sizes": {k: int(len(v.y)) for k, v in ds.splits.items()},
        },
    }
    _write_json(out_dir / "resolved_config.json", resolved)

    # Model metadata (for independent evaluation / registry).
    best_sha = sha256_file(checkpoint_path) if checkpoint_path.exists() else None
    final_sha = sha256_file(out_dir / "final_model.keras")
    metadata = {
        "schema_version": "astrotransit.model_metadata.v1",
        "created_utc": _utc_now(),
        "scientific_status": "UNVALIDATED_NOT_FOR_SCIENTIFIC_CONFIRMATION",
        "framework": {
            "name": "tensorflow.keras",
            "tensorflow_version": _runtime_details().get("tensorflow_version"),
        },
        "architecture": {
            "name": model_cfg.get("name", "astrotransit"),
            "type": "1d_cnn_binary_classifier",
            "config": model_cfg,
        },
        "input_contract": {
            "n_bins": ds.n_bins,
            "n_channels": ds.n_channels,
            "representation": ds.representation,
            "channel_meanings": (
                ["flux"]
                if ds.n_channels == 1
                else ["flux", "coverage_fraction"]
            ),
            "shape": [ds.n_bins, ds.n_channels],
        },
        "output_contract": {
            "units": 1,
            "activation": "sigmoid",
            "label_mapping": {"0": "false_positive_like", "1": "candidate_like"},
            "threshold_default": float(training_cfg.get("threshold", 0.5)),
            "threshold_note": "Threshold is UNVALIDATED; do not tune on test labels.",
        },
        "dataset_provenance": {
            "dataset_dir": str(dataset_dir),
            "dataset_id": ds.dataset_id,
            "checksums_manifest": checksum_report["manifest"],
            "checksum_verification": checksum_report,
            "split_info": {k: int(len(v.y)) for k, v in ds.splits.items()},
        },
        "training": {
            "training_config": training_cfg,
            "training_config_hash": _sha256_obj(training_cfg),
            "model_config_hash": _sha256_obj(model_cfg),
            "seed": seed,
            "class_weight": class_weight,
            "optimizer": optimizer_name,
            "learning_rate": learning_rate,
            "loss": loss,
            "batch_size": batch_size,
            "epochs_configured": epochs,
        },
        "artifacts": {
            "best_model": "best_model.keras",
            "final_model": "final_model.keras",
            "best_model_sha256": best_sha,
            "final_model_sha256": final_sha,
            "training_summary": "training_summary.json",
            "resolved_config": "resolved_config.json",
        },
        "runtime": _runtime_details(),
        "notes": [
            "UNVALIDATED_NOT_FOR_SCIENTIFIC_CONFIRMATION.",
            "Evaluate on held-out test split only via scripts/evaluate_cnn.py.",
            "Do not use test labels for threshold tuning or model selection.",
        ],
    }
    _write_json(out_dir / "model_metadata.json", metadata)

    summary = {
        "created_utc": _utc_now(),
        "dataset_dir": str(dataset_dir),
        "dataset_id": ds.dataset_id,
        "representation": ds.representation,
        "n_bins": ds.n_bins,
        "n_channels": ds.n_channels,
        "training_config": training_cfg,
        "model_config": model_cfg,
        "class_weight": class_weight,
        "seed": seed,
        "checksums_verified": checksum_report,
        "split_info": {k: int(len(v.y)) for k, v in ds.splits.items()},
        "runtime": _runtime_details(),
        "artifacts": {
            "best_model": str(checkpoint_path),
            "best_model_sha256": best_sha,
            "final_model": str(out_dir / "final_model.keras"),
            "final_model_sha256": final_sha,
            "history_csv": str(out_dir / "training_history.csv"),
            "model_metadata": str(out_dir / "model_metadata.json"),
            "resolved_config": str(out_dir / "resolved_config.json"),
        },
        "notes": [
            "Test split was not used for training, callbacks, class weights, or model selection.",
            "Run scripts/evaluate_cnn.py for independent held-out evaluation.",
            "Model/training outputs are UNVALIDATED until controlled evaluation is completed.",
            "No scientific confirmation claim is made.",
        ],
    }
    _write_json(out_dir / "training_summary.json", summary)
    print(json.dumps(summary, indent=2, default=_jsonable))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
