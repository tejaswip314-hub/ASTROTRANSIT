"""Independent evaluation for a trained ASTROTRANSIT CNN.

Evaluates a saved model on a verified dataset split (default: held-out test split).
Does NOT train, tune thresholds on test labels, preprocess, run BLS, or download data.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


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


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_threshold(
    args: argparse.Namespace,
    model_meta: dict[str, Any],
    *,
    context: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Resolve threshold without test-label tuning.

    Allowed:
    - explicit --threshold
    - model metadata default (recorded, UNVALIDATED)
    - --threshold-from-validation-report pointing to a validation evaluation artifact
      with provenance bound to the evaluated model/dataset/contract.

    Never selects/tunes thresholds on test labels.
    """
    if args.threshold is not None and args.threshold_from_validation_report is not None:
        raise ValueError("Provide only one of --threshold or --threshold-from-validation-report")

    if args.threshold is not None:
        t = float(args.threshold)
        source = {
            "type": "explicit_cli",
            "value": t,
            "threshold_selection_method": "explicit_cli_value",
            "note": "UNVALIDATED; must not be selected using test labels.",
        }
    elif args.threshold_from_validation_report is not None:
        report_path = Path(args.threshold_from_validation_report)
        report = _load_json(report_path)
        split = str(report.get("evaluated_split") or report.get("split") or "").lower()
        if split not in {"val", "validation"}:
            raise ValueError(
                "Validation-threshold source must be a validation report (evaluated_split=val). "
                f"Got evaluated_split={split!r}. Test-label threshold tuning is forbidden."
            )

        method = report.get("threshold_selection_method")
        if method is None:
            method = (report.get("threshold_source") or {}).get("threshold_selection_method")
        if not isinstance(method, str) or not method.strip():
            raise ValueError("Validation report missing explicit threshold_selection_method.")
        if "test" in method.lower():
            raise ValueError(
                "Validation report threshold_selection_method must not use test labels."
            )

        t = report.get("threshold")
        if t is None:
            metrics = report.get("metrics") or {}
            t = metrics.get("threshold")
        if t is None:
            raise ValueError("Validation report does not contain a threshold field.")
        t = float(t)

        model_sha = str(report.get("model_sha256") or "")
        if not model_sha:
            raise ValueError("Validation report missing model_sha256.")
        if model_sha.lower() != str(context["model_sha256"]).lower():
            raise ValueError("Validation report model_sha256 does not match evaluated model.")

        ds_id = report.get("dataset_id")
        if not ds_id:
            raise ValueError("Validation report missing dataset_id.")
        if str(ds_id) != str(context["dataset_id"]):
            raise ValueError("Validation report dataset_id does not match evaluated dataset.")

        report_manifest_sha = report.get("dataset_checksum_manifest_sha256")
        if not report_manifest_sha:
            dcv = report.get("dataset_checksums_verified") or {}
            report_manifest_sha = dcv.get("manifest_sha256")
        if not report_manifest_sha:
            raise ValueError("Validation report missing dataset checksum manifest SHA-256.")
        if str(report_manifest_sha).lower() != str(
            context["dataset_checksum_manifest_sha256"]
        ).lower():
            raise ValueError("Validation report dataset checksum manifest does not match dataset.")

        report_contract = report.get("input_contract_verified") or report.get("input_contract")
        if not isinstance(report_contract, dict):
            raise ValueError("Validation report missing input contract.")
        for key in ("n_bins", "n_channels", "representation"):
            if str(report_contract.get(key)) != str(context["input_contract"].get(key)):
                raise ValueError(f"Validation report input contract mismatch for {key}.")

        report_label_map = report.get("label_mapping")
        if report_label_map is None:
            report_label_map = ((report.get("output_contract") or {}).get("label_mapping"))
        if report_label_map is None:
            raise ValueError("Validation report missing label mapping.")
        if report_label_map != context["label_mapping"]:
            raise ValueError("Validation report label mapping does not match model metadata.")

        source = {
            "type": "validation_report",
            "path": str(report_path),
            "value": t,
            "threshold_selection_method": method,
            "bound_model_sha256": model_sha,
            "bound_dataset_id": str(ds_id),
            "bound_dataset_checksum_manifest_sha256": str(report_manifest_sha),
        }
    else:
        out = model_meta.get("output_contract") or {}
        t = float(out.get("threshold_default", 0.5))
        source = {
            "type": "model_metadata_default",
            "value": t,
            "threshold_selection_method": "model_metadata_default_threshold",
            "note": "UNVALIDATED",
        }

    if not (0.0 <= t <= 1.0):
        raise ValueError(f"Threshold must be in [0,1], got {t}")
    return t, source


def _load_split_metadata_kepids(dataset_dir: Path, split: str) -> dict[str, int]:
    """Load supervised metadata mapping for kepid by sample_id (provenance only)."""
    path = dataset_dir / "supervised_samples_metadata.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing supervised metadata: {path}")
    mapping: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if str(row.get("split", "")).strip() != split:
                continue
            included = str(row.get("included_in_supervised_arrays", "")).strip().lower()
            if included not in {"true", "1", "yes"}:
                continue
            sid = str(row.get("sample_id", "")).strip()
            if not sid:
                raise ValueError("supervised metadata row missing sample_id")
            if sid in mapping:
                raise ValueError(f"Duplicate sample_id in supervised metadata: {sid}")
            mapping[sid] = int(row["kepid"])
    return mapping


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-dir", required=True, help="Directory containing model and model_metadata.json"
    )
    p.add_argument(
        "--model-file",
        default=None,
        help="Model filename inside model-dir (default: metadata best_model/final_model)",
    )
    p.add_argument("--dataset-dir", required=True, help="Dataset directory")
    p.add_argument("--dataset-config", default="dataset")
    p.add_argument("--out-dir", required=True, help="Evaluation output directory")
    p.add_argument(
        "--split",
        default="test",
        choices=["test", "val", "train"],
        help="Split to evaluate (default: test)",
    )
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--threshold-from-validation-report", default=None)
    p.add_argument("--representation", choices=["flux_only", "flux_plus_coverage"], default=None)
    p.add_argument("--n-bins", type=int, choices=[128, 256, 512], default=None)
    p.add_argument("--allow-legacy-object-sample-ids", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = Path(args.model_dir)
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    from astrotransit.dataset.storage import sha256_file, verify_checksums
    from astrotransit.evaluation.metrics import aggregate_by_kepid, compute_binary_metrics
    from astrotransit.models.dataset_loader import load_supervised_dataset

    # Load model metadata and verify model checksum.
    metadata_path = model_dir / "model_metadata.json"
    model_meta = _load_json(metadata_path)

    model_name = args.model_file
    if not model_name:
        arts = model_meta.get("artifacts") or {}
        model_name = arts.get("best_model") or arts.get("final_model")
    if not model_name:
        raise ValueError("Model file not specified and not found in model metadata artifacts.")
    model_path = model_dir / str(model_name)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    expected_sha = None
    arts = model_meta.get("artifacts") or {}
    if str(model_name) == arts.get("best_model"):
        expected_sha = arts.get("best_model_sha256")
    elif str(model_name) == arts.get("final_model"):
        expected_sha = arts.get("final_model_sha256")
    if not expected_sha:
        # fall back by name
        if str(model_name).endswith("best_model.keras"):
            expected_sha = arts.get("best_model_sha256")
        elif str(model_name).endswith("final_model.keras"):
            expected_sha = arts.get("final_model_sha256")
    if not expected_sha:
        raise ValueError("Model metadata missing SHA-256 for selected model file.")
    actual_sha = sha256_file(model_path)
    if actual_sha.lower() != str(expected_sha).lower():
        raise ValueError(
            f"Model checksum mismatch for {model_path.name}: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    # Verify dataset checksums before loading.
    checksum_report = verify_checksums(dataset_dir)

    # Load dataset through strict loader.
    ds = load_supervised_dataset(
        dataset_dir,
        dataset_config=args.dataset_config,
        expected_representation=args.representation,
        expected_n_bins=args.n_bins,
        allow_legacy_object_sample_ids=bool(args.allow_legacy_object_sample_ids),
    )

    # Verify input contract compatibility.
    contract = model_meta.get("input_contract") or {}
    if int(contract.get("n_bins")) != int(ds.n_bins):
        raise ValueError(
            f"Input contract n_bins mismatch: model={contract.get('n_bins')} dataset={ds.n_bins}"
        )
    if int(contract.get("n_channels")) != int(ds.n_channels):
        raise ValueError(
            "Input contract n_channels mismatch: "
            f"model={contract.get('n_channels')} dataset={ds.n_channels}"
        )
    if str(contract.get("representation")) != str(ds.representation):
        raise ValueError(
            "Input contract representation mismatch: "
            f"model={contract.get('representation')} dataset={ds.representation}"
        )

    dataset_checksum_manifest_sha256 = sha256_file(dataset_dir / "checksums.sha256")
    checksum_report["manifest_sha256"] = dataset_checksum_manifest_sha256
    threshold, threshold_source = _resolve_threshold(
        args,
        model_meta,
        context={
            "model_sha256": actual_sha,
            "dataset_id": ds.dataset_id,
            "dataset_checksum_manifest_sha256": dataset_checksum_manifest_sha256,
            "input_contract": {
                "n_bins": int(ds.n_bins),
                "n_channels": int(ds.n_channels),
                "representation": str(ds.representation),
            },
            "label_mapping": ((model_meta.get("output_contract") or {}).get("label_mapping")),
        },
    )

    split_name = str(args.split)
    if split_name not in ds.splits:
        raise ValueError(f"Unknown split: {split_name}")
    split = ds.splits[split_name]

    # Load model and predict (no training / no weight updates).
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path)
    model.trainable = False
    for layer in model.layers:
        layer.trainable = False

    input_shape = tuple(model.input_shape[1:]) if isinstance(model.input_shape, tuple) else None
    if input_shape != (ds.n_bins, ds.n_channels):
        raise ValueError(
            f"Loaded model input shape {input_shape} incompatible with dataset "
            f"{(ds.n_bins, ds.n_channels)}"
        )

    probs = model.predict(split.X, batch_size=64, verbose=0).reshape(-1)
    y_true = split.y.astype(int).reshape(-1)
    sample_ids = [str(x) for x in split.sample_ids.tolist()]
    if len(probs) != len(y_true) or len(sample_ids) != len(y_true):
        raise ValueError("Prediction/sample/label count mismatch")

    # Per-sample predictions with provenance IDs.
    kepid_map = _load_split_metadata_kepids(dataset_dir, split_name)
    rows = []
    for sid, yt, yp in zip(sample_ids, y_true.tolist(), probs.tolist(), strict=True):
        if sid not in kepid_map:
            raise ValueError(
                f"Sample ID missing from supervised metadata for split {split_name}: {sid}"
            )
        rows.append(
            {
                "sample_id": sid,
                "kepid": int(kepid_map[sid]),
                "split": split_name,
                "y_true": int(yt),
                "y_prob": float(yp),
                "y_pred": int(float(yp) >= threshold),
            }
        )
    if set(kepid_map.keys()) != set(sample_ids):
        raise ValueError("Supervised metadata sample IDs do not match evaluated split sample IDs")

    metrics = compute_binary_metrics(y_true, probs, threshold=threshold)

    # KEPID-level evaluation (independent targets)
    kepid_rows = aggregate_by_kepid(rows, method="mean_probability")
    kepid_y = np.array([r["y_true"] for r in kepid_rows], dtype=int)
    kepid_p = np.array([r["y_prob"] for r in kepid_rows], dtype=float)
    kepid_metrics = compute_binary_metrics(kepid_y, kepid_p, threshold=threshold)
    kepid_metrics["n_independent_kepids"] = int(len(kepid_rows))
    kepid_metrics["aggregation_method"] = "mean_probability"
    kepid_metrics["note"] = (
        "Multiple candidates from one KEPID are aggregated; not independent targets."
    )

    # Save artifacts
    pred_path = out_dir / "per_sample_predictions.csv"
    with pred_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "kepid", "split", "y_true", "y_prob", "y_pred"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    confusion_path = out_dir / "confusion_matrix.json"
    metrics_path = out_dir / "evaluation_metrics.json"
    kepid_path = out_dir / "kepid_level_metrics.json"
    metadata_out_path = out_dir / "evaluation_metadata.json"

    _write_json(confusion_path, metrics["confusion_matrix"])
    metric_definitions = {
        "roc_auc": (
            "ROC-AUC via Mann-Whitney/Wilcoxon rank statistic; "
            "undefined for single-class sets."
        ),
        "average_precision": (
            "Average precision (AP) as step-wise precision-recall integral; "
            "undefined for single-class sets."
        ),
        "pr_auc_note": (
            "No separate trapezoidal PR-AUC is computed; "
            "pr_auc field reports average precision (AP)."
        ),
        "brier_score": (
            "Mean squared error between predicted probability and binary label."
        ),
        "single_class_policy": (
            "Undefined metrics are null with explicit reasons; no fabricated values."
        ),
    }
    _write_json(
        metrics_path,
        {
            "schema_version": "astrotransit.evaluation_metrics.v1",
            "evaluated_split": split_name,
            "threshold": threshold,
            "threshold_selection_method": threshold_source.get("threshold_selection_method"),
            "threshold_source": threshold_source,
            "metric_definitions": metric_definitions,
            "sample_level": metrics,
            "kepid_level": kepid_metrics,
        },
    )
    _write_json(
        kepid_path,
        {
            "split": split_name,
            "threshold": threshold,
            "aggregation_method": "mean_probability",
            "n_independent_kepids": len(kepid_rows),
            "metrics": kepid_metrics,
            "per_kepid": kepid_rows,
        },
    )
    _write_json(
        metadata_out_path,
        {
            "created_utc": _utc_now(),
            "schema_version": "astrotransit.evaluation_metadata.v1",
            "evaluated_split": split_name,
            "threshold": threshold,
            "threshold_selection_method": threshold_source.get("threshold_selection_method"),
            "threshold_source": threshold_source,
            "model_path": str(model_path),
            "model_sha256": actual_sha,
            "model_metadata_path": str(metadata_path),
            "model_metadata_scientific_status": model_meta.get("scientific_status"),
            "dataset_dir": str(dataset_dir),
            "dataset_id": ds.dataset_id,
            "dataset_checksum_manifest_sha256": dataset_checksum_manifest_sha256,
            "dataset_checksums_verified": checksum_report,
            "input_contract_verified": {
                "n_bins": ds.n_bins,
                "n_channels": ds.n_channels,
                "representation": ds.representation,
            },
            "label_mapping": ((model_meta.get("output_contract") or {}).get("label_mapping")),
            "n_samples": len(rows),
            "n_independent_kepids": len(kepid_rows),
            "metric_definitions": metric_definitions,
            "artifacts": {
                "evaluation_metrics": str(metrics_path),
                "per_sample_predictions": str(pred_path),
                "kepid_level_metrics": str(kepid_path),
                "confusion_matrix": str(confusion_path),
            },
            "notes": [
                "UNVALIDATED: metrics are unvalidated until scientifically validated "
                "against a sufficiently representative independent dataset.",
                "Test split is evaluated only by default; no test-label threshold "
                "tuning performed.",
                "Model weights were not modified during evaluation.",
                "KEPID-level metrics aggregate multiple candidate samples per KEPID; "
                "they are not independent targets.",
            ],
        },
    )

    print(
        json.dumps(
            {
                "ok": True,
                "split": split_name,
                "n_samples": len(rows),
                "n_independent_kepids": len(kepid_rows),
                "metrics_path": str(metrics_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
