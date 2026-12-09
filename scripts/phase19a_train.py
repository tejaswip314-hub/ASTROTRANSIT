"""Phase 19A experimental dual-branch CNN training (NOT scientific validation).

Trains a fresh AstroNet-inspired dual-branch TensorFlow model on the audited
Phase 17 + Phase 18 supervised populations, using Phase 9 adapter views
(global_view/local_view) built from original discovery light curves and
BLS-derived ephemerides only. Existing KEPID-level split assignments are
preserved; test views are built for adapter diagnostics only and are never
passed to the model. No threshold is selected; no test inference is run.

The architecture is built with the ASTROTRANSIT-owned implementation in
``astrotransit.models.astronet_architecture`` configured by
``config/astronet_inspired_model.yaml``. That implementation is inspired by
the original AstroNet local/global architecture
(https://github.com/google-research/exoplanet-ml); it is not an exact
reproduction of AstroNet. This script has no runtime dependency on the
external ``external/astronet_tf2`` working copy: the Phase 5 external
checkpoint is never loaded or used for initialisation. When that checkpoint
is present locally its SHA-256 is recorded before/after for integrity only
(a mismatch fails closed); when it is absent the run records
``not_present_locally`` instead of failing or fabricating hashes.

Experimental training run only. This dataset is insufficient for reliable
ASTROTRANSIT CNN domain validation, threshold selection, or scientific
performance claims.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASE17_DIR = ROOT / "data/processed/pilot/pilot_30_official_v2_d014_20261207T043413Z"
PHASE18_DIR = ROOT / "data/processed/phase18_batch1_20261209T101531Z"
PHASE18_WORK_DIR = ROOT / "data/processed/phase18_batch1_20261209T101531Z_work"
ASTRONET_ARCH_CONFIG = ROOT / "config/astronet_inspired_model.yaml"
# Provenance/integrity only: this Phase 5 checkpoint is never loaded. It is
# hashed before/after when present; absence is recorded, not fatal.
EXTERNAL_CHECKPOINT = (
    ROOT
    / "external/astronet_tf2/artifacts/runs/phase5_kepid_grouped_v1/checkpoints/best_model.keras"
)
PHASE5_CHECKPOINT_EXPECTED_SHA256 = (
    "088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa"
)
D014_REASON = "excluded_2p_alias_supervised_policy"
SPLIT_ORDER = ("train", "val", "test")
LIMITATION = (
    "Experimental training run only. This dataset is insufficient for reliable "
    "ASTROTRANSIT CNN domain validation, threshold selection, or scientific "
    "performance claims."
)
# Pre-existing Phase 17 checksum anomalies documented by the combined audit:
# transient artifacts, not scientific inputs. Any other mismatch fails closed.
KNOWN_CHECKSUM_ANOMALIES = {
    PHASE17_DIR.name: {
        ".run_lock.json": "listed but absent (transient run lock removed after run)",
        "pipeline_stdout.log": "shell log appended after checksum generation",
    }
}


class Phase19AError(RuntimeError):
    """Raised when a Phase 19A prerequisite or safeguard fails."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_external_checkpoint_before(
    checkpoint_path: Path = EXTERNAL_CHECKPOINT,
    expected_sha256: str = PHASE5_CHECKPOINT_EXPECTED_SHA256,
) -> dict[str, Any]:
    """Record the Phase 5 external checkpoint state before a run.

    The checkpoint is never loaded. If it exists locally its SHA-256 must
    match the recorded Phase 5 hash, otherwise this fails closed. If it is
    absent, an explicit ``not_present_locally`` record is returned (never
    reported as verified, and no hash is fabricated).
    """
    record: dict[str, Any] = {
        "path": str(checkpoint_path),
        "expected_phase5_sha256": expected_sha256,
        "loaded_for_initialization": False,
        "external_checkpoint_loaded": False,
    }
    if not checkpoint_path.exists():
        record.update(
            {
                "status": "not_present_locally",
                "present": False,
                "verified": False,
                "sha256_before": None,
                "sha256_after": None,
            }
        )
        return record
    actual = sha256_file(checkpoint_path)
    if actual != expected_sha256:
        raise Phase19AError(
            "external checkpoint hash differs from Phase 5 record: "
            f"{actual} != {expected_sha256}"
        )
    record.update(
        {
            "status": "present_verified",
            "present": True,
            "verified": True,
            "sha256_before": actual,
            "sha256_after": None,
        }
    )
    return record


def verify_external_checkpoint_after(
    record: dict[str, Any],
    checkpoint_path: Path = EXTERNAL_CHECKPOINT,
) -> dict[str, Any]:
    """Verify the external checkpoint is unchanged after a run.

    Present-then-changed (or unexpectedly appearing) checkpoints fail
    closed. A checkpoint recorded ``not_present_locally`` that remains
    absent stays ``not_present_locally`` with null before/after hashes.
    """
    expected = str(record.get("expected_phase5_sha256", ""))
    was_present = bool(record.get("present"))
    if not checkpoint_path.exists():
        if was_present:
            raise Phase19AError("external checkpoint disappeared during run")
        record = {
            **record,
            "status": "not_present_locally",
            "present": False,
            "verified": False,
            "sha256_before": None,
            "sha256_after": None,
            "loaded_for_initialization": False,
            "external_checkpoint_loaded": False,
        }
        return record
    actual = sha256_file(checkpoint_path)
    if not was_present:
        raise Phase19AError("external checkpoint appeared during run (unexpected)")
    if actual != expected or actual != record.get("sha256_before"):
        raise Phase19AError(
            "external checkpoint changed during run (must not happen): "
            f"{actual} != recorded {record.get('sha256_before')}"
        )
    record = {
        **record,
        "status": "present_verified",
        "present": True,
        "verified": True,
        "sha256_after": actual,
        "loaded_for_initialization": False,
        "external_checkpoint_loaded": False,
    }
    return record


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


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=_jsonable) + "\n", encoding="utf-8"
    )


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _parse_bool_true(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Sample/KEPID counts per phase and split (pure helper, unit-tested)."""
    summary: dict[str, Any] = {}
    phases = sorted({r["phase"] for r in rows})
    groups: dict[str, list[dict[str, Any]]] = {
        "combined": list(rows),
        **{ph: [r for r in rows if r["phase"] == ph] for ph in phases},
    }
    for name, grows in groups.items():
        entry: dict[str, Any] = {
            "n_samples": len(grows),
            "n_kepids": len({r["kepid"] for r in grows}),
            "n_pos_samples": sum(1 for r in grows if r["label"] == 1),
            "n_neg_samples": sum(1 for r in grows if r["label"] == 0),
            "n_pos_kepids": len({r["kepid"] for r in grows if r["label"] == 1}),
            "n_neg_kepids": len({r["kepid"] for r in grows if r["label"] == 0}),
            "splits": {},
        }
        for split in SPLIT_ORDER:
            srows = [r for r in grows if r["split"] == split]
            entry["splits"][split] = {
                "n_samples": len(srows),
                "n_kepids": len({r["kepid"] for r in srows}),
                "n_pos_samples": sum(1 for r in srows if r["label"] == 1),
                "n_neg_samples": sum(1 for r in srows if r["label"] == 0),
                "n_pos_kepids": len({r["kepid"] for r in srows if r["label"] == 1}),
                "n_neg_kepids": len({r["kepid"] for r in srows if r["label"] == 0}),
            }
        summary[name] = entry
    return summary


def load_supervised_rows(
    phase17_dir: Path = PHASE17_DIR,
    phase18_dir: Path = PHASE18_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load both supervised CSVs with D-001/D-011/D-014 safeguards enforced."""
    rows: list[dict[str, Any]] = []
    seen_samples: set[str] = set()
    seen_candidates: set[str] = set()
    kepid_split: dict[int, str] = {}
    kepid_label: dict[int, int] = {}
    for phase, ds_dir in (("phase17", phase17_dir), ("phase18", phase18_dir)):
        path = ds_dir / "supervised_samples_metadata.csv"
        if not path.exists():
            raise Phase19AError(f"missing supervised metadata: {path}")
        for raw in _load_csv(path):
            sid = str(raw.get("sample_id", "")).strip()
            cid = str(raw.get("candidate_id", "")).strip()
            if not sid or not cid:
                raise Phase19AError(f"{phase}: row missing sample/candidate id")
            if sid in seen_samples or cid in seen_candidates:
                raise Phase19AError(f"duplicate sample/candidate id: {sid} {cid}")
            seen_samples.add(sid)
            seen_candidates.add(cid)
            # D-014 guard (authoritative label_reason and matched-2P set).
            if raw.get("label_reason") == D014_REASON:
                raise Phase19AError(f"D-014 excluded row in supervised set: {sid}")
            if (
                raw.get("d011_outcome") == "matched"
                and raw.get("d011_period_relation") == "2P"
            ):
                raise Phase19AError(f"D-014 matched-2P row in supervised set: {sid}")
            if not _parse_bool_true(raw.get("included_in_supervised_arrays")):
                raise Phase19AError(f"row not included_in_supervised_arrays: {sid}")
            if not _parse_bool_true(raw.get("label_eligible")):
                raise Phase19AError(f"row not label_eligible: {sid}")
            split = str(raw.get("split", "")).strip()
            if split not in SPLIT_ORDER:
                raise Phase19AError(f"invalid split for {sid}: {split!r}")
            try:
                kepid = int(float(raw["kepid"]))
                label = int(float(raw["label"]))
            except Exception as exc:
                raise Phase19AError(f"invalid kepid/label for {sid}") from exc
            if label not in (0, 1) or kepid <= 0:
                raise Phase19AError(f"invalid label/kepid for {sid}")
            if kepid in kepid_split and kepid_split[kepid] != split:
                raise Phase19AError(f"KEPID {kepid} spans multiple splits")
            if kepid in kepid_label and kepid_label[kepid] != label:
                raise Phase19AError(f"KEPID {kepid} has mixed labels")
            kepid_split[kepid] = split
            kepid_label[kepid] = label
            rows.append(
                {
                    "phase": phase,
                    "dataset_id": str(raw.get("dataset_id", "")),
                    "sample_id": sid,
                    "candidate_id": cid,
                    "kepid": kepid,
                    "label": label,
                    "split": split,
                    "bls_period_days": raw.get("bls_period_days"),
                    "bls_epoch_bkjd": raw.get("bls_epoch_bkjd"),
                    "bls_duration_hours": raw.get("bls_duration_hours"),
                }
            )
    return rows, summarize_rows(rows)


def verify_dataset_checksums(dataset_dir: Path) -> dict[str, Any]:
    """Verify checksums.sha256; only explicitly known anomalies are tolerated."""
    manifest = dataset_dir / "checksums.sha256"
    if not manifest.exists():
        raise Phase19AError(f"missing checksums manifest: {manifest}")
    anomalies: dict[str, dict[str, str]] = KNOWN_CHECKSUM_ANOMALIES.get(dataset_dir.name, {})
    listed = 0
    verified: list[str] = []
    tolerated: list[dict[str, str]] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise Phase19AError(f"malformed checksum line in {manifest}: {line!r}")
        listed += 1
        expected, rel = parts[0].strip().lower(), parts[1].strip().lstrip("*")
        target = dataset_dir / rel
        kind = None
        if not target.exists():
            kind = "missing"
        elif sha256_file(target) != expected:
            kind = "hash_mismatch"
        if kind is None:
            verified.append(rel)
        elif rel in anomalies:
            tolerated.append({"file": rel, "kind": kind, "detail": anomalies[rel]})
        else:
            raise Phase19AError(f"checksum {kind} for {rel} in {dataset_dir}")
    return {
        "dataset_dir": str(dataset_dir),
        "checksums_sha256": sha256_file(manifest),
        "listed": listed,
        "verified": len(verified),
        "verified_files": verified,
        "known_anomalies": tolerated,
    }


def verify_recorded_manifest_hashes(dataset_dir: Path) -> dict[str, Any]:
    """Recompute selection/availability/download manifest hashes from record."""
    pm_path = dataset_dir / "processing_manifest.json"
    pm = json.loads(pm_path.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "processing_manifest_sha256": sha256_file(pm_path),
        "manifest_type": pm.get("manifest_type"),
        "created_utc": pm.get("created_utc"),
        "processing_software": pm.get("processing_software"),
        "summary": pm.get("summary"),
        "manifests": {},
    }
    for path_key, hash_key in (
        ("selection_manifest_path", "selection_manifest_sha256"),
        ("availability_manifest_path", "availability_manifest_sha256"),
        ("download_manifest_path", "download_manifest_sha256"),
    ):
        rel = pm.get(path_key)
        recorded = pm.get(hash_key)
        if not rel or not recorded:
            raise Phase19AError(f"processing manifest missing {path_key}/{hash_key}")
        target = ROOT / rel
        actual = sha256_file(target) if target.exists() else None
        if actual != recorded:
            raise Phase19AError(f"recorded manifest hash mismatch: {rel}")
        report["manifests"][rel] = {"sha256": actual, "verified": True}
    return report


def _ephemeris_matches(candidate_value: float, metadata_value: Any) -> bool:
    meta = float(metadata_value)
    return abs(float(candidate_value) - meta) <= 1e-9 * max(1.0, abs(meta))


class Phase18InputResolver:
    """Resolve Phase 18 inputs from persisted per-KEPID target results.

    The pickles are this project's own Phase 18 work artifacts (same trusted
    source phase18_batch1.py itself loads on resume). They contain the
    original BLSCandidate and combined preprocessing result per candidate.
    """

    def __init__(self, work_dir: Path = PHASE18_WORK_DIR) -> None:
        self.work_dir = work_dir
        self._cache: dict[int, dict[str, Any]] = {}

    def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        import pickle

        kepid = int(row["kepid"])
        if kepid not in self._cache:
            pkl = self.work_dir / "target_results" / f"kepid{kepid:09d}.pkl"
            if not pkl.exists():
                raise Phase19AError(f"missing Phase 18 target result: {pkl}")
            with pkl.open("rb") as f:
                self._cache[kepid] = pickle.load(f)  # noqa: S301 - own artifacts
        items = {
            str(it["candidate"].candidate_id): it for it in self._cache[kepid]["items"]
        }
        item = items.get(str(row["candidate_id"]))
        if item is None:
            raise Phase19AError(
                f"candidate {row['candidate_id']} not in Phase 18 record for {kepid}"
            )
        cand = item["candidate"]
        for field, col in (
            ("period_days", "bls_period_days"),
            ("epoch_bkjd", "bls_epoch_bkjd"),
            ("duration_hours", "bls_duration_hours"),
        ):
            if not _ephemeris_matches(float(getattr(cand, field)), row[col]):
                raise Phase19AError(
                    f"ephemeris mismatch {row['candidate_id']} {field}: "
                    f"{getattr(cand, field)} vs metadata {row[col]}"
                )
        pre = item["preprocessed"]
        return {
            "combined_time_bkjd": pre.combined_time_bkjd,
            "combined_flux": pre.combined_flux,
            "period_days": float(cand.period_days),
            "epoch_bkjd": float(cand.epoch_bkjd),
            "duration_hours": float(cand.duration_hours),
            "source": "phase18 target_results pickle (candidate+preprocessed)",
        }


class Phase17InputResolver:
    """Resolve Phase 17 combined light curves from verified raw FITS.

    Recomputes preprocessing with the approved pipeline (same functions and
    configs as the original pilot run) from download-manifest-verified FITS.
    BLS ephemerides are the original BLS discovery values recorded in the
    audited supervised metadata (bls_* columns); no KOI ephemeris is used
    and the BLS search itself is not rerun.
    """

    def __init__(self, dataset_dir: Path = PHASE17_DIR) -> None:
        self.dataset_dir = dataset_dir
        self._combined_cache: dict[int, Any] = {}
        self._by_kepid: dict[int, list[dict[str, Any]]] = {}
        self._init_download_manifest()

    def _init_download_manifest(self) -> None:
        pm = json.loads(
            (self.dataset_dir / "processing_manifest.json").read_text(encoding="utf-8")
        )
        dm_path = ROOT / pm["download_manifest_path"]
        if sha256_file(dm_path) != pm["download_manifest_sha256"]:
            raise Phase19AError("Phase 17 download manifest hash mismatch")
        dm = json.loads(dm_path.read_text(encoding="utf-8"))
        for rec in dm.get("products", []):
            if isinstance(rec, dict) and rec.get("status") == "verified":
                self._by_kepid.setdefault(int(rec["requested_kepid"]), []).append(rec)
        for recs in self._by_kepid.values():
            recs.sort(
                key=lambda r: (int(r.get("quarter", -1)), str(r.get("productFilename", "")))
            )

    def _combined_for_kepid(self, kepid: int) -> Any:
        if kepid in self._combined_cache:
            return self._combined_cache[kepid]
        from astrotransit.preprocessing.combined import combine_preprocessing_results
        from astrotransit.preprocessing.pipeline import (
            load_preprocessing_config,
            preprocess_lightcurve_file,
        )

        recs = self._by_kepid.get(kepid)
        if not recs:
            raise Phase19AError(f"no verified Phase 17 records for KEPID {kepid}")
        prep_cfg = load_preprocessing_config("preprocessing")
        prep_results = []
        for rec in recs:
            fits_path = Path(rec["local_path"])
            if not fits_path.exists():
                fits_path = ROOT / rec["local_path"]
            if sha256_file(fits_path) != rec.get("sha256"):
                raise Phase19AError(f"FITS checksum mismatch: {fits_path}")
            prep = preprocess_lightcurve_file(
                fits_path, prep_cfg, expected_kepid=kepid
            )
            if int(prep.kepid) != kepid:
                raise Phase19AError(f"preprocessed KEPID mismatch: {fits_path}")
            prep_results.append(prep)
        combined = combine_preprocessing_results(prep_results)
        self._combined_cache[kepid] = combined
        return combined

    def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        combined = self._combined_for_kepid(int(row["kepid"]))
        return {
            "combined_time_bkjd": combined.combined_time_bkjd,
            "combined_flux": combined.combined_flux,
            "period_days": float(row["bls_period_days"]),
            "epoch_bkjd": float(row["bls_epoch_bkjd"]),
            "duration_hours": float(row["bls_duration_hours"]),
            "source": (
                "recomputed preprocessing from verified FITS; BLS ephemeris "
                "from audited supervised metadata bls_* columns"
            ),
        }


def build_adapter_dataset(
    rows: list[dict[str, Any]],
    resolver: Any,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Phase 9 adapter views for every row; fail-closed on any failure.

    Returns (arrays_by_split, diagnostics, failures). Test-split views are
    built here for adapter diagnostics only; callers must never pass them
    to a model.
    """
    from astrotransit.adapter import AdapterConfig, build_astronet_views
    from astrotransit.adapter.models import AdapterResult

    cfg = AdapterConfig()
    arrays: dict[str, dict[str, Any]] = {
        s: {"global": [], "local": [], "y": [], "sample_ids": [], "kepids": []}
        for s in SPLIT_ORDER
    }
    diagnostics: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for row in rows:
        inp = resolver(row)
        result = build_astronet_views(
            combined_time_bkjd=np.asarray(inp["combined_time_bkjd"], dtype=np.float64),
            combined_flux=np.asarray(inp["combined_flux"], dtype=np.float64),
            period_days=float(inp["period_days"]),
            epoch_bkjd=float(inp["epoch_bkjd"]),
            duration_hours=float(inp["duration_hours"]),
            candidate_id=str(row["candidate_id"]),
            kepid=int(row["kepid"]),
            provenance={
                "phase19a_phase": row["phase"],
                "dataset_id": row.get("dataset_id", ""),
                "sample_id": row["sample_id"],
                "input_source": inp.get("source", ""),
            },
            config=cfg,
        )
        base = {
            "phase": row["phase"],
            "sample_id": row["sample_id"],
            "candidate_id": row["candidate_id"],
            "kepid": row["kepid"],
            "label": row["label"],
            "split": row["split"],
            "input_source": inp.get("source", ""),
            "adapter_config_hash": cfg.config_hash(),
        }
        if not isinstance(result, AdapterResult) or result.status != "ok":
            failures.append(
                {
                    **base,
                    "status": "failed",
                    "error_code": getattr(result, "error_code", "unexpected"),
                    "reason": str(getattr(result, "reason", "adapter failure")),
                }
            )
            continue
        gv = np.asarray(result.global_view, dtype=np.float32)
        lv = np.asarray(result.local_view, dtype=np.float32)
        if gv.shape != (2001, 1) or lv.shape != (201, 1):
            failures.append(
                {**base, "status": "failed", "error_code": "invalid_output_shape"}
            )
            continue
        if not (np.all(np.isfinite(gv)) and np.all(np.isfinite(lv))):
            failures.append(
                {**base, "status": "failed", "error_code": "nonfinite_output"}
            )
            continue
        slot = arrays[row["split"]]
        slot["global"].append(gv)
        slot["local"].append(lv)
        slot["y"].append(int(row["label"]))
        slot["sample_ids"].append(str(row["sample_id"]))
        slot["kepids"].append(int(row["kepid"]))
        prov = result.provenance or {}
        diagnostics.append(
            {
                **base,
                "status": "ok",
                "n_input_observations": prov.get("n_input_observations"),
                "period_days": prov.get("period_days"),
                "epoch_bkjd": prov.get("epoch_bkjd"),
                "duration_hours": prov.get("duration_hours"),
                "global_empty_bin_fraction": (
                    result.global_diagnostics.empty_bin_fraction
                ),
                "local_empty_bin_fraction": (
                    result.local_diagnostics.empty_bin_fraction
                ),
                "global_normalization_denominator": (
                    result.global_diagnostics.normalization_denominator
                ),
                "local_normalization_denominator": (
                    result.local_diagnostics.normalization_denominator
                ),
                "output_global_sha256": prov.get("output_global_sha256"),
                "output_local_sha256": prov.get("output_local_sha256"),
            }
        )
    assembled: dict[str, dict[str, Any]] = {}
    for split, slot in arrays.items():
        if slot["global"]:
            assembled[split] = {
                "global_view": np.stack(slot["global"]).astype(np.float32),
                "local_view": np.stack(slot["local"]).astype(np.float32),
                "y": np.asarray(slot["y"], dtype=np.float32),
                "sample_ids": slot["sample_ids"],
                "kepids": slot["kepids"],
            }
        else:
            assembled[split] = {
                "global_view": np.zeros((0, 2001, 1), dtype=np.float32),
                "local_view": np.zeros((0, 201, 1), dtype=np.float32),
                "y": np.zeros((0,), dtype=np.float32),
                "sample_ids": [],
                "kepids": [],
            }
    return assembled, diagnostics, failures


def _set_seeds(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)


def build_fresh_dual_branch_model(seed: int, learning_rate: float) -> dict[str, Any]:
    """Build the approved dual-branch architecture with FRESH weights.

    Uses only the ASTROTRANSIT-owned builder and configuration
    (``astrotransit.models.astronet_architecture`` +
    ``config/astronet_inspired_model.yaml``), an implementation inspired by
    the original AstroNet local/global architecture. No checkpoint is
    loaded here or anywhere in this script; the Phase 5 external
    checkpoint, when present, is hashed (record-only) to prove it was not
    modified or used for initialization.
    """
    _set_seeds(seed)
    import tensorflow as tf

    from astrotransit.models.astronet_architecture import (
        build_dual_branch_cnn,
        load_dual_branch_config,
    )

    config = load_dual_branch_config(ASTRONET_ARCH_CONFIG)
    model = build_dual_branch_cnn(config, learning_rate=float(learning_rate))
    fingerprint = hashlib.sha256()
    for w in model.get_weights():
        fingerprint.update(np.asarray(w).tobytes())
    layers = []
    for layer in model.layers:
        try:
            out_shape = [int(d) if d is not None else None for d in layer.output.shape]
        except Exception:
            out_shape = None
        layers.append(
            {
                "name": layer.name,
                "class": type(layer).__name__,
                "output_shape": out_shape,
                "n_params": int(layer.count_params()),
            }
        )
    return {
        "model": model,
        "initial_weights_sha256": fingerprint.hexdigest(),
        "n_params": int(model.count_params()),
        "n_trainable_params": int(
            sum(int(np.prod(v.shape)) for v in model.trainable_weights)
        ),
        "inputs": [
            {"name": i.name, "shape": [None if d is None else int(d) for d in i.shape]}
            for i in model.inputs
        ],
        "layers": layers,
        "config": config,
        "builder": "astrotransit.models.astronet_architecture.build_dual_branch_cnn",
        "config_path": str(ASTRONET_ARCH_CONFIG),
        "tensorflow_version": tf.__version__,
    }


def _runtime_details() -> dict[str, Any]:
    details: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
    }
    try:
        import tensorflow as tf

        details["tensorflow_version"] = tf.__version__
        details["keras_version"] = tf.keras.__version__
        details["devices"] = [
            {"type": d.device_type, "name": d.name}
            for d in tf.config.list_physical_devices()
        ]
    except Exception as exc:  # pragma: no cover
        details["tensorflow_error"] = str(exc)
    return details


def balanced_class_weights(y: np.ndarray) -> dict[int, float]:
    y = np.asarray(y).astype(int)
    weights: dict[int, float] = {}
    for cls in (0, 1):
        count = int((y == cls).sum())
        if count <= 0:
            raise Phase19AError(f"training split missing class {cls}")
        weights[cls] = float(len(y)) / (2.0 * float(count))
    return weights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", required=True, help="New, empty output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--patience", type=int, default=8)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "phase": "19A",
        "created_utc": _utc_now(),
        "status": "running",
        "scientific_status": "EXPERIMENTAL_NOT_SCIENTIFIC_VALIDATION",
        "limitation": LIMITATION,
        "test_policy": (
            "Test split never passed to fit/predict/evaluate; no threshold "
            "selected; test views built for adapter diagnostics only."
        ),
        "checkpoint_selection_policy": (
            "Best-by-validation-loss checkpoint is an engineering "
            "demonstration only; the 3-sample validation set cannot select "
            "a scientifically reliable checkpoint."
        ),
        "seed": int(args.seed),
        "training_config": {
            "epochs_max": int(args.epochs),
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.learning_rate),
            "optimizer": "adam",
            "loss": "binary_crossentropy",
            "early_stopping": {
                "monitor": "val_loss",
                "patience": int(args.patience),
                "restore_best_weights": False,
            },
            "class_weight": "balanced (computed from training split only)",
        },
    }
    try:
        rows, counts = load_supervised_rows()
        metadata["counts"] = counts
        metadata["source_datasets"] = {}
        for ds_dir in (PHASE17_DIR, PHASE18_DIR):
            metadata["source_datasets"][ds_dir.name] = {
                "path": str(ds_dir),
                "checksums": verify_dataset_checksums(ds_dir),
                "recorded_manifests": verify_recorded_manifest_hashes(ds_dir),
                "file_sha256": {
                    name: sha256_file(ds_dir / name)
                    for name in (
                        "supervised_samples_metadata.csv",
                        "samples_metadata.csv",
                        "split_manifest.json",
                        "audit_report.json",
                        "processing_manifest.json",
                    )
                },
            }
        # Integrity record only: present -> hash must match (fail closed);
        # absent -> recorded as not_present_locally, training may proceed.
        metadata["external_checkpoint"] = record_external_checkpoint_before()

        resolvers = {
            "phase17": Phase17InputResolver(),
            "phase18": Phase18InputResolver(),
        }

        def resolve(row: dict[str, Any]) -> dict[str, Any]:
            return resolvers[row["phase"]](row)

        arrays, diagnostics, failures = build_adapter_dataset(rows, resolve)
        _write_json(
            out_dir / "adapter_diagnostics.json",
            {
                "n_rows": len(rows),
                "n_ok": len(diagnostics),
                "n_failed": len(failures),
                "records_ok": diagnostics,
                "records_failed": failures,
            },
        )
        metadata["adapter"] = {
            "n_ok": len(diagnostics),
            "n_failed": len(failures),
            "by_phase": {
                ph: {
                    "ok": sum(1 for d in diagnostics if d["phase"] == ph),
                    "failed": sum(1 for f in failures if f["phase"] == ph),
                }
                for ph in ("phase17", "phase18")
            },
            "diagnostics_file": "adapter_diagnostics.json",
        }
        if failures:
            raise Phase19AError(
                f"adapter failed for {len(failures)} supervised row(s); refusing to train"
            )
        for split in SPLIT_ORDER:
            slot = arrays[split]
            if len(slot["y"]) == 0:
                raise Phase19AError(f"empty split after adapter: {split}")
            for key in ("global_view", "local_view", "y"):
                if not np.all(np.isfinite(slot[key])):
                    raise Phase19AError(f"non-finite values in {split} {key}")
        metadata["array_shapes"] = {
            s: {
                "global_view": list(arrays[s]["global_view"].shape),
                "local_view": list(arrays[s]["local_view"].shape),
                "y": list(arrays[s]["y"].shape),
                "sample_ids": arrays[s]["sample_ids"],
                "kepids": arrays[s]["kepids"],
            }
            for s in SPLIT_ORDER
        }
    except Exception as exc:
        metadata["status"] = "failed_preflight"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(out_dir / "run_metadata.json", metadata)
        raise

    import tensorflow as tf

    built = build_fresh_dual_branch_model(int(args.seed), float(args.learning_rate))
    model = built.pop("model")
    metadata["architecture"] = {
        "builder": built["builder"],
        "config_path": built["config_path"],
        "implementation": (
            "ASTROTRANSIT-owned AstroNet-inspired dual-branch CNN "
            "(astrotransit.models.astronet_architecture); inspired by the "
            "original AstroNet local/global architecture, not an exact "
            "reproduction of AstroNet"
        ),
        "original_reference": "https://github.com/google-research/exoplanet-ml",
        "config": built["config"],
        "inputs": built["inputs"],
        "n_params": built["n_params"],
        "n_trainable_params": built["n_trainable_params"],
        "layers": built["layers"],
    }
    metadata["initialization"] = {
        "fresh_weights": True,
        "initial_weights_sha256": built["initial_weights_sha256"],
        "external_checkpoint_loaded": False,
    }
    class_weight = balanced_class_weights(arrays["train"]["y"])
    metadata["training_config"]["class_weight_values"] = {
        str(k): float(v) for k, v in class_weight.items()
    }
    metadata["tensorflow_version"] = built["tensorflow_version"]

    checkpoint_path = out_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.CSVLogger(str(out_dir / "training_history.csv")),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(args.patience),
            restore_best_weights=False,
        ),
    ]
    history = model.fit(
        {
            "global_view": arrays["train"]["global_view"],
            "local_view": arrays["train"]["local_view"],
        },
        arrays["train"]["y"],
        validation_data=(
            {
                "global_view": arrays["val"]["global_view"],
                "local_view": arrays["val"]["local_view"],
            },
            arrays["val"]["y"],
        ),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        shuffle=True,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    model.save(out_dir / "final_model.keras")
    metadata["external_checkpoint"] = verify_external_checkpoint_after(
        metadata["external_checkpoint"]
    )

    history_json = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    _write_json(out_dir / "training_history.json", history_json)
    metadata["history"] = history_json
    metadata["epochs_run"] = len(history_json.get("loss", []))
    metadata["artifacts"] = {
        "best_model_checkpoint_engineering_demo": "best_model.keras",
        "best_model_sha256": sha256_file(checkpoint_path)
        if checkpoint_path.exists()
        else None,
        "final_model": "final_model.keras",
        "final_model_sha256": sha256_file(out_dir / "final_model.keras"),
        "training_history_csv": "training_history.csv",
        "training_history_json": "training_history.json",
        "adapter_diagnostics": "adapter_diagnostics.json",
    }
    metadata["runtime"] = _runtime_details()
    metadata["warnings"] = [
        LIMITATION,
        "Validation set has 3 samples / 3 KEPIDs; val_loss is not a reliable "
        "checkpoint-selection criterion (engineering demonstration only).",
        "No classification threshold was selected; the 0.5 sigmoid midpoint "
        "in metadata is a framework default, not a chosen operating point.",
        "Test split was not used for training, callbacks, class weights, "
        "checkpoint selection, or inference in this run.",
        "D-011 matching tolerances remain unvalidated (recorded limitation).",
    ]
    metadata["status"] = "completed_experimental"
    metadata["finished_utc"] = _utc_now()
    _write_json(out_dir / "run_metadata.json", metadata)
    print(json.dumps(metadata, indent=2, default=_jsonable))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())








