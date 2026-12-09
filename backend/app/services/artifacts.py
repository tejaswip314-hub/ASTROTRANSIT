"""Read-only access to verified local ASTROTRANSIT artifacts.

This module never fabricates metrics/candidates and never modifies data.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from astrotransit.paths import data_dir, manifests_dir, models_dir, project_root

from ..core.public_demo import is_public_demo_mode
from ..schemas import (
    CandidatesResponse,
    DatasetArtifact,
    DatasetsInfoResponse,
    DownloadManifestInfo,
    HealthResponse,
    MetricsResponse,
    ProvenanceManifest,
    ReadinessResponse,
)
from .model_status import SERVING_RUN_ID, get_model_status

logger = logging.getLogger(__name__)

# Known verified artifacts (from manifests present in repo)
KNOWN_DOWNLOAD_MANIFEST = "pilot_download_manifest_20261129T012221Z.json"
KNOWN_DOWNLOAD_MANIFEST_SHA256 = "423dc90ccbbd0859507799519fc903b9a4b0c82075f2cb02ea8df0e8a559dadf"
KNOWN_KOI_MANIFEST = "koi_cumulative_20261127T121456Z.manifest.json"
KNOWN_SELECTION_MANIFEST = "pilot_selection_30_2026-11-28.json"
KNOWN_PROVENANCE = {
    "kepid": 10797460,
    "file_name": "kplr010797460-2009259160929_llc.fits",
    "quarter": 2,
    "cadence_type": "long_cadence",
    "file_size_bytes": 466560,
    "sha256": "2227adc194c18877c6d8ecdeaad94751095f48d43bd92fbe06c59983eeae7d2e",
    "origin": "NASA Mikulski Archive for Space Telescopes (MAST)",
    "verified_timestamp": "2026-11-27T12:00:00Z",
    "hdu_count": 3,
    "row_count": 4354,
    "sap_quality_present": True,
    "time_system": "BKJD = BJD - 2454833.0 (TDB barycentric)",
}


def _now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read JSON artifact %s: %s", path, exc)
        return None


def _file_sha256(path: Path) -> str | None:
    try:
        import hashlib

        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _is_stale(created_utc: str | None, max_age_days: int = 30) -> bool:
    if not created_utc:
        return True
    try:
        dt = datetime.fromisoformat(created_utc.replace("Z", "+00:00"))
        age = datetime.now(UTC) - dt
        return age.days > max_age_days
    except Exception:
        return True


def find_verified_model_artifact() -> dict[str, Any] | None:
    """Return verified model metadata if a real model+metrics artifact exists.

    No model is considered verified unless both model file and metrics artifact exist
    and metrics are explicitly marked as verified (not placeholder).
    """
    mdir = models_dir()
    if not mdir.exists():
        return None
    # Conservative: require an explicit metrics json with verified status.
    for metrics_path in sorted(mdir.rglob("metrics.json")):
        meta = _load_json(metrics_path)
        if not isinstance(meta, dict):
            continue
        status = str(meta.get("status", "")).lower()
        if status in {"verified", "trained_verified"}:
            # Look for a model file nearby
            model_file = None
            for name in ("model.keras", "model.h5", "saved_model.pb"):
                cand = metrics_path.parent / name
                if cand.exists():
                    model_file = cand
                    break
            if model_file:
                return {"metrics_path": metrics_path, "model_path": model_file, "metrics": meta}
    return None


def _pipeline_available() -> bool:
    # Scientific pipeline is available as code in this repo.
    return (project_root() / "src" / "astrotransit").exists()


def get_health(start_time: float) -> HealthResponse:
    """Process health from the central model-status service.

    ``status``/``pipeline_available`` describe the process only; model load
    state is reported separately (``model_loaded`` mirrors the serving
    model's loaded fact) and never triggers model loading.
    """
    status = get_model_status()
    pipeline_available = _pipeline_available()
    return HealthResponse(
        status="ok" if pipeline_available else "degraded",
        model_loaded=status.serving_model.loaded,
        model_version=status.serving_model.model_name
        if status.serving_model.checkpoint_present
        else None,
        uptime_s=max(0.0, datetime.now(UTC).timestamp() - start_time),
        app_version="0.1.0",
        pipeline_available=pipeline_available,
        public_demo_mode=is_public_demo_mode(),
        model_status=status,
    )


def get_readiness() -> ReadinessResponse:
    """Readiness from the central model-status service.

    Ready means the pipeline code is present and the required serving
    dependency (Phase 5 checkpoint) is present and hash-verified. This
    does not claim the model is loaded, loadable-verified in this process,
    or scientifically validated.
    """
    status = get_model_status()
    serving = status.serving_model
    training = status.training_experiment
    pipeline_available = _pipeline_available()
    serving_ready = bool(
        serving.checkpoint_present
        and serving.checkpoint_verified
        and serving.load_state != "load_failed"
    )
    notes: list[str] = []
    if serving.load_state == "load_failed":
        notes.append("Phase 5 serving checkpoint failed to load in this process; see load_error.")
        if serving.load_error and serving.load_error.get("message"):
            notes.append(str(serving.load_error["message"]))
    elif not serving.checkpoint_present:
        notes.append(
            "Phase 5 serving checkpoint is not present locally; BLS discovery can "
            "still run but CNN inference will fail closed."
        )
    elif not serving.checkpoint_verified:
        notes.append(
            "Phase 5 serving checkpoint SHA-256 does not match the expected hash; "
            "inference will fail closed."
        )
    elif serving.load_state == "loaded":
        notes.append(
            "Phase 5 serving checkpoint is loaded in this process (experimental; "
            "not ASTROTRANSIT-domain scientifically validated)."
        )
    else:
        notes.append(
            "Phase 5 serving checkpoint is present and hash-verified but not yet "
            "loaded in this process; it is loaded lazily on first inference."
        )
    if training.training_completed:
        counts = (
            f" ({training.n_samples} samples / {training.n_kepids} KEPIDs)"
            if training.n_samples is not None
            else ""
        )
        notes.append(
            f"Phase 19A dual-branch training experiment completed{counts} and is "
            "not served; it has no scientifically selected threshold or "
            "performance claim."
        )
    notes.append(
        "Loadability, loading and scientific validation are distinct: no model "
        "here is ASTROTRANSIT-domain validated."
    )
    return ReadinessResponse(
        status="ok" if pipeline_available and serving_ready else "degraded",
        pipeline_available=pipeline_available,
        model_loadable=serving.loadable is True,
        model_checkpoint_sha256=serving.checkpoint_sha256,
        notes=notes,
        public_demo_mode=is_public_demo_mode(),
        model_status=status,
    )


def get_metrics() -> MetricsResponse:
    status = get_model_status()
    model = find_verified_model_artifact()
    if model:
        meta = model["metrics"]
        # Legacy verified-artifact path (preserved): pass through only
        # explicitly present values; never invent a threshold default.
        raw_threshold = meta.get("threshold")
        return MetricsResponse(
            model_name=str(meta.get("model_name", "astrotransit_1d_cnn")),
            model_version=str(meta.get("model_version", "unknown")),
            run_id=str(meta.get("run_id", "unknown")),
            status="trained",
            created_utc=meta.get("created_utc"),
            threshold=float(raw_threshold) if raw_threshold is not None else None,
            test_split_kepid_count=meta.get("test_split_kepid_count"),
            test_segments_count=meta.get("test_segments_count"),
            accuracy=meta.get("accuracy"),
            precision=meta.get("precision"),
            recall=meta.get("recall"),
            f1_score=meta.get("f1_score"),
            roc_auc=meta.get("roc_auc"),
            pr_auc=meta.get("pr_auc"),
            confusion_matrix=meta.get("confusion_matrix"),
            roc_curve=meta.get("roc_curve"),
            pr_curve=meta.get("pr_curve"),
            history=meta.get("history"),
            notes=meta.get("notes"),
            model_status=status,
        )
    training = status.training_experiment
    counts = (
        f" on {training.n_samples} samples / {training.n_kepids} KEPIDs"
        if training.n_samples is not None and training.training_completed
        else ""
    )
    return MetricsResponse(
        model_name=status.serving_model.model_name,
        model_version=SERVING_RUN_ID,
        run_id=SERVING_RUN_ID,
        status="experimental_not_domain_validated",
        threshold=None,
        notes=(
            "The serving model is the experimental Phase 5 AstroNet-derived "
            "checkpoint; ASTROTRANSIT-domain validation is pending. "
            f"Phase 19A dual-branch training completed experimentally{counts} "
            "and is not served. No scientifically selected threshold or "
            "performance metrics exist for either artifact, so metric fields "
            "are null rather than fabricated. See model_status for the "
            "authoritative per-artifact facts."
        ),
        model_status=status,
    )


def _summarize_download_manifest(path: Path) -> tuple[DownloadManifestInfo | None, dict[str, Any]]:
    meta = _load_json(path)
    if not isinstance(meta, dict):
        return None, {}
    products = meta.get("products", [])
    verified = [p for p in products if isinstance(p, dict) and p.get("status") == "verified"]
    actual_sha = _file_sha256(path)
    info = DownloadManifestInfo(
        manifest_id=path.name,
        manifest_sha256=actual_sha,
        verification_timestamp_utc=meta.get("created_utc"),
        target_kepids_count=len({p.get("requested_kepid") for p in verified if p.get("requested_kepid") is not None}),  # noqa: E501
        verified_fits_count=len(verified),
        total_downloaded=len([p for p in products if isinstance(p, dict) and p.get("download_status") in {"downloaded_and_verified", "reused_existing_verified"}]),  # noqa: E501
        origin="NASA Mikulski Archive for Space Telescopes (MAST)",
        collection="Kepler Science Long Cadence (LLC)",
        quarter_selection="All available matching quarters (per manifest policy)",
        policy_name=(meta.get("acquisition_policy") or {}).get("name"),
        source_status="verified_offline_manifest" if actual_sha == KNOWN_DOWNLOAD_MANIFEST_SHA256 else "manifest_present_unverified_hash",  # noqa: E501
    )
    details = {
        "created_utc": meta.get("created_utc"),
        "manifest_type": meta.get("manifest_type"),
        "acquisition_plan_sha256": meta.get("acquisition_plan_sha256"),
        "availability_manifest_sha256": meta.get("availability_manifest_sha256"),
        "verified_count": len(verified),
    }
    return info, details


def get_datasets_info() -> DatasetsInfoResponse:
    mdir = manifests_dir()
    artifacts: list[DatasetArtifact] = []
    notes: list[str] = []

    # Download manifest (primary verified provenance)
    download_path = mdir / KNOWN_DOWNLOAD_MANIFEST
    download_info: DownloadManifestInfo | None = None
    download_details: dict[str, Any] = {}
    if download_path.exists():
        download_info, download_details = _summarize_download_manifest(download_path)
        created = download_details.get("created_utc")
        stale = _is_stale(created)
        artifacts.append(
            DatasetArtifact(
                name=download_path.name,
                path=str(download_path.relative_to(project_root())).replace("\\", "/"),
                manifest_type=download_details.get("manifest_type"),
                sha256=download_info.manifest_sha256 if download_info else None,
                created_utc=created,
                status="verified_offline_manifest",
                is_stale=stale,
                details=download_details,
            )
        )
        if stale:
            notes.append("Download manifest is a last-verified offline artifact; not live and may be stale relative to current date.")  # noqa: E501
    else:
        notes.append("Known pilot download manifest not found.")

    # KOI manifest
    koi_manifest_path = mdir / KNOWN_KOI_MANIFEST
    koi_total = None
    koi_sha = None
    if koi_manifest_path.exists():
        koi = _load_json(koi_manifest_path) or {}
        snapshot = koi.get("snapshot") or {}
        source = koi.get("source") or {}
        koi_sha = snapshot.get("sha256") or koi.get("sha256")
        koi_total = snapshot.get("row_count") or koi.get("row_count")
        created = koi.get("retrieved_utc") or koi.get("created_utc")
        artifacts.append(
            DatasetArtifact(
                name=koi_manifest_path.name,
                path=str(koi_manifest_path.relative_to(project_root())).replace("\\", "/"),
                manifest_type="koi_catalogue_manifest",
                sha256=koi_sha,
                created_utc=created,
                status="verified_offline_manifest",
                is_stale=_is_stale(created),
                details={
                    "row_count": koi_total,
                    "filename": snapshot.get("filename") or koi.get("filename"),
                    "source_url": source.get("url") or koi.get("source_url"),
                    "snapshot_sha256": koi_sha,
                },
            )
        )

    # Selection manifest
    sel_path = mdir / KNOWN_SELECTION_MANIFEST
    if sel_path.exists():
        sel = _load_json(sel_path) or {}
        created = sel.get("created_utc")
        artifacts.append(
            DatasetArtifact(
                name=sel_path.name,
                path=str(sel_path.relative_to(project_root())).replace("\\", "/"),
                manifest_type=sel.get("manifest_type"),
                sha256=_file_sha256(sel_path),
                created_utc=created,
                status="verified_offline_manifest",
                is_stale=_is_stale(created),
                details={"summary": sel.get("summary"), "selection": sel.get("selection")},
            )
        )

    # Known invalid/incomplete pilot outputs - explicit
    v1 = data_dir("processed", "pilot", "pilot_30_official_20261129T012221Z")
    if v1.exists():
        artifacts.append(
            DatasetArtifact(
                name=v1.name,
                path=str(v1.relative_to(project_root())).replace("\\", "/"),
                manifest_type="processed_pilot_dataset",
                status="invalid_superseded_rc_1_2_3",
                is_stale=True,
                details={"note": "Known RC-1/RC-2/RC-3 defects; not usable for training or discovery claims."},  # noqa: E501
            )
        )
    recovery = data_dir("processed", "pilot", "pilot_30_official_v2_d008_recovery_20261129T130000Z")
    if recovery.exists():
        has_manifest = (recovery / "processing_manifest.json").exists()
        artifacts.append(
            DatasetArtifact(
                name=recovery.name,
                path=str(recovery.relative_to(project_root())).replace("\\", "/"),
                manifest_type="processed_pilot_dataset",
                status="incomplete_or_unverified" if not has_manifest else "present_unverified",
                is_stale=True,
                details={"has_processing_manifest": has_manifest, "note": "Recovery output must be verified before use."},  # noqa: E501
            )
        )

    status_label = "DATA SOURCE UNAVAILABLE — LAST VERIFIED STATUS: 2026-11-28T20:27:06Z"
    if download_info:
        status_label = f"OFFLINE VERIFIED MANIFEST — LAST VERIFIED STATUS: {download_info.verification_timestamp_utc or 'unknown'}"  # noqa: E501

    return DatasetsInfoResponse(
        status_label=status_label,
        is_live=False,
        is_stale=True,
        is_demo=False,
        provenance=ProvenanceManifest(**KNOWN_PROVENANCE),
        download_manifest=download_info,
        verified_fits_count=download_info.verified_fits_count if download_info else None,
        target_kepids_count=download_info.target_kepids_count if download_info else None,
        total_koi_snapshot=koi_total,
        manifest_id=download_info.manifest_id if download_info else None,
        manifest_sha256=download_info.manifest_sha256 if download_info else None,
        verification_timestamp=download_info.verification_timestamp_utc if download_info else None,
        origin=(download_info.origin if download_info else "NASA Mikulski Archive for Space Telescopes (MAST)"),  # noqa: E501
        artifacts=artifacts,
        notes=notes,
    )


def get_candidates() -> CandidatesResponse:
    """Return only traceable candidate artifacts.

    No valid BLS discovery artifact is currently available (v1 invalid, v2 incomplete).
    Do not return demo/catalogue candidates as discovered candidates.
    """
    # Look for a verified discovery artifact (future). Conservative: explicit marker required.
    candidates_dir = data_dir("processed")
    verified_discovery = None
    for p in candidates_dir.rglob("discovery_candidates_verified.json"):
        meta = _load_json(p)
        if isinstance(meta, dict) and meta.get("status") == "verified":
            verified_discovery = (p, meta)
            break

    if not verified_discovery:
        return CandidatesResponse(
            status="no_verified_discovery_artifact_available",
            candidates=[],
            source_artifact=None,
            notes=[
                "No verified BLS discovery candidate artifact is available.",
                "Pilot v1 processed dataset is invalid/superseded (RC-1/RC-2/RC-3).",
                "Recovery v2 output is incomplete/unverified and is not exposed as discovery candidates.",  # noqa: E501
                "Frontend catalogue demo rows are not discovery outputs and must not be treated as pipeline candidates.",  # noqa: E501
            ],
        )

    # Future path: map verified artifact to CandidateRecord with full provenance.
    # Not implemented until a real verified artifact exists.
    return CandidatesResponse(
        status="no_verified_discovery_artifact_available",
        candidates=[],
        source_artifact=str(verified_discovery[0].relative_to(project_root())).replace("\\", "/"),
        notes=["Verified discovery artifact format mapping not implemented."],
    )
