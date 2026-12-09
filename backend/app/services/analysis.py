"""Scientific workflow orchestration for FITS analysis.

Connects existing components:
FITS input -> preprocessing -> independent BLS discovery -> candidate extraction
-> AstroNet view adapter -> CNN inference -> structured API response.

This module does not modify scientific algorithms. It orchestrates them and
preserves provenance/failure isolation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from astrotransit.adapter.astronet_views import AdapterConfig, build_astronet_views
from astrotransit.adapter.models import AdapterFailure, AdapterResult
from astrotransit.data.fits_reader import (
    FitsReadError,
    FitsTargetIdentityError,
    validate_fits_target_identity,
)
from astrotransit.dataset.extraction import extract_candidate
from astrotransit.dataset.models import DatasetConfig
from astrotransit.models.astronet_inference import (
    DEFAULT_PHASE5_CHECKPOINT,
    PHASE5_BEST_CHECKPOINT_SHA256,
    AstroNetInferenceError,
    AstroNetInferenceService,
    InferenceFailure,
    InferenceResult,
)
from astrotransit.preprocessing.pipeline import (
    load_preprocessing_config,
    preprocess_lightcurve_file,
)
from astrotransit.search.bls import search_bls_from_preprocessing
from astrotransit.search.config import load_search_config

from ..core.config import settings

logger = logging.getLogger(__name__)

# Process-local model singleton (loaded once when first needed).
_MODEL_LOCK = threading.Lock()
_MODEL_SERVICE: AstroNetInferenceService | None = None
_MODEL_LOAD_ERROR: dict[str, Any] | None = None

# In-memory analysis store (process-local). No raw FITS bytes stored.
_STORE_LOCK = threading.Lock()
_ANALYSES: dict[str, dict[str, Any]] = {}
_ANALYSIS_BY_INPUT: dict[tuple[str, int], str] = {}  # (sha256, kepid) -> analysis_id


class AnalysisInputError(ValueError):
    """Invalid user input / validation failure."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "invalid_input",
        context: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.context = context or {}


class AnalysisProcessingError(RuntimeError):
    """Processing failure after validation."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "processing_error",
        context: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.context = context or {}


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _safe_model_unavailable(
    reason: str, diagnostics: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "score": None,
        "score_name": None,
        "model_name": "experimental_astronet_tf2_phase5_external_checkpoint",
        "checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
        "error_code": "model_unavailable",
        "reason": reason,
        "diagnostics": diagnostics or {},
        "experimental": True,
        "scientifically_validated": False,
        "validation_note": (
            "Experimental raw model output only; not a scientifically validated "
                "planet probability and not calibrated for ASTROTRANSIT domain decisions."
        ),
    }


def get_model_service() -> AstroNetInferenceService:
    """Load verified model once per process."""
    global _MODEL_SERVICE, _MODEL_LOAD_ERROR
    if _MODEL_SERVICE is not None:
        return _MODEL_SERVICE
    with _MODEL_LOCK:
        if _MODEL_SERVICE is not None:
            return _MODEL_SERVICE
        try:
            _MODEL_SERVICE = AstroNetInferenceService(
                DEFAULT_PHASE5_CHECKPOINT,
                expected_sha256=PHASE5_BEST_CHECKPOINT_SHA256,
            )
            _MODEL_LOAD_ERROR = None
            logger.info("Loaded verified AstroNet checkpoint for analysis service")
            return _MODEL_SERVICE
        except AstroNetInferenceError as exc:
            _MODEL_LOAD_ERROR = {
                "code": exc.code,
                "message": exc.message,
                "diagnostics": _json_safe(exc.diagnostics),
            }
            raise


def get_model_status() -> dict[str, Any]:
    try:
        svc = get_model_service()
        return {
            "model_loadable": True,
            "model_checkpoint_sha256": svc.model_metadata.get("checkpoint_sha256"),
            "error": None,
        }
    except Exception as exc:
        err = _MODEL_LOAD_ERROR or {"message": str(exc)}
        return {
            "model_loadable": False,
            "model_checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
            "error": err,
        }


def _validate_upload(filename: str | None, content: bytes, kepid: int) -> dict[str, Any]:
    if not filename:
        raise AnalysisInputError("FITS filename is required", error_type="invalid_upload")
    suffix = Path(filename).suffix.lower()
    if suffix not in {s.lower() for s in settings.allowed_fits_suffixes}:
        raise AnalysisInputError(
            f"Unsupported file type '{suffix}'. Allowed: {settings.allowed_fits_suffixes}",
            error_type="invalid_file_type",
            context={"filename": filename, "allowed_suffixes": settings.allowed_fits_suffixes},
        )
    if len(content) == 0:
        raise AnalysisInputError("Uploaded file is empty", error_type="invalid_upload")
    if len(content) > settings.max_upload_bytes:
        raise AnalysisInputError(
            f"Uploaded file too large ({len(content)} bytes). "
            f"Max is {settings.max_upload_bytes} bytes.",
            error_type="file_too_large",
            context={"size_bytes": len(content), "max_upload_bytes": settings.max_upload_bytes},
        )
    if not isinstance(kepid, int) or kepid <= 0:
        raise AnalysisInputError("kepid must be a positive integer", error_type="invalid_kepid")
    return {
        "filename": filename,
        "size_bytes": len(content),
        "kepid": kepid,
        "sha256": _sha256_bytes(content),
    }


def _candidate_to_response(candidate: Any) -> dict[str, Any]:
    d = candidate.to_dict()
    # Keep explicit discovery fields; avoid leaking local paths from provenance.
    prov = dict(d.get("provenance") or {})
    return {
        "candidate_id": d["candidate_id"],
        "target_id": d.get("target_id"),
        "period_days": d["period_days"],
        "epoch_bkjd": d["epoch_bkjd"],
        "duration_hours": d["duration_hours"],
        "power": d["power"],
        "depth": d["depth"],
        "snr": d.get("snr"),
        "n_transits_observed": d.get("n_transits_observed"),
        "n_points_in_transit": d.get("n_points_in_transit"),
        "quality_flags": list(d.get("quality_flags") or []),
        "ambiguity_flags": list(d.get("ambiguity_flags") or []),
        "provenance": _json_safe(prov),
    }


def _extraction_status(result: Any) -> dict[str, Any]:
    meta = dict(getattr(result, "metadata", None) or {})
    # Remove bulky/non-JSON-safe arrays if any; extraction metadata is scalar-heavy.
    safe_meta = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            safe_meta[k] = v
        elif isinstance(v, (list, dict)):
            safe_meta[k] = _json_safe(v)
        else:
            safe_meta[k] = _json_safe(v)
    return {
        "status": result.status,
        "exclusion_reason": result.exclusion_reason,
        "metadata": safe_meta,
    }


def _adapter_status(result: AdapterResult | AdapterFailure) -> dict[str, Any]:
    if isinstance(result, AdapterFailure) or getattr(result, "status", None) == "failed":
        return {
            "status": "failed",
            "error_code": getattr(result, "error_code", "adapter_failed"),
            "reason": getattr(result, "reason", "adapter failed"),
            "diagnostics": _json_safe(getattr(result, "diagnostics", {}) or {}),
            "config_hash": (getattr(result, "provenance", {}) or {}).get("config_hash"),
        }
    return {
        "status": "ok",
        "error_code": None,
        "reason": None,
        "diagnostics": {
            "global": _json_safe(asdict(result.global_diagnostics)),
            "local": _json_safe(asdict(result.local_diagnostics)),
        },
        "config_hash": (result.provenance or {}).get("config_hash"),
    }


def _inference_status(
    result: InferenceResult | InferenceFailure | dict[str, Any],
) -> dict[str, Any]:
    if isinstance(result, dict):
        return result
    if isinstance(result, InferenceFailure) or getattr(result, "status", None) == "failed":
        return {
            "status": "failed",
            "score": None,
            "score_name": None,
            "model_name": "experimental_astronet_tf2_phase5_external_checkpoint",
            "checkpoint_sha256": getattr(result, "provenance", {}).get(
                "expected_sha256", PHASE5_BEST_CHECKPOINT_SHA256
            ),
            "error_code": getattr(result, "error_code", "inference_failed"),
            "reason": getattr(result, "reason", "inference failed"),
            "diagnostics": _json_safe(getattr(result, "diagnostics", {}) or {}),
            "experimental": True,
            "scientifically_validated": False,
            "validation_note": (
                "Experimental raw model output only; not a scientifically validated "
                "planet probability and not calibrated for ASTROTRANSIT domain decisions."
            ),
        }
    return {
        "status": "ok",
        "score": float(result.score),
        "score_name": result.score_name,
        "model_name": result.model_name,
        "checkpoint_sha256": result.checkpoint_sha256,
        "error_code": None,
        "reason": None,
        "diagnostics": {},
        "experimental": True,
        "scientifically_validated": False,
        "validation_note": (
            "Experimental raw model output only; not a scientifically validated "
                "planet probability and not calibrated for ASTROTRANSIT domain decisions."
        ),
    }


def _store_analysis(record: dict[str, Any]) -> None:
    with _STORE_LOCK:
        _ANALYSES[record["analysis_id"]] = record
        prov = record.get("provenance", {})
        key = (prov.get("input_sha256"), prov.get("kepid"))
        if key[0] and key[1] is not None:
            _ANALYSIS_BY_INPUT[(str(key[0]), int(key[1]))] = record["analysis_id"]


def get_analysis(analysis_id: str) -> dict[str, Any] | None:
    with _STORE_LOCK:
        rec = _ANALYSES.get(analysis_id)
        return json.loads(json.dumps(rec)) if rec is not None else None


def get_analysis_candidate(analysis_id: str, candidate_id: str) -> dict[str, Any] | None:
    rec = get_analysis(analysis_id)
    if rec is None:
        return None
    for cand in rec.get("candidates", []):
        if cand.get("candidate_id") == candidate_id:
            return cand
    return None


def run_fits_analysis(*, filename: str | None, content: bytes, kepid: int) -> dict[str, Any]:
    """Run the full scientific workflow for a single uploaded FITS file."""
    upload = _validate_upload(filename, content, kepid)

    # Avoid processing same uploaded file repeatedly for same target.
    with _STORE_LOCK:
        existing_id = _ANALYSIS_BY_INPUT.get((upload["sha256"], int(kepid)))
        if existing_id and existing_id in _ANALYSES:
            return json.loads(json.dumps(_ANALYSES[existing_id]))

    analysis_id = str(uuid.uuid4())
    created_utc = _utc_now()

    # Load configs (existing loaders). Do not mutate configs.
    try:
        preprocessing_config = load_preprocessing_config("preprocessing")
        search_config = load_search_config("search")
    except Exception as exc:
        raise AnalysisProcessingError(
            f"Failed to load configuration: {exc}",
            error_type="config_error",
            context={"stage": "config_load"},
        ) from exc

    adapter_config = AdapterConfig()
    extraction_config = DatasetConfig()

    provenance: dict[str, Any] = {
        "analysis_id": analysis_id,
        "created_utc": created_utc,
        "input_filename": upload["filename"],
        "input_sha256": upload["sha256"],
        "kepid": int(kepid),
        "preprocessing_config": _json_safe(asdict(preprocessing_config)),
        "search_config": _json_safe(asdict(search_config)),
        "dataset_extraction_config": _json_safe(asdict(extraction_config)),
        "adapter_config": _json_safe(adapter_config.to_dict()),
        "adapter_config_hash": adapter_config.config_hash(),
        "checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
        "checkpoint_path": str(DEFAULT_PHASE5_CHECKPOINT),
        "source_fits_sha256s": [upload["sha256"]],
        "notes": [
            "BLS discovery is independent and uses preprocessed combined observations only.",
            "No KOI ephemerides/labels/dispositions/D-011/D-014/catalogue metadata are used as "
            "CNN inputs.",
            "CNN score is experimental raw sigmoid output; not scientifically validated.",
        ],
    }

    with TemporaryDirectory(prefix="astrotransit_analysis_") as tmp:
        tmp_path = Path(tmp) / Path(upload["filename"]).name
        tmp_path.write_bytes(content)

        # 1) Validate FITS identity before preprocessing.
        try:
            identity = validate_fits_target_identity(tmp_path, expected_kepid=int(kepid))
        except FitsTargetIdentityError as exc:
            raise AnalysisInputError(
                str(exc),
                error_type="fits_identity_invalid",
                context={"status": exc.status, **_json_safe(exc.detail)},
            ) from exc
        except (FitsReadError, FileNotFoundError, OSError) as exc:
            raise AnalysisInputError(
                f"Invalid FITS file: {exc}",
                error_type="fits_invalid",
            ) from exc

        provenance["fits_identity_validation"] = _json_safe(identity)

        # 2) Preprocessing (existing approved pipeline).
        try:
            pre = preprocess_lightcurve_file(
                tmp_path, config=preprocessing_config, expected_kepid=int(kepid)
            )
        except FitsTargetIdentityError as exc:
            raise AnalysisInputError(
                str(exc),
                error_type="fits_identity_invalid",
                context={"status": exc.status, **_json_safe(exc.detail)},
            ) from exc
        except Exception as exc:
            raise AnalysisProcessingError(
                f"Preprocessing failed: {exc}",
                error_type="preprocessing_failed",
                context={"stage": "preprocessing"},
            ) from exc

        provenance["preprocessing_summary"] = _json_safe(pre.summary)
        provenance["source_fits_sha256s"] = (
            [pre.source_sha256] if pre.source_sha256 else [upload["sha256"]]
        )

        # 3) BLS discovery (independent; no KOI labels/ephemerides).
        try:
            bls_result = search_bls_from_preprocessing(pre, config=search_config)
        except Exception as exc:
            raise AnalysisProcessingError(
                f"BLS discovery failed: {exc}",
                error_type="bls_failed",
                context={"stage": "bls_discovery"},
            ) from exc

    # 4-8) Per-candidate processing. Discovery results are preserved regardless of
    # downstream failures.
    candidate_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # Load model once (if possible). If unavailable, BLS candidates are still returned.
    model_service: AstroNetInferenceService | None = None
    model_error: dict[str, Any] | None = None
    try:
        model_service = get_model_service()
    except Exception as exc:
        model_error = {"code": getattr(exc, "code", "model_load_failed"), "message": str(exc)}
        errors.append({"stage": "model_load", **model_error})

    for candidate in bls_result.candidates:
        cand_response = _candidate_to_response(candidate)
        cand_provenance: dict[str, Any] = {
            "analysis_id": analysis_id,
            "kepid": int(kepid),
            "candidate_id": candidate.candidate_id,
            "source_fits_sha256": pre.source_sha256,
            "preprocessing_config_hash": None,
            "search_config": _json_safe(asdict(search_config)),
            "adapter_config_hash": adapter_config.config_hash(),
            "checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
        }

        # 5) Existing extraction logic (BLS-derived ephemerides only).
        try:
            extraction = extract_candidate(
                candidate,
                pre,
                extraction_config,
                extra_metadata={
                    "analysis_id": analysis_id,
                    "workflow_stage": "phase11_orchestration",
                },
            )
            extraction_out = _extraction_status(extraction)
        except Exception as exc:
            extraction_out = {
                "status": "failed",
                "exclusion_reason": f"extraction_exception:{type(exc).__name__}",
                "metadata": {"error": str(exc)},
            }
            errors.append(
                {
                    "stage": "extraction",
                    "candidate_id": candidate.candidate_id,
                    "message": str(exc),
                }
            )

        # 6) Adapter (BLS ephemerides only; no KOI/D-011/D-014 inputs).
        adapter_out: dict[str, Any]
        adapter_result: AdapterResult | AdapterFailure | None = None
        try:
            adapter_result = build_astronet_views(
                combined_time_bkjd=pre.combined_time_bkjd,
                combined_flux=pre.combined_flux,
                period_days=float(candidate.period_days),
                epoch_bkjd=float(candidate.epoch_bkjd),
                duration_hours=float(candidate.duration_hours),
                candidate_id=str(candidate.candidate_id),
                kepid=int(kepid),
                provenance={
                    "analysis_id": analysis_id,
                    "source_fits_sha256": pre.source_sha256,
                    "source_fits_sha256s": [pre.source_sha256] if pre.source_sha256 else [],
                    "bls_candidate_provenance": _json_safe(candidate.provenance),
                },
                config=adapter_config,
            )
            adapter_out = _adapter_status(adapter_result)
        except Exception as exc:
            adapter_out = {
                "status": "failed",
                "error_code": "adapter_exception",
                "reason": f"adapter_exception:{type(exc).__name__}:{exc}",
                "diagnostics": {},
                "config_hash": adapter_config.config_hash(),
            }
            errors.append(
                {
                    "stage": "adapter",
                    "candidate_id": candidate.candidate_id,
                    "message": str(exc),
                }
            )

        # 7) Inference (only when adapter succeeded).
        if adapter_out["status"] != "ok" or not isinstance(adapter_result, AdapterResult):
            inference_out = {
                "status": "not_run",
                "score": None,
                "score_name": None,
                "model_name": "experimental_astronet_tf2_phase5_external_checkpoint",
                "checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
                "error_code": "adapter_not_ok",
                "reason": "Inference not run because adapter did not produce valid views.",
                "diagnostics": {},
                "experimental": True,
                "scientifically_validated": False,
                "validation_note": (
                    "Experimental raw model output only; not a scientifically validated "
                "planet probability and not calibrated for ASTROTRANSIT domain decisions."
                ),
            }
        elif model_service is None:
            inference_out = _safe_model_unavailable(
                "Verified CNN model could not be loaded; BLS discovery result preserved.",
                diagnostics=model_error or {},
            )
        else:
            try:
                pred = model_service.predict_adapter_result(adapter_result)
                inference_out = _inference_status(pred)
            except Exception as exc:
                inference_out = {
                    "status": "failed",
                    "score": None,
                    "score_name": None,
                    "model_name": "experimental_astronet_tf2_phase5_external_checkpoint",
                    "checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
                    "error_code": "inference_exception",
                    "reason": f"inference_exception:{type(exc).__name__}:{exc}",
                    "diagnostics": {},
                    "experimental": True,
                    "scientifically_validated": False,
                    "validation_note": (
                        "Experimental raw model output only; not a scientifically validated "
                "planet probability and not calibrated for ASTROTRANSIT domain decisions."
                    ),
                }
                errors.append(
                    {
                        "stage": "inference",
                        "candidate_id": candidate.candidate_id,
                        "message": str(exc),
                    }
                )

        candidate_results.append(
            {
                "candidate_id": candidate.candidate_id,
                "kepid": int(kepid),
                "discovery": cand_response,
                "extraction": extraction_out,
                "adapter": adapter_out,
                "inference": inference_out,
                "provenance": _json_safe(cand_provenance),
            }
        )

    response = {
        "analysis_id": analysis_id,
        "status": "completed",
        "scientific_validation_status": "not_scientifically_validated",
        "message": (
            "Analysis completed. Discovery candidates are BLS results; CNN scores are experimental "
            "raw model outputs and are not scientifically validated."
        ),
        "provenance": _json_safe(provenance),
        "discovery_status": "ok" if bls_result.candidates else "no_candidates",
        "discovery_warning_count": len(bls_result.warnings),
        "discovery_warnings": list(bls_result.warnings),
        "candidate_count": len(candidate_results),
        "candidates": candidate_results,
        "errors": _json_safe(errors),
    }
    _store_analysis(response)
    return json.loads(json.dumps(response))
