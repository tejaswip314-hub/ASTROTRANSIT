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
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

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
    PHASE5_BEST_CHECKPOINT_SHA256,
    AstroNetInferenceError,
    AstroNetInferenceService,
    InferenceFailure,
    InferenceResult,
)
from astrotransit.preprocessing.combined import combine_preprocessing_results
from astrotransit.preprocessing.pipeline import (
    load_preprocessing_config,
    preprocess_lightcurve_file,
)
from astrotransit.search.bls import search_bls_from_preprocessing
from astrotransit.search.config import load_search_config

from ..core.config import settings
from ..core.public_demo import require_execution_enabled
from .model_status import (
    get_model_status as _get_central_model_status,
)
from .model_status import (
    resolve_serving_checkpoint_path,
    resolve_serving_expected_sha256,
)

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
    # Phase 23B: never load TensorFlow/the CNN in public demo mode (no
    # analysis can be triggered there anyway; this is the service-layer
    # backstop). Status queries peek via peek_model_load_state and are
    # unaffected.
    require_execution_enabled("model_loading")
    global _MODEL_SERVICE, _MODEL_LOAD_ERROR
    if _MODEL_SERVICE is not None:
        return _MODEL_SERVICE
    with _MODEL_LOCK:
        if _MODEL_SERVICE is not None:
            return _MODEL_SERVICE
        try:
            _MODEL_SERVICE = AstroNetInferenceService(
                resolve_serving_checkpoint_path(),
                expected_sha256=resolve_serving_expected_sha256(),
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


def peek_model_load_state() -> dict[str, Any]:
    """Report serving-singleton load state WITHOUT triggering a load.

    Used by the central model-status service so status queries stay cheap
    and side-effect free. The model still loads lazily, exactly as before,
    on the first actual inference via :func:`get_model_service`.
    """
    if _MODEL_SERVICE is not None:
        metadata = getattr(_MODEL_SERVICE, "model_metadata", {}) or {}
        return {
            "loaded": True,
            "load_error": None,
            "loaded_checkpoint_sha256": metadata.get("checkpoint_sha256"),
        }
    return {
        "loaded": False,
        "load_error": _MODEL_LOAD_ERROR,
        "loaded_checkpoint_sha256": None,
    }


def get_model_status() -> dict[str, Any]:
    """Legacy model-status summary, derived from the central status service.

    Backward-compatible shape (``model_loadable`` /
    ``model_checkpoint_sha256`` / ``error``). Unlike the previous
    implementation this never triggers model loading: ``model_loadable``
    is true only when loadability is actually verified (model currently
    loaded in this process).
    """
    serving = _get_central_model_status().serving_model
    return {
        "model_loadable": serving.loadable is True,
        "model_checkpoint_sha256": (
            serving.checkpoint_sha256 or serving.expected_checkpoint_sha256
        ),
        "error": serving.load_error,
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
    # Never leak local filesystem paths to API responses.
    if meta.get("source_fits_path"):
        meta["source_fits_path"] = Path(str(meta["source_fits_path"])).name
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
        # Bounded storage (Phase 22): evict oldest records past the cap so a
        # long-running process cannot grow without bound. Evicted analyses
        # simply become 404s; nothing is persisted across restarts anyway.
        cap = max(1, int(settings.max_stored_analyses))
        while len(_ANALYSES) > cap:
            oldest_id = next(iter(_ANALYSES))
            del _ANALYSES[oldest_id]
            stale = [k for k, v in _ANALYSIS_BY_INPUT.items() if v == oldest_id]
            for stale_key in stale:
                del _ANALYSIS_BY_INPUT[stale_key]


def get_analysis(analysis_id: str) -> dict[str, Any] | None:
    # Phase 23B: stored-analysis retrieval is disabled in public demo mode
    # (no public analyses can be created there; fail closed rather than
    # disclosing execution results). get_analysis_candidate delegates here.
    require_execution_enabled("analysis_retrieval")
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


def _load_configs() -> tuple[Any, Any]:
    """Load approved preprocessing/search configs (existing loaders)."""
    try:
        preprocessing_config = load_preprocessing_config("preprocessing")
        search_config = load_search_config("search")
    except Exception as exc:
        raise AnalysisProcessingError(
            f"Failed to load configuration: {exc}",
            error_type="config_error",
            context={"stage": "config_load"},
        ) from exc
    return preprocessing_config, search_config


def _load_model_or_none(errors: list[dict[str, Any]]) -> tuple[Any, dict[str, Any] | None]:
    """Load the verified model once. On failure, record and return None so
    BLS discovery results are still preserved."""
    try:
        return get_model_service(), None
    except Exception as exc:
        model_error = {"code": getattr(exc, "code", "model_load_failed"), "message": str(exc)}
        errors.append({"stage": "model_load", **model_error})
        return None, model_error


def _source_shas(pre: Any) -> list[str]:
    """Source FITS SHA-256 list for a single-file or combined result."""
    summary = getattr(pre, "summary", None) or {}
    shas = summary.get("source_fits_sha256s") if isinstance(summary, dict) else None
    if shas:
        return [str(s) for s in shas if s]
    sha = getattr(pre, "source_sha256", None)
    return [str(sha)] if sha else []


StageCallback = Callable[[str, dict[str, Any]], None]


def _notify_stage(callback: StageCallback | None, stage: str, detail: dict[str, Any]) -> None:
    """Invoke an optional stage callback; failures never affect science."""
    if callback is None:
        return
    try:
        callback(stage, detail)
    except Exception:  # noqa: BLE001 - observer must not break the pipeline
        logger.debug("stage callback failed for stage=%s", stage, exc_info=True)


def _process_candidates(
    *,
    bls_result: Any,
    pre: Any,
    kepid: int,
    analysis_id: str,
    search_config: Any,
    adapter_config: Any,
    extraction_config: Any,
    stage_callback: StageCallback | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extraction -> adapter -> inference for every BLS candidate.

    ``pre`` may be a single-file PreprocessingResult or a combined
    (unified D-008) CombinedPreprocessingResult; both expose the combined
    observation arrays used here. Discovery candidates are preserved
    regardless of downstream stage failures. Inference runs once per
    candidate (never per source file).
    """
    candidate_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    source_shas = _source_shas(pre)
    source_sha = getattr(pre, "source_sha256", None)
    model_service, model_error = _load_model_or_none(errors)

    for cand_index, candidate in enumerate(bls_result.candidates):
        _notify_stage(
            stage_callback,
            "extracting",
            {
                "candidate_id": candidate.candidate_id,
                "candidate_index": cand_index + 1,
                "candidate_count": len(bls_result.candidates),
            },
        )
        cand_response = _candidate_to_response(candidate)
        cand_provenance: dict[str, Any] = {
            "analysis_id": analysis_id,
            "kepid": int(kepid),
            "candidate_id": candidate.candidate_id,
            "source_fits_sha256": source_sha,
            "source_fits_sha256s": source_shas,
            "preprocessing_config_hash": None,
            "search_config": _json_safe(asdict(search_config)),
            "adapter_config_hash": adapter_config.config_hash(),
            "checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
        }

        # Existing extraction logic (BLS-derived ephemerides only).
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

        # Adapter (BLS ephemerides only; no KOI/D-011/D-014 inputs).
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
                    "source_fits_sha256": source_sha,
                    "source_fits_sha256s": source_shas,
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

        # Inference (only when adapter succeeded).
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
            _notify_stage(
                stage_callback,
                "inferring",
                {
                    "candidate_id": candidate.candidate_id,
                    "candidate_index": cand_index + 1,
                    "candidate_count": len(bls_result.candidates),
                },
            )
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

    return candidate_results, errors


def _sanitize_combined_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Strip local paths from a CombinedPreprocessingResult summary."""
    clean: dict[str, Any] = {}
    for key in (
        "discovery_mode",
        "kepid",
        "n_source_files",
        "source_fits_sha256s",
        "quarters",
        "n_combined_observations",
        "discovery_input_hash",
    ):
        if key in summary:
            clean[key] = _json_safe(summary[key])
    reports = []
    for rep in summary.get("source_identity_reports", []) or []:
        if not isinstance(rep, dict):
            continue
        reports.append(
            {
                "source_sha256": rep.get("source_sha256"),
                "observed_kepid": rep.get("observed_kepid"),
                "expected_kepid": rep.get("expected_kepid"),
                "validated": rep.get("validated"),
                "status": rep.get("status"),
                "mode": rep.get("mode"),
            }
        )
    clean["source_identity_reports"] = reports
    return clean


def run_fits_analysis(*, filename: str | None, content: bytes, kepid: int) -> dict[str, Any]:
    """Run the full scientific workflow for a single uploaded FITS file."""
    require_execution_enabled("fits_analysis")
    upload = _validate_upload(filename, content, kepid)

    # Avoid processing same uploaded file repeatedly for same target.
    with _STORE_LOCK:
        existing_id = _ANALYSIS_BY_INPUT.get((upload["sha256"], int(kepid)))
        if existing_id and existing_id in _ANALYSES:
            return json.loads(json.dumps(_ANALYSES[existing_id]))

    analysis_id = str(uuid.uuid4())
    created_utc = _utc_now()

    # Load configs (existing loaders). Do not mutate configs.
    preprocessing_config, search_config = _load_configs()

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
        "checkpoint_path": str(resolve_serving_checkpoint_path()),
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

    # 4-8) Per-candidate processing via shared helper (Phase 14 refactor;
    # behavior identical to the previous inline implementation).
    candidate_results, errors = _process_candidates(
        bls_result=bls_result,
        pre=pre,
        kepid=int(kepid),
        analysis_id=analysis_id,
        search_config=search_config,
        adapter_config=adapter_config,
        extraction_config=extraction_config,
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


def _clean_outcome_error(message: str, path: Path) -> str:
    """Remove local temp paths from a per-file outcome error message."""
    return message.replace(str(path), path.name).replace(str(path.parent), "<tmp>")[:500]


def _failed_multi_response(
    *,
    analysis_id: str,
    kepid: int,
    provenance: dict[str, Any],
    errors: list[dict[str, Any]],
    message: str,
) -> dict[str, Any]:
    return {
        "analysis_id": analysis_id,
        "status": "failed",
        "scientific_validation_status": "not_scientifically_validated",
        "message": message,
        "provenance": _json_safe(provenance),
        "discovery_status": "failed",
        "discovery_warning_count": 0,
        "discovery_warnings": [],
        "candidate_count": 0,
        "candidates": [],
        "errors": _json_safe(errors),
    }


def _record_unified_failure(
    outcomes: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    outcome: dict[str, Any],
    filename: str,
    stage: str,
    exc: Exception,
    path: Path,
) -> None:
    message = _clean_outcome_error(str(exc), path)
    outcome.update(status="failed", stage=stage, error=message)
    outcomes.append(outcome)
    errors.append({"stage": stage, "filename": filename, "message": message})


def run_multi_fits_analysis(
    *,
    files: list[dict[str, Any]],
    kepid: int,
    stage_callback: StageCallback | None = None,
) -> dict[str, Any]:
    """Unified D-008 multi-file analysis (Phase 14).

    Each FITS file is identity-validated and preprocessed independently
    (existing approved pipeline), valid observations are combined with
    ``combine_preprocessing_results``, and ONE BLS search is run on the
    combined observations. Extraction/adapter/inference then run once per
    unified candidate via the shared Phase 11 helper. Per-file failures are
    recorded in provenance ``unified_file_outcomes`` and never abort other
    files; if no valid combined observations remain, a structured failed
    response is returned (not stored).
    """
    require_execution_enabled("multi_fits_analysis")
    if not isinstance(kepid, int) or kepid <= 0:
        raise AnalysisInputError("kepid must be a positive integer", error_type="invalid_kepid")
    if not files:
        raise AnalysisInputError("At least one FITS file is required", error_type="invalid_upload")

    analysis_id = str(uuid.uuid4())
    created_utc = _utc_now()
    preprocessing_config, search_config = _load_configs()
    adapter_config = AdapterConfig()
    extraction_config = DatasetConfig()

    # Validate uploads and dedupe identical content (by SHA-256).
    outcomes: list[dict[str, Any]] = []
    unique_uploads: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    for entry in files:
        filename = entry.get("filename")
        content = entry.get("content") or b""
        quarter = entry.get("quarter")
        try:
            upload = _validate_upload(filename, content, kepid)
        except AnalysisInputError as exc:
            outcomes.append(
                {
                    "filename": str(filename),
                    "sha256": None,
                    "quarter": quarter,
                    "status": "failed",
                    "stage": "validation",
                    "error": str(exc),
                }
            )
            continue
        if upload["sha256"] in seen_sha:
            outcomes.append(
                {
                    "filename": upload["filename"],
                    "sha256": upload["sha256"],
                    "quarter": quarter,
                    "status": "skipped_duplicate",
                    "stage": None,
                    "error": None,
                }
            )
            continue
        seen_sha.add(upload["sha256"])
        unique_uploads.append({**upload, "content": content, "quarter": quarter})

    all_shas = sorted(seen_sha)
    discovery_key = _sha256_bytes(
        json.dumps(
            {"kepid": int(kepid), "source_fits_sha256s": all_shas}, sort_keys=True
        ).encode("utf-8")
    )

    provenance: dict[str, Any] = {
        "analysis_id": analysis_id,
        "created_utc": created_utc,
        "input_filename": ";".join(u["filename"] for u in unique_uploads) or "unified_multifits",
        "input_sha256": discovery_key,
        "kepid": int(kepid),
        "preprocessing_config": _json_safe(asdict(preprocessing_config)),
        "search_config": _json_safe(asdict(search_config)),
        "dataset_extraction_config": _json_safe(asdict(extraction_config)),
        "adapter_config": _json_safe(adapter_config.to_dict()),
        "adapter_config_hash": adapter_config.config_hash(),
        "checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
        "checkpoint_path": str(resolve_serving_checkpoint_path()),
        "source_fits_sha256s": all_shas,
        "discovery_mode": "unified_d008",
        "notes": [
            "Unified D-008: each quarter/segment preprocessed independently, valid "
            "observations combined chronologically, one BLS search on combined observations.",
            "No interpolation across quarter/segment boundaries "
            "(max_interpolation_gap_days=0.0); timestamps, quarters, segments and gaps preserved.",
            "BLS discovery is independent; no KOI ephemerides/labels/dispositions/"
            "D-011/D-014/catalogue metadata are used as CNN inputs.",
            "CNN score is experimental raw sigmoid output; not scientifically validated.",
        ],
    }

    errors: list[dict[str, Any]] = []
    pre_results: list[Any] = []

    with TemporaryDirectory(prefix="astrotransit_unified_") as tmp:
        tmp_root = Path(tmp)
        for idx, upload in enumerate(unique_uploads):
            tmp_path = tmp_root / f"{idx:03d}_{Path(upload['filename']).name}"
            tmp_path.write_bytes(upload["content"])
            outcome: dict[str, Any] = {
                "filename": upload["filename"],
                "sha256": upload["sha256"],
                "quarter": upload.get("quarter"),
                "status": "processed",
                "stage": None,
                "error": None,
            }
            # 1) FITS identity validation (per file).
            try:
                validate_fits_target_identity(tmp_path, expected_kepid=int(kepid))
            except FitsTargetIdentityError as exc:
                _record_unified_failure(
                    outcomes, errors, outcome, upload["filename"], "fits_identity", exc, tmp_path
                )
                continue
            except (FitsReadError, FileNotFoundError, OSError) as exc:
                _record_unified_failure(
                    outcomes, errors, outcome, upload["filename"], "fits_read", exc, tmp_path
                )
                continue

            # 2) Independent per-file preprocessing (existing approved pipeline).
            _notify_stage(
                stage_callback,
                "preprocessing",
                {
                    "filename": upload["filename"],
                    "quarter": upload.get("quarter"),
                    "file_index": idx + 1,
                    "file_count": len(unique_uploads),
                },
            )
            try:
                pre = preprocess_lightcurve_file(
                    tmp_path, config=preprocessing_config, expected_kepid=int(kepid)
                )
            except FitsTargetIdentityError as exc:
                _record_unified_failure(
                    outcomes, errors, outcome, upload["filename"], "fits_identity", exc, tmp_path
                )
                continue
            except Exception as exc:
                _record_unified_failure(
                    outcomes, errors, outcome, upload["filename"], "preprocessing", exc, tmp_path
                )
                continue

            if outcome["quarter"] is None:
                outcome["quarter"] = pre.quarter_header
            outcomes.append(outcome)
            pre_results.append(pre)

        provenance["unified_file_outcomes"] = _json_safe(outcomes)

        if not pre_results:
            provenance["unified_coverage"] = {
                "discovery_mode": "unified_d008",
                "quarters_represented": [],
                "n_combined_observations": 0,
                "n_segments": 0,
            }
            return _failed_multi_response(
                analysis_id=analysis_id,
                kepid=int(kepid),
                provenance=provenance,
                errors=errors,
                message=(
                    "Unified multi-quarter analysis failed: no input file passed "
                    "FITS identity validation and preprocessing. See provenance "
                    "unified_file_outcomes for per-file reasons."
                ),
            )

        # 3) Combine valid observations (existing D-008 implementation).
        try:
            combined = combine_preprocessing_results(pre_results)
        except Exception as exc:
            errors.append(
                {
                    "stage": "unified_combination",
                    "message": _clean_outcome_error(str(exc), tmp_root),
                }
            )
            provenance["unified_coverage"] = {
                "discovery_mode": "unified_d008",
                "quarters_represented": [],
                "n_combined_observations": 0,
                "n_segments": 0,
            }
            return _failed_multi_response(
                analysis_id=analysis_id,
                kepid=int(kepid),
                provenance=provenance,
                errors=errors,
                message=f"Unified multi-quarter analysis failed during combination: {exc}",
            )

        combined_summary = _sanitize_combined_summary(combined.summary or {})
        provenance["preprocessing_summary"] = combined_summary
        provenance["source_fits_sha256s"] = combined_summary.get("source_fits_sha256s", all_shas)
        provenance["input_sha256"] = combined.source_sha256 or discovery_key

        n_combined = int(len(combined.combined_time_bkjd))
        quarters_represented = (
            sorted({int(q) for q in np.unique(combined.combined_quarter).tolist()})
            if n_combined
            else []
        )
        n_segments = (
            int(len(np.unique(combined.combined_segment_id))) if n_combined else 0
        )
        n_gaps = 0
        if n_combined > 1:
            diffs = np.diff(np.asarray(combined.combined_time_bkjd, dtype=np.float64))
            n_gaps = int(np.sum(diffs > float(preprocessing_config.segment_gap_days)))
        provenance["unified_coverage"] = {
            "discovery_mode": "unified_d008",
            "quarters_represented": quarters_represented,
            "n_combined_observations": n_combined,
            "n_segments": n_segments,
            "n_gaps_over_segment_threshold": n_gaps,
            "discovery_input_hash": combined_summary.get("discovery_input_hash"),
        }

        if n_combined == 0:
            errors.append(
                {
                    "stage": "unified_combination",
                    "message": "no valid combined observations after preprocessing",
                }
            )
            return _failed_multi_response(
                analysis_id=analysis_id,
                kepid=int(kepid),
                provenance=provenance,
                errors=errors,
                message=(
                    "Unified multi-quarter analysis failed: preprocessing produced "
                    "zero valid combined observations."
                ),
            )

        # 4) ONE unified BLS search on combined observations (existing algorithm).
        _notify_stage(
            stage_callback,
            "searching",
            {"n_combined_observations": n_combined, "quarters_represented": quarters_represented},
        )
        try:
            bls_result = search_bls_from_preprocessing(combined, config=search_config)
        except Exception as exc:
            errors.append({"stage": "bls_discovery", "message": str(exc)})
            return _failed_multi_response(
                analysis_id=analysis_id,
                kepid=int(kepid),
                provenance=provenance,
                errors=errors,
                message=f"Unified BLS discovery failed: {exc}",
            )

    # 5-8) Extraction/adapter/inference once per unified candidate.
    candidate_results, cand_errors = _process_candidates(
        bls_result=bls_result,
        pre=combined,
        kepid=int(kepid),
        analysis_id=analysis_id,
        search_config=search_config,
        adapter_config=adapter_config,
        extraction_config=extraction_config,
        stage_callback=stage_callback,
    )
    errors.extend(cand_errors)

    response = {
        "analysis_id": analysis_id,
        "status": "completed",
        "scientific_validation_status": "not_scientifically_validated",
        "message": (
            "Unified D-008 analysis completed across combined multi-quarter observations. "
            "Discovery candidates are BLS results from the combined series; CNN scores are "
            "experimental raw model outputs and are not scientifically validated."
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
