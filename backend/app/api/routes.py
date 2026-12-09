"""FastAPI routes exposing existing ASTROTRANSIT artifacts and analysis workflow."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import JSONResponse

from ..core.config import settings
from ..core.public_demo import (
    PUBLIC_DEMO_MODE_ERROR_TYPE,
    PUBLIC_DEMO_MODE_MESSAGE,
    PublicDemoModeDisabled,
    is_public_demo_mode,
)
from ..core.runtime import START_TIME
from ..schemas import (
    AnalysisResultResponse,
    CandidateAnalysisResult,
    CandidatesResponse,
    DatasetsInfoResponse,
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
    ReadinessResponse,
    TargetAnalysisJobResponse,
    TargetAnalysisResponse,
    TargetAvailabilityResponse,
    TargetSearchResponse,
)
from ..services.analysis import (
    AnalysisInputError,
    AnalysisProcessingError,
    get_analysis,
    get_analysis_candidate,
    run_fits_analysis,
)
from ..services.artifacts import (
    get_candidates,
    get_datasets_info,
    get_health,
    get_metrics,
    get_readiness,
)
from ..services.target_retrieval import (
    TargetAvailabilityError,
    TargetInputError,
    TargetLimitError,
    TargetRetrievalDisabled,
    get_target_analysis_job,
    get_target_availability,
    run_target_analysis,
    search_targets,
    start_target_analysis_job,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _error(
    status_code: int, detail: str, error_type: str, context: dict[str, Any] | None = None
) -> JSONResponse:
    payload = ErrorResponse(detail=detail, error_type=error_type, context=context or {})
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _public_demo_error() -> JSONResponse:
    """Structured 403 for every operation disabled in public demo mode."""
    return _error(
        403,
        PUBLIC_DEMO_MODE_MESSAGE,
        PUBLIC_DEMO_MODE_ERROR_TYPE,
        {"public_demo_mode": True},
    )


def _public_demo_exc_error(exc: PublicDemoModeDisabled) -> JSONResponse:
    return _error(403, str(exc), exc.error_type, exc.context)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return get_health(START_TIME)


@router.get("/ready", response_model=ReadinessResponse)
def ready() -> ReadinessResponse:
    # Unified Phase 21 contract: readiness derives from the same central
    # model-status service as /health and /metrics.
    return get_readiness()


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    return get_metrics()


@router.get("/datasets/info", response_model=DatasetsInfoResponse)
def datasets_info() -> DatasetsInfoResponse:
    return get_datasets_info()


@router.get("/candidates")
def candidates() -> list[dict[str, Any]]:
    """Return traceable candidate records.

    Returns an empty list when no verified discovery artifact exists.
    This avoids exposing frontend demo catalogue rows as pipeline discoveries.
    """
    result: CandidatesResponse = get_candidates()
    if result.status != "verified":
        logger.info("Candidates unavailable: %s; notes=%s", result.status, result.notes)
    return [c.model_dump() for c in result.candidates]


@router.post("/predict")
async def predict(file: UploadFile | None = File(default=None)) -> JSONResponse:  # noqa: B008
    """Prediction endpoint.

    Disabled until a verified, compatible model artifact exists.
    Never simulates a prediction.
    """
    if is_public_demo_mode():
        return _public_demo_error()
    _ = file  # not read; no model available
    return _error(
        status_code=503,
        detail=(
            "Prediction unavailable: no verified trained model artifact is present. "
            "The 1D CNN has not been trained/verified; this endpoint does not simulate predictions."
        ),
        error_type="model_unavailable",
        context={
            "model_loaded": False,
            "status": "no_verified_artefact_available",
            "required": [
                "verified_model_artifact",
                "verified_metrics_artifact",
                "compatible_preprocessing_config",
            ],
        },
    )


@router.post("/analysis/fits", response_model=AnalysisResultResponse)
async def analyze_fits(
    file: UploadFile = File(...),  # noqa: B008
    kepid: int = Form(...),
) -> JSONResponse | AnalysisResultResponse:
    """Run FITS -> preprocessing -> BLS -> extraction -> adapter -> CNN inference.

    Synchronous workflow. Returns structured per-candidate results; downstream
    adapter/inference failures do not erase BLS discovery candidates.
    """
    if is_public_demo_mode():
        return _public_demo_error()
    try:
        # Bounded read backstop (the Content-Length middleware rejects
        # oversized requests before parsing; this caps actual bytes read).
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > settings.max_upload_bytes:
                return _error(
                    413,
                    "Uploaded file exceeds the maximum allowed size "
                    f"({settings.max_upload_bytes} bytes).",
                    "file_too_large",
                    {"max_upload_bytes": int(settings.max_upload_bytes)},
                )
            chunks.append(chunk)
        content = b"".join(chunks)
    except Exception:
        logger.exception("Failed to read uploaded file")
        return _error(400, "Failed to read uploaded file.", "invalid_upload")

    try:
        result = run_fits_analysis(filename=file.filename, content=content, kepid=int(kepid))
        return AnalysisResultResponse(**result)
    except PublicDemoModeDisabled as exc:
        return _public_demo_exc_error(exc)
    except AnalysisInputError as exc:
        return _error(400, str(exc), exc.error_type, exc.context)
    except AnalysisProcessingError as exc:
        return _error(422, str(exc), exc.error_type, exc.context)
    except Exception:
        logger.exception("Unhandled analysis failure")
        return _error(500, "Internal analysis failure", "internal_error", {})


@router.get("/analysis/{analysis_id}", response_model=AnalysisResultResponse)
def get_analysis_result(analysis_id: str) -> JSONResponse | AnalysisResultResponse:
    if is_public_demo_mode():
        return _public_demo_error()
    try:
        result = get_analysis(analysis_id)
    except PublicDemoModeDisabled as exc:
        return _public_demo_exc_error(exc)
    if result is None:
        return _error(404, "Analysis not found", "not_found", {"analysis_id": analysis_id})
    return AnalysisResultResponse(**result)


@router.get(
    "/analysis/{analysis_id}/candidates/{candidate_id}", response_model=CandidateAnalysisResult
)
def get_analysis_candidate_result(
    analysis_id: str, candidate_id: str
) -> JSONResponse | CandidateAnalysisResult:
    if is_public_demo_mode():
        return _public_demo_error()
    try:
        candidate = get_analysis_candidate(analysis_id, candidate_id)
    except PublicDemoModeDisabled as exc:
        return _public_demo_exc_error(exc)
    if candidate is None:
        # distinguish missing analysis vs candidate
        analysis = get_analysis(analysis_id)
        if analysis is None:
            return _error(404, "Analysis not found", "not_found", {"analysis_id": analysis_id})
        return _error(
            404,
            "Candidate not found in analysis",
            "not_found",
            {"analysis_id": analysis_id, "candidate_id": candidate_id},
        )
    return CandidateAnalysisResult(**candidate)


@router.get("/targets/search")
def targets_search(query: str = Query(..., description="KEPID or KIC identifier")) -> Any:
    """Search Kepler targets by KEPID/KIC identifier (curated examples included)."""
    if is_public_demo_mode():
        return _public_demo_error()
    try:
        return TargetSearchResponse(**search_targets(query))
    except PublicDemoModeDisabled as exc:
        return _public_demo_exc_error(exc)
    except TargetInputError as exc:
        return _error(400, str(exc), exc.error_type, exc.context)
    except TargetRetrievalDisabled as exc:
        return _error(403, str(exc), "target_retrieval_disabled", {})
    except Exception:
        logger.exception("Target search failed")
        return _error(500, "Target search failed", "internal_error", {})


@router.get("/targets/{kepid}/availability", response_model=TargetAvailabilityResponse)
def target_availability(kepid: int) -> Any:
    """Return MAST availability information for a KEPID (no download)."""
    if is_public_demo_mode():
        return _public_demo_error()
    try:
        return TargetAvailabilityResponse(**get_target_availability(kepid))
    except PublicDemoModeDisabled as exc:
        return _public_demo_exc_error(exc)
    except TargetInputError as exc:
        return _error(400, str(exc), exc.error_type, exc.context)
    except TargetAvailabilityError as exc:
        return _error(404, str(exc), "target_unavailable", {"kepid": kepid})
    except TargetRetrievalDisabled as exc:
        return _error(403, str(exc), "target_retrieval_disabled", {})
    except Exception:
        logger.exception("Target availability failed")
        return _error(500, "Target availability failed", "internal_error", {})


def _parse_quarters_param(quarters: str | None) -> tuple[list[int] | None, JSONResponse | None]:
    """Parse the optional comma-separated quarters query parameter."""
    if quarters is None or quarters.strip() == "":
        return None, None
    try:
        return [int(q.strip()) for q in quarters.split(",") if q.strip() != ""], None
    except ValueError:
        return None, _error(
            400,
            "quarters must be comma-separated integers",
            "invalid_quarters",
            {"quarters": quarters},
        )


@router.post("/analysis/targets/{kepid}", response_model=TargetAnalysisResponse)
def analyze_target(
    kepid: int,
    quarters: str | None = Query(default=None, description="Optional comma-separated quarter list"),
) -> Any:
    """Run automatic target analysis synchronously (backward-compatible route).

    MAST retrieval (public, user-initiated) followed by the existing unified
    FITS analysis pipeline. For long-running browser use, prefer the async
    job routes below (Phase 16).
    """
    if is_public_demo_mode():
        return _public_demo_error()
    quarter_list, parse_error = _parse_quarters_param(quarters)
    if parse_error is not None:
        return parse_error
    try:
        result = run_target_analysis(kepid=kepid, quarters=quarter_list)
        return TargetAnalysisResponse(**result)
    except PublicDemoModeDisabled as exc:
        return _public_demo_exc_error(exc)
    except TargetInputError as exc:
        return _error(400, str(exc), exc.error_type, exc.context)
    except TargetAvailabilityError as exc:
        return _error(404, str(exc), "target_unavailable", {"kepid": kepid})
    except TargetLimitError as exc:
        return _error(422, str(exc), "product_limit_exceeded", {"kepid": kepid})
    except TargetRetrievalDisabled as exc:
        return _error(403, str(exc), "target_retrieval_disabled", {})
    except Exception:
        logger.exception("Target analysis failed")
        return _error(500, "Target analysis failed", "internal_error", {})


@router.post(
    "/analysis/targets/{kepid}/jobs",
    response_model=TargetAnalysisJobResponse,
    status_code=202,
)
def start_target_analysis_job_route(
    kepid: int,
    quarters: str | None = Query(default=None, description="Optional comma-separated quarter list"),
) -> Any:
    """Start an asynchronous target-analysis job (Phase 16).

    Returns 202 with the queued job; poll GET .../jobs/{job_id} for
    substantiated stage updates and the final result. Abandoning polling
    does not cancel server-side work.
    """
    if is_public_demo_mode():
        return _public_demo_error()
    quarter_list, parse_error = _parse_quarters_param(quarters)
    if parse_error is not None:
        return parse_error
    try:
        job = start_target_analysis_job(kepid=kepid, quarters=quarter_list)
        return JSONResponse(status_code=202, content=TargetAnalysisJobResponse(**job).model_dump())
    except PublicDemoModeDisabled as exc:
        return _public_demo_exc_error(exc)
    except TargetInputError as exc:
        return _error(400, str(exc), exc.error_type, exc.context)
    except TargetLimitError as exc:
        return _error(429, str(exc), "job_capacity_exceeded", {"kepid": kepid})
    except TargetRetrievalDisabled as exc:
        return _error(403, str(exc), "target_retrieval_disabled", {})
    except Exception:
        logger.exception("Target analysis job start failed")
        return _error(500, "Target analysis job start failed", "internal_error", {})


@router.get("/analysis/targets/jobs/{job_id}", response_model=TargetAnalysisJobResponse)
def get_target_analysis_job_route(job_id: str) -> Any:
    """Return current status/stage/detail/result for an async target job."""
    if is_public_demo_mode():
        return _public_demo_error()
    try:
        job = get_target_analysis_job(job_id)
    except PublicDemoModeDisabled as exc:
        return _public_demo_exc_error(exc)
    if job is None:
        return _error(404, "Target analysis job not found", "not_found", {"job_id": job_id})
    return TargetAnalysisJobResponse(**job)
