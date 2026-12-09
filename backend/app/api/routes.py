"""FastAPI routes exposing existing ASTROTRANSIT artifacts and analysis workflow."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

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
)
from ..services.analysis import (
    AnalysisInputError,
    AnalysisProcessingError,
    get_analysis,
    get_analysis_candidate,
    get_model_status,
    run_fits_analysis,
)
from ..services.artifacts import get_candidates, get_datasets_info, get_health, get_metrics

logger = logging.getLogger(__name__)

router = APIRouter()


def _error(
    status_code: int, detail: str, error_type: str, context: dict[str, Any] | None = None
) -> JSONResponse:
    payload = ErrorResponse(detail=detail, error_type=error_type, context=context or {})
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return get_health(START_TIME)


@router.get("/ready", response_model=ReadinessResponse)
def ready() -> ReadinessResponse:
    model = get_model_status()
    notes: list[str] = []
    if not model["model_loadable"]:
        notes.append(
            "Verified CNN model is not loadable; discovery can still run but inference "
            "will fail closed."
        )
        err = model.get("error") or {}
        if err.get("message"):
            notes.append(str(err["message"]))
    return ReadinessResponse(
        status="ok" if model["model_loadable"] else "degraded",
        pipeline_available=True,
        model_loadable=bool(model["model_loadable"]),
        model_checkpoint_sha256=model.get("model_checkpoint_sha256"),
        notes=notes,
    )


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
    try:
        content = await file.read()
    except Exception as exc:
        return _error(400, f"Failed to read uploaded file: {exc}", "invalid_upload")

    try:
        result = run_fits_analysis(filename=file.filename, content=content, kepid=int(kepid))
        return AnalysisResultResponse(**result)
    except AnalysisInputError as exc:
        return _error(400, str(exc), exc.error_type, exc.context)
    except AnalysisProcessingError as exc:
        return _error(422, str(exc), exc.error_type, exc.context)
    except Exception as exc:
        logger.exception("Unhandled analysis failure")
        return _error(
            500,
            "Internal analysis failure",
            "internal_error",
            {"message": str(exc)},
        )


@router.get("/analysis/{analysis_id}", response_model=AnalysisResultResponse)
def get_analysis_result(analysis_id: str) -> JSONResponse | AnalysisResultResponse:
    result = get_analysis(analysis_id)
    if result is None:
        return _error(404, "Analysis not found", "not_found", {"analysis_id": analysis_id})
    return AnalysisResultResponse(**result)


@router.get(
    "/analysis/{analysis_id}/candidates/{candidate_id}", response_model=CandidateAnalysisResult
)
def get_analysis_candidate_result(
    analysis_id: str, candidate_id: str
) -> JSONResponse | CandidateAnalysisResult:
    candidate = get_analysis_candidate(analysis_id, candidate_id)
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
