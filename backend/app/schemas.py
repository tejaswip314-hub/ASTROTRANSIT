"""Pydantic schemas for FastAPI responses.

Shapes are kept compatible with frontend/src/types/index.ts and frontend/src/api/client.ts.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ServingModelStatus(BaseModel):
    """Phase 5 AstroNet-derived serving checkpoint (the only served model).

    ``present``, hash ``verified``, ``loadable`` and ``loaded`` are separate
    facts: ``loadable`` is ``None`` when loadability has not been checked in
    this process, and ``loaded`` is true only when the inference service
    singleton currently holds the model.
    """

    model_name: str
    artifact_role: Literal["serving"] = "serving"
    checkpoint_path: str
    expected_checkpoint_sha256: str
    checkpoint_present: bool
    checkpoint_sha256: str | None = None
    checkpoint_verified: bool = False
    loadable: bool | None = None
    loaded: bool = False
    load_state: Literal[
        "loaded", "load_failed", "blocked_unverified_checkpoint", "unknown_not_checked"
    ]
    load_error: dict[str, Any] | None = None
    experimental: bool = True
    scientifically_validated: bool = False
    domain_validation_status: Literal["not_domain_validated"] = "not_domain_validated"
    validation_note: str


class TrainingExperimentStatus(BaseModel):
    """Phase 19A dual-branch experimental training run (never served)."""

    experiment_name: str
    artifact_role: Literal["training_experiment"] = "training_experiment"
    artifact_dir: str
    directory_present: bool
    metadata_present: bool
    training_status: str | None = None
    training_completed: bool = False
    epochs_run: int | None = None
    checkpoint_present: bool = False
    checkpoint_sha256: str | None = None
    expected_checkpoint_sha256: str
    checkpoint_verified: bool = False
    final_checkpoint_present: bool = False
    final_checkpoint_sha256: str | None = None
    expected_final_checkpoint_sha256: str
    final_checkpoint_verified: bool = False
    loaded: bool = False
    served: bool = False
    n_samples: int | None = None
    n_kepids: int | None = None
    train_samples: int | None = None
    train_kepids: int | None = None
    val_samples: int | None = None
    val_kepids: int | None = None
    test_samples: int | None = None
    test_kepids: int | None = None
    threshold_selected: bool = False
    threshold: float | None = None
    experimental: bool = True
    scientifically_validated: bool = False
    domain_validation_status: Literal["not_domain_validated"] = "not_domain_validated"
    validation_note: str


class ModelStatusResponse(BaseModel):
    """Authoritative unified model status (Phase 21).

    Both artifacts are always reported independently; neither block may be
    used to imply the state of the other.
    """

    serving_model: ServingModelStatus
    training_experiment: TrainingExperimentStatus


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "offline"]
    # Backward-compatible: mirrors serving_model.loaded (process health is
    # reported by ``status``/``pipeline_available``, model state separately).
    model_loaded: bool
    model_version: str | None = None
    uptime_s: float | None = None
    # Extra fields (frontend ignores unknown fields)
    app_version: str
    pipeline_available: bool
    # Phase 23B: true on the public portfolio deployment, where execution
    # endpoints are disabled with structured 403s (see core/public_demo.py).
    public_demo_mode: bool = False
    model_status: ModelStatusResponse | None = None


class ConfusionMatrix(BaseModel):
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int


class CurvePointROC(BaseModel):
    fpr: list[float]
    tpr: list[float]
    thresholds: list[float]


class CurvePointPR(BaseModel):
    precision: list[float]
    recall: list[float]


class TrainingHistory(BaseModel):
    epochs: list[int]
    train_loss: list[float]
    val_loss: list[float]
    train_accuracy: list[float]
    val_accuracy: list[float]


class MetricsResponse(BaseModel):
    model_name: str
    model_version: str
    run_id: str
    status: Literal[
        "trained",
        "evaluating",
        "no_verified_artefact_available",
        "experimental_not_domain_validated",
    ]
    created_utc: str | None = None
    # No scientifically selected threshold exists for the serving or
    # Phase 19A artifacts, so this is null rather than a fabricated value.
    threshold: float | None = None
    test_split_kepid_count: int | None = None
    test_segments_count: int | None = None
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    roc_auc: float | None = None
    pr_auc: float | None = None
    confusion_matrix: ConfusionMatrix | None = None
    roc_curve: CurvePointROC | None = None
    pr_curve: CurvePointPR | None = None
    history: TrainingHistory | None = None
    notes: str | None = None
    model_status: ModelStatusResponse | None = None


class ProvenanceManifest(BaseModel):
    kepid: int | None = None
    file_name: str | None = None
    quarter: int | None = None
    cadence_type: str | None = None
    file_size_bytes: int | None = None
    sha256: str | None = None
    origin: str | None = None
    verified_timestamp: str | None = None
    hdu_count: int | None = None
    row_count: int | None = None
    sap_quality_present: bool | None = None
    time_system: str | None = None


class DownloadManifestInfo(BaseModel):
    manifest_id: str
    manifest_sha256: str | None = None
    verification_timestamp_utc: str | None = None
    target_kepids_count: int | None = None
    verified_fits_count: int | None = None
    total_downloaded: int | None = None
    origin: str | None = None
    collection: str | None = None
    quarter_selection: str | None = None
    policy_name: str | None = None
    source_status: str


class DatasetArtifact(BaseModel):
    name: str
    path: str
    manifest_type: str | None = None
    sha256: str | None = None
    created_utc: str | None = None
    status: str
    is_stale: bool
    is_live: bool = False
    is_demo: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class DatasetsInfoResponse(BaseModel):
    # Frontend-compatible fields
    status_label: str
    is_live: bool
    is_stale: bool
    is_demo: bool
    provenance: ProvenanceManifest | None = None
    download_manifest: DownloadManifestInfo | None = None
    verified_fits_count: int | None = None
    target_kepids_count: int | None = None
    total_koi_snapshot: int | None = None
    manifest_id: str | None = None
    manifest_sha256: str | None = None
    verification_timestamp: str | None = None
    origin: str | None = None
    # Extra explicit fields
    artifacts: list[DatasetArtifact] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CandidateProvenance(BaseModel):
    source: str
    catalog_snapshot: str
    dataset_manifest_id: str | None = None
    is_real_data: bool


class CandidateRecord(BaseModel):
    kepid: int
    koi_name: str
    kepler_name: str | None = None
    koi_pdisposition: Literal["CANDIDATE", "FALSE POSITIVE"]
    koi_disposition: Literal["CANDIDATE", "FALSE POSITIVE", "CONFIRMED"]
    period_days: float
    period_err: float
    epoch_bkjd: float
    epoch_err: float
    duration_hrs: float
    duration_err: float
    depth_ppm: float
    depth_err: float
    planet_radius_earth: float
    teff_kelvin: float
    stellar_radius_solar: float
    logg: float
    snr: float
    quarters: list[int]
    provenance: CandidateProvenance
    # Extra fields for scientific traceability
    candidate_id: str | None = None
    source_artifact: str | None = None
    match_status: str | None = None
    bls_period_days: float | None = None
    bls_epoch_bkjd: float | None = None
    bls_duration_hrs: float | None = None


class CandidatesResponse(BaseModel):
    """Explicit wrapper for candidate artifacts.

    Frontend currently expects Candidate[]; the route also exposes /candidates as list.
    This model is used for typed service results.
    """

    status: str
    candidates: list[CandidateRecord]
    source_artifact: str | None = None
    notes: list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    detail: str
    error_type: str
    context: dict[str, Any] = Field(default_factory=dict)


class ReadinessResponse(BaseModel):
    status: Literal["ok", "degraded"]
    pipeline_available: bool
    # Backward-compatible summary only: true only when loadability is
    # actually verified (serving model currently loaded). The authoritative
    # facts live in ``model_status.serving_model``.
    model_loadable: bool
    model_checkpoint_sha256: str | None = None
    notes: list[str] = Field(default_factory=list)
    # Phase 23B: true on the public portfolio deployment (see HealthResponse).
    public_demo_mode: bool = False
    model_status: ModelStatusResponse | None = None


class DiscoveryCandidateResponse(BaseModel):
    candidate_id: str
    target_id: str | int | None = None
    period_days: float
    epoch_bkjd: float
    duration_hours: float
    power: float
    depth: float
    snr: float | None = None
    n_transits_observed: int | None = None
    n_points_in_transit: int | None = None
    quality_flags: list[str] = Field(default_factory=list)
    ambiguity_flags: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)


class ExtractionStatusResponse(BaseModel):
    status: Literal["ok", "excluded", "failed", "not_run"]
    exclusion_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AdapterStatusResponse(BaseModel):
    status: Literal["ok", "failed", "not_run"]
    error_code: str | None = None
    reason: str | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    config_hash: str | None = None


class InferenceStatusResponse(BaseModel):
    status: Literal["ok", "failed", "not_run", "unavailable"]
    score: float | None = None
    score_name: str | None = None
    model_name: str | None = None
    checkpoint_sha256: str | None = None
    error_code: str | None = None
    reason: str | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    experimental: bool = True
    scientifically_validated: bool = False
    validation_note: str = (
        "Experimental raw model output only; not a scientifically validated planet probability "
        "and not calibrated for ASTROTRANSIT domain decisions."
    )


class CandidateAnalysisResult(BaseModel):
    candidate_id: str
    kepid: int
    discovery: DiscoveryCandidateResponse
    extraction: ExtractionStatusResponse
    adapter: AdapterStatusResponse
    inference: InferenceStatusResponse
    provenance: dict[str, Any] = Field(default_factory=dict)


class AnalysisProvenanceResponse(BaseModel):
    analysis_id: str
    created_utc: str
    input_filename: str
    input_sha256: str
    kepid: int
    preprocessing_config: dict[str, Any] = Field(default_factory=dict)
    search_config: dict[str, Any] = Field(default_factory=dict)
    adapter_config_hash: str | None = None
    checkpoint_sha256: str | None = None
    source_fits_sha256s: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    # Phase 16 (D15-2 fix): expose unified D-008 provenance set by the
    # analysis service (previously stripped by this schema).
    discovery_mode: str | None = None
    unified_coverage: dict[str, Any] | None = None
    preprocessing_summary: dict[str, Any] | None = None
    unified_file_outcomes: list[dict[str, Any]] | None = None


class AnalysisResultResponse(BaseModel):
    analysis_id: str
    status: Literal["completed", "failed"]
    scientific_validation_status: Literal["not_scientifically_validated"] = (
        "not_scientifically_validated"
    )
    message: str
    provenance: AnalysisProvenanceResponse
    discovery_status: Literal["ok", "no_candidates", "failed"]
    discovery_warning_count: int = 0
    discovery_warnings: list[str] = Field(default_factory=list)
    candidate_count: int = 0
    candidates: list[CandidateAnalysisResult] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class TargetProductResponse(BaseModel):
    obs_id: str | None = None
    product_filename: str | None = None
    quarter: int | None = None
    description: str | None = None
    size_bytes: int | None = None
    identity_status: str | None = None
    product_kepid: int | None = None


class TargetAvailabilityResponse(BaseModel):
    kepid: int
    query_status: Literal["ok", "error"]
    products_found: int = 0
    identity_matching_products: int = 0
    quarters_available: list[int] = Field(default_factory=list)
    products: list[TargetProductResponse] = Field(default_factory=list)
    identity_issues: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    error: str | None = None
    error_type: str | None = None


class TargetSearchResult(BaseModel):
    kepid: int
    label: str
    verified_target: bool = False
    notes: list[str] = Field(default_factory=list)


class TargetSearchResponse(BaseModel):
    query: str
    results: list[TargetSearchResult] = Field(default_factory=list)
    curated_examples: list[TargetSearchResult] = Field(default_factory=list)


class TargetFileRecord(BaseModel):
    quarter: int | None = None
    filename: str | None = None
    obs_id: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    status: Literal["downloaded", "already_present", "skipped_duplicate", "failed"]
    error: str | None = None


class TargetRetrievalResponse(BaseModel):
    kepid: int
    status: Literal["ok", "partial", "failed", "unavailable"]
    selected_quarters: list[int] = Field(default_factory=list)
    files: list[TargetFileRecord] = Field(default_factory=list)
    failures: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    # Phase 14 unified coverage accounting (optional for backward compatibility).
    products_discovered: int | None = None
    products_selected: int | None = None
    products_downloaded: int | None = None
    products_rejected_identity: int | None = None
    products_failed: int | None = None
    quarters_represented: list[int] = Field(default_factory=list)
    quarters_not_represented: list[dict[str, Any]] = Field(default_factory=list)
    coverage_status: Literal["complete", "partial", "unavailable", "failed"] | None = None
    unified_bls_status: str | None = None
    n_combined_observations: int | None = None


class TargetAnalysisResponse(BaseModel):
    analysis_id: str
    kepid: int
    status: Literal["completed", "failed"]
    message: str
    retrieval: TargetRetrievalResponse
    files: list[TargetFileRecord] = Field(default_factory=list)
    # Phase 14: the single unified target-level analysis (primary field).
    analysis: AnalysisResultResponse | None = None
    # Backward compatibility (Phase 13): [analysis] when completed, else [].
    analyses: list[AnalysisResultResponse] = Field(default_factory=list)


class TargetAnalysisJobResponse(BaseModel):
    """Asynchronous target-analysis job (Phase 16).

    ``stage``/``detail`` are updated only at substantiated backend
    checkpoints (retrieval per quarter, preprocessing per file, BLS start,
    per-candidate extraction/inference). No progress percentage is claimed.
    """

    job_id: str
    kepid: int
    status: Literal["queued", "running", "completed", "partially_completed", "failed"]
    stage: str
    detail: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    result: TargetAnalysisResponse | None = None
