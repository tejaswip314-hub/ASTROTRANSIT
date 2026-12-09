# Phase 11 — Scientific Backend Orchestration and API Integration Report

**Date:** 2026-12-09  
**Workspace:** `D:\ASTROTRANSIT`  
**Scope:** Backend orchestration + API integration only. No training, no fine-tuning, no calibration/threshold tuning, no official test-data access, no external AstroNet source/weight changes, no raw FITS/dataset mutation, no approved scientific algorithm/decision changes, no Git operations.

## 1. Objective

Connect existing ASTROTRANSIT scientific components into one backend workflow:

`FITS input -> preprocessing -> independent BLS discovery -> candidate extraction -> AstroNet view adapter -> CNN inference -> structured API response`

This is a technical integration milestone, not scientific validation.

## 2. Inspected Existing Implementation (before changes)

Inspected:
- Backend: `backend/app/main.py`, `backend/app/api/routes.py`, `backend/app/core/config.py`, `backend/app/core/runtime.py`, `backend/app/schemas.py`, `backend/app/services/artifacts.py`, `backend/tests/`
- Preprocessing: `src/astrotransit/preprocessing/pipeline.py`, `src/astrotransit/preprocessing/models.py` (via pipeline usage), `config/preprocessing.yaml`
- BLS discovery: `src/astrotransit/search/bls.py`, `src/astrotransit/search/config.py`, `src/astrotransit/search/models.py`, `config/search.yaml`
- FITS/identity: `src/astrotransit/data/fits_reader.py`
- Extraction: `src/astrotransit/dataset/extraction.py`, `src/astrotransit/dataset/models.py`
- Phase 9 adapter: `src/astrotransit/adapter/astronet_views.py`, `src/astrotransit/adapter/models.py`, `docs/decisions/ASTRONET_VIEW_ADAPTER_SPEC_V1.md`
- Phase 10 inference: `src/astrotransit/models/astronet_inference.py`, `reports/phase10_cnn_inference_integration_report.md`

No existing framework/routes were replaced; the existing FastAPI app was extended.

## 3. Workflow / Orchestration Implemented

### 3.1 Orchestration service

Created `backend/app/services/analysis.py` (`run_fits_analysis`) as an isolated orchestration layer that reuses existing components (no scientific algorithm rewrites).

Sequence per request:
1. **Validate upload/input**: filename suffix (`.fits`), non-empty, max size (backend policy), positive integer `kepid`.
2. **Deduplicate repeat upload** (process-local): same input SHA-256 + `kepid` returns stored result (avoids reprocessing same uploaded file repeatedly).
3. **Write uploaded bytes to temp file** (ephemeral; not exposed in response).
4. **Validate FITS target identity** using existing `validate_fits_target_identity` (fail closed on missing/malformed/conflicting/mismatch).
5. **Run existing preprocessing** via `preprocess_lightcurve_file(..., expected_kepid=...)` (approved pipeline; no KOI ephemerides).
6. **Run existing BLS discovery** via `search_bls_from_preprocessing(...)` using existing search config loader (`config/search.yaml`).
7. **Preserve all BLS candidates** and discovery metadata; per-candidate downstream processing is isolated.
8. **For each candidate** (BLS-derived ephemerides only):
   - Run existing extraction logic (`extract_candidate`) for extraction status/metadata (existing logic reused; no dataset artifact generation).
   - Build AstroNet views via Phase 9 adapter (`build_astronet_views`) using `pre.combined_time_bkjd`, `pre.combined_flux`, and BLS `period_days/epoch_bkjd/duration_hours` only.
   - If adapter succeeds and model is available, run Phase 10 inference (`AstroNetInferenceService.predict_adapter_result`) on adapter views only.
   - If adapter fails, inference is marked `not_run` (fail closed) and candidate discovery is preserved.
   - If model unavailable/fails, inference is marked `unavailable`/`failed` and candidate discovery is preserved.
9. **Assemble structured response** with analysis provenance, discovery result, per-candidate extraction/adapter/inference statuses, and explicit experimental/non-validated CNN labeling.
10. **Store result in memory** for retrieval by `analysis_id` and by `candidate_id`.

### 3.2 CNN loading lifecycle

- Phase 10 `AstroNetInferenceService` is loaded lazily and cached as a process-local singleton (`_MODEL_SERVICE`) guarded by a thread lock.
- Model is loaded once per process on first use (or readiness/model-status check), not per candidate.
- Loader verifies exact Phase 5 checkpoint SHA-256 before load (fail closed).
- Model unavailability is reported separately (readiness/model status and per-candidate inference status) and does not erase BLS discovery results.

### 3.3 Scientific/leakage safeguards (implemented)

- BLS discovery uses only preprocessed combined observations (`search_bls_from_preprocessing` on preprocessing result); no KOI ephemerides/labels passed.
- CNN/adapter inputs contain only combined LC arrays + BLS-derived ephemerides + IDs/provenance hashes; no KOI labels, dispositions, D-011 matches, D-014 eligibility, or catalogue metadata are passed to model tensors.
- Downstream adapter/inference failures are recorded per candidate; discovery candidates are not discarded.
- No threshold-based classification introduced; raw sigmoid score returned only as experimental output.
- Response explicitly marks CNN output `experimental=true`, `scientifically_validated=false` with validation note.
- Provenance includes input SHA-256, KEPID, preprocessing config, search config, adapter config/hash, checkpoint hash, and source FITS SHA-256(s).
- No local filesystem paths are exposed in API error/response payloads (temp files are ephemeral; adapter source paths not surfaced).
- Structured errors returned for invalid upload/identity/preprocessing/BLS/config/model failures; no fabricated predictions.

## 4. API Routes Implemented / Extended

Existing routes preserved:
- `GET /api/v1/health` (existing)
- `GET /api/v1/metrics` (existing)
- `GET /api/v1/datasets/info` (existing)
- `GET /api/v1/candidates` (existing traceable artifact list behavior preserved)
- `POST /api/v1/predict` (existing disabled behavior preserved)

Added routes:
- `GET /api/v1/ready` — readiness (pipeline availability + verified model loadability/checkpoint hash)
- `POST /api/v1/analysis/fits` — synchronous FITS analysis submission (`multipart/form-data`: `file`, `kepid`)
- `GET /api/v1/analysis/{analysis_id}` — analysis result retrieval (in-memory process store)
- `GET /api/v1/analysis/{analysis_id}/candidates/{candidate_id}` — candidate result retrieval

No asynchronous job infrastructure added (not required by existing backend).

## 5. Files Created / Modified

### Modified
- `backend/app/core/config.py` — added explicit upload policy settings (`max_upload_bytes`, allowed FITS suffixes)
- `backend/app/schemas.py` — added readiness/analysis response schemas (structured per-candidate discovery/extraction/adapter/inference/provenance)
- `backend/app/api/routes.py` — added readiness + analysis endpoints; preserved existing endpoints

### Created
- `backend/app/services/analysis.py` — orchestration service, process-local model cache, in-memory analysis store
- `backend/tests/test_analysis_workflow.py` — focused API/orchestration tests + one real-component slow integration smoke test
- `reports/phase11_backend_integration_report.md` — this report

### Not changed (intentional)
- No `src/astrotransit/preprocessing/*`, `src/astrotransit/search/*`, `src/astrotransit/matching/*`, `src/astrotransit/dataset/extraction.py` scientific logic changes
- No Phase 9 adapter logic changes
- No Phase 10 inference logic changes
- No external AstroNet source/weights/checkpoints
- No raw FITS/data files
- No Git operations

## 6. Request / Response Examples (shape)

### 6.1 Submit analysis

`POST /api/v1/analysis/fits` (multipart form)
- `file`: `kplr001234567-..._llc.fits`
- `kepid`: `1234567`

Example response (abbreviated):

```json
{
  "analysis_id": "uuid",
  "status": "completed",
  "scientific_validation_status": "not_scientifically_validated",
  "message": "Analysis completed. Discovery candidates are BLS results; CNN scores are experimental raw model outputs and are not scientifically validated.",
  "provenance": {
    "analysis_id": "uuid",
    "created_utc": "2026-...",
    "input_filename": "kplr001234567-..._llc.fits",
    "input_sha256": "...",
    "kepid": 1234567,
    "preprocessing_config": {"...": "..."},
    "search_config": {"...": "..."},
    "adapter_config_hash": "...",
    "checkpoint_sha256": "088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa",
    "source_fits_sha256s": ["..."],
    "notes": ["..."]
  },
  "discovery_status": "ok",
  "discovery_warning_count": 0,
  "discovery_warnings": [],
  "candidate_count": 1,
  "candidates": [
    {
      "candidate_id": "kep001234567-bls-0001-...",
      "kepid": 1234567,
      "discovery": {
        "candidate_id": "kep001234567-bls-0001-...",
        "period_days": 10.0,
        "epoch_bkjd": 5.0,
        "duration_hours": 2.4,
        "power": 0.01,
        "depth": 0.001,
        "quality_flags": [],
        "ambiguity_flags": [],
        "provenance": {"method": "astropy.timeseries.BoxLeastSquares"}
      },
      "extraction": {"status": "ok", "exclusion_reason": null, "metadata": {"...": "..."}},
      "adapter": {"status": "ok", "error_code": null, "reason": null, "diagnostics": {"global": {"...": "..."}, "local": {"...": "..."}}, "config_hash": "..."},
      "inference": {
        "status": "ok",
        "score": 0.0274,
        "score_name": "raw_sigmoid_output",
        "model_name": "experimental_astronet_tf2_phase5_external_checkpoint",
        "checkpoint_sha256": "088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa",
        "error_code": null,
        "reason": null,
        "diagnostics": {},
        "experimental": true,
        "scientifically_validated": false,
        "validation_note": "Experimental raw model output only; not a scientifically validated planet probability and not calibrated for ASTROTRANSIT domain decisions."
      },
      "provenance": {"analysis_id": "uuid", "candidate_id": "...", "source_fits_sha256": "...", "adapter_config_hash": "...", "checkpoint_sha256": "0889..."}
    }
  ],
  "errors": []
}
```

### 6.2 Per-candidate failure example (discovery preserved)

```json
{
  "discovery": {"candidate_id": "...", "period_days": 10.0},
  "adapter": {"status": "failed", "error_code": "invalid_duration", "reason": "..."},
  "inference": {"status": "not_run", "score": null, "experimental": true, "scientifically_validated": false}
}
```

### 6.3 Readiness

`GET /api/v1/ready`

```json
{
  "status": "ok",
  "pipeline_available": true,
  "model_loadable": true,
  "model_checkpoint_sha256": "088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa",
  "notes": []
}
```

## 7. Tests and Validation

### 7.1 Focused tests added (`backend/tests/test_analysis_workflow.py`)

Covers:
- Readiness endpoint
- FITS upload validation failures (bad extension, empty upload, KEPID identity mismatch)
- Analysis not found (404)
- Preprocessing failure returns structured 422 error
- BLS failure returns structured 422 error
- Zero-candidate discovery result preserved
- Multiple candidates: adapter failure on one candidate preserves other discovery results and inference path
- Inference failure preserves discovery/adapter result
- Model unavailable preserves discovery result (inference unavailable, no fabricated score)
- No KOI/D-011/D-014/label fields passed into adapter kwargs; model receives only adapter view tensors
- Candidate/provenance preservation and retrieval endpoints (`/analysis/{id}`, `/analysis/{id}/candidates/{cid}`)
- No threshold-based classification fields; CNN output explicitly experimental
- One slow integration smoke test using real preprocessing + real BLS (constrained config) + real adapter + real verified Phase 5 checkpoint inference on synthetic FITS only

No official test data used.

### 7.2 Commands run

From `D:\ASTROTRANSIT`:

```powershell
$env:TF_CPP_MIN_LOG_LEVEL='2'; .\.venv\Scripts\python.exe -m pytest backend/tests/test_analysis_workflow.py -q -m "not slow"
$env:TF_CPP_MIN_LOG_LEVEL='2'; .\.venv\Scripts\python.exe -m pytest backend/tests/test_analysis_workflow.py -q -m slow
.\.venv\Scripts\python.exe -m ruff check backend/app/schemas.py backend/app/core/config.py backend/app/api/routes.py backend/app/services/analysis.py backend/tests/test_analysis_workflow.py
```

### 7.3 Results

- Pytest (non-slow): `14 passed, 1 deselected, 1 warning in 30.69s`
- Pytest (slow integration, real components + real checkpoint, synthetic FITS): `1 passed, 14 deselected, 1 warning in 28.44s`
- Ruff: `All checks passed!`

Warnings observed:
- Starlette/FastAPI TestClient deprecation warning recommending `httpx2` (test environment only). This does not affect runtime API behavior.

## 8. Failures / Blockers / Notes

- **Scientific validation not established:** end-to-end workflow is technically integrated and smoke-tested on synthetic input only. No ASTROTRANSIT-domain scientific validation claim is made.
- **Domain shift remains unresolved:** CNN uses external Phase 5 checkpoint trained on AstroNet TFRecord preprocessing; adapter reproduces view semantics but upstream preprocessing differs.
- **No threshold/calibration approved:** API returns raw experimental sigmoid score only; no accept/reject planet classification.
- **Model loadability depends on local TF/Keras environment:** service fails closed with structured errors when unavailable; BLS discovery remains available.
- **Process-local in-memory analysis store:** analysis retrieval works for current process lifetime only; no persistent job DB was added (consistent with existing simple backend).
- **Upload policy is backend-configured** (`50 MB`, `.fits` suffix) because no pre-existing project-wide upload policy was found; validation is explicit.
- **Test environment note:** `httpx` was installed in the local venv to run FastAPI `TestClient` (project requirements did not include it). No project requirements file was modified.

## 9. Confirmation

- Existing scientific preprocessing/BLS/matching/extraction/adapter/inference algorithms were reused, not rewritten.
- CNN output cannot influence BLS discovery/candidate selection.
- No KOI labels/dispositions/D-011/D-014/catalogue metadata are used as CNN inputs.
- Discovery candidates are preserved when adapter/inference fails.
- Responses distinguish discovery, extraction, adapter, inference, and scientific validation status.
- No raw FITS files or datasets were modified.
- No external AstroNet source/weights/checkpoints were modified.
- No Git operations were performed.