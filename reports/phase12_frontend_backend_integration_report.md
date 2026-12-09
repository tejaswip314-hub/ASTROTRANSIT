# Phase 12 Frontend-Backend Integration Report

## Scope

Phase 12 connected the existing ASTROTRANSIT React/Vite frontend to the existing Phase 11 FastAPI backend. The work was integration-only: no frontend redesign, no scientific algorithm changes, no CNN training/fine-tuning, no calibration/threshold selection, no official test-data access, and no Git operations.

## Files changed (Phase 12)

- `frontend/src/api/client.ts`
  - Added typed API calls for `GET /api/v1/ready`, `POST /api/v1/analysis/fits`, `GET /api/v1/analysis/{analysis_id}`, and `GET /api/v1/analysis/{analysis_id}/candidates/{candidate_id}`.
  - Kept existing `getHealth()`, `getMetrics()`, `getDatasetsInfo()`, `getCandidates()`, and legacy `predict()` methods.
  - Uses existing frontend base URL convention: `import.meta.env.VITE_API_BASE_URL || '/api/v1'` (no hardcoded machine-specific URL in components).
  - Added structured API error parsing (`detail`, `error_type`, `context`) for non-2xx responses.
- `frontend/src/types/index.ts`
  - Added backend contract types for readiness and analysis responses: `BackendReadiness`, `AnalysisResult`, `CandidateAnalysis`, discovery/extraction/adapter/inference status types, provenance, and `ApiErrorPayload`.
- `frontend/src/pages/TransitAnalysis.tsx`
  - Added real FITS + KEPID analysis workflow connected to backend analysis endpoints.
  - Added loading/error/result states and analysis refresh by `analysis_id`.
  - Rendered actual backend-returned candidates and per-candidate statuses.
  - Added explicit experimental-score disclosure.
  - Kept existing synthetic demo charts, clearly labeled as illustrative/non-pipeline output.
- `frontend/src/App.tsx`
  - Fetches both `/health` and `/ready` on startup and passes readiness to layout/dashboard.
- `frontend/src/components/layout/Navbar.tsx`
  - Displays backend connectivity and model loadability status from real backend health/readiness (model labeled experimental/unavailable as reported).
- `frontend/src/pages/OverviewDashboard.tsx`
  - Connected dashboard status to real health/readiness/candidate/dataset info.
  - Shows model loadability from `/ready` (experimental) and avoids fabricated model/training metrics.
  - Keeps candidate/discovery counts only from actual backend candidate artifact response.

## API routes connected

- `GET /api/v1/health` (existing; used by App/Navbar/Dashboard)
- `GET /api/v1/ready` (new frontend integration; used by App/Navbar/Dashboard/Transit Analysis)
- `POST /api/v1/analysis/fits` (new frontend integration; multipart form fields: `file`, `kepid`)
- `GET /api/v1/analysis/{analysis_id}` (new frontend integration; refresh/details)
- `GET /api/v1/analysis/{analysis_id}/candidates/{candidate_id}` (client method added; available for candidate-detail fetches; UI currently renders candidates from analysis response)

Also still connected/used: `GET /api/v1/metrics`, `GET /api/v1/datasets/info`, `GET /api/v1/candidates`.

## Actual user workflow (implemented)

1. User opens Transit Analysis page.
2. UI shows backend readiness state (offline / model loadable experimental / model unavailable but backend reachable) based on `GET /api/v1/ready`.
3. User selects a `.fits` file and enters a positive integer KEPID.
4. Frontend validates inputs before submit:
   - file selected
   - `.fits` extension
   - KEPID is a positive integer
5. On submit, frontend sends `multipart/form-data` to `POST /api/v1/analysis/fits` with exact backend fields (`file`, `kepid`).
6. UI enters loading state and states results will be shown only after API response.
7. On success, UI renders the API-confirmed `AnalysisResult` (analysis ID, status, discovery status, candidate count, warnings/errors summary, provenance IDs/counts).
8. User can click Refresh to re-fetch `GET /api/v1/analysis/{analysis_id}`.
9. If backend returns no candidates, UI shows an explicit zero-candidate state (no fabricated candidates).
10. If BLS candidates exist but adapter/inference fails, candidates remain visible with per-stage statuses and failure reasons.

## Screens/components connected

- `App` (`frontend/src/App.tsx`): startup health/readiness wiring.
- `Navbar` (`frontend/src/components/layout/Navbar.tsx`): backend connectivity + model availability/loadability indicator.
- `Overview Dashboard` (`frontend/src/pages/OverviewDashboard.tsx`): backend connectivity/readiness, model loadability, dataset manifest info, verified candidate-artifact count/state.
- `Transit Analysis` (`frontend/src/pages/TransitAnalysis.tsx`): real FITS analysis workflow and backend result rendering.
- `Candidate Explorer` (`frontend/src/pages/CandidateExplorer.tsx`): unchanged logic; remains connected to `/api/v1/candidates` and shows only backend artifact records / explicit unavailable-empty-error states.

## Error/loading/empty-state behavior

- Loading states:
  - Dashboard shows loading checks for dataset/model/candidate status.
  - Transit Analysis shows "Processing request..." while awaiting analysis response and disables submit/refresh appropriately.
- Validation errors (client-side): missing file, non-FITS file, missing/invalid KEPID.
- Backend/API errors: structured `detail`/`error_type` shown; request failures shown without silent fallback.
- Backend unavailable: readiness/health display offline/unavailable; analysis submit will surface API/network error (no mock replacement).
- Model unavailable: readiness banner indicates CNN unavailable and that inference will fail closed; per-candidate inference status remains visible.
- Zero-candidate state: explicit "No BLS discovery candidates returned" message.
- Partial success: analysis-level errors count shown; per-candidate extraction/adapter/inference statuses and failure details shown while keeping discovered candidate visible.
- Retry behavior: safe manual retry by resubmitting; safe refresh by analysis ID.
- No local filesystem paths, secrets, or stack traces are rendered by the frontend error UI (context values containing `path` are filtered).

## Experimental CNN score presentation

When `inference.status === "ok"` and a score is present, the UI shows:
- label: "Experimental raw CNN score (sigmoid)"
- numeric raw score value
- explicit text: "Experimental raw sigmoid score only. Not a calibrated probability. Not a confirmed planet classification. ASTROTRANSIT-domain scientific validation has not been established."

The UI does **not** label scores as probability, does **not** show planet/false-positive classification, and does **not** apply a threshold-based decision badge.

## Validation results

### Frontend (run)

From `D:\ASTROTRANSIT\frontend`:

- `npm.cmd run build` (includes `tsc` + `vite build`): **PASS**
  - Built successfully (`vite v5.4.21`, 1593 modules transformed)

### Frontend tests/lint

- No frontend test script configured in `frontend/package.json`.
- No lint script configured in `frontend/package.json`.
- Type checking executed as part of `npm run build` (`tsc && vite build`): **PASS**.

### Backend contract tests (run)

From `D:\ASTROTRANSIT`:

- `.\.venv\Scripts\python.exe -m pytest backend/tests/test_analysis_workflow.py -q -m "not slow"`: **PASS**
  - `14 passed, 1 deselected, 1 warning in 25.66s`
  - Warning: existing Starlette/TestClient `httpx` deprecation warning (not introduced by this phase)

## Remaining blockers / limitations

- Real browser-based end-to-end verification was **not performed** (no browser automation run in this phase).
- External AstroNet CNN remains **not scientifically validated** for ASTROTRANSIT domain; scores are experimental raw sigmoid outputs only.
- Backend analysis is synchronous and in-memory (Phase 11 design): long runs block the request and analysis records are process-local/non-persistent.
- `/candidates` page remains tied to verified discovery artifact records (existing backend contract), not ad-hoc per-upload analysis history.
- No new frontend automated tests were added (none existed/configured).

## Browser-based end-to-end verification

**Not performed.** No real browser upload/results flow was executed in this session.
