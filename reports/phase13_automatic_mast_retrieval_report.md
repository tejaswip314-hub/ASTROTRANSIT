# Phase 13 — Automatic NASA MAST Target Retrieval Report

Date: 2026-12-09
Status: Implemented and validated with mocked-MAST tests. **A real browser-to-MAST
end-to-end run was NOT performed in Phase 13** (see §9).

## 1. Summary

Phase 13 replaces manual FITS upload as the primary workflow. The Transit Analysis
page now starts with target selection: search by KEPID/KIC → review MAST
availability → "Run Discovery". The backend retrieves public NASA MAST Kepler
long-cadence FITS products automatically, identity-validates them, and passes the
validated files through the **existing** Phase 11 orchestration
(preprocessing → independent BLS discovery → candidate extraction → Phase 9
adapter → Phase 10 experimental CNN inference). No new scientific pipeline was
introduced; preprocessing, search, adapter, and inference code are unchanged.
Manual FITS upload remains available as an optional advanced path (§8).

## 2. MAST interfaces used (existing `src/astrotransit/data/mast_client.py`)

| Interface | Use in Phase 13 |
|---|---|
| `inspect_kepler_long_cadence_availability_with_retry(kepid, max_attempts=3)` | Search verification and availability endpoint. Queries `Observations.query_object(f"KIC {kepid}")`, filters `obs_collection == "Kepler"`, `productType == "SCIENCE"`, `productSubGroupDescription == "LLC"`, annotates each product with quarter + identity status via `validate_product_identity`. Bounded retries only for transient errors. |
| `fetch_kepler_lightcurve(kepid, quarter, authorized=True)` | Per-quarter download. Internally: explicit-authorization gate → `select_quarter(..., requested_kepid=kepid)` (identity-validated, fails closed on mismatch/conflict) → `download_product(..., requested_kepid=kepid)` (revalidates product identity, streams to `*.part`, verifies SHA-256 after write) → FITS header check (`KEPLERID`/`QUARTER` must match) → provenance manifest. |
| `astrotransit.pilot.product_identity.validate_product_identity` | Product identity parsed from `productFilename`/`dataURI`; mismatch/missing/conflicting/unparseable ⇒ recorded as identity issue, never selected. |

Authorization path: downloads remain disabled by default in the core client
(`require_download_authorization`). Phase 13 passes `authorized=True` **only**
because the automatic-analysis endpoint is itself the explicit user action
("Run Discovery" button → `POST /api/v1/analysis/targets/{kepid}`), and only when
the backend config flag `mast_public_retrieval_enabled` is true. This is a
documented single-target public-data path, not bulk-download authorization.
TESS is out of scope and not implemented.

## 3. Search behavior

- `GET /api/v1/targets/search?query=...` accepts a numeric KEPID or `KIC <id>`.
  Free-text queries return no results (by design; identifiers only).
- A KEPID query is **verified against MAST** via the availability query:
  `verified_target=true` only if ≥1 identity-matching long-cadence quarter exists.
  MAST failures and empty results return `verified_target=false` with notes —
  targets/availability are never fabricated.
- Curated examples `10748393, 11074178, 12058931, 12643589` are real KEPIDs
  present in `data/manifests/pilot_selection_30_2026-11-28.json` (lines 402, 436,
  489, 505) and are always returned for selection.

## 4. Retrieval / identity workflow (`backend/app/services/target_retrieval.py`)

1. Validate KEPID (positive int) and `mast_public_retrieval_enabled`.
2. Availability query → identity-matching quarters (`identity_status == "match"`
   only). Mismatched products are listed under `identity_issues`.
3. Quarter selection: all available quarters, or an explicit validated subset.
   Unknown quarters → HTTP 400 (`invalid_quarter`). Count above
   `mast_max_products_per_target` (default 20) → HTTP 422. Nothing is silently
   truncated; selection/rejection reasons are reported.
4. Per quarter: `fetch_kepler_lightcurve(..., authorized=True)`; SHA-256 of the
   downloaded bytes is re-verified against the manifest checksum. Per-quarter
   failures (download, checksum, identity) are recorded and do not abort other
   quarters (`partial` retrieval status).
5. Duplicate SHA-256 content is recorded as `skipped_duplicate` and not
   re-analyzed. Raw downloaded FITS files are never modified.
6. Each validated file is analyzed via the existing `run_fits_analysis`
   (FITS identity revalidation → preprocessing → BLS → extraction → adapter →
   inference). BLS candidates/discovery status are preserved even if
   adapter/inference fails (Phase 11 behavior). No KOI/D-011/D-014/catalogue
   metadata enters CNN tensors; CNN scores remain experimental raw sigmoid
   outputs (`not_scientifically_validated`).

Responses never contain local filesystem paths: error strings are sanitized
(`_safe_error`) and manifest paths stay server-side.

## 5. New API routes (existing endpoints unchanged)

| Route | Purpose |
|---|---|
| `GET /api/v1/targets/search?query=` | Target search by KEPID/KIC + curated examples |
| `GET /api/v1/targets/{kepid}/availability` | MAST availability: products, identity-matching quarters, identity issues (no download) |
| `POST /api/v1/analysis/targets/{kepid}?quarters=1,2` | Automatic analysis: retrieve + run existing pipeline per file; returns `TargetAnalysisResponse` |

Existing routes reused unchanged: `GET /health`, `GET /ready`,
`POST /api/v1/analysis/fits` (manual upload), `GET /api/v1/analysis/{id}`,
`GET /api/v1/analysis/{id}/candidates/{candidate_id}`. The automatic endpoint is
**synchronous** — no async/job semantics are claimed. Individual per-file
analyses created by automatic runs are stored in the same analysis store and are
retrievable via the existing analysis/candidate GET routes.

## 6. Files changed in Phase 13

Backend:
- `backend/app/services/target_retrieval.py` (new) — search, availability, retrieval, automatic analysis service.
- `backend/app/api/routes.py` — 3 new routes + imports.
- `backend/app/schemas.py` — `TargetProductResponse`, `TargetAvailabilityResponse`, `TargetSearchResult/Response`, `TargetFileRecord`, `TargetRetrievalResponse`, `TargetAnalysisResponse`.
- `backend/app/core/config.py` — MAST settings: `mast_public_retrieval_enabled=True`, `mast_max_products_per_target=20`, `mast_max_concurrent_jobs=1`, download/query timeouts, `mast_cache_dir`.
- `backend/tests/test_target_retrieval.py` (new) — 17 tests.

Frontend:
- `frontend/src/types/index.ts` — target search/availability/retrieval/analysis types.
- `frontend/src/api/client.ts` — `searchTargets`, `getTargetAvailability`, `analyzeTarget`.
- `frontend/src/pages/TransitAnalysis.tsx` — target-selection card is now the primary workflow (search → availability → Run Discovery, with retrieval/identity/partial/zero/error states); analysis result block extracted into reusable `AnalysisResultView`; manual upload card retained below as the optional advanced path.

No changes were made under `src/astrotransit/` in Phase 13. No Git operations
were performed. Pre-existing dirty/untracked work (including
`src/astrotransit/data/mast_client.py`, `fits_reader.py`) was preserved untouched.
`external/astronet_tf2/` remains uncommitted.

## 7. Storage and concurrency

- Downloads use the existing MAST-client storage convention: raw FITS under
  `data/raw/kepler/` and per-file provenance manifests under `data/manifests/`
  (`kepler_fits_kplr<kepid>_q<quarter>.manifest.json`), with URLs, obs IDs,
  quarters, sizes, and SHA-256 checksums recorded. (`mast_cache_dir` is defined
  in config but the retrieval path intentionally uses the existing
  `data/raw/kepler` convention; see limitations.)
- Concurrency is bounded by a semaphore sized from
  `mast_max_concurrent_jobs` (default 1): retrieval sections execute serially.
- The analysis store remains the Phase 11 process-local in-memory store keyed by
  analysis ID and deduplicated by (input SHA-256, KEPID). **Results do not
  persist across backend restarts.** A durable database/job queue is the future
  migration path if persistence is required; it was not required for Phase 13.

## 8. Manual upload remains optional

Confirmed: `POST /api/v1/analysis/fits` and the upload card in Transit Analysis
are unchanged and fully functional; they are now presented below the primary
target-selection workflow as the optional advanced path.

## 9. Validation

- New tests: `backend/tests/test_target_retrieval.py` — **17 passed**. Coverage:
  search by KEPID/KIC, text-query empty results + curated examples, no-observation
  search, availability ok/empty/identity-issue/MAST-error(404)/disabled(403),
  single-quarter retrieval→preprocessing→BLS→adapter→inference integration
  (mocked BLS/adapter/model, real preprocessing + FITS identity validation),
  partial download failure (with path-leakage assertion), duplicate-SHA skip,
  checksum-mismatch fail-closed, no-observations (`unavailable`), invalid
  quarter (400), product-limit (422), zero candidates preserved, quarter subset.
  All MAST network calls are mocked; only synthetic FITS are used; the official
  AstroNet test split was not accessed.
- Full backend suite (`-m "not slow"`): **31 passed, 1 deselected** (includes the
  14 pre-existing Phase 11 workflow tests).
- Ruff on all Phase 13 Python files: **All checks passed!**
- Frontend: `npm.cmd run build` (`tsc && vite build`): **passed**.
- **Browser-to-MAST end-to-end (real network) was NOT performed.** The UI was
  validated by TypeScript build and API-contract tests with mocked MAST only.

## 10. Limitations

1. Synchronous execution: a multi-quarter retrieval blocks the request until
   completion; the frontend shows an honest loading state (no fabricated
   progress). A job queue would be needed for long-running async behavior.
2. Per-file analysis: each retrieved quarter is analyzed independently through
   the Phase 11 single-file orchestration. Multi-quarter combined-baseline BLS
   (`combine_preprocessing_results`) exists in core but is not used by the
   automatic Phase 13 path.
3. Process-local, non-persistent analysis store (Phase 11 limitation). Automatic
   run metadata itself is returned in the response but not persisted as a
   first-class job record beyond the per-file analyses.
4. `mast_cache_dir` config is currently unused (existing `data/raw/kepler`
   convention is used instead); `mast_download_timeout_s`/
   `mast_query_timeout_s` are documented settings, with timeouts currently
   governed by the core client defaults.
5. Search supports KEPID/KIC identifiers only (no free-text name search).
6. CNN inference remains experimental and not scientifically validated for
   ASTROTRANSIT domain decisions (unchanged from Phases 10–12).

## 11. Suggested next steps (future phases)

- Persistent job store/queue + polling for long retrievals; browser E2E against
  real MAST for one curated target.
- Combined multi-quarter preprocessing/BLS for automatic runs.
- ASTROTRANSIT-specific model validation before any scientific claim.
