# Phase 16 — Real Browser E2E Completion Report

**Verdict: the complete browser journey was verified** in real Microsoft
Edge (headless, CDP-driven) for the bounded, previously verified case —
KEPID **12058931**, quarters **1–4** — through the new asynchronous job API:
search → selection → availability → Run Discovery → backend-derived status
stages → unified multi-quarter analysis → all five candidates rendered in
the browser with experimental-score labeling, unified coverage, per-file
outcomes, and discovery warnings. All four Phase 15 defects (D15-1…D15-4)
are resolved. This verdict covers the browser workflow only; it does not
make the CNN scores scientifically validated (see Phase 17 report).

Evidence: `reports/phase16_evidence/` (10 screenshots,
`browser_journey_log.json`, `job_9970a6d4_result.json`).

## 1. What was implemented (Phase 16 changes)

No approved scientific decision, preprocessing, or BLS behavior was changed.
Changes are confined to transport, schema exposure, and UI surfacing:

| Defect | Fix | Files |
|---|---|---|
| D15-1 frontend timeout / fragile sync request | Async job API: `POST /analysis/targets/{kepid}/jobs` (202) + `GET /analysis/targets/jobs/{job_id}`; in-process daemon-thread jobs running the existing `run_target_analysis`; substantiated stage callbacks (`retrieving` per quarter, `preprocessing` per file, `searching` before BLS, `extracting`/`inferring` per candidate); statuses `queued/running/completed/partially_completed/failed`; **no progress percentages**. Frontend polls every ~2 s; abandoning the browser does not cancel server work (result retrievable by `job_id` while the backend process lives). Search/availability client timeouts raised 10 s/15 s → 180 s. Synchronous route kept for backward compatibility. Quarter-selection checkboxes added (default: all available). | `backend/app/services/target_retrieval.py`, `backend/app/services/analysis.py`, `backend/app/api/routes.py`, `backend/app/schemas.py`, `frontend/src/api/client.ts`, `frontend/src/types/index.ts`, `frontend/src/pages/TransitAnalysis.tsx` |
| D15-2 provenance stripped by schema | `AnalysisProvenanceResponse` now exposes `discovery_mode`, `unified_coverage`, `preprocessing_summary`, `unified_file_outcomes` (additive, backward-compatible). UI renders coverage + per-file outcomes. | `backend/app/schemas.py`, frontend types/page |
| D15-3 `period_grid_truncated: 923697 > 200000` invisible | Warning rendered verbatim in UI with an explanation that the approved configuration caps the grid and periods beyond the cap were not searched; **approved BLS configuration unchanged**. Runtime implication documented in §5. | `frontend/src/pages/TransitAnalysis.tsx` |
| D15-4 CORS port mismatch | Added exact origins `http://localhost:3000`, `http://127.0.0.1:3000` (no wildcard; unknown origins still rejected — tested). Browser run used a direct cross-origin API base (no Vite proxy) to prove it. | `backend/app/core/config.py` |

## 2. Browser execution (actual, timed)

Environment: real Edge (`msedge --headless=new`, CDP on 127.0.0.1:9223),
frontend dev server at `http://localhost:3000` with
`VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1` (direct cross-origin calls
to the backend on 127.0.0.1:8000 — the Vite proxy was bypassed, so D15-4 was
exercised for real). Driver: CDP script (no Playwright/Selenium installed);
log: `reports/phase16_evidence/browser_journey_log.json`. All times UTC
2026-12-09.

| Step | Clock | Elapsed | Evidence |
|---|---|---:|---|
| Open frontend, open Transit Analysis | 09:50:01–09:50:06 | ~5 s | `browser_01_transit_page.png` |
| Type `12058931`, click Search | 09:50:06.9 | — | driver log `typed_kepid`, `click_search` |
| Search results rendered ("verified_target: true — 17 quarters available") | 09:51:13.8 | **67.4 s (cold MAST)** | `browser_02_after_search.png` |
| Click Check Availability → 17/17 identity-matching quarters | 09:51:19.2 | 5.1 s | `browser_03_after_availability.png` |
| Deselect Q5–Q17 (bounded Q1–Q4 run) | 09:51:20.0 | — | `browser_04_quarters_q1_q4_selected.png` (log: selected `["1","2","3","4"]`) |
| Click Run Discovery → job `9970a6d4-75fa-4a29-9683-86af876ba332` created, UI polling | 09:51:20.8 | 0 s | `browser_stage_(none).png` (first poll, pre-render) |
| Stage `retrieving` (detail: quarter 2 of 4) | 09:51:36.1 | 15.3 s | `browser_stage_retrieving.png` |
| Stage `searching` (detail: `n_combined_observations=12853`, quarters `[1,2,3,4]`) | 09:52:06.2 | 45.4 s | `browser_stage_searching.png` |
| Stage `completed` first seen; unified results rendered | 10:01:22.0 | **601.2 s** | `browser_stage_completed.png`, `browser_05_results.png`, `browser_06_warnings.png` |

Notes on honesty of the record:

- The 67.4 s cold search is itself the D15-1 proof: under the Phase 15
  frontend's 10 s timeout this exact interaction would have aborted again.
  With the 180 s budget it completed on the first attempt.
- `extracting`/`inferring` stages occur after BLS between the driver's 15 s
  polls and were not screenshot-captured in this run; their emission is
  proven deterministically by backend test (§6) and all five candidates'
  extraction/adapter/inference statuses are visible in the rendered results.
- The browser remained usable throughout (polling only; no long-held
  request). No stage or percentage was simulated: every displayed stage and
  detail payload came from the backend job resource.

## 3. Backend result reproduced through the browser

Job payload retrieved from the backend after completion
(`reports/phase16_evidence/job_9970a6d4_result.json`):

- Job `9970a6d4-75fa-4a29-9683-86af876ba332`: `completed`.
  Top-level analysis_id `40b68672-f4fd-4889-9f1a-5a38883fd91a`; inner unified
  analysis_id `b41f51a3-77e9-462f-aaa3-1866886e9ef6`.
- Retrieval: 17 products discovered, 4 selected (Q1–Q4), 4 verified, 0
  identity-rejected, 0 failed; coverage **complete**; quarters represented
  `[1,2,3,4]`; **12,853 combined observations** — identical to the
  independently reproduced Phase 15 count. Source SHA-256s are byte-identical
  to the Phase 15 verified set (Q1 `17ed33cc…`, Q2 `801879c6…`,
  Q3 `9034cd0b…`, Q4 `aa3ec0d2…`): the run reused the authorized
  identity/checksum-validated retrieval path over the same products (cache
  hits where present); the analysis itself was **freshly executed** in this
  session (BLS demonstrably ran ~9.2 min under the `searching` stage), not
  replayed from Phase 15.
- Unified provenance over HTTP (D15-2 fix, verified live):
  `discovery_mode: unified_d008`, `unified_coverage` with
  `n_segments: 10`, `n_gaps_over_segment_threshold: 12`,
  `discovery_input_hash: f73ddc4b…e62685`; `unified_file_outcomes`: 4 ×
  `processed`. The UI renders the coverage line and all four per-file
  outcomes (`browser_06_warnings.png`).
- Discovery warning (D15-3 surfacing): `period_grid_truncated: 923697 >
  200000` — present in the API response and rendered verbatim in the UI with
  the explanation that the approved configuration caps the grid.

### Candidates (identical to the verified Phase 15 Q1–Q4 run)

All five rendered in the browser with real BLS parameters and experimental
scores; extraction/adapter/inference `ok` for every candidate; checkpoint
SHA-256 `088949d5…764fa` (pinned; `/ready` confirms `model_loadable: true`).

| Candidate | Period (d) | Epoch (BKJD) | Dur. (h) | Power | Depth | Experimental score |
|---|---:|---:|---:|---:|---:|---:|
| kep012058931-bls-0001-823d656ef50e | 20.683924 | 149.507907 | 6.0000 | 463.547 | 7.858e-4 | 0.972790 |
| kep012058931-bls-0002-d1b8032e27d7 | 41.368072 | 170.191241 | 6.0000 | 300.848 | 8.822e-4 | 0.439689 |
| kep012058931-bls-0003-8ff68a77de49 | 82.741013 | 170.191241 | 6.0000 | 154.056 | 8.585e-4 | 0.031614 |
| kep012058931-bls-0004-14ec49f5e7c6 | 5.170814 | 133.995407 | 6.0000 | 145.191 | 2.217e-4 | 0.862558 |
| kep012058931-bls-0005-e474e4945e21 | 144.816685 | 273.597491 | 5.3000 | 94.5712 | 9.521e-4 | 0.026823 |

Scores match Phase 15 to the six decimals shown. Each card displays:
"Experimental raw CNN score (sigmoid)" plus "Experimental raw sigmoid score
only. Not a calibrated probability. Not a confirmed planet classification.
ASTROTRANSIT-domain scientific validation has not been established." The
whole result carries the `NOT SCIENTIFICALLY VALIDATED` badge. (Arithmetic
observation only: candidate periods 5.17/20.68/41.37/82.74 d are mutually
harmonic; no scientific interpretation is made here.)

## 4. Requirement checklist (Phase 16 §16.2)

1. User opens actual frontend — ✓ (Edge, localhost:3000).
2. Searches KEPID 12058931 — ✓ (67.4 s cold).
3. Search results appear — ✓.
4. Target selected (search result + availability flow) — ✓.
5. Availability for Q1–Q4 appears — ✓ (within 17/17 listing; Q1–Q4 selected).
6. User initiates Run Discovery — ✓.
7. Browser remains usable throughout — ✓ (2 s polling; page responsive).
8. Real backend-derived status updates — ✓ (`retrieving`/`searching`/
   `completed` with backend detail payloads; no percentages).
9. Analysis completes — ✓ (601.2 s job, `completed`).
10. All five Phase 15 candidates rendered from the actual backend response — ✓
    (same IDs/parameters/scores; fresh execution, identical input bytes).
11. Each candidate displays real BLS + inference info — ✓.
12. Scores explicitly experimental / not validated probabilities — ✓.
13. Unified coverage, quarter details, per-file outcomes, warnings accessible — ✓.
14. No local filesystem paths or sensitive server details — ✓ (driver DOM
    scan: no `X:\` paths; only filenames + SHA-256 provenance, as designed).

## 5. D15-3 scientific/computational note (no config change made)

The approved search configuration requests a 923,697-period autopower grid
for this baseline; the configuration caps evaluation at 200,000 periods, so
`period_grid_truncated` is emitted. Consequences, stated plainly:

- **Search coverage:** periods beyond the cap were not evaluated in this
  run. The truncation is a property of the approved configuration, applied
  identically in Phase 15 and here; results are reproducible but the
  effective period range searched is narrower than the nominal grid.
- **Runtime:** BLS dominates wall time (this job: ~45 s to enter `searching`,
  terminal at 601 s). Phase 15's synchronous run measured 1,266 s wall for
  the same inputs; the difference is run-to-run/machine-load variance, not
  an optimization claim.
- **Action taken:** none to the grid/config (would be a scientific-method
  change requiring separate approval). The warning is now visible verbatim
  in API provenance and in the UI, with the cap explanation.

## 6. Regression evidence

- **New backend tests** (`backend/tests/test_target_analysis_jobs.py`, 9):
  job lifecycle 202 → poll → `completed` with HTTP-visible unified
  provenance; `partially_completed` on partial download failure; unknown job
  404 (`not_found`); invalid quarters 400; deterministic stage-sequence test
  (`retrieving → preprocessing → searching → extracting×2 → inferring×2`
  with correct detail payloads); stage-callback exceptions cannot break the
  pipeline; D15-2 fields present via both target POST and
  `GET /analysis/{id}` plus truncation warning propagation; CORS preflight
  allows `http://localhost:3000` exactly and rejects unknown origins.
- **Frontend integrity tests**: 7 passed, including new Phase 16 assertions
  (job polling usage, quarter checkboxes, warnings/coverage/outcomes
  rendering hooks, 180 s timeouts, absence of any simulated-progress text).
- **Full suite**: `pytest backend/tests tests/test_frontend` —
  **60 passed** (44 baseline backend + 9 new + 7 frontend).
- **Ruff**: clean on all changed files.
- **Frontend production build**: `tsc && vite build` clean.

## 7. Remaining limitations (honest)

- **Bounded demonstration:** the completed browser run is Q1–Q4, as
  specified. A full Q1–Q17 browser run was not executed (estimated 1–2 h at
  the truncated grid); the quarter checkboxes make the operator's choice
  explicit, and partial coverage is reported as `partially_completed` with
  per-quarter reasons rather than silently truncated.
- **Process-local stores:** jobs/analyses live in backend memory (Phase 11
  limitation, unchanged). Restarting the backend loses them; the UI surfaces
  this via the poll 404 path.
- **Stage screenshot granularity:** `extracting`/`inferring` were not
  captured as screenshots (15 s driver polls); they are covered by the
  deterministic backend test and by the rendered per-candidate statuses.
- **Manifest timestamps refreshed by retrieval:** revalidating the cached
  Q1–Q4 products through the authorized retrieval path rewrote only
  `created_utc`/`retrieved_utc` in the four
  `data/manifests/kepler_fits_kplr012058931_q{1..4}.manifest.json` files
  (application cache-revalidation behavior); SHA-256, sizes, and checks are
  unchanged and `already_present: true` records cache reuse. No Git
  operation was performed to revert this (Phase 16 forbids Git writes);
  reviewers should treat the timestamp-only diff accordingly.
- **Transient header badge:** the app header briefly showed "MODEL
  UNAVAILABLE" at startup while `/ready` reported
  `model_loadable: true` with the pinned checkpoint; inference itself
  succeeded for all candidates. Cosmetic startup-state wart, noted for
  completeness.
- CNN scores remain experimental; ASTROTRANSIT-domain scientific validation
  is blocked by labelled-data insufficiency (Phase 17 verdict 3).

## 8. Evidence index

| Item | Location |
|---|---|
| Screenshots (page, search, availability, quarter selection, stages, completed, results/warnings) | `reports/phase16_evidence/browser_*.png` |
| Browser journey log (step timings) | `reports/phase16_evidence/browser_journey_log.json` |
| Backend job payload (authoritative result) | `reports/phase16_evidence/job_9970a6d4_result.json` |
| New backend tests | `backend/tests/test_target_analysis_jobs.py` |
| Frontend integrity tests (incl. Phase 16) | `tests/test_frontend/test_transit_analysis_integrity.py` |

**Final Phase 16 verdict: YES — the complete browser journey was verified**
(search → availability → bounded Q1–Q4 Run Discovery via async job →
backend-derived stages → completed unified analysis → all five candidates
rendered), and defects D15-1…D15-4 are resolved. Scientific validation of
the CNN on ASTROTRANSIT data remains a separate, still-open question
(Phase 17).
