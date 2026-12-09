# Phase 15 — Real MAST-to-Browser End-to-End Verification Report

Date: 2026-12-09
Status: Verification only. No scientific code, configuration, adapter
mathematics, or CNN weights were changed. No Git operations were performed.

## 1. Environment and versions

- Workspace: `D:\ASTROTRANSIT`, HEAD `38d2414` ("feat: integrate AstroNet
  inference and full-stack analysis workflow"); working tree was dirty on
  entry (Phases 13–14 uncommitted) and all pre-existing modified/untracked
  work was preserved. Only the files listed in §11 were added/changed.
- Backend: Python 3.11.9, FastAPI 0.165.0, Astropy 8.0.3, NumPy 2.4.6,
  TensorFlow 2.21.0. Started with
  `.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`.
- Frontend: Node v24.20.0, npm 11.19.0, Vite (package `^5.4.11`, dev server
  reported v5.4.21), `npm.cmd run dev` on `http://localhost:3000` with the
  Vite `/api` proxy to `http://127.0.0.1:8000`.
- Browser: Microsoft Edge 158.0.4370.61, headless, driven over the Chrome
  DevTools Protocol by a small dependency-free Node script (global
  `WebSocket`). Playwright and Selenium are **not** installed
  (`importlib.util.find_spec` → `None` for both) and no browser-automation
  dependency exists in `frontend/package.json`; the custom CDP driver is the
  reason an actual browser (not just HTTP) could be exercised.
- Server readiness during the run: `GET /api/v1/health` → `ok`;
  `GET /api/v1/ready` → `status: ok`, `model_loadable: true`,
  checkpoint SHA-256
  `088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa`.

## 2. Selected target and rationale

- Target: **KEPID 12058931**, from the existing curated list
  `[10748393, 11074178, 12058931, 12643589]`
  (`backend/app/services/target_retrieval.py`).
- Rationale: the prior pilot availability manifest
  (`data/manifests/pilot_mast_availability_30.json`, 2026-11-28) showed
  12058931 with a clean 17 products / 17 quarters (Q1–Q17), within the
  configured 20-product-per-target limit, whereas 10748393 (26 products /
  15 quarters) and 12643589 (25 / 17) contain duplicate products per quarter
  that risk the client’s “multiple identity-matching products” fail-closed
  path. Availability was re-verified live (see §3) rather than assumed.
- The completed backend analysis (§4–§7) was explicitly **bounded to
  quarters Q1–Q4** via the supported `?quarters=1,2,3,4` parameter. This is
  a subset of the 17 available quarters; “complete coverage” below means
  complete with respect to the requested selection, not all 17 quarters.

## 3. Actual MAST retrieval evidence

MAST query used by the existing client
(`src/astrotransit/data/mast_client.py`):
`astroquery.mast.Observations.query_object("KIC 12058931", radius="0.001 deg")`,
filtered to `obs_collection=Kepler`, `productType=SCIENCE`,
`productSubGroupDescription=LLC`; downloads from
`https://mast.stsci.edu/api/v0.1/Download/file?uri=<dataURI>`.

Live API results (real backend, no mocks):

| Call | Result | Elapsed |
|---|---|---|
| `GET /api/v1/targets/search?query=12058931` (cold, first) | 200, `verified_target: true`, “17 quarters available” | 56,224 ms |
| `GET /api/v1/targets/search?query=12058931` (warm repeat) | 200, same | 5,064 ms |
| `GET /api/v1/targets/12058931/availability` | 200, `products_found=17`, `identity_matching_products=17`, quarters 1–17, 0 identity issues | 5,609 ms |

The large cold/warm variance is itself a finding (defect D15-1): the first
search evidently consumed slow/transient-retried MAST attempts
(`inspect_kepler_long_cadence_availability_with_retry`, up to 3 attempts),
while warm calls took ≈5 s.

Bounded analysis call:
`POST /api/v1/analysis/targets/12058931?quarters=1,2,3,4` →
HTTP 200 after **1,266,217 ms (≈21.1 min)**, response 61,252 bytes;
`analysis_id=ad87fb64-722c-4726-a68d-1f2b64ca8830`,
created `2026-12-09T08:51:22Z`. Retrieval manifests for Q1–Q4 were written
14:20:54–14:21:22 local time (≈28 s for 4 quarters, ≈7 s each including a
fresh MAST product query per quarter).

## 4. FITS identity and checksum verification

Retrieval accounting from the real response: `products_discovered=17`
(availability query inside the run), `products_selected=4`,
`products_downloaded=4`, `products_rejected_identity=0`,
`products_failed=0`, `failures=[]`.

| Quarter | Filename | Size (bytes) | SHA-256 |
|---|---|---|---|
| Q1 | `kplr012058931-2009166043257_llc.fits` | 192,960 | `17ed33cccb095116adbf7cfb8d78785af0bb96e464463fe3097f93875dfb5f6c` |
| Q2 | `kplr012058931-2009259160929_llc.fits` | 466,560 | `801879c648a872098d817e6e06e86b16b3fd96481067201fd9a3b60db4b44f95` |
| Q3 | `kplr012058931-2009350155506_llc.fits` | 466,560 | `9034cd0b2cdca588015746fe0d5ab899019172314d2596da902eb28ed99a8147` |
| Q4 | `kplr012058931-2010078095331_llc.fits` | 469,440 | `aa3ec0d24000edf05fe239b1846be65e40408175f3a37ad63f18b23fda666a02` |

All four share `obs_id=kplr012058931_lc_Q011111111111111111`.
Independently re-verified after download: SHA-256 of each file on disk
equals its manifest (`data/manifests/kepler_fits_kplr012058931_q<N>.manifest.json`);
every manifest check is `true` (`sha256_verified_after_write`,
`size_matches_mast`, `fits_opens`, `header_kepid_matches`,
`header_quarter_matches`); FITS headers independently read as
`KEPLERID=12058931` with `QUARTER` matching the requested quarter.
No product was silently discarded or substituted; Q5–Q17 were simply not
selected in the bounded run. (A later browser-initiated full run, §8,
additionally retrieved Q5 — `kplr012058931-2010174085026_llc.fits`,
492,480 bytes, SHA-256
`b450c73798f45ee16a5240e2152077cd652bd794526b95229c85f73001a0c19d`, all
manifest checks `true` — before the operator stopped the backend.)

## 5. Quarter coverage and partial failures

For the bounded run: retrieval `status=ok`, `coverage_status=complete`
(w.r.t. the requested Q1–Q4), `quarters_represented=[1,2,3,4]`,
`quarters_not_represented=[]`, `n_combined_observations=12853`,
`unified_bls_status=ok`. No partial-coverage situation occurred in the
completed run, so the partial-coverage path was **not** exercised with real
data in Phase 15 (it remains covered by Phase 14 mocked tests). The
browser-initiated all-quarter run (§8) was stopped during retrieval/BLS
and produced no analysis, so it is not evidence of partial coverage either.

## 6. Unified BLS invocation evidence

Independent re-processing of the four downloaded files with the approved
core pipeline (no backend, no BLS) reproduced the API result exactly:

- Loaded config: `max_interpolation_gap_days=0.0`,
  `segment_gap_days=0.75`, `quality_policy="zero"`.
- Per-file preprocessing (independent, timed): Q1 1417 valid (0.03 s),
  Q2 3793 (0.03 s), Q3 3888 (0.02 s), Q4 3755 (0.02 s).
- `combine_preprocessing_results` (existing D-008 implementation, 0.04 s):
  `n_combined=12853` — identical to the API’s `n_combined_observations`;
  strictly increasing chronological BKJD order; quarters `[1,2,3,4]`;
  10 segments; retained quality values `[0]`; BKJD range
  131.5121–442.2032 (310.69 d baseline).
- Gaps preserved: 12 gaps > 0.75 d, largest 4.802 d at the Q1→Q2 boundary
  (BKJD 164.983 → 169.785), then 3.985 d, 2.902 d (Q3→Q4), 2.207 d, …
  No observations exist inside these gaps (no interpolation across them).

Exactly one unified BLS invocation is evidenced by: a single
`analysis_id`; every candidate’s discovery provenance carries
`discovery_mode="unified_d008"` and the 4-element `source_fits_sha256s`;
extraction metadata likewise has `discovery_mode="unified_d008"`; and the
Phase 14 code path (`run_target_analysis` → one `run_multi_fits_analysis`).
The search warning was `period_grid_truncated: 923697 > 200000` — the
approved config’s autopower grid (923,697 periods) was truncated to the
configured 200,000 cap by the existing implementation. Stage timings are
not emitted by the API; derived from manifest timestamps (≈28 s retrieval)
plus the independent preprocessing/combination timings (<0.2 s total), the
≈21 min wall time is dominated by BLS (inference, below, is comparatively
negligible). This attribution is arithmetic inference, not instrumentation.

## 7. Candidate extraction and CNN inference evidence

`discovery_status=ok`, `candidate_count=5`, `errors=[]`. Every candidate
has extraction `ok`, adapter `ok`, inference `ok` (once per candidate;
checkpoint SHA-256 `088949d5…a76764fa`, adapter config hash
`b7e9f61d…cbcff815`). Scores are the experimental raw sigmoid output
(`score_name=raw_sigmoid_output`, `experimental=true`,
`scientifically_validated=false`) — not probabilities of planethood and
not ASTROTRANSIT-validated classifications:

| Candidate | Period (d) | Epoch BKJD | Duration (h) | BLS power | SNR | Transits | Raw score |
|---|---|---|---|---|---|---|---|
| `…-bls-0001-823d656ef50e` | 20.683924 | 149.5079 | 6.0 | 463.547 | 30.26 | 14 | 0.972790 |
| `…-bls-0002-d1b8032e27d7` | 41.368072 | 170.1912 | 6.0 | 300.848 | 24.45 | 7 | 0.439689 |
| `…-bls-0003-8ff68a77de49` | 82.741013 | 170.1912 | 6.0 | 154.056 | 17.52 | 4 | 0.031614 |
| `…-bls-0004-14ec49f5e7c6` | 5.170814 | 133.9954 | 6.0 | 145.191 | 16.62 | 58 | 0.862558 |
| `…-bls-0005-e474e4945e21` | 144.816685 | 273.5975 | 5.3 | 94.571 | 13.74 | 2 | 0.026823 |

Arithmetic observation only (no scientific interpretation is made):
candidates 4, 1, 2, 3 have periods ≈ P, 4P, 2P, 4P of 5.170814 d, i.e.
harmonic-related peaks from the same BLS search; candidate 5 is distinct.
`GET /api/v1/analysis/{id}` and
`GET /api/v1/analysis/{id}/candidates/{candidate_id}` both returned 200
with the same 5 candidates; an unknown analysis id returned a clean 404
`not_found` error body. The response text contains no local filesystem
path (`D:` check negative; temp paths are sanitized to basenames).

## 8. Browser/API journey results

Real Edge (CDP) journey against the real backend + Vite dev server:

- **Attempt 1 — search failed in the browser.** Typing 12058931 and
  clicking Search produced the UI error
  “Target workflow error (request_failed) — signal timed out”, while the
  backend log shows the same search query eventually returning HTTP 200.
  Cause: the frontend `searchTargets` uses `AbortSignal.timeout(10000)`
  (availability: 15 s) against MAST calls whose observed latency ranged
  5–56 s (defect D15-1). Check Availability/Run Discovery stayed disabled.
- **Attempt 2 — search + availability succeeded.** Search results rendered
  in ≈5.1 s (“KEPID 12058931 — verified_target: true — 17 quarters
  available”); Check Availability rendered in ≈5.1 s (“Quarters
  available: 1…17”, “Products found: 17 (identity-matching: 17)”).
- **Attempt 3 — Run initiated, not completed in browser.** With search
  (≈5.1 s) and availability (≈5.1 s) again successful, Run Discovery was
  clicked; the honest loading state “Retrieving & analyzing…” was visible
  at 0 s/15 s/30 s polls (screenshot 04). The frontend requests **all 17
  quarters** (no subset UI), and the 4-quarter subset alone took ≈21 min
  at the 200,000-period cap, so a full run is expected to take on the
  order of 1–2 hours (estimate by point-count scaling, not measured). The
  browser observation was stopped after 30 s; backend retrieval had
  reached Q5 (manifest 09:18:41Z, §4) when the operator stopped the
  backend. **Result rendering in the browser was therefore not verified.**
- Experimental labeling was visible throughout (header “MODEL LOADABLE
  (EXPERIMENTAL)”, ready banner “experimental; not ASTROTRANSIT-domain
  scientifically validated”); no fake progress percentage is shown; no
  local paths appeared in the rendered DOM text.

Screenshots/log: `reports/phase15_evidence/01_transit_page.png`,
`02_after_search.png`, `03_after_availability.png`,
`04_run_started_loading.png`, `05_run_not_completed_within_30s.png`
(Attempt 1’s timeout screenshot was overwritten by later attempts with the
same filename; its DOM error text is recorded in the driver log output
quoted above). Full JSON responses and driver logs were kept outside the
repo under the session temp `phase15/` directory.

## 9. Screenshots or logs where available

See §8 list. Backend/frontend logs and the raw API JSON
(`analysis_q1-4_12058931.json`) were retained in the session temp
directory rather than committed into the tree.

## 10. Regression test results

| Suite | Result |
|---|---|
| Full backend (`backend/tests`, incl. Phase 13 retrieval, Phase 14 unified non-slow + slow real-pipeline integration) | **44 passed** (40.27 s) |
| `tests/test_preprocessing` + `tests/test_search` | **50 passed** (22.72 s) |
| `tests/test_adapter` + `tests/test_models` | **56 passed** (137.81 s) |
| `tests/test_frontend` | **6 passed** after the Step 6 correction; before it: 4 passed, 2 failed (stale assertions, §11) |
| Ruff (backend app, touched test files incl. corrected frontend test) | **All checks passed** (one E501 introduced by the correction was fixed by string splitting and re-verified) |
| Frontend production build (`npm.cmd run build`) | **passed** (7.25 s) |

One pre-existing `StarletteDeprecationWarning` (httpx/starlette testclient)
appears throughout; no test failed.

## 11. Limitations and unresolved defects

Step 6 (stale frontend tests) — evidence and narrow correction made:
`test_transit_analysis_has_persistent_illustrative_disclosure` failed at
line 20 (`"Catalogue-sourced parameters"`), and three further exact phrases
on lines 21–23 are also absent. The disclosure *intent* is intact in the
current UI (lines 584–587: “Illustrative demo data — not actual pipeline
output”, “synthetic demonstrations”, “not NASA FITS observations, not
ASTROTRANSIT BLS discoveries, not trained CNN predictions”; provenance
panel with `Catalogue-sourced` values, “not measured by this
UI/pipeline run”). `test_upload_ui_is_disabled_and_does_not_promise_inference`
asserted the pre-Phase-11 disabled-upload UI, behavior intentionally
replaced in Phases 11–12 (commit `38d2414`) once the verified checkpoint
was integrated, with experimental-raw-score labeling retained.
Both tests were therefore corrected narrowly in
`tests/test_frontend/test_transit_analysis_integrity.py`: stale exact
phrases replaced by equivalent current honesty strings, and the
disabled-upload assertions replaced by enabled-upload assertions that
preserve the anti-fabrication requirements (experimental labeling present,
`apiClient.analyzeFits` used, no `/predict`, no threshold/classification
promise, no fabricated prediction rendering). Result: 4 passed/2 failed →
**6 passed**. This does not conceal a regression: the replaced behavior is
the documented, committed Phase 11/12 decision, and the honesty assertions
were kept or strengthened.

Unresolved defects found by this verification (none fixed — verification
phase; recommendations only):

- **D15-1 (browser journey, intermittent):** frontend search timeout 10 s /
  availability 15 s vs MAST latency observed at 5–56 s. Attempt 1 failed in
  a real browser while the backend succeeded seconds later. Recommend
  aligning client timeouts with the backend retry budget (or a retry UX).
- **D15-2 (provenance loss in HTTP responses):** `AnalysisProvenanceResponse`
  (`backend/app/schemas.py`) drops the `unified_coverage`,
  `preprocessing_summary`, and `unified_file_outcomes` keys that
  `run_multi_fits_analysis` sets — both the target-analysis response and
  `GET /analysis/{id}` expose only 11 provenance keys. Retrieval-level
  coverage fields remain available, but per-file outcomes are not visible
  via the API (Phase 14 service-level tests could not see this). Recommend
  adding the fields to the schema plus a TestClient regression assertion.
- **D15-3 (runtime):** default search config truncates 923,697 autopower
  periods to 200,000 and BLS dominates (≈21 min for 4Q/12,853 points;
  full-target browser run impractical, synchronous endpoint, no progress
  or cancellation). Any grid/config change is a scientific-method decision
  requiring separate approval; an async-job UX is an implementation change.
- **D15-4 (minor):** backend CORS origins list Vite ports 5173/4173 but the
  dev server uses port 3000; masked by the Vite `/api` proxy in dev.

Other limitations: single target, single bounded (Q1–Q4) completed real
run; all-17-quarter completion not demonstrated anywhere; browser result
rendering not reached; analysis store is process-local (stopping the
backend discards `ad87fb64…` — by design, Phase 11 limitation);
`mast_cache_dir`/timeout settings remain documented-but-unused;
CNN remains experimental (domain-shift validation outstanding).

## 12. Final readiness verdict (claims kept distinct)

- **Implementation complete:** *Yes, with open defects.* Phases 11–14 code
  paths are implemented and were exercised end-to-end at API level;
  defects D15-1…D15-4 remain open.
- **Real-data backend verified:** *Yes for the bounded run; no for the
  full target.* Real MAST retrieval, identity/checksum validation, D-008
  combination (independently reproduced, 12,853 observations), one unified
  BLS, extraction/adapter/CNN, and GET endpoints were verified on real
  Q1–Q4 data for KEPID 12058931. The all-17-quarter analysis was not
  completed.
- **Browser E2E verified:** *No — partially exercised only.* A real Edge
  browser successfully searched and checked availability and initiated a
  run with a visible loading state (after one timeout failure, D15-1);
  candidate/provenance rendering after a completed browser-initiated run
  was **not** reached or verified.
- **Scientifically validated CNN:** *No.* Scores shown are experimental raw
  sigmoid outputs from the pinned external checkpoint, explicitly labeled
  not scientifically validated / not calibrated for ASTROTRANSIT use.

Files changed by Phase 15: this report; screenshots under
`reports/phase15_evidence/`; the documented test correction in
`tests/test_frontend/test_transit_analysis_integrity.py`; downloaded
KEPID-12058931 Q1–Q5 FITS files and their manifests under `data/`
(produced by the application itself). No application code, scientific
configuration, or CNN weights were modified, and no Git operations were run.
