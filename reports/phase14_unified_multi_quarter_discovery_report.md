# Phase 14 — Unified Multi-Quarter BLS Discovery Report

Date: 2026-12-09
Status: Implemented and validated with mocked-MAST tests (including one slow
real-pipeline integration test). **No real MAST/browser end-to-end run was
performed in Phase 14.**

## 1. Summary

Phase 14 removes the Phase 13 limitation (§10.2 of the Phase 13 report) where
each automatically retrieved FITS product received its own BLS search. The
automatic target workflow is now:

**MAST retrieval → per-file FITS identity validation → independent
quarter/segment preprocessing → D-008 combination of valid observations →
ONE unified BLS search → candidate extraction → Phase 9 adapter →
Phase 10 CNN inference (once per unified candidate).**

Manual single-file upload (`POST /api/v1/analysis/fits`) is unchanged in
behavior and remains the optional advanced path.

## 2. Existing D-008 implementation reused (no new science code)

Inspection confirmed the approved D-008 implementation already exists and is
used by the pilot workflow (`scripts/pilot_workflow.py`):

- `src/astrotransit/preprocessing/combined.py::combine_preprocessing_results`
  — concatenates only *valid, already-preprocessed* observations; stable
  chronological ordering; globally unique segment IDs; per-observation
  quarter/segment/quality/cadence arrays; source SHA-256 list; per-source
  identity reports; `discovery_input_hash`. Single-KEPID enforced.
  Raw flux is never re-concatenated or re-detrended.
- `src/astrotransit/preprocessing/pipeline.py::preprocess_lightcurve_file`
  — per-file preprocessing with `expected_kepid` identity validation
  (quality filtering, segment identification, segment-wise normalization/
  detrending; `config/preprocessing.yaml` has
  `max_interpolation_gap_days: 0.0`, `segment_gap_days: 0.75`).
- `src/astrotransit/search/bls.py::search_bls_from_preprocessing` — duck-typed
  on `combined_*` arrays + `kepid` + `to_metadata()`; works unchanged on a
  `CombinedPreprocessingResult` (`discovery_mode="unified_d008"` propagates
  into candidate provenance). Algorithm/config unchanged.
- `src/astrotransit/dataset/extraction.py::extract_candidate` — likewise
  duck-typed on combined arrays; works unchanged on the combined result.
- Existing tests: `tests/test_preprocessing/` (incl. combination tests in
  `test_checkpoint_parallel.py`) and `tests/test_dataset/test_rc_fixes.py`.

No files under `src/astrotransit/` were changed in Phase 14.

## 3. End-to-end architecture (what changed)

### `backend/app/services/analysis.py`
- Extracted shared helpers from `run_fits_analysis` (behavior verified
  unchanged by the Phase 11 test suite): `_load_configs`,
  `_load_model_or_none`, `_source_shas`, `_process_candidates`
  (extraction → adapter → inference per candidate, discovery preserved on
  downstream failure). Both single-file and unified paths use them.
- New `run_multi_fits_analysis(*, files, kepid)`:
  1. Per-file upload validation; identical SHA-256 content deduped
     (`skipped_duplicate` outcome; no duplicate preprocessing/BLS/records).
  2. Per file: `validate_fits_target_identity` then independent
     `preprocess_lightcurve_file(..., expected_kepid=kepid)`. Failures are
     recorded per file (`unified_file_outcomes`: stage
     `validation|fits_identity|fits_read|preprocessing`) and exclude only
     that file.
  3. `combine_preprocessing_results` over successful results.
  4. Zero valid combined observations → structured failed response
     (no BLS fabricated, nothing stored).
  5. Exactly one `search_bls_from_preprocessing(combined, search_config)`.
  6. `_process_candidates` on the combined representation: extraction and
     adapter use combined arrays; inference runs once per unified candidate.
- Provenance now includes sanitized `unified_coverage`
  (`quarters_represented`, `n_combined_observations`, `n_segments`,
  gap count, `discovery_input_hash`), sanitized combined summary (paths
  stripped), `source_fits_sha256s`, and per-file outcomes.
  Also fixed extraction metadata leaking local temp paths
  (`source_fits_path` reduced to basename) — affects single-file path too,
  strictly less leakage than before.

### `backend/app/services/target_retrieval.py`
- `run_target_analysis` now retrieves products (Phase 13 path unchanged:
  identity-validated selection, checksum re-verification, dedupe, limits,
  semaphore) and calls `run_multi_fits_analysis` **once** with all unique
  downloaded files. Per-file processing failures from the unified stage are
  merged into retrieval reporting.
- Coverage accounting in `TargetRetrievalResponse`: `products_discovered`,
  `products_selected`, `products_downloaded`, `products_rejected_identity`,
  `products_failed`, `quarters_represented`, `quarters_not_represented`
  (quarter + reason), `coverage_status`
  (`complete|partial|unavailable|failed`), `unified_bls_status`,
  `n_combined_observations`. Retrieval failures carry `failure_kind`
  (`checksum_failed|fits_identity_rejected|download_failed|processing_failed`).
- `TargetAnalysisResponse` gains primary field `analysis` (the single unified
  analysis); Phase 13 field `analyses` retained as `[analysis]`/`[]` for
  backward compatibility.

### Partial-coverage policy (explicit)
If ≥1 valid quarter remains after partial retrieval/processing failure, the
unified analysis proceeds on the remaining valid observations and the
response reports `coverage_status="partial"` with per-quarter reasons —
complete coverage is never claimed silently. If no valid observations
remain, status is `failed` with `unified_bls_status="not_run"` (or the BLS
failure status) and zero fabricated candidates.

### Frontend (`TransitAnalysis.tsx`, `types/index.ts`)
Target card now displays product counts (discovered/selected/downloaded/
identity-rejected/failed), quarters included in the unified analysis,
coverage status, a **Partial coverage** warning banner, per-quarter
not-represented reasons, unified BLS status and combined-observation count,
and renders the single unified analysis. No progress percentages are
fabricated (honest loading state retained).

## 4. Files changed

- `backend/app/services/analysis.py` — shared candidate-processing refactor;
  new `run_multi_fits_analysis`; path-leak fixes.
- `backend/app/services/target_retrieval.py` — unified target analysis +
  coverage accounting + failure classification.
- `backend/app/schemas.py` — coverage fields on `TargetRetrievalResponse`;
  `analysis` field on `TargetAnalysisResponse`.
- `frontend/src/types/index.ts` — matching type updates.
- `frontend/src/pages/TransitAnalysis.tsx` — unified/partial-coverage display.
- `backend/tests/test_unified_discovery.py` (new) — 12 Phase 14 tests.
- `reports/phase14_unified_multi_quarter_discovery_report.md` (this file).

No Git operations. All pre-existing dirty/untracked work preserved.

## 5. Provenance / safeguard guarantees

- BKJD timestamps, quarter, segment, quality and cadence preserved per
  retained observation through preprocessing → combination (asserted in
  tests against an independent core-only reference combination).
- No cross-quarter detrending or interpolation: preprocessing is per-file;
  combination concatenates preprocessed valid points only
  (`max_interpolation_gap_days=0.0` asserted from loaded config).
- BLS uses combined preprocessed observations only; no KOI ephemerides,
  labels, dispositions, D-011 or D-014 metadata anywhere in upstream inputs
  (adapter-kwarg leakage test scans for catalogue terms).
- CNN stays experimental raw sigmoid, `scientifically_validated=false`, no
  thresholds/binary classifications added.
- No local filesystem paths in API responses (sanitized summaries/outcomes;
  API test asserts the pytest temp path is absent).
- Raw FITS never modified; downloads keep Phase 13 storage/manifests.

## 6. Tests and validation (actual results)

New `backend/tests/test_unified_discovery.py` (12 tests):
1. Multi-quarter combination equals independent core reference; quarters
   represented; source SHA list; gap interval contains zero observations.
2. Call counting (real implementations wrapped): preprocessing ×3 files,
   BLS ×1, adapter ×candidates with combined-length inputs, inference
   ×candidates (not ×files); extraction `discovery_mode="unified_d008"`.
3. Duplicate product preprocessed once.
4. Identity-mismatch file excluded (`fits_identity`), other quarter proceeds.
5. All-invalid input → structured failed response.
6. Corrupt FITS excluded; good quarter proceeds.
7. All-quality-flagged input → zero combined observations → failed.
8. Adapter failure preserves all unified candidates + discovery fields.
9. No KOI/catalogue leakage into adapter inputs/extraction metadata.
10. API partial coverage: 3 selected quarters, Q2 download fails →
    `coverage_status="partial"`, represented `[1,3]`, not-represented Q2
    with reason, single unified `analysis`, `analyses` compat length 1.
11. Frontend partial-coverage strings present (static check).
12. **Slow real integration**: 3 synthetic quarters through real
    preprocessing + combination + BLS + adapter + real CNN inference →
    completed, all quarters represented, ≥1 candidate with real
    experimental inference score. (Search grid pinned via existing
    `load_search_config` test pattern; algorithm itself unmocked.)

Results:
- Phase 14 non-slow: **11 passed, 1 deselected** (slow excluded).
- Slow real integration: **1 passed** (10.3 s).
- Full backend suite: **44 passed** (42 non-slow incl. Phase 11 + Phase 13
  regression + 2 slow), 0 failed.
- `tests/test_preprocessing` + `tests/test_search`: **50 passed**.
- `tests/test_adapter` + `tests/test_models`: **56 passed**.
- Ruff on all touched Python files: **All checks passed!**
- Frontend `npm.cmd run build`: **passed**.
- `tests/test_frontend`: **4 passed, 2 failed — pre-existing stale tests.**
  `test_transit_analysis_has_persistent_illustrative_disclosure` asserts
  pre-Phase-12 disclosure wording ("Catalogue-sourced parameters") and
  `test_upload_ui_is_disabled_and_does_not_promise_inference` asserts the
  pre-Phase-11/12 disabled-upload UI. Both assert behaviors intentionally
  replaced in Phases 11–12; Phase 14 did not change those strings/behavior.
  They should be updated in a dedicated frontend-test maintenance change,
  not silently edited here.

## 7. Remaining limitations

1. Synchronous execution retained: multi-quarter retrieval + unified BLS
   blocks the request; frontend shows an honest loading state only.
2. Analysis store remains process-local/non-persistent (Phase 11 limitation);
   automatic-run metadata is returned but not persisted as a job record.
3. `mast_cache_dir`/timeout settings remain documented-but-unused (Phase 13
   limitation carried over; core client defaults govern).
4. Search supports KEPID/KIC identifiers only.
5. Default `config/search.yaml` grid is heavy (up to 200k periods); automatic
   runs with many quarters/points may be slow under the approved default
   config — unchanged by design (no config changes permitted).
6. CNN inference remains experimental and not scientifically validated.
7. No real MAST/browser end-to-end verification was performed; MAST access
   is mocked in tests, and the frontend was validated by build + static
   checks only.
