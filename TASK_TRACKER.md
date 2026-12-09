# TASK_TRACKER.md — ASTROTRANSIT

Live delivery plan. Source of truth for what is actually done.
Deliverables and gates come from `TECHNICAL_SPEC.md` §14 and §12.2.

**Last updated:** 2026-11-29
**Current phase:** 30-KEPID pilot readiness workflow implemented offline. Frontend fully built and verified (1593 modules, exit 0). Simulator usability improvements complete: 3D/2D synchronization, 5-step guided tour, host-star identity panels, parameter docs, dashboard data corrected to 471 FITS from verified manifest. Backend (FastAPI) not yet started; frontend operates in graceful offline mode. Approved policies D-001..D-005, D-007, D-008, D-011..D-013, DS-001..DS-006 remain in force. Dataset remains insufficient for meaningful CNN training.

---

## Status legend

| Status | Meaning |
|---|---|
| `Not started` | No work begun |
| `In progress` | Work begun, not verified |
| `Blocked` | Cannot proceed; see blockers |
| `Done` | Implemented **and** verified, with evidence recorded |

A task is never `Done` because code exists. It is `Done` when its verification step was
executed and its evidence is recorded here.

---

## Summary

| Day | Theme | Gate | Status |
|---|---|---|---|
| 0 | Documentation and project foundation | Docs consistent | **Done** |
| 1 | Foundation and data exploration | G1 (partial) | **Done** |
| 2 | Data acquisition and preprocessing | G1, G2 | **Replanned** (D-001 resolved; architecture reset to independent discovery) |
| 3 | Dataset preparation and baseline | G3 | Not started |
| 4 | 1D CNN development | G4 | Not started |
| 5 | Evaluation and backend | G5, G6 | Not started |
| 6 | Frontend | G7 (partial) | Not started |
| 7 | Integration and delivery | All acceptance criteria | Not started |

---

## Day 0 — Documentation and project foundation

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
| D0-01 | Inspect workspace, confirm no existing project or Git repo | Inspection notes | Directory listing executed | **Done** |
| D0-02 | Write expanded technical specification | `TECHNICAL_SPEC.md` v1.1 | Consistency review (D0-06) | **Done** |
| D0-03 | Write permanent agent rules | `AGENTS.md` | Manual review | **Done** |
| D0-04 | Write delivery tracker | `TASK_TRACKER.md` | Manual review | **Done** |
| D0-05 | Write data dictionary template | `DATA_DICTIONARY.md` | Schema fields checked against live archive | **Done** |
| D0-06 | Write ML methodology | `ML_METHODOLOGY.md` | Consistency review | **Done** |
| D0-07 | Cross-document consistency check | Check output | Script executed, results recorded | **Done** |

**Evidence**

- Workspace inspection: no `ASTROTRANSIT` directory and no Git repository existed before this
  task; nothing was overwritten.
- KOI catalogue columns verified on 2026-11-27 with a TAP query against
  `https://exoplanetarchive.ipac.caltech.edu/TAP/sync` (see `DATA_DICTIONARY.md` §3).
- Cross-document consistency check: see §Verification log below.

---

## Day 1 — Foundation and data exploration

**Goal:** a real Kepler FITS file parses, the catalogue snapshot is checksummed, and the quality
bit table is transcribed from the Kepler Archive Manual.

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
| D1-01 | Initialise repo structure, `requirements.txt`, `.gitignore`, `.env.example`, `config/*.yaml` skeletons | Working tree + installable env | `pip install -r requirements.txt` succeeds | **Done** |
| D1-02 | MAST connectivity check and raw cache layout | `src/astrotransit/data/mast_client.py`, cache dir | Script fetches metadata for one target | **Done** |
| D1-03 | Download and checksum a KOI catalogue snapshot; verify schema | `data/raw/koi/*.csv` + manifest | Row count, column presence, disposition value domains | **Done** |
| D1-04 | Inspect a real Kepler FITS file; confirm columns, units, header keys | Updated `DATA_DICTIONARY.md` | Field-by-field comparison with the file | **Done** |
| D1-05 | Transcribe `QUALITY` bit table from the Kepler Archive Manual | `DATA_DICTIONARY.md` quality table | Review against the manual; mark verified | **Done** |
| D1-06 | Plot one real light curve | `reports/figures/day1_<kepid>.png` | Figure exists, axes labelled, source recorded | Not started |

**Evidence**

- Repository structure created under `D:\ASTROTRANSIT`; no Git repository existed beforehand.
- `requirements.txt` installed into `.venv` (Python 3.11.9); `pip check` → **No broken requirements
  found**; TensorFlow 2.21.0 / Keras 3.12.0 import on CPU.
- All four `config/*.yaml` files load through `astrotransit.config.load_config`;
  `catalogue.disposition_field` is `null` (D-001 open).
- KOI snapshot: `data/raw/koi/koi_cumulative_20261127T121456Z.csv`, 9,564 rows, 925,231 bytes,
  SHA-256 `45fb460e21f9fdb5932e293d2d6ce6cc69582ce1b14588aed37410893ed4653c`.
  `koi_disposition`: CANDIDATE 1,977 / CONFIRMED 2,748 / FALSE POSITIVE 4,839;
  `koi_pdisposition`: CANDIDATE 4,717 / FALSE POSITIVE 4,847; 2,749 rows differ.
- FITS product: `kplr010797460-2009259160929_llc.fits`, KIC 10797460, Q2, long cadence, 466,560
  bytes, SHA-256 `2227adc194c18877c6d8ecdeaad94751095f48d43bd92fbe06c59983eeae7d2e`; 3 HDUs,
  4,354 rows; `SAP_QUALITY` present, `QUALITY` absent.
- Time system verified as BKJD = JD − 2454833.0, TDB, barycentric (Kepler Archive Manual
  KDMC-10008-006 p.13/p.17); quality table transcribed from Table 2-3, p.19.
- `pytest -q` → **16 passed**; `ruff check .` → **All checks passed**.
- D1-06 real light curve: eports/figures/day1_lightcurve.png\ (1500x900), metadata eports/experiments/day1_lightcurve_metadata.json\; raw PDCSAP_FLUX plotted, no filtering/normalization/detrending; non-finite points marked.
- Quality bit audit: KSCI-19116-002 Appendix A (Table 2-3, p.37) confirmed bit 20 = 524288 (2^19); KDMC-10008-006 printed 545288. Bits 20-21 K2-only. Docs updated; discrepancy preserved.
- Git repository initialized on `main`; `.gitignore` excludes raw/processed data, model artefacts,
  `.venv` and `.env`.

**Day 1 exit criteria:** FITS parses, snapshot checksum recorded, quality table verified, and one real light-curve plot produced. Day 1 is complete.

---

## Day 2 — Data acquisition and preprocessing

**Goal:** reproducible ingestion and segment extraction with full rejection accounting.

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
| D2-A1 | KOI disposition exploratory audit (\koi_disposition\ vs \koi_pdisposition\) | \scripts/audit_koi_dispositions.py\, eports/experiments/day2_koi_audit.*\ | \pytest tests/test_data/test_koi_audit.py -q\ (7 passed); outputs generated | **Done** |
| D2-01 | MAST downloader for multiple quarters with caching and deduplication | `data/mast_client.py` | Re-run produces identical checksums; duplicates detected | Not started |
| D2-02 | KOI label association using the approved disposition field | `data/koi_catalogue.py` | Label mapping tests; excluded categories counted | Not started |
| D2-03 | FITS reader implementing the extraction contract | `data/fits_reader.py` | Unit tests: valid file, missing column, corrupt file | Not started |
| D2-04 | Quality filtering + rejection accounting | `preprocessing/quality_filter.py` | Unit tests per rejection reason; counts reconcile | Not started |
| D2-05 | Median normalisation | `preprocessing/normalization.py` | Unit tests: median ≈ 0 after transform; originals preserved | Not started |
| D2-06 | Transit-centred segmentation (Strategy A) with coverage rules | `preprocessing/segmentation.py` | Shape, finiteness, coverage and gap rejection tests | Not started |
| D2-07 | Dataset assembly + manifest generation | `data/manifests/dataset_manifest.json` | Manifest validates; all fields populated from real data | Not started |
| D2-08 | Segment store (`.npz` + index CSV) | `data/processed/` | Reload test: arrays and metadata match | Not started |

**Exit criteria:** G1 and G2 pass. Every dropped sample is counted. No synthetic values.

---

## Day 3 — Dataset preparation and baseline

**Goal:** leakage-safe splits and a reference classifier.

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
| D3-01 | Deterministic target-level stratified split | `data/splitting.py` + `split_manifest.json` | Manifest hash stable across two runs | Not started |
| D3-02 | Scientific leakage test suite | `tests/test_scientific/` | Disjointness, duplicate, provenance tests pass | Not started |
| D3-03 | Class distribution analysis per split | `reports/experiments/day3_class_balance.md` | Counts derived from manifest, not estimated | Not started |
| D3-04 | Baseline feature extraction + classifier | `models/baseline.py` | Trains on train split, evaluates on val split | Not started |
| D3-05 | Baseline evaluation record | `reports/experiments/baseline_metrics.json` | Metrics reproducible from stored predictions | Not started |
| D3-06 | CNN dataset builder (phase-folded BLS-aligned tensors, eligibility, KEPID split, NPZ/manifest/audit/checksums, CLI, tests) | `src/astrotransit/dataset/`, `config/dataset.yaml`, `scripts/build_cnn_dataset.py`, `tests/test_dataset/` | `pytest -q` 103 passed; `ruff check .` pass; smoke build on verified FITS+KOI with `--allow-small-dataset` | **Done** (insufficient data for meaningful CNN training) |
| D3-07 | 30-KEPID pilot acquisition/readiness workflow (offline implementation only) | `src/astrotransit/pilot/`, `scripts/pilot_workflow.py`, `tests/test_pilot/`, `data/manifests/pilot_selection_30_2026-11-28.json`, readiness report | `pytest -q` 117 passed; `ruff check .` pass; selection manifest has 30 unique KEPIDs from real local KOI snapshot; no downloads/network | **Done** (no data downloaded; availability/processing NOT MEASURED) |

**Exit criteria:** G3 passes. Training is blocked until it does. Dataset builder implemented but current local verified data insufficient for meaningful CNN training/evaluation. Pilot workflow ready; actual MAST acquisition/processing requires separate user authorization.

---

## Day 4 — 1D CNN development

**Goal:** a complete, reproducible training run.

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
| D4-01 | CNN module matching `config/model.yaml` | `models/cnn.py` | Model summary matches configured shapes | Not started |
| D4-02 | CPU smoke test on a tiny subset | Smoke run log | Run completes; loss finite; artefacts written | Not started |
| D4-03 | Colab training entry point | `notebooks/04_cnn_experiments.ipynb` / `training/train.py` | Same config runs locally and on Colab | Not started |
| D4-04 | Checkpointing, early stopping, history | Run directory | Reload best checkpoint; history length matches epochs | Not started |
| D4-05 | Full training run and artefact set | `models/astrotransit_v1_<run_id>/` | §7.10 completeness check passes | Not started |

**Exit criteria:** G4. Complete artefact directory, no hand-edited metrics.

---

## Day 5 — Evaluation and backend

**Goal:** honest test-set evaluation and a serving API.

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
| D5-01 | Test evaluation + bootstrap CIs + breakdowns | `metrics.json`, `roc.json`, `pr.json` | Recomputed from frozen model; matches stored values | Not started |
| D5-02 | Error analysis (≥10 FP, ≥10 FN or all) | `reports/experiments/day5_error_analysis.md` | Every listed case traceable to a KEPID | Not started |
| D5-03 | Model export + metadata + env capture | `metadata.json`, `env.json` | Reload test reproduces predictions | Not started |
| D5-04 | FastAPI skeleton, lifespan model load, health + model info | `backend/app/` | `/health`, `/model/info` tests pass | Not started |
| D5-05 | `/predict` and `/lightcurves/preview` | Route + service modules | Contract tests with a real sample | Not started |
| D5-06 | Validation, error taxonomy, CORS, size limits | Error handlers | Tests for every error code in Appendix B | Not started |

**Exit criteria:** G5 and G6. No test-set tuning occurred.

---

## Day 6 — Frontend

**Goal:** a scientific dashboard driven entirely by real artefacts.

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
| D6-01 | App shell, routing, design tokens, API client | `frontend/src/` | Builds; routes render | Not started |
| D6-02 | Dashboard with real dataset/model/metrics summaries | `/` route | Values match API responses | Not started |
| D6-03 | Light Curve Explorer with Plotly zoom/pan | `/explorer` | Real curve renders; metadata shown | Not started |
| D6-04 | Detect flow with explicit state machine | `/detect` | Stale results cleared on new upload; error codes shown | Not started |
| D6-05 | Performance page from stored artefacts | `/performance` | Charts match `metrics.json` / `roc.json` / `pr.json` | Not started |
| D6-06 | Dataset Explorer | `/dataset` | Displays manifest provenance | Not started |

**Exit criteria:** G7 (partial). No hardcoded metrics anywhere.

---

## Day 7 — Integration and delivery

**Goal:** end-to-end, documented, deployable MVP.

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
| D7-01 | End-to-end upload → preview → predict → render | Integration test + screenshots | Executed against the real model | Not started |
| D7-02 | Full test suite + lint | Test report | `pytest -q` and `ruff check .` output captured | Not started |
| D7-03 | Deployment preparation | Container/static build config | Service starts from a clean environment | Not started |
| D7-04 | README, setup, usage, limitations | `README.md` | Followed from scratch in ≤ 30 min | Not started |
| D7-05 | Final review against acceptance criteria | `reports/final_review.md` | All 12 criteria evidenced | Not started |

**Exit criteria:** all acceptance criteria in `TECHNICAL_SPEC.md` §12.3 evidenced.

---

## Cross-cutting backlog (not day-bound)

| ID | Task | Status |
|---|---|---|
| X-01 | `.gitignore` covering data, models, `.env`, caches | **Done** |
| X-02 | `README.md` with architecture diagram and honest limitations | **Done** |
| X-03 | Logging configuration with request IDs | Not started |
| X-04 | Dependency pinning + environment capture | **Done** (direct pins; transitive capture at training time) |
| X-05 | Licence/attribution section for NASA data | **Done** (README attribution section) |
| X-06 | CNN dataset architecture design/audit (independent BLS candidates, D-001/D-011 labels, KEPID split, leakage controls) | **Done** (design only; no implementation) — `reports/experiments/CNN_DATASET_DESIGN.md` |

---

## Blockers and open decisions

| ID | Question | Blocks | Status |
|---|---|---|---|
| D-001 | Label source field - `koi_pdisposition` approved (2026-11-27) | D2-02, D3-01 | **Approved/Resolved** (see `reports/experiments/D001_DECISION_RECORD.md`) |
| D-002 (original) | Inference without ephemeris (reject proposed) | - | **Superseded 2026-11-27** (history preserved) |
| D-003 (original) | Catalogue-ephemeris bias acceptance | - | **Superseded/reassessed 2026-11-27** |
| D-002 (revised) | Independent blind full-LC BLS search -> estimated ephemerides -> CNN candidate classification; no catalogue ephemeris in search | D2+ | **Approved (policy)**; implementation partial; numerical thresholds UNVALIDATED |
| D-003 (revised) | Catalogue ephemeris prohibited in search; controlled post-hoc matching/evaluation only | D2+, eval | **Approved (policy)**; implementation partial; numerical thresholds UNVALIDATED |
| D-004 | Phase-folded, transit-centred, fixed-length flux sequence as primary MVP representation | D3-06 | **Approved (policy)**; implemented; parameter choices UNVALIDATED |
| D-005 | Evaluate 128, 256, 512 bins; choose by measured resolution/occupancy/coverage | D3-06 | **Approved (policy)**; no bin count scientifically validated |
| D-007 | Conservative transit-preserving detrending; injection-and-recovery validation required | preprocessing | **Approved (policy)**; implementation present; parameters UNVALIDATED |
| D-008 | Process quarters/uninterrupted segments independently; preserve timestamps/gaps; no long-gap/quarter-boundary interpolation | preprocessing | **Approved (policy)**; implementation present |
| D-011 | Post-discovery candidate-to-KOI matching (KEPID, period/alias, epoch, duration); ambiguous/unmatched not auto-FP | matching/eval | **Approved (policy)**; numerical tolerances/score weights UNVALIDATED |
| D-012 | Initial BLS configuration for independent discovery | search | **Approved (policy)**; numerical grid/thresholds UNVALIDATED; 2026-11-28 incompatible default `duration_max_hours` made config-compatible as PROPOSED UNVALIDATED numerical adjustment for review |
| D-013 | MVP prioritizes complete, scientifically honest end-to-end pipeline over large unreliable dataset | planning | **Approved (policy)**; current local dataset insufficient for meaningful CNN training |
| DS-001 | Only sufficiently unambiguous D-011 matches with complete evidence, no hard contradictions, and valid D-001 labels enter supervised dataset | dataset | **Approved (policy)**; implemented |
| DS-002 | Minimum observation/transit/occupancy thresholds determined from diagnostics/validation; no arbitrary fixed thresholds | dataset | **Approved (policy)**; current thresholds UNVALIDATED initial settings |
| DS-003 | Exclude mixed-label KEPIDs from supervised training initially; preserve in audit with reasons | dataset/split | **Approved (policy)**; implemented |
| DS-004 | Retain distinct candidates; all candidates from same KEPID in same split | dataset/split | **Approved (policy)**; implemented |
| DS-005 | Versioned NPZ tensor shards, manifests, checksums, separate metadata | dataset/storage | **Approved (policy)**; implemented; checksum ordering fixed 2026-11-28 |
| DS-006 | Compare flux-only and flux-plus-coverage-mask experimentally; do not assume mask improves performance | dataset/experiments | **Approved (policy)**; both representations supported; no performance claim |
| D-009 | Deployment target | D7-03 | Open |
| D-010 | Upload persistence policy | D5-06 | Open |


Full descriptions: `TECHNICAL_SPEC.md` §18.

**Verification items carried forward (not scientific decisions):**

| ID | Item | Impact | Status |
|---|---|---|---|
| V-001 | `koi_time0bk` unit not independently verified from archive documentation | Segmentation time alignment (D2-06) | Open — expected BKJD |
| V-002 | `koi_score` semantics not independently verified | Baseline / score-based analysis (D3-04) | Open |
| V-003 | Manual prints quality bit 20 as `545288` (2¹⁹ = 524288) | Any bit-20 logic | Open — bits 20/21 never set |
| V-004 | Other FITS product versions may use `QUALITY` instead of `SAP_QUALITY` | Quality filtering (D2-04) | Mitigated — reader accepts either |

---

## Verification log

| Date | Check | Command | Result |
|---|---|---|---|
| 2026-11-27 | KOI schema existence | TAP `select top 1 …` on `cumulative` | 13/13 fields returned; `K00752.01` shows `koi_disposition=CONFIRMED`, `koi_pdisposition=CANDIDATE` |
| 2026-11-27 | Dependency resolution | `pip install -r requirements.txt`; `pip check` | All pins installed; **No broken requirements found** |
| 2026-11-27 | YAML configuration syntax | `load_config` for `data`, `model`, `training`, `serving` | All four load as mappings; D-001 field is `null` |
| 2026-11-27 | KOI snapshot checksum | SHA-256 vs manifest; `pytest` integration test | Match: `45fb460e…`; 9,564 rows; 925,231 bytes |
| 2026-11-27 | KOI disposition separation | Row-wise comparison on the snapshot | 2,749 / 9,564 rows differ; both columns distinct |
| 2026-11-27 | FITS opens and checksum | Astropy read-only open; SHA-256 vs manifest | 3 HDUs; 4,354 rows; match `2227adc1…` |
| 2026-11-27 | FITS columns/units/time system | Header and column inspection; Kepler Archive Manual p.13/p.17 | `SAP_QUALITY` (no `QUALITY`); `TIME` = BKJD, TDB, barycentric |
| 2026-11-27 | Quality bit table | Kepler Archive Manual Table 2-3, p.19 | Transcribed; bit-20 typo flagged (V-003) |
| 2026-11-27 | Test suite and lint | `pytest -q`; `ruff check .` | **16 passed**; **All checks passed** |
| 2026-11-27 | Git hygiene | `git status --ignored`; `.gitignore` review | Raw data, model artefacts, `.venv` and `.env` excluded |
| 2026-11-27 | Document consistency | `python %TEMP%\opencode\check_docs.py` | **PASS** — 5/5 files; 13 unique NFR ids; 10 decision ids mirrored; required sections present; all Markdown tables rectangular; all `file §section` references resolve; no absolute machine paths; no invented metric literals |

---

## Change log

| Date | Change |
|---|---|
| 2026-11-27 | Tracker created; Day 0 documentation complete; all implementation days not started |
| 2026-11-27 | Day 1: repo foundation, pinned env, KOI snapshot, real FITS inspection, quality table; D1-01 … D1-05 done; D1-06 pending |
