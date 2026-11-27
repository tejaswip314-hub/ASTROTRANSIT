# TASK_TRACKER.md — ASTROTRANSIT

Live delivery plan. Source of truth for what is actually done.
Deliverables and gates come from `TECHNICAL_SPEC.md` §14 and §12.2.

**Last updated:** 2026-11-27
**Current phase:** Day 0 — Documentation and project foundation (complete)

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
| 1 | Foundation and data exploration | G1 (partial) | Not started |
| 2 | Data acquisition and preprocessing | G1, G2 | Not started |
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
| D1-01 | Initialise repo structure, `requirements.txt`, `.gitignore`, `.env.example`, `config/*.yaml` skeletons | Working tree + installable env | `pip install -r requirements.txt` succeeds | Not started |
| D1-02 | MAST connectivity check and raw cache layout | `src/astrotransit/data/mast_client.py` (probe only), cache dir | Script fetches metadata for one target | Not started |
| D1-03 | Download and checksum a KOI catalogue snapshot; verify schema | `data/manifests/koi_snapshot_<date>.csv` + manifest | Row count, column presence, disposition value domains | Not started |
| D1-04 | Inspect a real Kepler FITS file; confirm columns, units, header keys | Updated `DATA_DICTIONARY.md` | Field-by-field comparison with the file | Not started |
| D1-05 | Transcribe `QUALITY` bit table from the Kepler Archive Manual | `DATA_DICTIONARY.md` quality table | Review against the manual; mark verified | Not started |
| D1-06 | Plot one real light curve | `reports/figures/day1_<kepid>.png` | Figure exists, axes labelled, source recorded | Not started |

**Exit criteria:** FITS parses, snapshot checksum recorded, quality table verified, one real plot
produced. No preprocessing or model code yet.

---

## Day 2 — Data acquisition and preprocessing

**Goal:** reproducible ingestion and segment extraction with full rejection accounting.

| ID | Task | Deliverable | Verification | Status |
|---|---|---|---|---|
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

**Exit criteria:** G3 passes. Training is blocked until it does.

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
| X-01 | `.gitignore` covering data, models, `.env`, caches | Not started |
| X-02 | `README.md` with architecture diagram and honest limitations | Not started |
| X-03 | Logging configuration with request IDs | Not started |
| X-04 | Dependency pinning + environment capture | Not started |
| X-05 | Licence/attribution section for NASA data | Not started |

---

## Blockers and open decisions

| ID | Question | Blocks | Status |
|---|---|---|---|
| D-001 | Label source field (`koi_disposition` proposed) | D2-02, D3-01 | Open |
| D-002 | Inference without ephemeris (reject proposed) | D5-05, D6-04 | Open |
| D-003 | Catalogue-ephemeris bias acceptance | D5-01, final report | Open |
| D-004 | Segment strategy A vs B | D2-06 | Open |
| D-005 | Sequence length `N` | D2-06, D4-01 | Open |
| D-008 | Multi-quarter handling | D2-06 | Open |
| D-009 | Deployment target | D7-03 | Open |
| D-010 | Upload persistence policy | D5-06 | Open |

Full descriptions: `TECHNICAL_SPEC.md` §18.

---

## Verification log

| Date | Check | Command | Result |
|---|---|---|---|
| 2026-11-27 | KOI schema existence | TAP `select top 1 …` on `cumulative` | 13/13 fields returned; `K00752.01` shows `koi_disposition=CONFIRMED`, `koi_pdisposition=CANDIDATE` |
| 2026-11-27 | Document consistency | `python %TEMP%\opencode\check_docs.py` | **PASS** — 5/5 files; 13 unique NFR ids; 10 decision ids mirrored; required sections present; all Markdown tables rectangular; all `file §section` references resolve; no absolute machine paths; no invented metric literals |

---

## Change log

| Date | Change |
|---|---|
| 2026-11-27 | Tracker created; Day 0 documentation complete; all implementation days not started |
