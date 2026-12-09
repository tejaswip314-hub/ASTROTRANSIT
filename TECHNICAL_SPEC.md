# ASTROTRANSIT
## Technical Specification Document (TSD)

**Document version:** 1.1
**Supersedes:** 1.0 (approved baseline)
**Status:** Approved baseline, expanded with engineering detail. No scope change.
**Project type:** AI / Deep Learning / Astronomy / Full-Stack Application
**Development approach:** AI-assisted engineering using OpenCode
**Primary language:** Python 3.11
**Primary ML framework:** TensorFlow / Keras
**Training infrastructure:** Local CPU + Google Colab cloud GPU
**Target development period:** 7 days (intensive MVP)
**Last updated:** 2026-11-27

> **Tagline:** DECODING STARLIGHT. DISCOVERING WORLDS.

---

## 0. Document Control

### 0.1 Purpose of this revision

Version 1.0 defined *what* ASTROTRANSIT is and *what it must do*. Version 1.1 keeps every
approved requirement of 1.0 and adds the engineering detail needed to build it without
ambiguity: data contracts, algorithms, configuration keys, error taxonomy, artefact schemas,
verification gates and an explicit register of open scientific decisions.

Version 1.1 does **not** widen the project scope. It resolves nothing scientifically on the
user's behalf: decisions that change scientific meaning are listed in §18 as *open decisions*
with a proposed default and must be explicitly approved before the dependent work starts.

### 0.2 Change log (1.0 → 1.1)

| Area | Change |
|---|---|
| §2 | Requirement verification methods added; non-functional requirements made measurable |
| §3 | Layer/dependency rules and runtime topologies added |
| §5 | KOI catalogue schema verified against the live archive; `koi_disposition` vs `koi_pdisposition` distinction documented |
| §6 | Preprocessing algorithms, coverage rules, split algorithm and dataset manifest schema specified |
| §7 | Baseline features, CNN defaults, evaluation protocol, bootstrap uncertainty and artefact schemas specified |
| §8 | Full API contract, error taxonomy, upload-validation order and performance targets added |
| §9 | Route map, explicit UI state machine and data-fetching rules added |
| §12 | Test pyramid, scientific gates and verification commands added |
| §18 | Open-decisions register introduced (D-001 … D-010) |
| Appendices | Config key reference, error codes, artefact schemas, full change log |

### 0.3 Document map

| Document | Role |
|---|---|
| `TECHNICAL_SPEC.md` | Authoritative requirements and system design (this file) |
| `AGENTS.md` | Permanent operating rules for the implementing agent |
| `ML_METHODOLOGY.md` | Scientific method: preprocessing, splitting, models, evaluation, status of each choice |
| `DATA_DICTIONARY.md` | Field-level data contracts and verified/unverified status of every field |
| `TASK_TRACKER.md` | Live delivery plan, status and evidence |

### 0.4 Normative language

`MUST` = mandatory. `SHOULD` = expected unless a documented reason exists. `MAY` = optional.
Requirement IDs (`FR-###`, `NFR-###`, `D-###`) are stable and must not be renumbered.

---

## 1. PROJECT OVERVIEW

### 1.1 Project description

ASTROTRANSIT is an AI-powered astronomical signal analysis platform that identifies potential
exoplanetary transit signals in stellar light curves observed by NASA's Kepler space telescope.

The system implements a one-dimensional Convolutional Neural Network (1D CNN) that learns
temporal patterns in stellar brightness measurements and separates planetary-transit-like
observations from labelled false-positive observations.

The project combines:

- Astronomical data acquisition.
- Scientific time-series preprocessing.
- Deep learning and supervised classification.
- Model evaluation and explainability.
- REST API development.
- Interactive scientific data visualisation.
- Full-stack application development.

### 1.2 Core problem

The transit method detects an exoplanet when it passes between its host star and the observer,
causing a measurable decrease in observed stellar brightness. Kepler records these brightness
measurements over time, producing light curves.

Not every brightness reduction represents a planetary transit. Similar signals can originate
from:

- Eclipsing binary stars.
- Background eclipsing binaries.
- Stellar variability.
- Instrumental artefacts.
- Contaminated observations.

ASTROTRANSIT learns patterns associated with planetary transit candidates and distinguishes
them from labelled false-positive observations.

### 1.3 Objectives

**Primary objective:** develop a reproducible 1D CNN classification pipeline using authentic
NASA Kepler observations and scientifically sourced labels.

**Secondary objectives:**

1. Build a reproducible astronomical data ingestion pipeline.
2. Implement FITS light-curve extraction.
3. Develop normalisation and transit-segment extraction procedures.
4. Establish a baseline machine learning classifier.
5. Train and evaluate a 1D CNN.
6. Provide model predictions through a FastAPI backend.
7. Build an interactive React dashboard.
8. Display actual light curves and prediction results.
9. Maintain complete experiment and dataset provenance.

### 1.4 Scientific scope and integrity statement

ASTROTRANSIT is a **candidate-screening and classification system**. It does not independently
confirm astronomical discoveries, establish planetary existence, or replace professional
astronomical validation.

- Predictions MUST be presented as model classifications, not confirmed discoveries.
- The positive class is "planetary-candidate-like", not "planet".
- A model score is a network output, not a calibrated probability that a planet exists.
- No observation, label, metric, plot or prediction displayed by the system may be synthetic,
  estimated or illustrative unless it is explicitly and visibly labelled as such.
- Reported performance MUST come from the independent test set defined in §6.7 and §7.7.

### 1.5 Glossary

| Term | Meaning |
|---|---|
| Light curve | Time series of stellar flux measurements |
| Cadence | Time interval between consecutive flux measurements |
| PDCSAP_FLUX | Presearch Data Conditioning Simple Aperture Photometry flux (systematics-corrected) |
| SAP_FLUX | Simple Aperture Photometry flux (uncorrected) |
| KOI | Kepler Object of Interest |
| KEPID | Kepler Input Catalog identifier of a target star |
| Disposition | Catalogue classification of a KOI (CONFIRMED / CANDIDATE / FALSE POSITIVE) |
| Ephemeris | Period, epoch and duration describing a repeating transit signal |
| Transit event | One predicted crossing of the planet in front of the star |
| Segment / window | Fixed-length flux sequence extracted around a transit event |
| Phase folding | Stacking observations by orbital phase using the period |
| Leakage | Information from test targets influencing training or model selection |
| BLS | Box Least Squares period-search algorithm |

---

## 2. SYSTEM REQUIREMENTS

### 2.1 Functional requirements

| ID | Requirement | Verification method |
|---|---|---|
| FR-001 | Retrieve authentic Kepler light-curve observations. | Integration test against MAST; dataset manifest records URLs and checksums |
| FR-002 | Retrieve corresponding KOI catalogue dispositions. | Catalogue snapshot test; disposition value-domain test |
| FR-003 | Parse astronomical FITS files. | Unit tests on a real sample FITS file and on malformed inputs |
| FR-004 | Extract time and PDCSAP_FLUX measurements. | Unit test asserting arrays, units and metadata are populated |
| FR-005 | Validate and clean observational data. | Unit tests for every rejection rule; rejected-row accounting test |
| FR-006 | Generate fixed-length model input sequences. | Shape/dtype/finiteness tests; coverage-rule tests |
| FR-007 | Train a supervised 1D CNN. | Training run produces complete artefact set (§7.10) |
| FR-008 | Evaluate model performance using independent test data. | Scientific gate: split-disjointness test + metrics provenance test |
| FR-009 | Save and reload trained model checkpoints. | Round-trip test: reloaded model reproduces predictions bit-for-bit on CPU |
| FR-010 | Expose prediction functionality through REST endpoints. | API contract tests (§8.4) |
| FR-011 | Visualise light curves in the web application. | Frontend integration test / manual acceptance checklist |
| FR-012 | Allow supported light-curve uploads. | API tests for accepted and rejected uploads |
| FR-013 | Display classification, confidence scores and analysis metadata. | UI acceptance checklist against response schema |
| FR-014 | Display model evaluation metrics. | UI renders only values present in `*_metrics.json` |
| FR-015 | Maintain reproducible experiment metadata. | Artefact completeness test; config hash recorded |

### 2.2 Non-functional requirements

| ID | Requirement | Target / measure |
|---|---|---|
| NFR-REP-01 | Reproducibility | Fixed seeds; resolved config snapshotted and hashed; split manifest hash stable across runs on the same platform |
| NFR-REP-02 | Determinism | CPU inference deterministic; GPU training nondeterminism documented, not hidden |
| NFR-REL-01 | Input robustness | 100% of malformed inputs return a 4xx with a documented error code; no unhandled 500s |
| NFR-REL-02 | Degraded mode | If the model artefact is missing, the service starts, reports `model_loaded=false`, and returns `503 MODEL_NOT_LOADED` for predictions |
| NFR-MAINT-01 | Modularity | Data, preprocessing, models, evaluation, backend and UI remain separately importable; dependency direction enforced (§3.2) |
| NFR-SCALE-01 | Separation | Ingestion, training and inference are separate executables/processes; inference never trains |
| NFR-PERF-01 | Inference latency | p95 ≤ 2.0 s for one long-cadence quarter light curve on a 2 vCPU / 4 GB container (to be measured, not assumed) |
| NFR-PERF-02 | Cold start | Model load ≤ 10 s; total service start ≤ 15 s |
| NFR-SEC-01 | Upload safety | ≤ 10 MB per file (configurable); extension **and** content validation; no deserialisation of untrusted objects; no path traversal |
| NFR-SEC-02 | Secrets | No credentials, tokens or absolute machine paths in source control |
| NFR-OBS-01 | Observability | Structured logs with `request_id`, route, status, latency; no flux arrays or file contents logged |
| NFR-A11Y-01 | Accessibility | Text contrast ≥ WCAG 2.1 AA; keyboard-operable upload flow; results announced via `aria-live` |
| NFR-DOC-01 | Onboarding | A clean environment can be set up and tests run by following `README.md` in ≤ 30 minutes |
| NFR-SCI-01 | Scientific integrity | No fabricated data, labels, metrics or predictions at any layer, including demo/seed content |

### 2.3 Constraints and assumptions

- Kepler long-cadence data only in the MVP (nominal ~29.4 min; confirm `TIMEDEL` per file).
- A single star may host multiple KOIs; splits are grouped by KEPID regardless (§6.7).
- Catalogue dispositions are a moving target; every dataset snapshot pins a retrieval date.
- Colab sessions are ephemeral: training artefacts must be written to mounted storage and
  downloaded before the runtime ends.
- The MVP targets one model family (1D CNN) and one positive class definition (§5.3).
- No GPU is assumed for development; all code paths must run on CPU with small batches.

---

## 3. SYSTEM ARCHITECTURE

### 3.1 Context

```
                    ┌──────────────────────────────┐
                    │  NASA MAST (Kepler FITS)     │
                    └──────────────┬───────────────┘
                                   │ HTTPS (astroquery/lightkurve)
┌──────────────────────────────┐   ▼   ┌──────────────────────────────┐
│ NASA Exoplanet Archive (KOI) │──────▶│  Offline pipeline (Python)   │
└──────────────────────────────┘       │  ingest → clean → segment    │
                                       │  → split → train → evaluate  │
                                       └──────────────┬───────────────┘
                                                      │ artefacts (model, metrics, manifests)
                                                      ▼
                                       ┌──────────────────────────────┐
                                       │  FastAPI service (inference) │
                                       └──────────────┬───────────────┘
                                                      │ HTTPS/JSON
                                                      ▼
                                       ┌──────────────────────────────┐
                                       │  React + TypeScript SPA      │
                                       └──────────────────────────────┘
```

### 3.2 Layers and dependency rules

| Layer | Package | May import | Must not import |
|---|---|---|---|
| L0 Config/util | `astrotransit.config`, `astrotransit.paths`, `astrotransit.logging` | stdlib, PyYAML | any higher layer |
| L1 Data | `astrotransit.data` | L0 | preprocessing, models, backend |
| L2 Preprocessing | `astrotransit.preprocessing` | L0, L1 | models, backend |
| L3 Models/evaluation | `astrotransit.models`, `astrotransit.evaluation` | L0–L2 | backend |
| L4 API | `backend.app` | L0–L3 | frontend |
| L5 UI | `frontend` | HTTP only | Python internals |

Rules:

- No circular imports between layers.
- Configuration is loaded once through `astrotransit.config`; modules receive typed config
  objects rather than reading YAML ad hoc.
- Paths are resolved from a single project root (env `ASTROTRANSIT_ROOT` or repository
  discovery); no module may embed an absolute machine path.
- The backend imports a *frozen* preprocessing implementation; training-time and inference-time
  preprocessing MUST be the same code path and the same resolved config hash.

### 3.3 Runtime topologies

| Topology | Purpose | Notes |
|---|---|---|
| Local CPU | Development, unit tests, smoke training on tiny subsets | No GPU assumptions; small batch sizes |
| Colab GPU | Full training | Repo cloned or mounted; artefacts copied to Drive then downloaded |
| Deployed | API + static frontend | Container-friendly; model artefact baked in or mounted read-only |

### 3.4 Data flow

**Offline (batch):**
`MAST query → raw FITS cache → extraction → quality filtering → normalisation →
segment extraction → segment store → dataset manifest → target-level split →
train/validate → test evaluation → artefacts`

**Online (request):**
`upload → size/type check → FITS parse → schema check → finite/quality filter →
normalisation → ephemeris resolution → segmentation → tensor → model → response`

---

## 4. TECHNOLOGY STACK

### 4.1 Machine learning and science

| Technology | Responsibility |
|---|---|
| Python 3.11 | Main language |
| TensorFlow / Keras | Neural network implementation |
| NumPy | Numerical operations |
| Pandas | Tabular data management |
| SciPy | Scientific signal processing |
| Scikit-learn | Evaluation and baseline models |
| Matplotlib | Scientific plotting |
| Astropy | FITS parsing and astronomical data |
| Lightkurve | Kepler light-curve access and analysis |

### 4.2 Backend

| Technology | Responsibility |
|---|---|
| FastAPI | REST API |
| Uvicorn | ASGI server |
| Pydantic v2 | Request/response validation |
| TensorFlow | Model inference |
| Python `logging` | Structured application logging |

### 4.3 Frontend

| Technology | Responsibility |
|---|---|
| React | Component-based interface |
| TypeScript | Static typing |
| Vite | Development and bundling |
| Tailwind CSS | Styling |
| Plotly.js | Interactive light-curve plots |
| Axios or Fetch | Backend communication |

### 4.4 Infrastructure and tooling

- Git + GitHub for version control.
- Google Colab for GPU training.
- Google Drive for temporary training artefacts and checkpoints.
- Local filesystem for development and smaller experiments.
- Environment variables for configuration and secrets.
- `pytest` for tests; `ruff` for lint/format (SHOULD).
- Cloud hosting for final deployment.

PostgreSQL is optional and not required for the MVP.

### 4.5 Version pinning policy

- Runtime dependencies are pinned to exact versions in `requirements.txt`
  (and `frontend/package.json` lockfile for the UI).
- TensorFlow is pinned; Keras is used through `tf.keras` only.
- The resolved environment (`pip freeze`, Python version, OS, git commit) is written into every
  model's `env` artefact (§7.10).
- Upgrading a pinned dependency requires re-running the scientific gates in §12.2.

---

## 5. DATA SOURCES AND GOVERNANCE

### 5.1 Primary dataset: NASA Kepler

- Primary archive: <https://mast.stsci.edu/>
- Preferred product: Kepler long-cadence light-curve FITS files.
- Relevant FITS fields: `TIME`, `PDCSAP_FLUX`, `PDCSAP_FLUX_ERR`, `SAP_FLUX`,
  `SAP_FLUX_ERR`, and the product's quality column. **Verified 2026-11-27:** the inspected DR25
  long-cadence product exposes `SAP_QUALITY`, not `QUALITY`; code must accept either name
  (`DATA_DICTIONARY.md` §4).
- `PDCSAP_FLUX` is the primary channel (systematics-corrected).
- `SAP_FLUX` is retained for diagnostics only.
- Original time and quality information MUST be preserved.

Field existence, units and header keywords are recorded in `DATA_DICTIONARY.md` with an
explicit verification status. They MUST be confirmed against the first real downloaded file
before the ingestion implementation is declared complete.

### 5.2 Label source: NASA Exoplanet Archive

- Archive: <https://exoplanetarchive.ipac.caltech.edu/>
- Primary catalogue: KOI cumulative table, with the selected data release and retrieval date
  recorded.
- Fields used: `kepid`, `kepoi_name`, `koi_disposition`, `koi_pdisposition`, `koi_score`,
  `koi_period`, `koi_duration`, `koi_depth`, `koi_time0bk`, `koi_fpflag_nt`, `koi_fpflag_ss`,
  `koi_fpflag_co`, `koi_fpflag_ec`.

**Verified 2026-11-27 (TAP query against the live archive):** the KOI cumulative table
(`cumulative`) exposes all of the above columns. A real row (`K00752.01`, `kepid=10797460`)
returned `koi_disposition=CONFIRMED` with `koi_pdisposition=CANDIDATE`. The two fields are
therefore **not interchangeable**:

- `koi_disposition` — the final/expert disposition of the KOI.
- `koi_pdisposition` — the automated pipeline disposition.

The selected field is a scientific decision recorded as **D-001 (approved 2026-11-27)**. The
primary label source is `koi_pdisposition`. It MUST be identical for every record in a training
run and recorded in the dataset manifest. The machine-readable policy is
`config/label_mapping.yaml`; the decision record is `reports/experiments/D001_DECISION_RECORD.md`.

The exact table schema MUST still be re-verified against the downloaded snapshot before the
ingestion pipeline is implemented, because the archive can add columns or revise values.

### 5.3 Label policy

Supervised classification (approved D-001, 2026-11-27):

| `koi_pdisposition` value | Treatment | Label |
|---|---|---|
| `CANDIDATE` | Positive class (candidate-like) | 1 |
| `FALSE POSITIVE` | Negative class (false-positive-like) | 0 |
| `NOT DISPOSITIONED` | Excluded from supervised training, counted and reported | — |
| Any other or missing value | Fail closed: error/excluded and reported; never silently mapped | — |

Rules:

- The system MUST NOT treat all KOIs as confirmed planets.
- The positive class means "planetary-candidate-like", not "planet".
- **`koi_disposition` must not independently determine training labels.** In particular, a
  `CONFIRMED` value in `koi_disposition` must not override `koi_pdisposition`.
- `koi_score` must be excluded from model input features (Robovetter disposition leakage risk).
- Final model features must be explicitly selected from validated light-curve-derived data.
  Arbitrary remaining KOI catalogue columns are not automatically valid CNN inputs and must not be
  silently passed through as features.
- All train/validation/test splitting must remain grouped by `KEPID`.
- The selected disposition field and catalogue release MUST stay consistent throughout a run.
- Dispositions change over time; every dataset release MUST record source, retrieval timestamp
  and label version.
- Rows with conflicting or duplicate `(kepid, kepoi_name)` keys MUST be detected and reported,
  not silently deduplicated.
- Original catalogue values are preserved; mapping is a derived supervised label only.

**Verified 2026-11-27** from the stored snapshot (9564 rows): `koi_disposition` contains only
`CANDIDATE` (1977), `CONFIRMED` (2748) and `FALSE POSITIVE` (4839); `koi_pdisposition` contains
`CANDIDATE` (4717) and `FALSE POSITIVE` (4847). 2749 rows differ between the two fields, so they
are not interchangeable. D-001 resolves the label source as `koi_pdisposition`; it does not
reinterpret `koi_disposition` values.

### 5.4 Data acquisition rules

- Download observations through supported MAST interfaces.
- Associate targets to light curves using catalogue identifiers.
- Support multiple observing quarters.
- Record unavailable observations explicitly.
- Preserve source filenames and observation identifiers.
- Verify FITS readability before processing.
- Avoid duplicate observations (key: target + quarter + product + cadence type).
- Maintain a dataset manifest.
- Never silently replace missing observations with synthetic measurements.
- Respect archive rate limits; cache raw files and never re-download unnecessarily.

### 5.5 Provenance

Every artefact chain MUST be traceable:

`dataset_manifest_id → split_manifest_id → training_config_hash → model_version → metrics`

Each manifest records: source URL/table, retrieval UTC timestamp, query parameters, row counts,
file checksums (SHA-256), software versions and the random seed.

### 5.6 Attribution and licensing

Kepler data are public; the UI and `README.md` MUST credit NASA/MAST and the NASA Exoplanet
Archive. Catalogue and mission data usage terms must be checked before public deployment.

---

## 6. DATA PROCESSING ARCHITECTURE

### 6.1 Ingestion pipeline

`MAST query → target identification → light-curve retrieval → FITS parsing →
quality inspection → observation manifest generation`

### 6.2 FITS extraction contract

Extract per file:

- `TIME` (array, days; confirm time system and reference epoch from header)
- `PDCSAP_FLUX`, `PDCSAP_FLUX_ERR`
- `SAP_FLUX`, `SAP_FLUX_ERR`
- The quality column actually present (`QUALITY` or `SAP_QUALITY`; verified product-dependent)
- Target identifier (`KEPLERID` or equivalent header key; verify)
- Quarter/module/output metadata (verify available header keys)
- Cadence (`TIMEDEL`, verify)

Output record (in memory, then persisted):

```
TargetObservation:
  kepid: int
  quarter: int | null
  product: str            # e.g. "kepler_lc", "llc"
  source_uri: str
  sha256: str
  time: float64[n]        # days, original values preserved
  pdcsap_flux: float64[n]
  pdcsap_flux_err: float64[n]
  sap_flux: float64[n] | null
  quality: int32[n]
  cadence_days: float
  extraction_utc: str
  header_subset: dict     # whitelisted keys only
```

### 6.3 Quality filtering

The pipeline MUST, in this order:

1. Remove non-finite timestamps.
2. Remove non-finite flux values.
3. Remove invalid or non-positive flux values.
4. Apply a documented Kepler quality policy (`QUALITY` or `SAP_QUALITY`).
5. Preserve a record of rejected measurements (counts by reason).
6. Handle observation gaps without inventing data.
7. Validate minimum sequence length.

`QUALITY` / `SAP_QUALITY` policy (default, configurable):

- Candidate default (requires evaluation, not an approved universal rule): keep only cadences whose quality value is `0`, applied to whichever quality column
  the product provides.
- Configurable ignore-bitmask may be introduced **only** after the bit table is transcribed from
  the Kepler Archive Manual into `DATA_DICTIONARY.md` and reviewed.
- The chosen policy and the exact bit definitions MUST be stored in the dataset manifest.
- **No** implicit interpolation across gaps at this stage.

Rejection accounting is mandatory: `n_input`, `n_nonfinite_time`, `n_nonfinite_flux`,
`n_nonpositive_flux`, `n_quality_rejected`, `n_retained`. These counts are stored per target and
aggregated in the manifest.

### 6.4 Flux normalisation

For each valid observation segment:

```
median_flux = median(flux)
normalized_flux = (flux / median_flux) - 1
```

Rules:

- Normalise per star per observation segment; never across unrelated stars.
- Preserve original flux for visualisation and auditing.
- No detrending in v1. Any detrending experiment MUST be separately configurable, documented
  and shown not to remove genuine transit signals.
- No aggressive sigma clipping in v1; only finite/positive filtering. If outlier rejection is
  later added, it MUST be documented and evaluated against transit depth.

### 6.5 Transit segment extraction

Two strategies are defined. Both output fixed-length, single-channel sequences.

**Strategy A — transit-centred time windows (baseline).**

For each target with an ephemeris (`P`, `t0`, `duration`):

1. Compute transit epochs `t_k = t0 + k·P` inside the observed time span.
2. Window half-width `w = max(k_window · duration / 2, w_min)` with `k_window` configurable
   (proposed default 3).
3. Select samples with `|t − t_k| ≤ w`.
4. Resample onto a uniform grid of `N` points in **time** (linear interpolation), never by
   index.
5. Reject a window if:
   - retained samples `< min_samples` (proposed 32),
   - time coverage `< coverage_min` (proposed 0.80),
   - largest internal gap `> gap_max_fraction · 2w` (proposed 0.25).
6. Record `kepid`, `quarter`, `event_index`, `ephemeris_source`, `coverage`, `n_samples`.

**Strategy B — phase-folded profile (evaluated alternative).**

1. Fold times on `P` and `t0` into phase `φ ∈ [−0.5, 0.5)`.
2. Bin into `N` phase bins and take the median per bin.
3. Reject bins with no samples; reject the profile if the fraction of empty bins exceeds a
   configurable limit (proposed 0.10).
4. Normalise as in §6.4.

Strategy A is the v1 baseline. Strategy B is a controlled experiment (decision **D-004**) and
must not replace the baseline without recorded evidence.

Prohibitions:

- Do not assume every observation contains a complete transit.
- Do not create labels from visual inspection.
- Do not zero-pad short sequences; resample or reject.
- Do not use future samples relative to the transit window.

### 6.6 Input tensor

Proposed model input: `(batch_size, sequence_length, channels)`.

- Initial channel: normalised relative flux only.
- Optional future channels: time delta, flux uncertainty, quality indicator.
- The first model MUST use a single flux channel to establish a controlled baseline.
- `sequence_length` is configurable (proposed default `N = 256`, to be set by EDA — **D-005**).
- Sequences of different lengths are handled by time-based resampling to `N` or rejection.
  Padding that could mimic a transit shape is forbidden.

### 6.7 Dataset assembly and target-level splitting

**Split unit:** KEPID. No star may appear in more than one split.

Deterministic algorithm (proposed, to be implemented exactly):

```
stars = sorted(unique(kepid))
label(star) = majority label of its KOIs
              (if tied or mixed, star is flagged `mixed_label` and excluded from
               stratified allocation keys but never split across sets)

rng = numpy.random.default_rng(seed)
for each label group (0, 1):
    permute group stars with rng
    allocate 70% train, 15% validation, 15% test
    (integer counts via floor; distribute remainder to train)
if any split has < 2 stars of a class: fail loudly and report
```

Mandatory assertions, executed as tests:

1. `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅` (by KEPID).
2. Every segment's KEPID maps to exactly one split.
3. No duplicate `(kepid, quarter, event_index)` across splits.
4. Class counts per split are recorded.
5. The test set is never used for hyperparameter selection, early stopping or threshold choice.

The split manifest stores: seed, algorithm version, per-split KEPID lists, counts, SHA-256 of
the canonicalised manifest.

### 6.8 Dataset manifest schema

```json
{
  "manifest_version": "1.0",
  "dataset_id": "kepler-koi-<snapshot_date>-<hash8>",
  "created_utc": "ISO-8601",
  "catalogue": {
    "table": "cumulative",
    "disposition_field": "koi_disposition",
    "retrieved_utc": "ISO-8601",
    "row_count": 0,
    "sha256": "..."
  },
  "observations": {
    "n_targets_requested": 0,
    "n_targets_available": 0,
    "n_files": 0,
    "n_quarters": 0,
    "unavailable": [{"kepid": 0, "reason": "..."}],
    "sha256_index": "..."
  },
  "preprocessing": {
    "quality_policy": "QUALITY==0",
    "normalisation": "median_divide_minus_one",
    "segmentation": "transit_centred_v1",
    "sequence_length": 256,
    "config_hash": "..."
  },
  "counts": {
    "segments_total": 0,
    "segments_by_class": {"0": 0, "1": 0},
    "segments_by_split": {"train": 0, "val": 0, "test": 0},
    "rejections": {"coverage": 0, "samples": 0, "gap": 0}
  },
  "software": {"python": "3.11.x", "astropy": "...", "lightkurve": "..."}
}
```

No manifest field may be filled with a guessed value. Unavailable data is recorded as
unavailable.

### 6.9 Edge cases

| Case | Required behaviour |
|---|---|
| Empty or unreadable FITS | Reject with `FITS_PARSE_ERROR`; record target as unavailable |
| Missing `PDCSAP_FLUX` | Reject with `MISSING_FLUX`; do not substitute `SAP_FLUX` silently |
| All samples filtered out | Reject segment; count reason; never emit a zero array |
| One transit event only | Allowed if coverage rules pass; flag low-event count |
| Ephemeris absent | Segment cannot be built in ephemeris-aware mode; record and exclude |
| Multiple KOIs per star | All KOIs share the star's split; mixed labels flagged |
| Duplicate product | Deduplicate by `(kepid, quarter, product)`; report duplicates |
| Gap spanning the transit | Reject the window; do not interpolate across the gap |
| Flux median ≤ 0 | Reject target; record reason |

---

## 7. MACHINE LEARNING

### 7.1 Problem formulation

Binary classification of fixed-length, single-channel light-curve segments:

- Input: `x ∈ R^{N×1}`, normalised relative flux.
- Target: `y ∈ {0, 1}` — 0 = false-positive-like, 1 = planetary-candidate-like.
- Output: score `s ∈ [0, 1]` and thresholded class.

### 7.2 Baseline

Before the CNN, establish a reference classifier:

- Candidate approaches: Logistic Regression and/or Random Forest on extracted features
  (e.g., transit depth estimate, duration, signal-to-noise, number of in-transit points,
  scatter, skewness).
- Features MUST be computed only from the same permitted input window and preprocessing used by
  the CNN, so the comparison is fair.
- The baseline is trained and evaluated with the same split manifest and metrics as the CNN.
- Baseline results are reported next to CNN results; the CNN is not declared "better" without
  a recorded comparison.

### 7.3 Primary model: 1D CNN

Proposed architecture (proposal, not a scientifically established optimum):

| Stage | Layer | Proposed default |
|---|---|---|
| Input | — | `(N, 1)` |
| Block 1 | Conv1D → BatchNorm → ReLU → MaxPool | filters 16, kernel 5, pool 2 |
| Block 2 | Conv1D → BatchNorm → ReLU → MaxPool | filters 32, kernel 5, pool 2 |
| Block 3 | Conv1D → BatchNorm → ReLU → GlobalAveragePooling | filters 64, kernel 3 |
| Head | Dense → Dropout → Dense(1, sigmoid) | 32 units, dropout 0.3 |

All values are configurable in `config/model.yaml` and must be selected through controlled
experiments, not asserted as optimal.

**Implementation status (2026-11-28):** CNN dataset builder implemented in `src/astrotransit/dataset/`
with `config/dataset.yaml`, CLI, tests, manifests/checksums, and audits. Supports 128/256/512 bins
and flux-only/flux+coverage-mask representations; all thresholds/windows/splits are UNVALIDATED.
Current verified local data (1 FITS, 1 KEPID) is insufficient for meaningful CNN training.

### 7.4 Training configuration

Proposed defaults (`config/training.yaml`):

| Parameter | Default |
|---|---|
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Loss | Binary cross-entropy |
| Output activation | Sigmoid |
| Batch size | 64 (32 fallback for CPU) |
| Max epochs | 50 |
| Early stopping | `val_loss`, patience 8, restore best weights |
| Checkpoint | Best `val_loss` only |
| LR schedule | `ReduceLROnPlateau`, factor 0.5, patience 4 |
| Seed | 42 (configurable; recorded) |
| Mixed precision | Optional on GPU; recorded when used |

Every parameter is stored in the training configuration and snapshotted with the model.

### 7.5 Class imbalance

- Inspect the actual class distribution per split before choosing a strategy.
- Default: class weights computed from the **training** split only.
- Undersampling/oversampling MAY be evaluated on the training split only.
- Validation and test data MUST NOT be resampled.
- Do not discard scientifically valuable observations silently; any exclusion is counted and
  documented.
- If the minority class has fewer than a documented minimum (proposed 100 segments), the
  dataset is flagged insufficient and results are reported with that caveat.

### 7.6 Model outputs

The model returns:

- Predicted class.
- Positive-class score.
- Configured classification threshold.
- Model version.
- Input validation status.

The score is a model output, not a calibrated probability of a planet existing. Calibration is
explicitly out of scope for v1 and any calibration analysis must be labelled as such.

### 7.7 Evaluation protocol

#### 7.7.1 Mandatory metrics (test split only)

Accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC.

#### 7.7.2 Threshold policy

- Primary threshold: 0.5, reported for transparency.
- Secondary threshold: selected on the **validation** split only (e.g., max F1).
- Both are reported for the test split; the test set is never used to choose a threshold.
- Threshold sensitivity curves are reported as diagnostics.

#### 7.7.3 Uncertainty and breakdowns

- 95% confidence intervals by bootstrap resampling at the **target (KEPID)** level
  (proposed 1000 resamples, seeded).
- Class-wise performance.
- False-positive and false-negative listings (KEPID, KOI name, score, split metadata).
- Performance by quarter where each group has a minimum sample size (proposed ≥ 30).
- Per-target aggregation to avoid a single star dominating the metric.

#### 7.7.4 Secondary analysis (optional, clearly separated)

`CONFIRMED` KOIs are excluded from v1 training but MAY be scored by the trained model as a
separate, clearly labelled analysis ("confirmed-vs-false-positive sanity check"). These results
MUST NOT be merged into the headline test metrics.

#### 7.7.5 Reporting rules

- No metric may be reported until calculated from the independent test set.
- Every reported number is linked to a model version and artefact file.
- If a metric cannot be computed (e.g., one class absent in a subgroup), report "not computable",
  never 0.

### 7.8 Error analysis

Required before delivery:

- Inspect at least 10 false positives and 10 false negatives (or all, if fewer).
- Group errors by quarter, KOI disposition subgroup, signal-to-noise proxy and number of
  available transit events.
- Document plausible causes without asserting physical conclusions.

### 7.9 Explainability

Initial implementation:

- Display the input light curve.
- Highlight transit-like regions where ephemeris information exists.
- Display classification and score.
- Show model evaluation information.

Future investigation: Integrated Gradients, gradient saliency, occlusion analysis.

Any explanation MUST be identified as a model interpretation, not physical proof.

### 7.10 Experiment tracking and artefacts

Each successful training run produces a directory:

```
models/<model_name>_<run_id>/
  model.keras
  metadata.json
  metrics.json
  history.json
  confusion_matrix.json
  roc.json
  pr.json
  label_map.json
  split_manifest.json
  dataset_manifest.json
  env.json
  resolved_config.yaml
  figures/
    training_curves.png
    confusion_matrix.png
    roc_curve.png
    pr_curve.png
```

`metadata.json` (minimum):

```json
{
  "model_name": "astrotransit",
  "model_version": "v1",
  "run_id": "20261127T120000Z-abc123",
  "created_utc": "ISO-8601",
  "input_shape": [256, 1],
  "classes": {"0": "false_positive_like", "1": "planetary_candidate_like"},
  "threshold": 0.5,
  "dataset_manifest_id": "...",
  "split_manifest_sha256": "...",
  "config_sha256": "...",
  "seed": 42,
  "git_commit": "...",
  "env": {"python": "3.11.x", "tensorflow": "..."}
}
```

`metrics.json` (minimum): split name, `n`, per-metric values, confusion matrix, bootstrap CIs,
thresholds, generation timestamp, model version. Metrics files MUST be generated by code, never
hand-edited.

The backend loads one selected model once at startup. Inference MUST NOT trigger training.

---

## 8. BACKEND ARCHITECTURE

### 8.1 Framework and responsibilities

FastAPI + Uvicorn. Responsibilities: model loading, input validation, light-curve preprocessing,
prediction generation, metadata retrieval, health monitoring, error handling.

### 8.2 Lifecycle

- Application factory pattern; configuration via environment variables.
- Model loaded once during startup (lifespan).
- If the artefact is missing/corrupt: start in degraded mode, log an error, expose
  `model_loaded=false`, return `503 MODEL_NOT_LOADED` for prediction routes.
- No training, no data download, no catalogue refresh at request time.
- Read-only access to artefacts and manifests.

### 8.3 API conventions

- Base path: `/api/v1`.
- JSON responses; errors follow RFC 7807 `application/problem+json`:

```json
{
  "type": "https://astrotransit.local/errors/insufficient-coverage",
  "title": "Insufficient transit coverage",
  "status": 422,
  "code": "INSUFFICIENT_COVERAGE",
  "detail": "Only 42% of the requested window contains valid samples.",
  "request_id": "..."
}
```

- Every response includes `request_id`; logs correlate on it.
- Status codes: `200` success, `400` malformed request, `413` too large, `415` unsupported
  media type, `422` semantically invalid data, `503` model unavailable, `500` unexpected.
- OpenAPI docs are generated automatically and must match this document.

### 8.4 Endpoints

#### `GET /api/v1/health`

Example shape only — values are illustrative and are **not** project results:

```json
{"status": "ok", "model_loaded": true, "model_version": "v1", "uptime_s": 123}
```

Returns `200` when the process is alive. `status` is `"degraded"` when the model is not loaded.

#### `GET /api/v1/model/info`

Returns model name, version, input shape, classes, threshold, training metadata summary,
dataset manifest ID and creation time. `503` if no model.

#### `POST /api/v1/predict`

`multipart/form-data`:

| Field | Type | Required | Notes |
|---|---|---|---|
| `file` | FITS | yes | `.fits`, `.fit`, `.fits.gz` |
| `kepid` | int | no | If absent, read from header; used for catalogue lookup |
| `period_days` | float | conditional | Required if no catalogue ephemeris is found |
| `t0_days` | float | conditional | Transit epoch in the file's time system |
| `duration_days` | float | conditional | Transit duration |

Response:

Example shape only — values are illustrative and are **not** project results.

```json
{
  "prediction": "planetary_candidate_like",
  "label": 1,
  "score": 0.87,
  "threshold": 0.5,
  "model_version": "v1",
  "preprocessing": {
    "n_input": 4200,
    "n_retained": 3900,
    "n_rejected": 300,
    "coverage": 0.93,
    "segments_used": 3,
    "aggregation": "mean_score",
    "ephemeris_source": "catalogue"
  },
  "warnings": []
}
```

Multiple transit windows in one file are scored individually and aggregated with a documented
rule (proposed: mean score; also report min/max and per-window scores).

#### `POST /api/v1/lightcurves/preview`

Accepts the same upload; returns validated, downsampled plotting data (≤ 2000 points), time
range, flux range, rejection counts and metadata. No model call.

#### `GET /api/v1/metrics`

Returns the stored test-set metrics artefact verbatim (plus model version). `404` if absent.

#### `GET /api/v1/datasets/info`

Returns dataset provenance, counts, split summary and available example targets.

### 8.5 Validation and security

Validation order (fail fast):

1. Request size ≤ limit.
2. Extension allowlist.
3. Parse with Astropy in a safe mode; catch all parse exceptions.
4. Required columns present; arrays 1-D and equal length.
5. Finite, positive flux; minimum length.
6. Ephemeris present (request or catalogue).
7. Coverage rules.
8. Tensor shape/dtype/finiteness.

Additional rules:

- Never pass a raw upload directly to TensorFlow.
- Never unpickle or `eval` uploaded content.
- Reject gzip bombs by enforcing the decompressed size limit as well.
- CORS allowlist from `ASTROTRANSIT_CORS_ORIGINS`; no wildcard in production.
- Log metadata only — never log flux arrays or full file contents.
- Uploaded files are processed in a temporary directory and deleted after the request;
  no indefinite retention (see §10).

### 8.6 Performance targets

Measured, not assumed: p95 ≤ 2.0 s per single-quarter light curve on the reference container;
cold start ≤ 15 s; preview ≤ 1.0 s. If targets are missed, record the measurement and the cause.

### 8.7 Observability

- Structured logs (JSON) with timestamp, level, request_id, route, status, latency_ms.
- Startup logs model version and config hash.
- No silent exception swallowing; every caught error is logged with context and mapped to an
  error code.

---

## 9. FRONTEND ARCHITECTURE

### 9.1 Stack

React + TypeScript + Vite + Tailwind CSS + Plotly.js.

### 9.2 Design direction

Professional scientific dashboard, not a chatbot:

- Deep navy / space-inspired backgrounds.
- Blue, violet and restrained cyan accents.
- High-contrast scientific plots.
- Clear data hierarchy; responsive layout.
- Minimal unnecessary animation.
- Readable scientific labels and units.
- Empty states that say "no verified artefact available" instead of showing placeholder numbers.

### 9.3 Routes and modules

| Route | Module | Content |
|---|---|---|
| `/` | Dashboard | Project intro, dataset info, model version, verified metrics, recent sessions (if implemented) |
| `/explorer` | Light Curve Explorer | Time vs relative flux, zoom/pan, metadata, transit markers |
| `/detect` | Exoplanet Detection | Upload, validation, preview, prediction, result, warnings |
| `/performance` | Model Performance | Accuracy, precision, recall, F1, confusion matrix, ROC, PR — from artefacts only |
| `/dataset` | Dataset Explorer | Source, KEPIDs, dispositions, observation metadata, processing info, examples |

### 9.4 UI state machine (Detect flow)

```
idle → uploading → validating → processing → success
             ↘ invalid            ↘ failed
```

Rules:

- States are mutually exclusive.
- A new upload resets all previous results immediately.
- A failed validation clears any prior prediction (no stale results).
- The prediction button is disabled unless validation succeeded.
- Errors show the API `code` and `detail` in human-readable form.
- Results display the model version and threshold alongside the score.

### 9.5 Data fetching rules

- All numeric values come from the API; no hardcoded metrics, demo scores or fake charts.
- Charts render from stored artefacts (`metrics.json`, `roc.json`, `pr.json`) or preview data.
- Network errors are surfaced, not replaced with sample data.
- The API base URL is provided via environment configuration.

### 9.6 Accessibility

- WCAG 2.1 AA contrast for text.
- Keyboard-navigable upload and result panels.
- `aria-live="polite"` on the result region.
- Charts accompanied by textual summaries (score, class, counts).

---

## 10. DATABASE AND STORAGE

No database is required for the MVP.

Initial storage:

- Filesystem for datasets.
- JSON for manifests and metrics.
- Keras format for model artefacts.
- YAML for configuration.
- `.npz` for segment arrays; CSV/Parquet for catalogue snapshots.

If persistence becomes necessary, PostgreSQL can store analysis ID, upload metadata, model
version, prediction result, timestamp and processing status.

Retention:

- Uploaded files are deleted after the request (or after a configurable short TTL).
- No indefinite retention of user uploads without a stated policy.
- Raw Kepler files are cached with checksums and may be re-downloaded deterministically.

---

## 11. REPOSITORY ARCHITECTURE

```
ASTROTRANSIT/
├── AGENTS.md
├── TECHNICAL_SPEC.md
├── ML_METHODOLOGY.md
├── DATA_DICTIONARY.md
├── TASK_TRACKER.md
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
│
├── config/
│   ├── data.yaml
│   ├── model.yaml
│   ├── training.yaml
│   └── serving.yaml
│
├── data/
│   ├── raw/            # cached FITS (not committed)
│   ├── processed/      # segments, catalogues (not committed)
│   ├── samples/        # small, licensed example files (committed only if justified)
│   └── manifests/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_lightcurve_preprocessing.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_cnn_experiments.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   └── astrotransit/
│       ├── config.py
│       ├── paths.py
│       ├── data/
│       │   ├── mast_client.py
│       │   ├── koi_catalogue.py
│       │   ├── fits_reader.py
│       │   ├── manifest.py
│       │   └── splitting.py
│       ├── preprocessing/
│       │   ├── quality_filter.py
│       │   ├── normalization.py
│       │   └── segmentation.py
│       ├── models/
│       │   ├── baseline.py
│       │   ├── cnn.py
│       │   └── inference.py
│       └── evaluation/
│           ├── metrics.py
│           └── visualizations.py
│
├── training/
│   ├── train.py
│   └── evaluate.py
│
├── backend/
│   └── app/
│       ├── main.py
│       ├── routes/
│       ├── schemas/
│       └── services/
│
├── frontend/
├── models/
├── reports/
│   ├── figures/
│   └── experiments/
│
└── tests/
    ├── conftest.py
    ├── test_data/
    ├── test_preprocessing/
    ├── test_models/
    ├── test_api/
    └── test_scientific/
```

Rules: responsibilities stay separated; the structure may evolve, but layer boundaries in §3.2
must hold. No absolute machine paths anywhere.

---

## 12. TESTING AND VERIFICATION

### 12.1 Test pyramid

**Unit**

- FITS extraction, missing-value handling, quality filtering, normalisation, segmentation,
  label mapping, model input dimensions, prediction output validation, split algorithm.

**Integration**

- Catalogue-to-light-curve association, end-to-end preprocessing on a real sample, model
  loading, backend preprocessing + inference, API contracts, frontend/backend integration.

**Scientific gates (automated where possible)**

- No target-level train/test leakage.
- No duplicate observations across splits.
- Correct label provenance and consistent disposition field.
- No future information leaking into inputs (documented where unavoidable — D-003).
- No synthetic measurements used as real observations.
- Test data independent of model tuning.
- All metrics correspond to a recorded model version.

**Test data policy:** synthetic arrays MAY be used inside unit tests to exercise code paths, but
they MUST be clearly named as synthetic fixtures, kept in `tests/`, and never used to produce a
reported metric or a shipped artefact. Real FITS fixtures MUST record their source and checksum.

### 12.2 Gate sequence

| Gate | Precondition | Evidence |
|---|---|---|
| G1 Data | FITS parse + catalogue snapshot verified | manifest + unit tests |
| G2 Preprocessing | Rejection accounting + coverage rules pass | test report |
| G3 Split | Disjointness assertions pass | `test_scientific` output |
| G4 Training | Complete artefact set produced | run directory |
| G5 Evaluation | Test metrics generated from frozen model | `metrics.json` |
| G6 Serving | API contract tests pass with the frozen model | pytest output |
| G7 UI | End-to-end upload → result works | manual checklist + screenshots |

Training MUST NOT begin before G3 passes.

### 12.3 Acceptance criteria (MVP complete)

1. Authentic Kepler observations obtained.
2. Catalogue labels associated and verified.
3. Preprocessing executes reproducibly.
4. Baseline classifier evaluated.
5. 1D CNN trained successfully.
6. Independent target-level test evaluation available.
7. Trained model reloads.
8. FastAPI service produces predictions.
9. React interface submits supported observations.
10. Light curves and prediction results render correctly.
11. Automated tests pass.
12. Setup and usage documented.

No arbitrary accuracy threshold defines scientific success. Quality is reported honestly,
including limitations.

### 12.4 Verification commands (once implementation exists)

```
pytest -q
pytest -q tests/test_scientific
ruff check .
python -m training.train --config config/training.yaml --dry-run
```

Results must be pasted into the completion report exactly as produced. A command that was not
executed must not be reported as passing.

---

## 13. OPENCODE ENGINEERING RULES

OpenCode is the primary AI-assisted implementation agent. It MUST:

1. Read `AGENTS.md` and `TECHNICAL_SPEC.md` before modifying project code.
2. Inspect existing files before creating or overwriting anything.
3. Implement one bounded task at a time.
4. Not rewrite unrelated working components.
5. Never fabricate dataset samples, labels, model outputs or metrics.
6. Never claim a command or test passed without executing it.
7. Never silently ignore errors.
8. Not hardcode machine-specific absolute paths.
9. Keep secrets out of source control.
10. Keep acquisition, preprocessing, training, inference and UI responsibilities separate.
11. Add tests for important functionality.
12. Run relevant verification after each implementation task.
13. Update `TASK_TRACKER.md` with actual completion status.
14. Document unresolved technical limitations.
15. Not begin model training before data validation and leakage-safe splitting are implemented.

**Completion report (mandatory after each task):** files created, files modified,
implementation details, commands executed, tests executed, test results, known limitations,
remaining work. A task is not complete merely because code was generated.

---

## 14. DEVELOPMENT ROADMAP

### Day 1 — Foundation and data exploration

- Project initialisation; environment setup; repository architecture.
- MAST connectivity check.
- KOI catalogue inspection and schema verification → `DATA_DICTIONARY.md`.
- FITS inspection; first real light-curve plot.
- **Exit:** a real FITS file parses, the catalogue snapshot is checksummed, the quality-bit
  table is transcribed and reviewed.

### Day 2 — Data acquisition and preprocessing

- Retrieve observations; associate labels.
- FITS ingestion, quality filtering, normalisation, segmentation, manifests.
- **Exit:** G1 and G2 pass; rejection accounting is complete.

### Day 3 — Dataset preparation and baseline

- Target-level splitting; class distribution; baseline model; leakage checks.
- **Exit:** G3 passes; baseline metrics recorded.

### Day 4 — 1D CNN development

- Architecture; local CPU smoke tests; Colab GPU training; checkpointing; history.
- **Exit:** a full training run produces the complete artefact set.

### Day 5 — Evaluation and backend

- Independent test evaluation; error analysis; model export; FastAPI; prediction endpoint.
- **Exit:** G5 and G6 pass.

### Day 6 — Frontend

- Dashboard, explorer, upload workflow, prediction UI, performance charts.
- **Exit:** G7 passes.

### Day 7 — Integration and delivery

- Full-system testing; bug fixes; deployment preparation; README; screenshots; review.
- **Exit:** all acceptance criteria evidenced.

**Timeline policy:** seven days is an aggressive target, not a guarantee of scientifically
adequate data or performance. If data or validation requirements are not met, extend the
schedule rather than compromise integrity.

---

## 15. RISKS

| ID | Risk | Impact | Mitigation |
|---|---|---|---|
| R-01 | MAST/archive rate limits or downtime | Delayed ingestion | Cache raw files; retry with backoff; record unavailable targets |
| R-02 | Catalogue disposition drift | Labels not reproducible | Pin retrieval timestamp + checksum; record label version |
| R-03 | Small or imbalanced sample | Unstable metrics | Report CIs; target-level bootstrap; document insufficiency |
| R-04 | Independent search compute cost | BLS over full LCs may exceed schedule/compute budget | Scope to verified subset; cache intermediates; profile early; report limits |
| R-05 | Catalogue leakage into discovery/evaluation | Optimistic or invalid results | D-002/D-003 revised: no catalogue ephemeris in search; controlled post-hoc matching only; audit |
| R-06 | Colab session expiry | Lost training | Save to Drive each epoch; checkpointing |
| R-07 | Overfitting / leakage | Invalid conclusions | Gate G3; frozen test set; no test tuning |
| R-08 | TensorFlow CPU/GPU nondeterminism | Reproducibility gaps | Fixed seeds; document nondeterminism; CPU inference deterministic |
| R-09 | Scope creep into TESS/multi-class | Missed MVP | Out-of-scope list enforced |
| R-10 | Deployment environment mismatch | Broken demo | Pin versions; container; smoke test on target |

---

## 16. EXPLICIT OUT-OF-SCOPE FEATURES

The initial MVP will not include:

- Discovering entirely new confirmed planets.
- Direct telescope control.
- Autonomous astronomical confirmation.
- Real-time space-telescope monitoring.
- Multi-mission training across Kepler and TESS.
- Large-scale distributed training.
- Generative AI for astronomical discovery.
- A public planetary discovery registry.

---

## 17. FUTURE EXTENSIONS

- NASA TESS light-curve support.
- Multi-class astronomical signal classification.
- Transit injection and recovery experiments.
- Integrated Gradients visualisation.
- Advanced transit morphology classification.
- Multi-quarter and phase-folded analysis.
- Model calibration.
- Batch target screening.
- Experiment comparison dashboard.
- Confirmed exoplanet discovery claims (the system reports transit candidates / candidate classifications only).

---

## 18. OPEN DECISIONS

These decisions change scientific meaning. Proposed defaults are not approvals. The 2026-11-27
independent-discovery architecture reset superseded the original D-002 framing; see
`reports/experiments/INDEPENDENT_DISCOVERY_ARCHITECTURE_RESET_2026-11-27.md`.

| ID | Question | Proposed / recorded default | Status |
|---|---|---|---|
| D-001 | Label source field and mapping | `koi_pdisposition` (CANDIDATE->1, FALSE POSITIVE->0, NOT DISPOSITIONED excluded; koi_disposition must not override; koi_score excluded from features; splits by KEPID) | **Approved 2026-11-27** - see `config/label_mapping.yaml`, `reports/experiments/D001_DECISION_RECORD.md` |
| D-002 (original) | Inference without ephemeris | Reject with `UNSUPPORTED_EPHEMERIS`; BLS deferred | **Superseded 2026-11-27** by explicit user direction; history preserved |
| D-002 (revised) | Independent discovery from full light curves | Full-LC preprocessing -> blind periodic transit search (BLS initial) -> candidate extraction with estimated ephemerides -> 1D CNN candidate classification. No catalogue ephemeris (`koi_period`, `koi_time0bk`, `koi_duration`) in search stage; BLS output is not proof of planet; CNN classifies candidates, does not search periods | **Approved (policy)**; numerical thresholds UNVALIDATED |
| D-003 (original) | Catalogue ephemeris used to centre windows (potential optimistic bias) | Accept, document, add sensitivity check | **Superseded/reassessed 2026-11-27** ? original framing obsolete under independent discovery; leakage risk remains in matching/evaluation |
| D-003 (revised) | Catalogue ephemeris use under independent discovery | Prohibited in discovery/search; permitted only in separately controlled post-hoc ground-truth matching/evaluation with documented tolerances and leakage controls | **Approved (policy)**; numerical tolerances UNVALIDATED |
| D-004 | Phase-folded, transit-centred, fixed-length flux sequence as primary MVP representation | BLS-aligned phase-folded candidate tensors for CNN; strategy/parameters evaluated experimentally | **Approved (policy)**; parameter choices UNVALIDATED |
| D-005 | Sequence length `N` | Evaluate 128/256/512; choose by measured resolution/occupancy/coverage | **Approved (policy)**; no bin count scientifically validated |
| D-006 | Positive class definition | CANDIDATE vs FALSE POSITIVE (via `koi_pdisposition` per D-001) | Approved baseline |
| D-007 | Detrending | None in v1 | Open ? high priority; likely insufficient for BLS search, requires explicit review |
| D-008 | Multi-quarter handling | Per-quarter segments; no cross-quarter stitching | Open ? high priority for independent search |
| D-009 | Deployment target | Single container, static frontend + API | Proposed |
| D-010 | Upload persistence | None; delete after request | Proposed |
| D-011 | Candidate-to-KOI matching tolerances / alias handling | Define period/epoch/duration tolerances, harmonic/alias rules, unmatched-candidate handling before evaluation; tolerances/score weights remain unvalidated until experiments | **Approved (2026-11-28)** ? numerical tolerances unvalidated; requires experiment selection |
| D-012 | BLS search configuration | Period/duration grid, detrending, top-N peaks, per-target/per-quarter strategy | **Approved (policy)**; numerical grid/thresholds UNVALIDATED |
| D-013 | 6 Dec MVP scope (targets/quarters/compute) | Verified small subset first; expand only with integrity | **Approved (policy)**; sufficiency criteria UNVALIDATED |

---

## 19. FINAL PROJECT DEFINITION

ASTROTRANSIT is a reproducible, AI-powered astronomical transit-candidate discovery and
classification platform that analyses NASA Kepler stellar light curves, performs independent
periodic transit search (BLS as the initial evaluated method), extracts candidate signals with
estimated ephemerides, and uses a one-dimensional convolutional neural network to classify
candidate signals as candidate-like or false-positive-like.

The platform combines scientific data processing, signal search, deep learning, model evaluation,
REST API services, and an interactive web application. It does **not** claim confirmed exoplanet
discovery; outputs are transit candidates and candidate classifications with explicit caveats.

**Official tagline:** DECODING STARLIGHT. DISCOVERING WORLDS.

---

## Appendix A — Configuration key reference

### `config/data.yaml`

```yaml
catalogue:
  table: cumulative
  disposition_field: koi_disposition
  retrieval_date: null          # set when snapshot is taken
mast:
  mission: Kepler
  cadence: long
  max_targets: null
  request_pause_s: 1.0
quality:
  policy: "QUALITY==0"
  ignore_bits: []
normalisation:
  method: median_divide_minus_one
segmentation:
  strategy: transit_centred_v1
  sequence_length: 256
  window_duration_multiplier: 3.0
  min_samples: 32
  coverage_min: 0.80
  gap_max_fraction: 0.25
split:
  seed: 42
  train: 0.70
  val: 0.15
  test: 0.15
```

### `config/model.yaml`

```yaml
name: astrotransit
input_channels: 1
conv_blocks:
  - {filters: 16, kernel: 5, pool: 2}
  - {filters: 32, kernel: 5, pool: 2}
  - {filters: 64, kernel: 3, pool: null}
head: {units: 32, dropout: 0.3}
```

### `config/training.yaml`

```yaml
seed: 42
optimizer: adam
learning_rate: 0.001
loss: binary_crossentropy
batch_size: 64
epochs: 50
early_stopping: {monitor: val_loss, patience: 8, restore_best_weights: true}
reduce_lr: {factor: 0.5, patience: 4}
class_weight: balanced
threshold: 0.5
```

### `config/serving.yaml`

```yaml
model_dir: models/astrotransit_v1
max_upload_mb: 10
max_preview_points: 2000
cors_origins: []
log_level: INFO
```

---

## Appendix B — Error codes

| Code | HTTP | Meaning |
|---|---|---|
| `INVALID_FILE_TYPE` | 415 | Extension not in allowlist |
| `FILE_TOO_LARGE` | 413 | Size limit exceeded (compressed or decompressed) |
| `FITS_PARSE_ERROR` | 422 | File could not be parsed as FITS |
| `MISSING_FLUX` | 422 | Required flux column absent |
| `EMPTY_SEQUENCE` | 422 | No usable samples after filtering |
| `NON_FINITE_VALUES` | 422 | Remaining non-finite values |
| `INSUFFICIENT_COVERAGE` | 422 | Window coverage below threshold |
| `UNSUPPORTED_EPHEMERIS` | 422 | Legacy (D-002 original, superseded). Under D-002 revised proposal: search returns `NO_CANDIDATE`/`SEARCH_FAILED`/`INSUFFICIENT_COVERAGE` as applicable; requires explicit approval. |
| `INVALID_SEQUENCE_SHAPE` | 422 | Tensor shape/dtype mismatch |
| `MODEL_NOT_LOADED` | 503 | Artefact unavailable |
| `ARTEFACT_NOT_FOUND` | 404 | Requested metrics/dataset artefact absent |
| `INTERNAL_ERROR` | 500 | Unexpected failure (logged with request_id) |

---

## Appendix C — Artefact JSON schemas (minimum fields)

**`split_manifest.json`**

```json
{
  "algorithm": "stratified_group_by_kepid_v1",
  "seed": 42,
  "counts": {"train": 0, "val": 0, "test": 0},
  "class_counts": {"train": {"0": 0, "1": 0}, "val": {}, "test": {}},
  "kepid": {"train": [], "val": [], "test": []},
  "sha256": "..."
}
```

**`label_map.json`**

```json
{"0": "FALSE POSITIVE", "1": "CANDIDATE", "excluded": ["CONFIRMED"]}
```

**`env.json`**

```json
{"python": "3.11.x", "platform": "...", "tensorflow": "...", "numpy": "...", "git_commit": "..."}
```

**`metrics.json`**

```json
{
  "split": "test",
  "n": 0,
  "threshold_primary": 0.5,
  "threshold_secondary": null,
  "metrics": {"accuracy": null, "precision": null, "recall": null, "f1": null,
               "roc_auc": null, "pr_auc": null},
  "confusion_matrix": [[0, 0], [0, 0]],
  "bootstrap_ci": {"n_resamples": 1000, "seed": 42, "f1": [null, null]},
  "model_version": "v1",
  "generated_utc": "ISO-8601"
}
```

`null` means "not computed". It is never replaced with a placeholder number.

---

## Appendix D — Change log

| Version | Date | Change |
|---|---|---|
| 1.0 | — | Approved baseline specification |
| 1.1 | 2026-11-27 | Engineering expansion: requirement verification, architecture rules, verified catalogue schema note, algorithms, API/error contracts, artefact schemas, gates, open decisions. No scope change. |
