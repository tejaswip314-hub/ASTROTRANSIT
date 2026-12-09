# ASTROTRANSIT

AI-assisted **independent discovery and classification** of exoplanet transit candidates in **real NASA Kepler
light curves**, with verified KOI catalogue labels and a reproducible, leakage-aware pipeline.

> **Direction reset (2026-11-27):** The project now targets full-light-curve independent periodic transit search (BLS initial) -> candidate extraction with estimated ephemerides -> 1D CNN candidate classification. See `reports/experiments/INDEPENDENT_DISCOVERY_ARCHITECTURE_RESET_2026-11-27.md`. No confirmed exoplanet discovery claims.

> **Status (2026-11-27):** Day 1/2 foundation and D-001 label policy are complete. Day 1 evidence (KOI snapshot, FITS, manifests, checksums) and Day 2 KOI disposition audit are preserved. The independent discovery pipeline (preprocessing, BLS search, candidate extraction, CNN, backend, frontend) is **not implemented yet**. Architecture has been reset to independent discovery; D-002/D-003 revised proposals require explicit approval before implementation.

This repository is being built against the fixed deadline **6 December 2026**. The authoritative
requirements are in [`TECHNICAL_SPEC.md`](TECHNICAL_SPEC.md); project rules are in
[`AGENTS.md`](AGENTS.md); live status is in [`TASK_TRACKER.md`](TASK_TRACKER.md).

---

## What is verified right now

| Item | Verified fact |
|---|---|
| KOI catalogue snapshot | 9,564 rows, 13 required fields, 925,231 bytes, SHA-256 `45fb460e21f9fdb5932e293d2d6ce6cc69582ce1b14588aed37410893ed4653c` |
| Catalogue source | NASA Exoplanet Archive TAP/sync, table `cumulative`, retrieved 2026-11-27T12:14:56Z |
| Disposition domains | `koi_disposition`: CANDIDATE 1977 / CONFIRMED 2748 / FALSE POSITIVE 4839; `koi_pdisposition`: CANDIDATE 4717 / FALSE POSITIVE 4847 |
| Field separation | 2,749 of 9,564 rows differ between the two disposition fields |
| Missing values | `koi_score` 1,510; `koi_depth` 363; all other required fields 0 |
| Kepler FITS product | `kplr010797460-2009259160929_llc.fits`, KIC 10797460, quarter 2, long cadence, DR25 |
| FITS checksum | 466,560 bytes, SHA-256 `2227adc194c18877c6d8ecdeaad94751095f48d43bd92fbe06c59983eeae7d2e` |
| FITS structure | 3 HDUs (`PRIMARY`, `LIGHTCURVE`, `APERTURE`), 4,354 light-curve rows |
| Time system | `TIME` is BKJD = JD − 2454833.0, TDB, barycentric (Kepler Archive Manual p.13/p.17) |
| Quality column | This product uses **`SAP_QUALITY`**, not `QUALITY`; both are accepted by the reader |
| Quality bits | Transcribed from Kepler Archive Manual Table 2-3, p.19 (see `DATA_DICTIONARY.md` §5) |
| Tests / lint | 16 tests pass; `ruff check .` clean |

Full evidence: [`reports/experiments/DAY1_DATA_REPORT.md`](reports/experiments/DAY1_DATA_REPORT.md),
[`data/manifests/`](data/manifests), and [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) §9.

---

## Scientific integrity rules

- No fabricated observations, labels, metadata, metrics or experimental results.
- No synthetic data presented as real astronomical observations.
- Raw downloads are preserved byte-for-byte; every dataset has a SHA-256 checksum, retrieval UTC
  timestamp, exact query and a manifest.
- Missing FITS metadata is never inferred. Unknowns are recorded as unknown.
- Verified facts, assumptions and open questions are kept distinct.
- Open scientific decisions (D-001 … D-010) are not resolved silently.
- **D-001 (label source field) remains open.** No label policy is applied by the current code.

---

## Repository layout

```
ASTROTRANSIT/
├── AGENTS.md                  # binding project rules
├── TECHNICAL_SPEC.md          # authoritative requirements
├── TASK_TRACKER.md            # live task status and verification log
├── DATA_DICTIONARY.md         # verified fields, domains, quality bits
├── ML_METHODOLOGY.md          # modelling and evaluation methodology
├── README.md
├── requirements.txt           # pinned direct dependencies
├── pyproject.toml             # packaging + pytest/ruff configuration
├── config/                    # data / model / training / serving YAML
├── data/
│   ├── raw/                   # untracked raw downloads (catalogue, FITS, docs)
│   ├── processed/             # untracked processed arrays
│   ├── samples/               # untracked sample artefacts
│   └── manifests/             # tracked provenance manifests (JSON)
├── notebooks/
├── src/astrotransit/
│   ├── paths.py               # project-root and data-path resolution
│   ├── config.py              # YAML configuration loader
│   └── data/
│       ├── koi_catalogue.py   # D1-03 TAP snapshot + manifest
│       ├── mast_client.py     # D1-04 MAST discovery + download + manifest
│       └── fits_reader.py     # read-only FITS inspection
├── tests/                     # config + real-data integration tests
├── training/                  # (empty until Day 4)
├── backend/                   # (empty until Day 5)
├── frontend/                  # (empty until Day 6)
├── models/                    # untracked model artefacts
└── reports/
    ├── figures/
    └── experiments/           # Day 1 inspection JSON + report
```

### Planned pipeline (only the two data sources are implemented)

```mermaid
flowchart LR
    A["NASA Exoplanet Archive<br/>KOI TAP"] --> B["Raw catalogue snapshot<br/>+ manifest"]
    C["MAST<br/>Kepler FITS"] --> D["Raw FITS<br/>+ manifest"]
    B --> E["Label join<br/>(D-001 approved)"]
    D --> F["Quality filter<br/>+ normalise"]
    E --> G["Transit-centred<br/>segments"]
    F --> G
    G --> H["1D CNN"]
    H --> I["FastAPI"]
    I --> J["React / PWA"]
```

---

## Setup

**Interpreter:** CPython 3.11 (developed and verified on 3.11.9, Windows x64).

```powershell
cd D:\ASTROTRANSIT
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
Copy-Item .env.example .env
```

On Linux/macOS use `source .venv/bin/activate` and `cp .env.example .env`.

Notes:

- TensorFlow on native Windows is CPU-only. GPU training is planned for Google Colab with the
  same pin (`tensorflow==2.21.0`).
- NASA public data require **no credentials**. `.env` is for deployment configuration only and is
  git-ignored.
- Pin rationale and compatibility checks are recorded at the top of `requirements.txt`.

---

## Reproducing the Day 1 data

### 1. KOI catalogue snapshot (NASA Exoplanet Archive)

```powershell
python -m astrotransit.data.koi_catalogue
```

This sends the exact TAP query

```sql
select kepid, kepoi_name, koi_disposition, koi_pdisposition, koi_score,
       koi_period, koi_duration, koi_depth, koi_time0bk,
       koi_fpflag_nt, koi_fpflag_ss, koi_fpflag_co, koi_fpflag_ec
from cumulative
```

to `https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv`, writes the response bytes
unmodified to `data/raw/koi/`, and writes a provenance manifest to `data/manifests/`.

### 2. Kepler light curve (MAST)

```powershell
python -m astrotransit.data.mast_client --kepid 10797460 --quarter 2
```

This discovers long-cadence (`LLC`) products through `astroquery.mast`, downloads the selected
quarter through the official MAST Download API, verifies the FITS magic and SHA-256, inspects the
file, and writes `data/manifests/kepler_fits_kplr010797460_q2.manifest.json`.

### 3. Inspect a FITS file

```powershell
python -m astrotransit.data.fits_reader `
  data/raw/kepler/kplr010797460-2009259160929_llc.fits `
  --out reports/experiments/day1_fits_inspection.json
```

Raw data are **not committed**. The tracked manifests are sufficient to verify a locally
downloaded copy: re-running the downloader with the same inputs reproduces the recorded SHA-256.

---

## Tests and lint

```powershell
python -m pytest -q
python -m ruff check .
```

Current result: **16 passed** and **All checks passed**. The integration tests verify the stored
catalogue checksum, row count, disposition separation and FITS checksum against their manifests.

---

## Deployment (private staging)

Docker packaging (backend + frontend/nginx), environment configuration,
Phase 5 checkpoint provisioning, and the private-staging security boundary
are documented in [`DEPLOYMENT.md`](DEPLOYMENT.md). Quick start:

```bash
cp .env.example .env
docker compose up --build -d
```

The serving checkpoint is provisioned by the operator (never committed or
baked into images); without it the deployment still builds and starts, and
the API honestly reports the serving model as unavailable. **Public
internet exposure is blocked** until authentication and rate limiting are
implemented — see `DEPLOYMENT.md`.

---

## Scientific decisions

| ID | Question | Status |
|---|---|---|
| D-001 | Label source field | **Resolved (2026-11-27)** — `koi_pdisposition`; CANDIDATE→candidate_like(1), FALSE POSITIVE→false_positive_like(0), NOT DISPOSITIONED excluded; `koi_disposition` must not override; `koi_score` excluded from model features. See `config/label_mapping.yaml` and `reports/experiments/D001_DECISION_RECORD.md`. |
| D-002 (original/revised) | Inference without ephemeris / independent discovery | **Original superseded 2026-11-27**; **revised proposed** (blind full-LC BLS initial, no catalogue ephemeris in search, CNN classifies candidates). Requires explicit approval. |
| D-003 (original/revised) | Catalogue ephemeris bias / evaluation-only use | **Original reassessed 2026-11-27**; **revised proposed** (prohibited in search; controlled post-hoc matching/evaluation only). Requires explicit approval. |
| D-004 | Segment strategy A vs B | Open |
| D-005 | Sequence length `N` | Open |
| D-011 | Matching tolerances/alias handling | **Approved (2026-11-28)** ? numerical tolerances unvalidated; experiment selection required. |
| D-012-D-013 | BLS config, MVP scope | **Proposed** ? see reset doc. |

Full descriptions and the complete list are in `TECHNICAL_SPEC.md` §18 and
`TASK_TRACKER.md` §Blockers.

Additional verification items found during Day 1:

- `koi_time0bk` is expected to be BKJD, but its unit was not independently verified from archive
  documentation.
- `koi_score` semantics were not independently verified.
- Kepler Archive Manual Table 2-3 prints quality bit 20 as `545288`, which is not a power of two
  (2¹⁹ = 524288). Recorded verbatim; bits 20/21 are documented as never set in Kepler data.

---

## Data sources and attribution

- **NASA Exoplanet Archive**, KOI cumulative table, TAP interface:
  <https://exoplanetarchive.ipac.caltech.edu/TAP/sync>
- **NASA MAST**, Kepler light curves:
  <https://mast.stsci.edu/>
- **Kepler Archive Manual**, KDMC-10008-006, 2016-05-02:
  <https://archive.stsci.edu/kepler/manuals/archive_manual.pdf>
  (SHA-256 `EEC13CF6E8A326A0AF5A2C0BA77BEEA0B6AD25332FF8C7234B921AEE0E9D2BA5`)

Kepler was a NASA Discovery mission. Data are archived and served by the Space Telescope Science
Institute (STScI) through MAST and by the NASA Exoplanet Archive at IPAC/Caltech. Users should
follow the archive citation guidance when publishing results derived from these data.

---

## Limitations (current)

- Only **one** FITS product has been inspected. Other product versions may expose `QUALITY`
  instead of `SAP_QUALITY`; the reader accepts either.
- The inspected quarter contains 284 NaN `PDCSAP_FLUX` values and 1,483 cadences with nonzero
  `SAP_QUALITY`. No filtering, normalisation or segmentation is implemented yet.
- The catalogue is a time-stamped snapshot; the live archive changes as new KOIs are added.
- No model, API, UI, BLS implementation or training result exists yet. Nothing in this repository
  should be read as a detection performance claim.
