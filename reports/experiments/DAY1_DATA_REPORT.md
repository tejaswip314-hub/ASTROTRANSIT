# Day 1 Data Report — ASTROTRANSIT

**Date:** 2026-11-27
**Scope:** D1-01 (foundation), D1-03 (KOI catalogue snapshot), D1-04 (real Kepler FITS
inspection), including the D1-05 quality-bit transcription.
**Status:** D1-01 through D1-06 complete. No model, preprocessing, backend or frontend code was written.

All values below were read from the actual downloaded files or from the cited authoritative
documents. Nothing is estimated or invented.

---

## 1. Environment and dependency validation

| Item | Value |
|---|---|
| Interpreter | CPython 3.11.9, Windows x64 |
| Virtual environment | `D:\ASTROTRANSIT\.venv` |
| Install command | `python -m pip install -r requirements.txt` |
| Conflict check | `python -m pip check` → **No broken requirements found.** |
| TensorFlow import | 2.21.0, Keras 3.12.0, CPU devices only (native Windows) |
| Tests | `python -m pytest -q` → **16 passed** |
| Lint | `python -m ruff check .` → **All checks passed!** |

Pinned direct dependencies: numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, matplotlib 3.11.2,
astropy 8.0.3, astroquery 0.4.11, lightkurve 2.6.0, scikit-learn 1.9.1, tensorflow 2.21.0,
keras 3.12.0, fastapi 0.165.0, uvicorn 0.54.0, pydantic 2.14.4, python-multipart 0.0.34,
PyYAML 6.0.3, requests 2.34.2, pytest 9.2.0, ruff 0.17.6.

The key constraint is `lightkurve 2.6.0`, which requires `pandas<3.0`; pandas is therefore held at
2.3.3. `scipy 1.17.1` (cp311) requires `numpy>=1.26.4,<2.7`, and `astropy 8.0.3` requires
`numpy>=2.0`, so numpy 2.4.6 satisfies all three. TensorFlow 2.21.0 requires `numpy>=1.26`,
`keras>=3.12.0` and `h5py<3.15`.

---

## 2. D1-03 — NASA KOI catalogue snapshot

### 2.1 Source and exact query

| Item | Value |
|---|---|
| Archive | NASA Exoplanet Archive |
| Interface | TAP/sync |
| Endpoint | `https://exoplanetarchive.ipac.caltech.edu/TAP/sync` |
| Table | `cumulative` |
| Format | CSV |
| Retrieval UTC | **2026-11-27T12:14:56Z** |

Exact SQL:

```sql
select kepid, kepoi_name, koi_disposition, koi_pdisposition, koi_score,
       koi_period, koi_duration, koi_depth, koi_time0bk,
       koi_fpflag_nt, koi_fpflag_ss, koi_fpflag_co, koi_fpflag_ec
from cumulative
```

Encoded request URL (from the manifest):

```text
https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid%2C+kepoi_name%2C+koi_disposition%2C+koi_pdisposition%2C+koi_score%2C+koi_period%2C+koi_duration%2C+koi_depth%2C+koi_time0bk%2C+koi_fpflag_nt%2C+koi_fpflag_ss%2C+koi_fpflag_co%2C+koi_fpflag_ec+from+cumulative&format=csv
```

### 2.2 Stored snapshot

| Item | Value |
|---|---|
| Raw file | `data/raw/koi/koi_cumulative_20261127T121456Z.csv` |
| Manifest | `data/manifests/koi_cumulative_20261127T121456Z.manifest.json` |
| Format | CSV (header + 9,564 data rows) |
| Size | **925,231 bytes** |
| Rows | **9,564** |
| SHA-256 | `45fb460e21f9fdb5932e293d2d6ce6cc69582ce1b14588aed37410893ed4653c` |

The response bytes were written unmodified. The checksum was recomputed after writing and again by
the integration test; both match the manifest.

### 2.3 Fields, inferred types and missing values

The TAP CSV response does not carry SQL types; the types below are **inferred from the CSV** and
are labelled as such in the manifest.

| Field | Inferred type | Missing |
|---|---|---:|
| `kepid` | int64 | 0 |
| `kepoi_name` | object (string) | 0 |
| `koi_disposition` | object (string) | 0 |
| `koi_pdisposition` | object (string) | 0 |
| `koi_score` | float64 | **1,510** |
| `koi_period` | float64 | 0 |
| `koi_duration` | float64 | 0 |
| `koi_depth` | float64 | **363** |
| `koi_time0bk` | float64 | 0 |
| `koi_fpflag_nt` | int64 | 0 |
| `koi_fpflag_ss` | int64 | 0 |
| `koi_fpflag_co` | int64 | 0 |
| `koi_fpflag_ec` | int64 | 0 |

### 2.4 Disposition value domains

| Field | Observed values (count) |
|---|---|
| `koi_disposition` | CANDIDATE 1,977; CONFIRMED 2,748; FALSE POSITIVE 4,839 |
| `koi_pdisposition` | CANDIDATE 4,717; FALSE POSITIVE 4,847 |

Neither field has missing values. The two fields are present as separate columns.

### 2.5 Separation check

**2,749 of 9,564 rows** have different values in `koi_disposition` and `koi_pdisposition`.
This confirms they are distinct measurements and must not be treated as aliases.

### 2.6 Label policy

**D-001 remains open.** No label column was selected, no label mapping was applied, and
`config/data.yaml` intentionally keeps `catalogue.disposition_field: null`.

---

## 3. D1-04 — Real Kepler FITS inspection

### 3.1 Target selection and catalogue linkage

The target **KIC 10797460** was selected because it is present in the stored KOI snapshot and has
public Kepler long-cadence products:

| KOI | Disposition |
|---|---|
| K00752.01 | CONFIRMED |
| K00752.02 | CONFIRMED |

This is a data-linkage choice only. It does not select a label policy.

### 3.2 Product identity and provenance

| Item | Value |
|---|---|
| Archive | NASA MAST |
| Discovery service | `astroquery.mast.Observations.query_object("KIC 10797460", radius="0.001 deg")` |
| Product filter | `obs_collection=Kepler`, `productType=SCIENCE`, `productSubGroupDescription=LLC` |
| MAST observation ID | `kplr010797460_lc_Q011111111111111111` |
| Product description | `Lightcurve Long Cadence (CLC) - Q2` |
| Product filename | `kplr010797460-2009259160929_llc.fits` |
| MAST data URI | `mast:KEPLER/url/missions/kepler/lightcurves/0107/010797460/kplr010797460-2009259160929_llc.fits` |
| Download endpoint | `https://mast.stsci.edu/api/v0.1/Download/file?uri=<dataURI>` |
| Quarter | 2 |
| Cadence | long |
| Data release | DR25 (`DATA_REL = 25`) |
| Retrieved UTC | **2026-11-27T12:23:07Z** |
| Local file | `data/raw/kepler/kplr010797460-2009259160929_llc.fits` |
| Size | **466,560 bytes** (matches MAST) |
| SHA-256 | `2227adc194c18877c6d8ecdeaad94751095f48d43bd92fbe06c59983eeae7d2e` |

The file begins with the FITS magic `SIMPLE`. It opens read-only in Astropy; the original bytes
were not modified.

### 3.3 HDUs

| Index | Name | Class |
|---|---|---|
| 0 | `PRIMARY` | `PrimaryHDU` |
| 1 | `LIGHTCURVE` | `BinTableHDU` |
| 2 | `APERTURE` | `ImageHDU` |

### 3.4 Light-curve columns (HDU 1)

| Column | FITS format | Unit |
|---|---|---|
| `TIME` | `D` (float64) | `BJD - 2454833` |
| `TIMECORR` | `E` (float32) | `d` |
| `CADENCENO` | `J` (int32) | — |
| `SAP_FLUX` | `E` | `e-/s` |
| `SAP_FLUX_ERR` | `E` | `e-/s` |
| `SAP_BKG` | `E` | `e-/s` |
| `SAP_BKG_ERR` | `E` | `e-/s` |
| `PDCSAP_FLUX` | `E` | `e-/s` |
| `PDCSAP_FLUX_ERR` | `E` | `e-/s` |
| `SAP_QUALITY` | `J` | — |
| `PSF_CENTR1` | `D` | `pixel` |
| `PSF_CENTR1_ERR` | `E` | `pixel` |
| `PSF_CENTR2` | `D` | `pixel` |
| `PSF_CENTR2_ERR` | `E` | `pixel` |
| `MOM_CENTR1` | `D` | `pixel` |
| `MOM_CENTR1_ERR` | `E` | `pixel` |
| `MOM_CENTR2` | `D` | `pixel` |
| `MOM_CENTR2_ERR` | `E` | `pixel` |
| `POS_CORR1` | `E` | `pixels` |
| `POS_CORR2` | `E` | `pixels` |

**There is no `QUALITY` column in this product.** The quality column is `SAP_QUALITY`. The Kepler
Archive Manual explicitly allows either name (KDMC-10008-006, p.18).

### 3.5 Header metadata (actual values)

`PRIMARY` HDU:

| Key | Value |
|---|---|
| `ORIGIN` | `NASA/Ames` |
| `CREATOR` | `823069 FluxExporter2PipelineModule` |
| `DATE` | `2015-09-06` |
| `PROCVER` | `svn+ssh://murzim/repo/soc/tags/release/9.3.22 r60269` |
| `DATA_REL` | `25` |
| `OBJECT` | `KIC 10797460` |
| `KEPLERID` | `10797460` |
| `QUARTER` | `2` |
| `MISSION` | `Kepler` |
| `OBSMODE` | `long cadence` |
| `MODULE` | `19` |
| `OUTPUT` | `2` |
| `CHANNEL` | `66` |
| `SEASON` | `0` |
| `RA_OBJ` | `291.93423` |
| `DEC_OBJ` | `48.14165` |
| `EQUINOX` | `2000.0` |
| `RADESYS` | `ICRS` |

`LIGHTCURVE` HDU (time-related keys):

| Key | Value | FITS comment |
|---|---|---|
| `TIMEDEL` | `0.02043359821692` | `[d] time resolution of data` |
| `TIMEREF` | `SOLARSYSTEM` | `barycentric correction applied to times` |
| `TASSIGN` | `SPACECRAFT` | `where time is assigned` |
| `BJDREFI` | `2454833` | `integer part of BJD reference date` |
| `BJDREFF` | `0.0` | `fraction of the day in BJD reference date` |
| `EXPOSURE` | `81.90713977` | `[d] time on source` |
| `LIVETIME` | `81.90713977` | `[d] TELAPSE multiplied by DEADC` |
| `READTIME` | `0.518948526144` | `[s] readout time per frame` |
| `DEADC` | `0.92063492` | `deadtime correction` |

`QUARTER` is present in `PRIMARY`, not in `LIGHTCURVE`. The manifest merges whitelisted header keys
across HDUs, so the quarter check passes.

### 3.6 Time reference and units (verified)

The inspected file stores `TIME` with FITS unit string **`BJD - 2454833`**, and the header sets
`BJDREFI = 2454833`, `BJDREFF = 0.0`, `TIMEREF = SOLARSYSTEM`, `TASSIGN = SPACECRAFT`.

The Kepler Archive Manual (KDMC-10008-006, 2016-05-02) defines `TIME` as the mid-cadence time in
**BKJD**: Julian Day minus 2454833.0, corrected to the solar-system barycenter. The manual also
states that the time system is TDB (p.13) and gives the BKJD definition on p.17.

Therefore, for this file:

```text
BJD = TIME + 2454833.0
```

`koi_time0bk` is expected to use the same BKJD scale, but its unit was **not independently
verified** from archive documentation in this task. The pipeline must compare the catalogue epoch
with the file's time range and fail loudly on an implausible mismatch.

### 3.7 Observed data statistics (not filtered)

| Quantity | Value |
|---|---|
| Light-curve rows | **4,354** |
| `TIME` minimum | `169.51973902442842` BKJD |
| `TIME` maximum | `258.46740552192205` BKJD |
| Time span | `88.94766649749363` days |
| Median cadence | `0.02043364807832404` days (≈ 1,765.47 s ≈ 29.42 min) |
| Minimum cadence | `0.020433041783689987` days |
| Maximum cadence | `0.020434226193174254` days |
| Gaps > 1 day | **0** |
| `PDCSAP_FLUX` finite | 4,070 |
| `PDCSAP_FLUX` NaN | **284** |
| `PDCSAP_FLUX` ≤ 0 | 0 |
| `SAP_QUALITY == 0` | 2,871 |
| `SAP_QUALITY != 0` | **1,483** |
| Distinct `SAP_QUALITY` values | 40 |

Most frequent raw `SAP_QUALITY` values:

| Value | Count |
|---:|---:|
| 0 | 2,871 |
| 262,144 | 786 |
| 393,216 | 158 |
| 98,314 | 106 |
| 16 | 64 |
| 8,192 | 62 |
| 32,772 | 55 |
| 98,312 | 52 |
| 128 | 45 |
| 262,160 | 30 |

These are raw counts. No quality filtering or bit interpretation was applied to the data in this
task.

### 3.8 Consequence for the implementation

The spec and code must treat the quality column as **product-dependent** (`QUALITY` or
`SAP_QUALITY`). `src/astrotransit/data/fits_reader.py` accepts either and requires only the core
flux/time columns for table detection.

---

### 3.9 D1-06 — Real light-curve plot

| Item | Value |
|---|---|
| Figure |
eports/figures/day1_lightcurve.png |
| Metadata |
eports/experiments/day1_lightcurve_metadata.json |
| Input file | data/raw/kepler/kplr010797460-2009259160929_llc.fits |
| Column plotted | PDCSAP_FLUX (electrons/second) |
| X axis | TIME as BKJD (days) |
| Rows plotted | 4,354 (4,070 finite, 284 non-finite shown separately) |
| Filtering/normalization/detrending | **None** — raw observations plotted as-is |
| Source SHA-256 | 2227adc194c18877c6d8ecdeaad94751095f48d43bd92fbe06c59983eeae7d2e |

The plot shows all observations without silent cadence filtering. Non-finite PDCSAP_FLUX values are
explicitly marked. The original FITS file was not modified.

---

## 4. D1-05 — Verified quality bit definitions

**Authoritative sources (both consulted 2026-11-27):**

- *Kepler Archive Manual* (KDMC-10008-006, 2016-05-02), Table 2-3, p.19.
  <https://archive.stsci.edu/kepler/manuals/archive_manual.pdf>
  PDF SHA-256: `EEC13CF6E8A326A0AF5A2C0BA77BEEA0B6AD25332FF8C7234B921AEE0E9D2BA5`
- *Kepler Data Characteristics Handbook* (KSCI-19116-002, Rev. 2, 2019-02-01), Appendix A, “Revised Kepler Archive Manual (KAM) Table 2-3”, p.37.
  <https://archive.stsci.edu/files/live/sites/mast/files/home/missions-and-data/kepler/_documents/KSCI-19116-002.pdf>
  PDF SHA-256: `1d3d8cc20b8ee4106a6c86b0d569a9a005ef25542bccdba18f0fa3f939feb3d2`

The revised Appendix A table is the canonical working reference. It corrects bit 20 from
`545288` (printed in KDMC-10008-006) to `524288` (2^19) and marks bits 20 and 21 as K2-only.

| Bit | Value | Meaning (as published in KSCI-19116-002 Appendix A) | Gapped by pipeline |
|---|---|---|---|
| 1 | 1 | Attitude Tweak | Yes |
| 2 | 2 | Safe Mode | Yes |
| 3 | 4 | Spacecraft is in coarse point. It is set manually to pad not-in-fine point data. | Yes |
| 4 | 8 | Spacecraft is in Earth point. The first real cadence after Earth point is marked. | Yes |
| 5 | 16 | Reaction wheel zero crossing | No |
| 6 | 32 | Reaction wheel desaturation event | Yes |
| 7 | 64 | Argabrightening detected across multiple channels on this cadence | Yes |
| 8 | 128 | Cosmic Ray was found and corrected in optimal aperture pixel | No |
| 9 | 256 | Manual Exclude. The cadence was excluded because of an anomaly. | Yes |
| 10 | 512 | This bit is unused by Kepler. | No |
| 11 | 1024 | SPSD detected. This bit is flagged on the last non-gapped cadence before the maximum positive change due to the detected SPSD. | No |
| 12 | 2048 | Impulsive outlier removed before cotrending | No |
| 13 | 4096 | Argabrightening event on specified CCD mod/out detected | Yes |
| 14 | 8192 | Cosmic Ray detected on collateral pixel row or column in optimal aperture. | No |
| 15 | 16384 | Detector anomaly flag was raised. | Yes |
| 16 | 32768 | Spacecraft is not in fine point. | Yes |
| 17 | 65536 | No data collected. | Yes |
| 18 | 131072 | Rolling Band detected in optimal aperture. | No |
| 19 | 262144 | Rolling Band detected in full mask. | No |
| 20 | 524288 | Possible thruster firing. Only set in K2 data. | No |
| 21 | 1048576 | Thruster firing. Only set in K2 data. | No |

The manual's footnote marks the "Yes" rows as cadences gapped by the pipeline (CAL, PA or PDC);
original pixel-level data are usually available.

**Historical discrepancy (preserved, not hidden):** KDMC-10008-006 Table 2-3 (2016-05-02, p.19)
printed bit 20 as `545288`, which is not a power of two (2^19 = 524288). The revised KSCI-19116-002
Appendix A (p.37) corrects this to `524288`. The original printed value is recorded here for
provenance; the corrected value is used in this table.

**K2-specific flags:** Bits 20 and 21 are documented as "Only set in K2 data" in KSCI-19116-002.
They are not expected in ordinary Kepler prime-mission data. Any Kepler-only processing should not
rely on these bits being set.

**Terminology:** The quality column name is product-dependent (`QUALITY` or `SAP_QUALITY`). The
inspected DR25 long-cadence product uses `SAP_QUALITY`; code and documentation must accept either.

**Default policy (candidate, not approved):** keeping cadences whose quality value is exactly `0`,
applied to `QUALITY` or `SAP_QUALITY`, is a candidate conservative policy requiring evaluation. It
is not an already approved universal rule. Any future bitmask policy must be recorded in the
dataset manifest. All original quality values are preserved in the raw data.

---
## 5. Verified vs unverified

### Verified

- The 13 catalogue fields exist and the stored snapshot matches its SHA-256 and row count.
- The observed disposition domains and missing-value counts.
- The two disposition fields are separate (2,749 rows differ).
- The FITS product identity, MAST URI, quarter, cadence, size and SHA-256.
- The file opens as FITS with 3 HDUs and 4,354 light-curve rows.
- The actual column names, FITS formats and units.
- `TIME` is BKJD = JD − 2454833.0, TDB, barycentric, consistent with the header.
- The quality column in this product is `SAP_QUALITY`, not `QUALITY`.
- The quality bit table transcription from the manual.
- Dependency resolution and the 16-test suite.

### Unverified / open

- `koi_time0bk` unit from archive documentation (expected BKJD).
- `koi_score` semantics.
- The manual's bit-20 printed value.
- Whether other Kepler product versions use `QUALITY` instead of `SAP_QUALITY`.
- The label policy (D-001) and the other scientific decisions D-002 … D-010.

---

## 6. Reproducibility commands

```powershell
cd D:\ASTROTRANSIT

# Environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .

# D1-03: catalogue snapshot + manifest
.\.venv\Scripts\python.exe -m astrotransit.data.koi_catalogue

# D1-04: MAST product + manifest
.\.venv\Scripts\python.exe -m astrotransit.data.mast_client --kepid 10797460 --quarter 2

# Read-only FITS inspection
.\.venv\Scripts\python.exe -m astrotransit.data.fits_reader `
  data/raw/kepler/kplr010797460-2009259160929_llc.fits `
  --out reports/experiments/day1_fits_inspection.json

# Verification
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

The snapshot and FITS timestamps are embedded in filenames, so a later run creates a new snapshot
rather than overwriting the recorded one. Raw data are git-ignored; the manifests are tracked.

---

## 7. Documentation impact

The following targeted corrections were made because the real data justified them:

- `TECHNICAL_SPEC.md` §5.1, §5.3, §6.2, §6.3: quality column is product-dependent; verified
  disposition value domain recorded; D-001 remains open.
- `DATA_DICTIONARY.md` §2–§5, §9: live source status, verified catalogue domains and missing
  counts, actual FITS columns/units/headers, time system, and the full quality table.
- `ML_METHODOLOGY.md` §3.2, §3.4: `QUALITY`/`SAP_QUALITY` and the verified BKJD time system.
- `TASK_TRACKER.md`: Day 1 statuses and verification evidence.

No scientific decision was resolved.

---

## 8. Recommended next task

**D1-06:** plot one real light curve from the inspected FITS product, with labelled axes,
units (BKJD and e-/s), the source file and checksum recorded, and no filtering presented as
science. After that, obtain the user's decision on **D-001** before any label mapping.
