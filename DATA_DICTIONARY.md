# DATA_DICTIONARY.md

> **Architecture reset (2026-11-27):** Independent discovery direction adopted. Catalogue ephemeris fields (`koi_period`, `koi_time0bk`, `koi_duration`) remain in the KOI catalogue but are **prohibited as discovery/search inputs** under D-002 revised (proposed). They may be used only in controlled post-hoc matching/evaluation under D-003 revised (proposed). Estimated ephemeris/BLS candidate fields will be added when implementation is approved. — ASTROTRANSIT

Field-level data contracts for every dataset the project touches.

**Status:** Initial template. Partially verified against live sources; everything unverified is
marked as such.
**Last updated:** 2026-11-27

---

## 1. Rules for this document

1. Never invent a column, unit, value domain or description. If it has not been observed in a
   real file or official documentation, its status is `Unverified`.
2. Every field carries an explicit status:

| Status | Meaning |
|---|---|
| `Verified (live)` | Observed in a real archive response or file during this project, with the check recorded in §9 |
| `Documented` | Taken from official mission/archive documentation, citation recorded |
| `Expected` | Strongly implied by the specification or domain knowledge, **not yet confirmed** |
| `Unverified` | Placeholder; must be confirmed before use |
| `Project-defined` | A field this project creates (not an archive field) |

3. Units are recorded exactly as the source defines them. If the unit is not confirmed, write
   `expected: <unit>` and do not use it in calculations until confirmed.
4. Value domains are recorded from observed data or documentation, never assumed.
5. When a snapshot is taken, its retrieval date, row count and SHA-256 are recorded in §9 and in
   the dataset manifest.

---

## 2. Source inventory

| Source | Product | Access | Used for | Status |
|---|---|---|---|---|
| NASA MAST | Kepler long-cadence light-curve FITS | MAST Download API | Flux time series | Verified (live) |
| NASA Exoplanet Archive | KOI cumulative table (`cumulative`) | TAP / CSV download | Labels + ephemeris | Verified (live) for column existence |

---

## 3. KOI catalogue fields

**Verification performed 2026-11-27** with a TAP query:

```
https://exoplanetarchive.ipac.caltech.edu/TAP/sync
  ?query=select top 1 kepid,kepoi_name,koi_disposition,koi_pdisposition,koi_score,
         koi_period,koi_duration,koi_depth,koi_time0bk,
         koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec
         from cumulative&format=csv
```

All 13 requested columns were returned. Observed row: `K00752.01`, `kepid=10797460`,
`koi_disposition=CONFIRMED`, `koi_pdisposition=CANDIDATE`, `koi_score=1.0000`,
`koi_period=9.48803557`, `koi_duration=2.9575`, `koi_depth=615.8`, `koi_time0bk=170.53875`,
`koi_fpflag_nt=0`, `koi_fpflag_ss=0`, `koi_fpflag_co=0`, `koi_fpflag_ec=0`.

> **Critical distinction confirmed by this row:** `koi_disposition` and `koi_pdisposition`
> differ. They are not interchangeable. See `TECHNICAL_SPEC.md` D-001.

| Field | Type (observed) | Unit | Description | Status |
|---|---|---|---|---|
| `kepid` | integer | — | Kepler Input Catalog identifier of the target star | Verified (live) |
| `kepoi_name` | string | — | KOI identifier, e.g. `K00752.01` | Verified (live) |
| `koi_disposition` | string | — | Final/expert disposition of the KOI | Verified (live); domain verified 2026-11-27 |
| `koi_pdisposition` | string | — | Automated pipeline disposition | Verified (live); domain verified 2026-11-27 |
| `koi_score` | float | — | Catalogue-provided score associated with the disposition | Verified (live); semantics/range to confirm |
| `koi_period` | float | days (expected) | Orbital period of the candidate | Verified (live); unit to confirm |
| `koi_duration` | float | hours (expected) | Transit duration | Verified (live); unit to confirm |
| `koi_depth` | float | ppm (expected) | Transit depth | Verified (live); unit to confirm |
| `koi_time0bk` | float | BKJD days (expected) | Transit epoch | Verified (live); time system to confirm |
| `koi_fpflag_nt` | integer (0/1) | — | False-positive flag: not transit-like | Verified (live); meaning to confirm |
| `koi_fpflag_ss` | integer (0/1) | — | False-positive flag: stellar eclipse | Verified (live); meaning to confirm |
| `koi_fpflag_co` | integer (0/1) | — | False-positive flag: centroid offset | Verified (live); meaning to confirm |
| `koi_fpflag_ec` | integer (0/1) | — | False-positive flag: ephemeris match / contamination | Verified (live); meaning to confirm |

**Label value domain (verified 2026-11-27 from the stored snapshot, 9564 rows):**

| Field | Observed values (count) |
|---|---|
| `koi_disposition` | `CANDIDATE` 1977; `CONFIRMED` 2748; `FALSE POSITIVE` 4839 |
| `koi_pdisposition` | `CANDIDATE` 4717; `FALSE POSITIVE` 4847 |

No missing values in either disposition field. **2749 of 9564 rows have different values in the
two fields**, which confirms they are distinct measurements, not aliases.

Missing-value counts across the 13 required fields: `koi_score` 1510, `koi_depth` 363; all other
fields 0. Full per-field counts and checksums are in
`data/manifests/koi_cumulative_20261127T121456Z.manifest.json`.

---

## 4. FITS light-curve fields

**Verified 2026-11-27** against a real MAST product:
`kplr010797460-2009259160929_llc.fits` (KIC 10797460, quarter 2, DR25, long cadence,
4354 rows, SHA-256 `2227adc194c18877c6d8ecdeaad94751095f48d43bd92fbe06c59983eeae7d2e`).

| Field | Type (observed) | Unit (observed) | Description | Status |
|---|---|---|---|---|
| `TIME` | float64 array | `BJD - 2454833` (BKJD days) | Mid-cadence barycentric time | Verified (live) |
| `PDCSAP_FLUX` | float32 array | `e-/s` | Systematics-corrected flux; primary channel | Verified (live) |
| `PDCSAP_FLUX_ERR` | float32 array | `e-/s` | Uncertainty on `PDCSAP_FLUX` | Verified (live) |
| `SAP_FLUX` | float32 array | `e-/s` | Uncorrected aperture flux; diagnostics only | Verified (live) |
| `SAP_FLUX_ERR` | float32 array | `e-/s` | Uncertainty on `SAP_FLUX` | Verified (live) |
| `QUALITY` | — | — | **Not present** in this DR25 LLC product | Verified absence (one product) |
| `SAP_QUALITY` | int32 array | bitmask | Quality flags per cadence (this product) | Verified (live) |
| `TIMEDEL` | float header | days | Cadence interval; 0.02043359821692 here | Verified (live) |
| `KEPLERID` | int header | — | Target identifier; 10797460 here | Verified (live) |
| `QUARTER` | int header | — | Observing quarter; 2 here | Verified (live) |
| `BJDREFI` | int header | days | 2454833 here | Verified (live) |
| `BJDREFF` | float header | days | 0.0 here | Verified (live) |
| `TIMEREF` | string header | — | `SOLARSYSTEM` here | Verified (live) |
| `TASSIGN` | string header | — | `SPACECRAFT` here | Verified (live) |

**Product-dependent quality column:** the inspected file exposes `SAP_QUALITY` and has no
`QUALITY` column. The Kepler Archive Manual states that light-curve files contain a column
called `QUALITY` **or** `SAP_QUALITY` (KDMC-10008-006, p.18). Code must accept either name and
must not silently assume `QUALITY` exists.

**Header policy:** only whitelisted header keys are persisted (see
`TECHNICAL_SPEC.md` §6.2). Unknown keys are not copied into manifests.

**Time system (verified):** `TIME` is Kepler Barycentric Julian Day (BKJD), defined as
Julian Day − 2454833.0, in the TDB time system, corrected to the solar-system barycenter
(Kepler Archive Manual KDMC-10008-006, p.17 and p.13). The inspected header is consistent:
`BJDREFI=2454833`, `BJDREFF=0.0`, `TIMEREF=SOLARSYSTEM`, `TASSIGN=SPACECRAFT`.
Catalogue `koi_time0bk` is expected to use BKJD; its unit was not independently verified from
archive documentation in this task.

---

## 5. Quality bitmask table (`QUALITY` / `SAP_QUALITY`)

**Authoritative sources (both consulted 2026-11-27):**

- *Kepler Archive Manual* (KDMC-10008-006, 2016-05-02), Table 2-3, p.19.
  <https://archive.stsci.edu/kepler/manuals/archive_manual.pdf>
  PDF SHA-256: `EEC13CF6E8A326A0AF5A2C0BA77BEEA0B6AD25332FF8C7234B921AEE0E9D2BA5`
- *Kepler Data Characteristics Handbook* (KSCI-19116-002, Rev. 2, 2019-02-01), Appendix A, “Revised Kepler Archive Manual (KAM) Table 2-3”, p.37.
  <https://archive.stsci.edu/files/live/sites/mast/files/home/missions-and-data/kepler/_documents/KSCI-19116-002.pdf>
  PDF SHA-256: `1d3d8cc20b8ee4106a6c86b0d569a9a005ef25542bccdba18f0fa3f939feb3d2`

The revised Appendix A table (KSCI-19116-002) is the canonical working reference below. It
corrects bit 20 from `545288` (as printed in KDMC-10008-006) to `524288` (2^19) and clarifies that
bits 20 and 21 are K2-only flags.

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

**Pipeline-gapped footnote (both manuals):** bits marked "Yes" are gapped by the pipeline (in
CAL, PA or PDC); original pixel-level data are usually available.

**Historical discrepancy (preserved, not hidden):** KDMC-10008-006 Table 2-3 (2016-05-02, p.19)
printed bit 20 as `545288`, which is not a power of two (2^19 = 524288). The revised KSCI-19116-002
Appendix A (p.37) corrects this to `524288`. The original printed value is recorded here for
provenance; the corrected value is used in this table.

**K2-specific flags:** Bits 20 and 21 are documented as "Only set in K2 data" in KSCI-19116-002.
They are not expected in ordinary Kepler prime-mission data. Any processing of Kepler data should
not rely on these bits being set; any K2 processing must handle them explicitly.

**Terminology:** The quality column name is product-dependent. The inspected DR25 long-cadence
product uses `SAP_QUALITY`; other products may use `QUALITY`. Code and documentation must accept
either name and must not silently assume `QUALITY` exists.

**Default policy (candidate, not approved):** keeping cadences whose quality value is exactly `0`
is a **candidate conservative policy requiring evaluation**. It is not an already approved
universal rule. The effect of this policy on signal retention, false positives, and scientific
conclusions must be measured and reported before adoption. Any future bitmask policy must be
recorded in the dataset manifest. All original quality values are preserved in the raw data.

---
## 6. Label mapping (project-defined)

**Approved D-001 (2026-11-27).** Primary label source: `koi_pdisposition`. `koi_disposition`
must not independently determine training labels. Machine-readable policy:
`config/label_mapping.yaml`. Decision record: `reports/experiments/D001_DECISION_RECORD.md`.

| `koi_pdisposition` value | Label | Class | Treatment |
|---|---:|---|---|
| `CANDIDATE` | `1` | `candidate_like` | Positive class (planetary-candidate-like) |
| `FALSE POSITIVE` | `0` | `false_positive_like` | Negative class |
| `NOT DISPOSITIONED` | — | — | Excluded from supervised training, counted/reported |
| Any other / missing | — | — | Fail closed: error/excluded and reported; never silently mapped |

Rules:

- `koi_disposition` must not override `koi_pdisposition` (including when `koi_disposition=CONFIRMED`).
- `koi_score` is excluded from model input features (Robovetter disposition leakage risk).
- Final model features must be explicitly selected from validated light-curve-derived data.
  Arbitrary remaining KOI catalogue columns are not automatically valid CNN inputs.
- Original catalogue values are preserved; mapping is a derived supervised label only.
- One disposition field per run (`koi_pdisposition`, per D-001); recorded in the dataset manifest.
- Class meanings are recorded in `label_map.json`.
- No KOI is relabelled by hand. Corrections require a documented, versioned mapping policy.
- Splitting remains grouped by `KEPID`.

---
## 7. Project-defined derived fields

These are created by ASTROTRANSIT, not by the archives.

### 7.1 `TargetObservation` (per file)

Array fields (`time`, `pdcsap_flux`, `pdcsap_flux_err`, `sap_flux`, `quality`) are defined in
`TECHNICAL_SPEC.md` §6.2 and are omitted here for brevity. This table lists the scalar summary
fields persisted alongside them.

| Field | Type | Description |
|---|---|---|
| `kepid` | int | Target identifier |
| `quarter` | int \| null | Observing quarter if known |
| `product` | string | Product type, e.g. `kepler_lc` |
| `source_uri` | string | Where the file came from |
| `sha256` | string | File checksum |
| `cadence_days` | float | Cadence from the file |
| `n_input` | int | Number of cadences read |
| `n_retained` | int | Cadences surviving filtering |
| `rejections` | object | Counts per rejection reason (§7.3) |
| `extraction_utc` | string | ISO-8601 extraction timestamp |

### 7.2 `SegmentRecord` (per extracted window)

| Field | Type | Description |
|---|---|---|
| `kepid` | int | Target identifier |
| `kepoi_name` | string | KOI identifier |
| `quarter` | int \| null | Observing quarter |
| `event_index` | int | Transit event number within the observation |
| `t_center` | float | Window centre in the file's time system |
| `coverage` | float | Fraction of the window containing valid samples |
| `n_samples` | int | Samples before resampling |
| `sequence_length` | int | Length after resampling |
| `ephemeris_source` | string | `bls_estimated` \| `catalogue_evaluation_only` \| `none` (legacy `catalogue`/`request` retained for historical compatibility only; D-002 revised proposed) |
| `label` | int \| null | 0/1 for training data; null at inference |
| `split` | string \| null | `train` \| `val` \| `test`; null at inference |

### 7.3 Rejection reasons

| Code | Meaning |
|---|---|
| `nonfinite_time` | Timestamp was NaN or infinite |
| `nonfinite_flux` | Flux value was NaN or infinite |
| `nonpositive_flux` | Flux ≤ 0 |
| `quality` | Rejected by the `QUALITY` / `SAP_QUALITY` policy |
| `coverage` | Window coverage below `coverage_min` |
| `samples` | Fewer than `min_samples` retained |
| `gap` | Internal gap exceeded `gap_max_fraction` |
| `no_ephemeris` | Legacy D-002 original rejection. Under D-002 revised proposal, use `NO_CANDIDATE` / `SEARCH_FAILED` / `INSUFFICIENT_COVERAGE` as applicable. |
| `short_sequence` | Target light curve shorter than the minimum |
| `unavailable` | File missing or unreadable at source |

### 7.4 CNN dataset artifacts (implemented, D-004/D-005/DS-001..DS-006)

Produced by `scripts/build_cnn_dataset.py` / `astrotransit.dataset.builder.build_dataset`. No raw FITS or secrets stored.

| Artifact | Description |
|---|---|
| `shards/<split>_*.npz` | Compressed NPZ tensor shards with `X` `(N_bins,C)`, `y`, `sample_ids`, `coverage_mask` |
| `samples_metadata.csv` | All extracted candidates with extraction/label/split/provenance fields and exclusion reasons |
| `supervised_samples_metadata.csv` | Supervised split rows only (`train/val/test`) |
| `extraction_failures.jsonl` | Failed/excluded extraction records |
| `split_manifest.json` | KEPID-grouped split report, counts, excluded targets, seed/fractions |
| `label_map.json` | D-001 label mapping summary |
| `audit_report.json` / `audit_report.md` | Counts, exclusions, audits, limitations, warnings, checksums |
| `checksums.sha256` | SHA-256 checksums for generated artifacts |

Tensor representations (experimental, UNVALIDATED): `flux_only (N,1)`, `flux_plus_coverage (N,2)`. Empty bins are NaN in raw flux but explicitly filled to 0 in tensor where coverage mask is 0; coverage mask preserves missingness. Bin counts supported: 128/256/512.

---

## 8. Provenance record

Every dataset snapshot and model artefact records:

| Field | Description |
|---|---|
| `source` | Archive URL or table name |
| `query` | Exact query parameters or download URL |
| `retrieved_utc` | ISO-8601 retrieval timestamp |
| `row_count` | Rows returned (catalogue) |
| `sha256` | Checksum of the snapshot file |
| `software` | Versions of the tools used |
| `seed` | Random seed, where applicable |

---

## 9. Verification log

| Date | Check | Method | Result |
|---|---|---|---|
| 2026-11-27 | KOI columns exist | TAP `select top 1` on `cumulative` | 13/13 fields returned |
| 2026-11-27 | KOI snapshot captured | TAP `select … from cumulative`, CSV | 9564 rows; 925,231 bytes; SHA-256 `45fb460e21f9fdb5932e293d2d6ce6cc69582ce1b14588aed37410893ed4653c` |
| 2026-11-27 | Disposition value domain | `value_counts` on the snapshot | `koi_disposition`: CANDIDATE 1977 / CONFIRMED 2748 / FALSE POSITIVE 4839; `koi_pdisposition`: CANDIDATE 4717 / FALSE POSITIVE 4847 |
| 2026-11-27 | Fields are separate | Row-wise comparison | 2749 / 9564 rows differ; both columns present and distinct |
| 2026-11-27 | Missing values | `isna().sum()` per field | `koi_score` 1510, `koi_depth` 363; all other required fields 0 |
| 2026-11-27 | FITS opens | Astropy read-only open | 3 HDUs (PRIMARY, LIGHTCURVE, APERTURE); 4354 light-curve rows |
| 2026-11-27 | FITS checksum | SHA-256 vs MAST manifest | Match: `2227adc194c18877c6d8ecdeaad94751095f48d43bd92fbe06c59983eeae7d2e` |
| 2026-11-27 | FITS columns and units | Column metadata inspection | `TIME` (`BJD - 2454833`), `PDCSAP_FLUX` (`e-/s`), `PDCSAP_FLUX_ERR` (`e-/s`), `SAP_FLUX` (`e-/s`), `SAP_FLUX_ERR` (`e-/s`), `SAP_QUALITY` (int32) |
| 2026-11-27 | Quality column name | Column inventory | No `QUALITY` column; product uses `SAP_QUALITY` |
| 2026-11-27 | Time system | Header + Kepler Archive Manual p.13, p.17 | BKJD = JD − 2454833.0, TDB, barycentric; `BJDREFI=2454833`, `BJDREFF=0.0`, `TIMEREF=SOLARSYSTEM`, `TASSIGN=SPACECRAFT` |
| 2026-11-27 | Quality bit definitions | Kepler Archive Manual Table 2-3 (KDMC-10008-006, 2016-05-02, p.19) and revised Appendix A Table A.1 (KSCI-19116-002); bit 20 corrected 545288->524288; bits 20-21 K2-specific | Transcribed; discrepancy preserved in §5 |
| — | `koi_time0bk` unit | Archive column documentation | Not independently verified; expected BKJD |
| — | `koi_score` semantics | Archive column documentation | Not independently verified |
| 2026-11-27 | Bit-20 value resolved | KSCI-19116-002 Appendix A, p.37 | Corrected to 524288 (2^19); original 545288 in KDMC-10008-006 preserved as historical discrepancy; bits 20-21 K2-only |

---

## Appendix A — Verified column inventory of `cumulative` (2026-11-27)

Retrieved with `select top 0 * from cumulative` (header only). Recorded so that later schema
checks can detect additions/removals. This is an inventory, not a semantic contract.

```
kepid,kepoi_name,kepler_name,ra,ra_err,ra_str,dec,dec_err,dec_str,koi_gmag,koi_gmag_err,koi_rmag,koi_rmag_err,koi_imag,koi_imag_err,koi_zmag,koi_zmag_err,koi_jmag,koi_jmag_err,koi_hmag,koi_hmag_err,koi_kmag,koi_kmag_err,koi_kepmag,koi_kepmag_err,koi_delivname,koi_vet_stat,koi_quarters,koi_disposition,koi_pdisposition,koi_count,koi_num_transits,koi_max_sngle_ev,koi_max_mult_ev,koi_bin_oedp_sig,koi_limbdark_mod,koi_ldm_coeff4,koi_ldm_coeff3,koi_ldm_coeff2,koi_ldm_coeff1,koi_trans_mod,koi_model_snr,koi_model_dof,koi_model_chisq,koi_time0bk,koi_time0bk_err1,koi_time0bk_err2,koi_eccen,koi_eccen_err1,koi_eccen_err2,koi_longp,koi_longp_err1,koi_longp_err2,koi_prad,koi_prad_err1,koi_prad_err2,koi_sma,koi_sma_err1,koi_sma_err2,koi_impact,koi_impact_err1,koi_impact_err2,koi_duration,koi_duration_err1,koi_duration_err2,koi_ingress,koi_ingress_err1,koi_ingress_err2,koi_depth,koi_depth_err1,koi_depth_err2,koi_period,koi_period_err1,koi_period_err2,koi_ror,koi_ror_err1,koi_ror_err2,koi_dor,koi_dor_err1,koi_dor_err2,koi_incl,koi_incl_err1,koi_incl_err2,koi_teq,koi_teq_err1,koi_teq_err2,koi_steff,koi_steff_err1,koi_steff_err2,koi_slogg,koi_slogg_err1,koi_slogg_err2,koi_smet,koi_smet_err1,koi_smet_err2,koi_srad,koi_srad_err1,koi_srad_err2,koi_smass,koi_smass_err1,koi_smass_err2,koi_sage,koi_sage_err1,koi_sage_err2,koi_sparprov,koi_fwm_stat_sig,koi_fwm_sra,koi_fwm_sra_err,koi_fwm_sdec,koi_fwm_sdec_err,koi_fwm_srao,koi_fwm_srao_err,koi_fwm_sdeco,koi_fwm_sdeco_err,koi_fwm_prao,koi_fwm_prao_err,koi_fwm_pdeco,koi_fwm_pdeco_err,koi_dicco_mra,koi_dicco_mra_err,koi_dicco_mdec,koi_dicco_mdec_err,koi_dicco_msky,koi_dicco_msky_err,koi_dikco_mra,koi_dikco_mra_err,koi_dikco_mdec,koi_dikco_mdec_err,koi_dikco_msky,koi_dikco_msky_err,koi_comment,koi_vet_date,koi_tce_plnt_num,koi_tce_delivname,koi_datalink_dvs,koi_disp_prov,koi_parm_prov,koi_time0,koi_time0_err1,koi_time0_err2,koi_datalink_dvr,koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec,koi_insol,koi_insol_err1,koi_insol_err2,koi_srho,koi_srho_err1,koi_srho_err2,koi_fittype,koi_score
```

---

## Change log

| Date | Change |
|---|---|
| 2026-11-27 | Template created; KOI columns verified live; FITS and quality tables pending |
| 2026-11-27 | Day 1: KOI snapshot verified (9564 rows); FITS product inspected; quality table transcribed from the Kepler Archive Manual; `SAP_QUALITY` finding recorded |
| 2026-11-27 | Day 1 final validation: D1-06 light curve plotted; quality bit audit corrected via KSCI-19116-002 Appendix A (bit 20 = 524288, bits 20-21 K2-only); quality==0 documented as candidate policy requiring evaluation |
| 2026-11-28 | CNN dataset builder implemented (DS-001..DS-006, D-001/D-011/D-004/D-005): added dataset artifact schema, NPZ/metadata/manifest/checksum outputs, and smoke validation on verified KIC 10797460 Q2 + KOI snapshot (insufficient for meaningful CNN training) |
| 2026-11-28 | 30-KEPID pilot readiness workflow implemented offline: deterministic selection manifest (30 unique KEPIDs, seed 42, real local KOI snapshot), MAST availability/download safety gates, pilot manifests/CLI/tests; no downloads or network acquisition executed |
