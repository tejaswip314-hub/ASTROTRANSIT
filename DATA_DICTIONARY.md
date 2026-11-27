# DATA_DICTIONARY.md — ASTROTRANSIT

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
| NASA MAST | Kepler long-cadence light-curve FITS | `lightkurve` / MAST API | Flux time series | Expected |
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
| `koi_disposition` | string | — | Final/expert disposition of the KOI | Verified (live); value domain to confirm from snapshot |
| `koi_pdisposition` | string | — | Automated pipeline disposition | Verified (live); value domain to confirm from snapshot |
| `koi_score` | float | — | Catalogue-provided score associated with the disposition | Verified (live); semantics/range to confirm |
| `koi_period` | float | days (expected) | Orbital period of the candidate | Verified (live); unit to confirm |
| `koi_duration` | float | hours (expected) | Transit duration | Verified (live); unit to confirm |
| `koi_depth` | float | ppm (expected) | Transit depth | Verified (live); unit to confirm |
| `koi_time0bk` | float | BKJD days (expected) | Transit epoch | Verified (live); time system to confirm |
| `koi_fpflag_nt` | integer (0/1) | — | False-positive flag: not transit-like | Verified (live); meaning to confirm |
| `koi_fpflag_ss` | integer (0/1) | — | False-positive flag: stellar eclipse | Verified (live); meaning to confirm |
| `koi_fpflag_co` | integer (0/1) | — | False-positive flag: centroid offset | Verified (live); meaning to confirm |
| `koi_fpflag_ec` | integer (0/1) | — | False-positive flag: ephemeris match / contamination | Verified (live); meaning to confirm |

**Label value domain:** the exact set of `koi_disposition` values in the downloaded snapshot MUST
be enumerated (e.g. with a `GROUP BY`) and written here before label mapping is implemented.
`CANDIDATE`, `CONFIRMED` and `FALSE POSITIVE` are expected; any other value is treated as
"not in scope" and counted, not guessed.

---

## 4. FITS light-curve fields

Status applies to field existence, not to values.

| Field | Type | Unit | Description | Status |
|---|---|---|---|---|
| `TIME` | float64 array | days | Observation timestamps | Expected — confirm on first real file |
| `PDCSAP_FLUX` | float64 array | e-/s (expected) | Systematics-corrected flux; primary channel | Expected |
| `PDCSAP_FLUX_ERR` | float64 array | e-/s (expected) | Uncertainty on `PDCSAP_FLUX` | Expected |
| `SAP_FLUX` | float64 array | e-/s (expected) | Uncorrected aperture flux; diagnostics only | Expected |
| `SAP_FLUX_ERR` | float64 array | e-/s (expected) | Uncertainty on `SAP_FLUX` | Expected |
| `QUALITY` | int32 array | bitmask | Quality flags per cadence | Expected |
| `TIMEDEL` | float | days | Cadence interval | Expected — confirm header key |
| `KEPLERID` | int | — | Target identifier in the FITS header | Expected — confirm header key |
| `QUARTER` | int | — | Observing quarter | Expected — may only exist in filename/header |
| `BJDREFI` / `BJDREFF` | int / float | — | Time reference epoch components | Expected — required to interpret `TIME` |
| `TIMEREF` | string | — | Time reference frame | Expected |

**Header policy:** only whitelisted header keys are persisted (see
`TECHNICAL_SPEC.md` §6.2). Unknown keys are not copied into manifests.

**Time system:** `TIME` MUST be interpreted using the file's own reference keywords. Do not
assume that catalogue epochs (`koi_time0bk`) and FITS `TIME` share a reference epoch until this
is confirmed and documented here.

---

## 5. `QUALITY` bitmask table

**Status: NOT YET TRANSCRIBED.** Do not use any bit meaning in code until this table is filled
from the Kepler Archive Manual and reviewed.

| Bit | Value | Name | Meaning | Status |
|---|---|---|---|---|
| 0 | 1 | — | — | Unverified |
| 1 | 2 | — | — | Unverified |
| 2 | 4 | — | — | Unverified |
| 3 | 8 | — | — | Unverified |
| 4 | 16 | — | — | Unverified |
| 5 | 32 | — | — | Unverified |
| 6 | 64 | — | — | Unverified |
| 7 | 128 | — | — | Unverified |
| 8 | 256 | — | — | Unverified |
| 9 | 512 | — | — | Unverified |
| 10 | 1024 | — | — | Unverified |
| 11 | 2048 | — | — | Unverified |
| 12 | 4096 | — | — | Unverified |
| 13 | 8192 | — | — | Unverified |
| 14 | 16384 | — | — | Unverified |
| 15 | 32768 | — | — | Unverified |

**Default policy until transcription:** keep `QUALITY == 0` only. This is conservative and does
not require knowing individual bit meanings.

---

## 6. Label mapping (project-defined)

Approved baseline policy (`TECHNICAL_SPEC.md` §5.3). The field name shown is the proposed
default (D-001); if the field changes, this mapping still applies.

| Catalogue value (`koi_disposition`) | Label | Treatment |
|---|---|---|
| `CANDIDATE` | `1` | Positive class: planetary-candidate-like |
| `FALSE POSITIVE` | `0` | Negative class |
| `CONFIRMED` | — | Excluded from v1 training; retained for secondary analysis |
| `NOT DISPOSITIONED` | — | Excluded |
| Anything else / missing | — | Excluded and counted |

Rules:

- One disposition field per run; recorded in the dataset manifest.
- Class meanings are recorded in `label_map.json`.
- No KOI is relabelled by hand. Corrections require a documented, versioned mapping policy.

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
| `ephemeris_source` | string | `catalogue` \| `request` \| `none` |
| `label` | int \| null | 0/1 for training data; null at inference |
| `split` | string \| null | `train` \| `val` \| `test`; null at inference |

### 7.3 Rejection reasons

| Code | Meaning |
|---|---|
| `nonfinite_time` | Timestamp was NaN or infinite |
| `nonfinite_flux` | Flux value was NaN or infinite |
| `nonpositive_flux` | Flux ≤ 0 |
| `quality` | Rejected by the `QUALITY` policy |
| `coverage` | Window coverage below `coverage_min` |
| `samples` | Fewer than `min_samples` retained |
| `gap` | Internal gap exceeded `gap_max_fraction` |
| `no_ephemeris` | No period/epoch/duration available |
| `short_sequence` | Target light curve shorter than the minimum |
| `unavailable` | File missing or unreadable at source |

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
| 2026-11-27 | Disposition fields differ | Observed `K00752.01` | `koi_disposition=CONFIRMED`, `koi_pdisposition=CANDIDATE` |
| — | FITS columns | Pending first real download | Not yet performed |
| — | `QUALITY` bits | Pending manual transcription | Not yet performed |
| — | Disposition value domain | Pending snapshot `GROUP BY` | Not yet performed |
| — | Time system consistency | Pending comparison of FITS `TIME` and `koi_time0bk` | Not yet performed |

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
