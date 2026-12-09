# Phase 8 / 8.1 — AstroNet View-Adapter Spec Review

Date: 2026-12-09  
Scope: documentation/configuration design only. No adapter code implemented. No existing ASTROTRANSIT preprocessing/BLS code modified. No external CNN/weights modified. No retraining/evaluation. No BLS/preprocessing runs. No data downloads. No official test-data access/modification. No dataset/provenance artifact mutation. No Git operations.

## 1. Original source references and revision

Authoritative repository (inspected): `https://github.com/google-research/exoplanet-ml`

Immutable revision (GitHub API, `master`):
- Commit SHA: `134f3875e1b2b3df6165bdaaac24f9e7cea344a4`
- Commit date (UTC): 2022-05-10T19:16:14Z
- URL: https://github.com/google-research/exoplanet-ml/commit/134f3875e1b2b3df6165bdaaac24f9e7cea344a4

Inspected source files (raw, pinned to commit):
- `exoplanet-ml/astronet/data/preprocess.py`  
  https://raw.githubusercontent.com/google-research/exoplanet-ml/134f3875e1b2b3df6165bdaaac24f9e7cea344a4/exoplanet-ml/astronet/data/preprocess.py
- `exoplanet-ml/light_curve/binning.py`  
  https://raw.githubusercontent.com/google-research/exoplanet-ml/134f3875e1b2b3df6165bdaaac24f9e7cea344a4/exoplanet-ml/light_curve/binning.py
- `exoplanet-ml/light_curve/util.py`  
  https://raw.githubusercontent.com/google-research/exoplanet-ml/134f3875e1b2b3df6165bdaaac24f9e7cea344a4/exoplanet-ml/light_curve/util.py
- `exoplanet-ml/astronet/data/generate_input_records.py` (Phase 8.1)  
  https://raw.githubusercontent.com/google-research/exoplanet-ml/134f3875e1b2b3df6165bdaaac24f9e7cea344a4/exoplanet-ml/astronet/data/generate_input_records.py

## 2. Exact global/local view mathematics

### Global view (verified)
- Function: `preprocess.global_view(time, values, period, num_bins=2001, bin_width_factor=1/2001)`
- `num_bins = 2001`
- `bin_width = period * bin_width_factor = P / 2001`
- `t_min = -period / 2 = -P/2`
- `t_max = period / 2 = +P/2`
- Interval: phase-folded `[-P/2, P/2)`.

### Local view (verified)
- Function: `preprocess.local_view(time, values, period, duration, num_bins=201, bin_width_factor=0.16, num_durations=4)`
- `num_bins = 201`
- `bin_width = duration * bin_width_factor = 0.16 * D`
- `t_min = max(-period / 2, -duration * num_durations) = max(-P/2, -4D)`
- `t_max = min(period / 2, duration * num_durations) = min(P/2, 4D)`
- Interval: `[-min(P/2, 4D), +min(P/2, 4D))`.

### Shared generation (verified)
- `generate_view` calls `bin_and_aggregate(time, values, num_bins, bin_width, t_min, t_max)`.
- Empty bins (`bin_count == 0`) replaced with `np.median(values)` (median of full input values array for that view).
- Normalization (default on): `view -= np.median(view, axis=0); view /= np.abs(np.min(view, axis=0))`.

### Phase folding (verified)
- `util.phase_fold_time`: `half_period = period/2; result = mod(time + (half_period - t0), period) - half_period`.
- Maps `t0` to 0; output in `[-P/2, P/2)`.
- `phase_fold_and_sort_light_curve`: fold then sort by ascending folded time (`np.argsort`).

## 3. Exact sliding-bin semantics

Verified from `binning.bin_and_aggregate`:
- Inputs must be sorted ascending in `x`; `len(x)==len(y)`, `num_bins>=2`, `bin_width>0`, `bin_width < (x_max-x_min)`, `x_min<x_max`.
- `bin_spacing = (x_max - x_min - bin_width) / (num_bins - 1)`.
- For bin `i` (0-based): `bin_min = x_min + i*bin_spacing`, `bin_max = bin_min + bin_width`, interval `[bin_min, bin_max)`.
- Bins are **sliding** and may **overlap** when `bin_width > bin_spacing`. They are **not** non-overlapping histogram bins.
- Aggregation: `aggr_fn(y[j_start:j_end], axis=0)`, default `np.median`.
- Empty bins remain default zero in `result` and `bin_count=0`; `generate_view` then replaces them with median(values).
- No interpolation, no resizing.

## 4. Original TCE field semantics (Phase 8.1 verified)

Verified from `generate_input_records.py` (pinned commit `134f3875e1b2b3df6165bdaaac24f9e7cea344a4`):
- `tce_period`: days.
- `tce_time0bk`: BKJD, BJD minus 2,454,833.0 days.
- `tce_duration`: hours in input CSV.
- Conversion in code: `tce_table["tce_duration"] /= 24` before processing.
- `generate_example_for_tce` passes `tce_period`/`tce_duration`/`tce_time0bk` directly to view generation after conversion; view generation therefore receives duration in days.

This verifies units/field semantics and conversion only. It does **not** prove BLS-estimated ephemeris accuracy is equivalent to catalogue TCE ephemerides.

## 5. Original versus ASTROTRANSIT preprocessing comparison

| Aspect | Original AstroNet (inspected) | ASTROTRANSIT (inspected) |
|---|---|---|
| Detrending/flattening | Piecewise spline fit; `flux /= spline` (`process_light_curve`) | Segment-wise rolling median detrend (window 121 cadences), conservative/transit-preserving (`preprocessing/detrending.py`) |
| Normalization | Divide by spline; then per-view median-subtract/abs-min scaling | Segment-wise median divide minus one (`normalization.py`) + detrend; adapter would still apply original per-view scaling as part of view generation |
| Segmentation | Split on gaps > 0.75 days (`util.split`) | Split on gap > 0.75 days OR quarter boundary; undersized segments removed (`segmentation.py`) |
| Gap handling | Gaps split; no bin interpolation in view generation | No interpolation across gaps (`max_interpolation_gap_days=0.0`); gaps preserved |
| Quarter boundaries | Not explicit in inspected files | Explicit quarter boundary split/provenance |
| Ephemeris source for folding | TCE `tce_period/tce_duration/tce_time0bk` | BLS-derived `period_days/epoch_bkjd/duration_hours` only (independent discovery) |

Conclusion: view algorithm can be matched; preprocessing/domain is not identical.

## 6. BLS-only input contract

Allowed inputs (verified/proposed): `PreprocessingResult.combined_time_bkjd`, `PreprocessingResult.combined_flux` (validated preprocessed, gap-preserving, no-interpolation, time-ordered), BLS `period_days`, `epoch_bkjd`, `duration_hours` (converted to days explicitly), candidate/KEPID identity, source/preprocessing/BLS provenance hashes, segment/quarter provenance metadata.

Forbidden inputs: KOI ephemerides (`koi_period/koi_time0bk/koi_duration`), KOI dispositions/labels, D-011 match outcomes/alias metadata, D-014 eligibility metadata, catalogue-derived candidate parameters, CNN predictions feeding back into BLS.

Mapping (verified): `P = BLS period_days`; `t0 = BLS epoch_bkjd` (BKJD); `D = BLS duration_hours / 24.0` (days).

## 7. Verified ASTROTRANSIT flux-field finding

Verified from actual code (`src/astrotransit/preprocessing/models.py`, `pipeline.py`, `search/bls.py`, `dataset/extraction.py`):

- **Exact field name:** `combined_flux` (paired with `combined_time_bkjd`).
- **Units/normalization semantics:** dimensionless detrended normalized flux. Pipeline computes segment-wise median-divide-minus-one normalization, then segment-wise rolling-median detrending (`detrended = normalized - baseline`), keeps valid observations only, sorts by ascending BKJD.
- **Length matching:** `combined_time_bkjd`, `combined_flux`, `combined_flux_err`, `combined_segment_id`, `combined_quality`, `combined_quarter`, `combined_cadenceno` are built from the same validity mask and same sort order; matching lengths by construction.
- **Quarter/segment provenance:** retained in combined per-point arrays (`combined_segment_id`, `combined_quarter`, `combined_quality`, `combined_cadenceno`) and in full `PreprocessingResult` segment metadata/per-cadence arrays.
- **Why correct:** it is the exact validated preprocessed observation field already used by BLS discovery and dataset extraction; no other combined flux field is used downstream.
- **Unresolved domain-shift concern:** `combined_flux` is not AstroNet spline-flattened flux (`flux/spline`); this is a known domain shift and must be evaluated later. No preprocessing change made.

## 8. Leakage prevention rules

- Use only BLS-derived ephemerides for folding/centering/windowing.
- Do not pass KOI/D-011/D-014/label fields into adapter inputs or model tensors.
- Do not alter BLS discovery based on adapter/CNN outputs.
- Preserve KEPID-grouped evaluation rules downstream; no same-KEPID train/val/test leakage.
- Keep external AstroNet benchmark metrics separate from ASTROTRANSIT performance.
- Do not use official AstroNet test data for tuning.
- Record provenance linking prediction-ready tensors to source FITS SHA(s), preprocessing config/hash, BLS candidate/config/hash, and adapter config hash.

## 9. Numerical failure behavior

Hard failures (no tensor; structured failure record preserved): missing/invalid identity/KEPID; missing/non-finite/non-positive period or duration; missing/non-finite epoch; `duration_days >= period_days`; time/flux missing/length mismatch/<2; non-finite selected input time/flux; `bin_and_aggregate` precondition failure; zero/non-finite normalization denominator; non-finite output; output shape/dtype mismatch; checksum/provenance mismatch.

Coverage/min-observation thresholds beyond mathematical preconditions are **UNVALIDATED**: compute and record diagnostics only; do not apply arbitrary numeric accept/reject cutoffs until separately approved.

## 10. Decision table

| Item | Status | Decision / note |
|---|---|---|
| Original source commit pinned | Verified/resolved | `google-research/exoplanet-ml` commit `134f3875e1b2b3df6165bdaaac24f9e7cea344a4` (2022-05-10T19:16:14Z). |
| `tce_period` units | Verified/resolved | Days (`generate_input_records.py` docstring). |
| `tce_time0bk` convention | Verified/resolved | BKJD = BJD - 2,454,833.0 days. |
| `tce_duration` units + conversion | Verified/resolved | Hours in input CSV; converted by `tce_duration /= 24` before view generation. |
| ASTROTRANSIT mapping | Verified/resolved | `P=period_days`, `t0=epoch_bkjd`, `D=duration_hours/24.0`. Unit mapping verified; BLS-vs-TCE ephemeris accuracy not equivalent. |
| Adapter flux field | Verified/resolved | `PreprocessingResult.combined_flux` with `combined_time_bkjd` (validated, detrended normalized, valid-only, time-sorted, no interpolation; used by BLS/extraction). |
| Sort order | Resolved implementation choice | Stable ascending sort of folded observations; deterministic choice, not a claim about original behavior. Preserve provenance/identity mapping where supported. |
| Zero/non-finite normalization denominator | Resolved | Hard failure; emit no tensor; preserve structured failure record with candidate identity and reason. |
| Mathematical preconditions / non-finite values | Resolved | Hard failures. |
| `min_finite_observations` numeric threshold | Deferred UNVALIDATED | No invented cutoff; record diagnostics only until separately approved. |
| Global/local non-empty bin fraction thresholds | Deferred UNVALIDATED | Record-only until separately approved. |
| Local transit coverage threshold | Deferred UNVALIDATED | Record-only until separately approved. |
| Domain shift (preprocessing/ephemeris/population) | Known unresolved risk | Must be evaluated later; no preprocessing change; no performance claim. |
| Adapter implementation | Blocked/not done | Documentation/config only in this phase. |

## 11. Remaining blocker / implementation-readiness verdict

**Conditionally ready for controlled implementation (spec lock achieved for verified semantics); not ready for scientific claims.**

Remaining blocker before scientific use (not before coding the adapter under controls): domain-shift evaluation on ASTROTRANSIT BLS candidates with KEPID-grouped protocol and adequate labeled data. Also, any numeric coverage/min-observation acceptance cutoffs remain UNVALIDATED and must not be invented.

## Deliverables updated

- `D:\ASTROTRANSIT\docs\decisions\ASTRONET_VIEW_ADAPTER_SPEC_V1.md`
- `D:\ASTROTRANSIT\config\astronet_view_adapter.yaml`
- `D:\ASTROTRANSIT\reports\phase8_adapter_spec_review.md`
