# ASTRONET View Adapter Spec v1 (Proposed)

Status: **PROPOSED / NOT IMPLEMENTED / NOT SCIENTIFICALLY VALIDATED**  
Date: 2026-12-09 (Phase 8; Phase 8.1 decision lock update 2026-12-09)  
Phase: 8 / 8.1 (documentation/configuration design only)  
Project: `D:\ASTROTRANSIT`  
External CNN: `D:\ASTROTRANSIT\external\astronet_tf2`

## 1. Purpose

Define a versioned, scientifically explicit specification for generating the original AstroNet CNN `global_view` and `local_view` inputs from ASTROTRANSIT's **independently BLS-discovered** candidates.

This spec is for a future adapter implementation only. It does **not** implement code, does **not** modify preprocessing/BLS/CNN, does **not** authorize training/evaluation, and does **not** claim domain equivalence.

## 2. Authoritative source reference (inspected)

Repository (archived Google Research): `https://github.com/google-research/exoplanet-ml`

Immutable revision identifier (GitHub API, `master`):
- Commit SHA: `134f3875e1b2b3df6165bdaaac24f9e7cea344a4`
- Commit date: 2022-05-10T19:16:14Z
- Commit URL: `https://github.com/google-research/exoplanet-ml/commit/134f3875e1b2b3df6165bdaaac24f9e7cea344a4`

Inspected raw source files (exact, pinned to commit):
- `exoplanet-ml/astronet/data/preprocess.py`  
  `https://raw.githubusercontent.com/google-research/exoplanet-ml/134f3875e1b2b3df6165bdaaac24f9e7cea344a4/exoplanet-ml/astronet/data/preprocess.py`
- `exoplanet-ml/light_curve/binning.py`  
  `https://raw.githubusercontent.com/google-research/exoplanet-ml/134f3875e1b2b3df6165bdaaac24f9e7cea344a4/exoplanet-ml/light_curve/binning.py`
- `exoplanet-ml/light_curve/util.py`  
  `https://raw.githubusercontent.com/google-research/exoplanet-ml/134f3875e1b2b3df6165bdaaac24f9e7cea344a4/exoplanet-ml/light_curve/util.py`
- `exoplanet-ml/astronet/data/generate_input_records.py` (Phase 8.1 verification)  
  `https://raw.githubusercontent.com/google-research/exoplanet-ml/134f3875e1b2b3df6165bdaaac24f9e7cea344a4/exoplanet-ml/astronet/data/generate_input_records.py`

Notes:
- Semantics are traced to inspected source files above, not README prose.
- The Phase 8.1 inspection verifies TCE field units/mappings and the generator's duration conversion; it does **not** prove equivalence between BLS-estimated ephemerides and catalogue TCE ephemeris accuracy.

## 3. Scope and non-goals

### In scope (spec only)
- Exact original AstroNet global/local view-generation mathematics and binning semantics.
- Verified original TCE field semantics relevant to adapter parameter mapping.
- BLS-only adapter input contract for ASTROTRANSIT.
- Fail-closed numerical/identity/provenance rules.
- Deterministic implementation choices (where justified).
- Config schema for a future implementation.

### Out of scope
- No Python adapter implementation.
- No changes to existing ASTROTRANSIT preprocessing/BLS/matching/dataset code.
- No changes to external CNN code/weights.
- No retraining/evaluation, no BLS/preprocessing runs, no data downloads, no test-data access.
- No dataset/provenance artifact mutation.

## 4. Original AstroNet semantics (verified from source)

### 4.1 Phase folding (`util.phase_fold_time`)

Source: `light_curve/util.py::phase_fold_time(time, period, t0)`

Formula (as implemented):
```text
half_period = period / 2
result = mod(time + (half_period - t0), period)
result -= half_period
```

Properties (from code):
- Maps `t0` to phase 0.
- Returns values in `[-period/2, period/2)` for positive period.
- No NaN/invalid-period guard in the original function (caller responsibility).

### 4.2 Fold + sort (`preprocess.phase_fold_and_sort_light_curve`)

Source: `astronet/data/preprocess.py::phase_fold_and_sort_light_curve`

Behavior:
1. `time = util.phase_fold_time(time, period, t0)`
2. `sorted_i = np.argsort(time)` (ascending)
3. Return `time[sorted_i], values[sorted_i]`

Determinism note (Phase 8.1 decision): original uses `np.argsort` default (not guaranteed stable). The adapter spec **requires stable ascending sort** as a deterministic ASTROTRANSIT implementation choice; this is not a claim about original runtime behavior. Original observation identity/provenance must be preserved through sorting where supported.

### 4.3 Sliding-bin aggregation (`binning.bin_and_aggregate`)

Source: `light_curve/binning.py::bin_and_aggregate`

Validation (original code): `num_bins >= 2`; `len(x) >= 2`; `len(x) == len(y)`; `x_min < x_max`; `x_min <= x[-1]`; `bin_width > 0`; `bin_width < x_max - x_min`; `x` must be sorted ascending.

Exact sliding-bin math:
```text
bin_spacing = (x_max - x_min - bin_width) / (num_bins - 1)
bin_min_i = x_min + i * bin_spacing
bin_max_i = bin_min_i + bin_width
interval_i = [bin_min_i, bin_max_i)   # left inclusive, right exclusive
```

Behavior:
- Linear scan advances `j_start`/`j_end` for each bin.
- If `j_end > j_start`: `result[i] = aggr_fn(y[j_start:j_end], axis=0)` (default `np.median`), `bin_count[i]=j_end-j_start`.
- Else result remains default zero and bin_count 0.
- Bins are sliding and may overlap when `bin_width > bin_spacing`. **Not** histogram bins, not non-overlapping bins, not interpolation/resampling.

### 4.4 View generation (`preprocess.generate_view`)

Source: `astronet/data/preprocess.py::generate_view`

1. `view, bin_counts = binning.bin_and_aggregate(time, values, num_bins, bin_width, t_min, t_max)`
2. Empty-bin fallback: `view = np.where(bin_counts > 0, view, np.median(values))` (median of the **full input `values` array** passed to this view).
3. Normalize (default): `view -= np.median(view, axis=0); view /= np.abs(np.min(view, axis=0))`.

### 4.5 Global view (`preprocess.global_view`)

- `num_bins = 2001`
- `bin_width = period * (1/2001) = P/2001`
- `t_min = -P/2`, `t_max = P/2`
- Phase-folded interval `[-P/2, P/2)`.

### 4.6 Local view (`preprocess.local_view`)

- `num_bins = 201`
- `bin_width = duration * 0.16 = 0.16*D`
- `num_durations = 4`
- `t_min = max(-P/2, -4D)`, `t_max = min(P/2, 4D)`
- Interval `[-min(P/2,4D), +min(P/2,4D))`.

### 4.7 Original TCE field semantics (Phase 8.1 verified)

Source: `astronet/data/generate_input_records.py` (same immutable commit)

Verified mappings (from docstring/code):
- `tce_period`: orbital period of detected event, in **days**.
- `tce_time0bk`: center of first detected transit in **Barycentric Julian Day (BJD) minus 2,454,833.0 days** (BKJD).
- `tce_duration`: duration of detected transit, in **hours** in input CSV.
- Generator conversion (code): `tce_table["tce_duration"] /= 24  # Convert hours to days.` before processing.
- `_process_tce` passes processed `tce` to `preprocess.generate_example_for_tce`, which reads `period=tce["tce_period"]`, `duration=tce["tce_duration"]`, `t0=tce["tce_time0bk"]` and passes them directly to view generation. Therefore view generation receives duration in **days**.

This verifies original field units/semantics and the duration conversion. It does **not** verify equivalence between BLS-estimated ephemerides and catalogue TCE ephemerides.

## 5. ASTROTRANSIT adapter input contract (BLS-only, proposed)

### 5.1 Allowed inputs (only)

- Validated preprocessed observations for the target/candidate: `time_bkjd` and preprocessed flux field (see §5.3), with matching lengths; finite/quality status; segment/quarter provenance.
- BLS-derived candidate parameters only: `period_days` (P), `epoch_bkjd` (t0), `duration_hours` (source) and derived `duration_days` (D).
- Candidate/target identity: `candidate_id`, `kepid`.
- Existing provenance/checksums: source FITS SHA-256(s), preprocessing config hash/version, BLS config hash/version, candidate signature.
- Existing quality/segment/quarter provenance for audit metadata (not CNN features).

### 5.2 Forbidden inputs (must never be used)

- KOI period/epoch/duration (`koi_period`, `koi_time0bk`, `koi_duration`).
- KOI disposition/labels (`koi_disposition`, `koi_pdisposition`, `av_training_set`, labels).
- D-011 matching outcomes, match scores, alias metadata.
- D-014 eligibility metadata.
- Catalogue-derived candidate parameters.
- Any field that would guide/modify BLS discovery.
- CNN predictions to modify BLS discovery.

### 5.3 Verified ASTROTRANSIT flux/time field (Phase 8.1)

Verified from actual code (`src/astrotransit/preprocessing/models.py`, `src/astrotransit/preprocessing/pipeline.py`, usage in `src/astrotransit/search/bls.py` and `src/astrotransit/dataset/extraction.py`):

- **Exact adapter flux field:** `PreprocessingResult.combined_flux` (`np.ndarray`).
- **Paired time field:** `PreprocessingResult.combined_time_bkjd` (`np.ndarray`).
- **Paired error field (audit/optional, not a CNN view input):** `PreprocessingResult.combined_flux_err`.
- **Provenance fields retained alongside:** `combined_segment_id`, `combined_quality`, `combined_quarter`, `combined_cadenceno`.

Semantics (verified):
- `combined_flux` contains only observations where the preprocessing validity mask is true (`is_valid`), ordered by ascending time (`np.argsort` with `kind="mergesort"` in pipeline).
- Values are **detrended normalized flux**: segment-wise median normalization (`(flux/median)-1.0`, per segment, valid points only) followed by segment-wise rolling-median detrending (`detrended = normalized_flux - rolling_median_baseline`, within segment only). Units are dimensionless relative flux deviation.
- `combined_flux_err` is raw flux error scaled by segment raw-flux median (`raw_flux_err / abs(segment_median)`) for valid normalized points.
- `combined_time_bkjd` is BKJD (`BJD - 2454833.0`), filtered to valid observations and sorted ascending.
- **Length matching:** all `combined_*` arrays are sliced from the same `valid` mask and same sort order; they have matching lengths by construction (pipeline builds them together).
- **Quarter/segment provenance:** per-point `combined_segment_id`, `combined_quarter`, `combined_quality`, and `combined_cadenceno` are retained; full per-cadence arrays and segment metadata are also retained in `PreprocessingResult`.
- **Why this is the correct adapter input:** this is the exact validated, preprocessed, gap-preserving, no-interpolation, time-ordered observation set already consumed by ASTROTRANSIT BLS (`search/bls.py`) and dataset extraction (`dataset/extraction.py`). Using a different field would diverge from the pipeline's actual discovery/extraction contract.

Unresolved domain-shift concern (not a field-selection ambiguity):
- `combined_flux` is not equivalent to original AstroNet spline-flattened flux (`flux /= spline` after piecewise spline). This is an expected preprocessing domain shift; the adapter must record it and must not alter ASTROTRANSIT preprocessing to imitate AstroNet.

### 5.4 BLS-to-AstroNet parameter mapping (Phase 8.1 verified)

| AstroNet argument | ASTROTRANSIT source | Unit/convention | Verified |
|---|---|---|---|
| `time` | `PreprocessingResult.combined_time_bkjd` | BKJD days | Code-verified |
| `values` | `PreprocessingResult.combined_flux` | dimensionless detrended normalized flux | Code-verified; domain-shifted vs AstroNet |
| `period` (P) | `BLSCandidate.period_days` | days | Original `tce_period` is days; BLS period is days |
| `t0` | `BLSCandidate.epoch_bkjd` | BKJD days | Original `tce_time0bk` is BKJD; BLS epoch is BKJD (same axis) |
| `duration` (D) | `BLSCandidate.duration_hours / 24.0` | days | Original `tce_duration` is hours in CSV and divided by 24 before view generation; BLS duration is hours |

No KOI ephemerides may be substituted, even when missing.

## 6. Required adapter behavior (proposed)

### 6.1 Pre-conditions / fail-closed validation

The adapter must fail closed (no tensor emitted) when any required condition fails:

- Missing/invalid `kepid` or `candidate_id`.
- Missing/invalid source/provenance identifiers where required by config.
- `period_days` missing/non-finite/<= 0.
- `epoch_bkjd` missing/non-finite.
- `duration_hours` missing/non-finite/<= 0.
- `duration_days >= period_days`.
- Time/flux arrays missing, length mismatch, or length < 2 (binning precondition).
- Time values non-finite in selected input (fail closed).
- Flux values non-finite in selected input (fail closed).
- Epoch/time convention mismatch or unknown (must be BKJD-consistent).
- Post-fold/sort arrays violate `bin_and_aggregate` preconditions.
- Generated view contains non-finite values.
- Normalization denominator `abs(min(view_centered, axis=0))` is zero or non-finite (**hard failure**).
- Output shape/dtype mismatch (`global` 2001, `local` 201, float32).
- Checksum/provenance validation fails (when enabled).

Candidates that cannot be adapted must be preserved as structured exclusion/failure records with explicit reasons. No silent drops.

### 6.2 View construction (must match original semantics)

For each valid candidate:
1. Select validated preprocessed observations (`combined_time_bkjd`, `combined_flux`) with matching lengths; no interpolation.
2. Convert BLS duration to days: `D_days = duration_hours / 24.0`.
3. Phase fold with original formula: `folded_time = phase_fold_time(time_bkjd, P_days, epoch_bkjd)`.
4. Sort by ascending folded time using a **stable sort** (deterministic implementation choice; record in provenance). Preserve observation identity/provenance mapping where supported.
5. Build global view: `num_bins=2001`, `bin_width=P_days/2001`, `t_min=-P_days/2`, `t_max=P_days/2`.
6. Build local view: `num_bins=201`, `bin_width=0.16*D_days`, `t_min=max(-P_days/2,-4*D_days)`, `t_max=min(P_days/2,4*D_days)`.
7. Run original `bin_and_aggregate` sliding-bin semantics (median, `[bin_min,bin_max)`).
8. Empty-bin fallback: bins with count==0 get `median(full folded/sorted values array for that view)`.
9. Normalize each view independently: subtract view median; divide by `abs(min(centered_view))`. Zero/non-finite denominator => hard failure.
10. Emit float32 tensors shaped `(2001,1)` and `(201,1)` plus provenance metadata.

### 6.3 Empty-bin / coverage / minimum-observation policy (Phase 8.1 decision)

- Empty bins are identified by `bin_count == 0` from `bin_and_aggregate`.
- Fallback value is `median(values)` of the full phase-folded values array for that view (original behavior).
- Adapter must compute and record per-view diagnostics: total bins, empty bins, empty fraction, non-empty fraction, min/max bin count, number of finite input points used, local in-window coverage stats as definable.
- **No arbitrary numerical thresholds are invented.** `min_finite_observations` (beyond mathematical preconditions), global/local nonempty-bin fractions, and local transit coverage remain **UNVALIDATED** until separately approved.
- Until separately approved, diagnostics are **recorded only**; they must not be used as arbitrary numeric accept/reject cutoffs.
- Mathematical precondition failures and non-finite values remain **hard failures** regardless of threshold-approval status.

### 6.4 Determinism and provenance

The adapter must be deterministic for identical inputs + config:
- Record `adapter_spec_version`, config hash, source revision SHA.
- Record candidate identity and BLS ephemeris used.
- Record input checksums/hashes (source FITS SHA(s), selected observation array hash as defined).
- Record output tensor hashes and shapes/dtypes.
- Record per-view coverage and normalization scalars (median before centering, min after centering, denominator).
- Record sort policy and any deterministic implementation choices.
- Record exclusion/failure reason codes.

## 7. Original AstroNet vs ASTROTRANSIT preprocessing (critical distinction)

| Aspect | Original AstroNet (inspected reference) | ASTROTRANSIT (current) | Adapter implication |
|---|---|---|---|
| Low-frequency variability removal | Piecewise spline fit (`kepler_spline.fit_kepler_spline`) then `flux /= spline` | Segment-wise rolling median detrend (window 121 cadences), then detrended normalized flux | Different signal conditioning; same view math does not imply same domain. |
| Segmentation | `util.split(..., gap_width=0.75)` then concatenate after spline | Split on gap > 0.75 days OR quarter boundary; process segments independently; no cross-segment smoothing/fill | Both gap-aware; ASTROTRANSIT also hard-splits on quarter boundaries and keeps segment provenance. |
| Normalization | Divide by spline; later per-view median-subtract / abs-min divide | Segment-wise median divide minus one during preprocessing; adapter then applies AstroNet per-view median-subtract/abs-min scaling to the selected view | Different upstream normalization; per-view scaling is part of original view generation. |
| Gaps/interpolation | No interpolation in viewed binning; spline NaNs removed | No long-gap interpolation (`max_interpolation_gap_days=0.0`); NaNs/missing preserved as gaps | Compatible principle (no fabricated gap values). |
| Quarter/segment boundaries | Split by gaps; quarter handling not explicit in inspected files | Explicit quarter boundary segmentation and provenance | ASTROTRANSIT is stricter/more explicit. |
| Input to view builder | Spline-flattened flux, phase-folded by TCE period/epoch | `combined_flux` (detrended normalized), phase-folded by BLS period/epoch | Same algorithmic shape, different upstream distribution. |

**Required statement:** matching the AstroNet view-generation algorithm does **not** guarantee matching the original model's training-domain distribution. This is a domain-shift limitation requiring later evaluation.

## 8. Domain-shift limitations (must be reported)

- Upstream preprocessing differs (spline flattening/division vs rolling-median detrend + median normalization).
- Candidate source differs (independent BLS candidates vs original TCEs).
- Ephemeris source differs (BLS period/epoch/duration vs TCE ephemerides); BLS errors can smear/shift transits.
- Label/population differs (D-001/D-011/D-014-filtered `koi_pdisposition` workflow vs AstroNet `av_training_set` PC/AFP/NTP TFRecords).
- Coverage/missingness patterns may differ.
- The external CNN was benchmarked on official AstroNet test TFRecords (Phase 6) only; that is not ASTROTRANSIT performance evidence.

## 9. Proposed configuration schema (v1)

See `config/astronet_view_adapter.yaml` (proposed, not active). The schema distinguishes:
- **Original AstroNet constants** (fixed by reference implementation).
- **ASTROTRANSIT-specific controls** (provenance, safety thresholds, fail-closed behavior) marked UNVALIDATED where not scientifically approved.

## 10. Unvalidated parameters / unresolved assumptions requiring approval

1. **Minimum finite observations for adapter input** (beyond mathematical preconditions): UNVALIDATED.
2. **Minimum global/local view non-empty-bin fractions / max empty-bin fractions**: UNVALIDATED. Original code has no explicit threshold; it falls back to median(values) for empty bins.
3. **Minimum local transit coverage**: UNVALIDATED.
4. **Sort stability (`stable`) vs original `np.argsort` default**: deterministic implementation choice recorded; not a claim about original behavior.
5. **Domain-shift acceptance for `combined_flux` input**: field is verified correct for ASTROTRANSIT pipeline; equivalence to AstroNet spline-flattened input is not claimed.

Resolved in Phase 8.1:
- Original TCE field units/mapping and duration-hours-to-days conversion (verified from `generate_input_records.py` at pinned commit).
- Adapter flux/time field (`combined_flux` / `combined_time_bkjd`) verified from ASTROTRANSIT code.
- Zero/non-finite normalization denominator = hard failure.
- Coverage/min-observation thresholds are record-only until separately approved; no arbitrary numeric cutoffs.

## 11. Implementation-readiness verdict

**Verdict: CONDITIONALLY READY FOR CONTROLLED IMPLEMENTATION — NOT READY FOR SCIENTIFIC CLAIMS.**

Ready/verified:
- Global/local view math, binning, empty-bin fallback, and normalization are fully specified from inspected source.
- Original TCE field units and duration conversion are verified.
- ASTROTRANSIT adapter input field (`combined_flux` / `combined_time_bkjd`) is verified.
- BLS-only input contract and leakage prohibitions are clear.
- Fail-closed posture is defined.
- Deterministic choices are recorded.

Blocked/unresolved before implementation use:
- Approve UNVALIDATED coverage/min-observation thresholds (or explicitly accept record-only policy in an approved run manifest).
- Domain-shift evaluation plan required before any scientific claim.
- No adapter code implemented by this phase.

No adapter code is implemented by this phase.
