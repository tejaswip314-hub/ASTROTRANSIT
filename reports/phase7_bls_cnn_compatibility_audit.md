# Phase 7 — BLS-to-CNN Compatibility and Adapter Design Audit

Date: 2026-12-09  
Scope: read-only inspection of `D:\ASTROTRANSIT` (ASTROTRANSIT pipeline + `external/astronet_tf2`). No code/config/data/model/report/manifest/provenance files modified. No training, no CNN evaluation, no test-data access, no downloads, no new BLS/preprocessing run, no Git operations.

## Evidence boundary

- **Verified facts** are traced to inspected code/config/artifacts in this workspace.
- **Proposed design** is implementation guidance only (not implemented).
- **Unresolved assumptions** are items that cannot be verified from workspace evidence alone.
- This audit does **not** claim ASTROTRANSIT performance, label equivalence, or adapter correctness.

Inspected code (primary): `src/astrotransit/data/fits_reader.py`, `preprocessing/{models,pipeline,normalization,detrending,segmentation,quality,combined}.py`, `search/{models,config,bls}.py`, `matching/{models,config,matcher}.py`, `data/label_mapping.py`, `dataset/{models,config,folding,extraction,eligibility,builder,storage}.py`, `models/{cnn,dataset_loader}.py`; configs `config/{preprocessing,search,matching,dataset,model}.yaml`; external `external/astronet_tf2/src/astronet_tf2/{data/tfrecord_loader.py,models/two_branch_cnn.py,training/{runner,metrics}.py,config.py}` and `external/astronet_tf2/config/{dataset,model,training,label_mapping,evaluation}.yaml`; external reports `reports/phase4_evaluation_readiness_audit.md`, `reports/phase5_kepid_independent_training_report.md`, Phase 6 reports/artifacts; local dataset audit `data/processed/pilot/pilot_30_official_v2_d014_20261207T043413Z/{audit_report.json,split_manifest.json}`.

---

## 1) Actual ASTROTRANSIT data-flow findings (verified)

### 1.1 FITS reading and identity validation
- `data/fits_reader.py` reads Kepler light-curve FITS via Astropy. `read_lightcurve(..., expected_kepid=None)` validates KEPID before use when `expected_kepid` is provided (`FitsTargetIdentityError` on missing/mismatch). It extracts header KEPID/QUARTER, time column (`TIME`), PDCSAP flux/err, quality, cadence number; computes `time_bkjd = time_raw + bkjd_offset` (default offset 2454833.0, BKJD convention). File SHA-256 is computed (`sha256_file`).
- `preprocessing/pipeline.py` also enforces identity validation (`target_identity_validation` record; `expected_kepid` match required when supplied) and records source SHA-256.

### 1.2 Preprocessing / detrending / segmentation / combination
- Config (`config/preprocessing.yaml`, `PreprocessingConfig`): `flux_column=PDCSAP_FLUX`, `flux_err_column=PDCSAP_FLUX_ERR`, quality policy `zero` (keeps `quality==0`), `segment_gap_days=0.75`, `min_segment_samples=32`, `normalization_method=median_divide_minus_one`, `detrend_method=rolling_median`, window 121 cadences (min 31), edge mode `nearest` (within-segment only), `max_interpolation_gap_days=0.0` (no interpolation), `random_seed=42`.
- Pipeline (`preprocess_lightcurve`): preserves original arrays (`time_bkjd`, raw flux/err, quality, quarter, cadenceno). Builds per-cadence masks/reasons: non-finite time/flux excluded, quality filtered, segments identified, segment-wise normalization, segment-wise detrending; final valid mask requires finite detrended value and assigned segment. No KOI ephemerides used.
- Segmentation (`segmentation.identify_segments`): splits on time gap > `segment_gap_days` OR quarter change (always boundary). Undersized segments (< `min_segment_samples`) removed; IDs renumbered contiguously. -1 = unassigned/excluded.
- Normalization (`normalization.normalize_segments`): per segment, median of valid finite flux only; output `(flux/median)-1.0`; invalid/undefined -> NaN. No cross-segment normalization.
- Detrending (`detrending.detrend_segments`): per segment rolling median (`window=121`, centered, min periods 31), edge fill within segment only (`bfill/ffill` nearest); output `seg_x - baseline`; no cross-segment fill, no transit masking.
- Flux error scaling: `norm_flux_err = raw_flux_err / abs(segment_median)` for valid normalized points (keeps units consistent).
- Combination (`PreprocessingResult` combined_*): valid observations only, sorted by time (`mergesort`), **no interpolation**. Carries `combined_time_bkjd`, `combined_flux` (detrended normalized), `combined_flux_err` (median-scaled), segment/quality/quarter/cadenceno. Gaps remain gaps.
- Provenance: per-segment metadata, rejection reasons, medians, detrend reports, source SHA-256, identity validation, config snapshot.

### 1.3 BLS search configuration and output
- Config (`config/search.yaml`, `BLSSearchConfig`): `period_min_days=0.5`, `period_max_days=300.0`, `duration_min_hours=1.0`, `duration_max_hours=11.0` (user-authorized experimental setting; not validated optimum), `n_durations=15`, `min_n_transits=2`, `frequency_factor=5.0`, `max_periods=200000`, `top_n_peaks=5`, `power_threshold=null`, `snr_threshold=null`, `objective=likelihood`, `min_observations=100`, `min_baseline_fraction=2.0`.
- BLS (`search/bls.py`): uses `astropy.timeseries.BoxLeastSquares(t, y, dy)` on finite valid observations only. No KOI catalogue ephemerides/labels used. Effective max period capped by baseline/min_n_transits. Duration grid is linear in hours converted to days. `autoperiod` + `power`.
- Candidate fields (`BLSCandidate`): `candidate_id`, `target_id` (KEPID), `period_days` (float), `epoch_bkjd` (float; BLS `transit_time` in same time units as input = BKJD), `duration_hours` (float), `power`, `depth`, `snr` (astropy depth_snr mapped), `astropy_depth_snr`, `transit_snr` (diagnostic median-depth/OOT-std metric), `n_transits_observed`, `n_points_in_transit`, `v_shape_metric` (diagnostic only), `statistics`, `quality_flags`, `ambiguity_flags`, `provenance` (method/config/source SHA/alias notes/discovery mode).
- Result (`BLSSearchResult`): carries source SHA, preprocessing provenance, baseline, n_obs, periods/durations evaluated, candidates, periodogram arrays, warnings/limitations.

### 1.4 Candidate extraction and phase folding (ASTROTRANSIT CNN dataset path)
- Config (`config/dataset.yaml`, `DatasetConfig`): representation `flux_only` (or `flux_plus_coverage`), `n_bins=256` supported {128,256,512}, `phase_window_k_duration=3.0`, `min_half_phase=0.05`, `max_half_phase=0.25`, `bin_aggregation=median`, `empty_bin_fill=nan` (preserve missingness), coverage `fraction`; min obs/transits/in-transit points/occupied bins/empty-bin fraction constraints; D-011/DS-001 label-eligibility constraints; KEPID-grouped stratified split (70/15/15), `exclude_mixed_label_kepids=true`.
- Folding (`dataset/folding.py`): `compute_phase` gives transit-centered phase in `[-0.5,0.5)` using BLS period/epoch only: `((time-epoch+0.5*period)%period)/period - 0.5`. `half_width_phase = clamp(k_duration * duration_hours/24 / period_days, min_half_phase, max_half_phase)`. Bins over `[-half_width,+half_width]` into `n_bins` fixed bins; median (or mean) aggregation; empty bins remain NaN/count 0; coverage mask/value computed. No interpolation across gaps/quarters.
- Extraction (`dataset/extraction.py`): uses **BLS-derived period/epoch/duration only** (no KOI ephemerides). Rejects missing KEPID / non-finite/invalid BLS params / insufficient observations. Builds tensor with explicit empty-bin fill to 0.0 **only in tensor** where coverage is 0, preserving missingness via coverage mask/channel (`empty_bin_fill_strategy = nan_in_raw_flux_zero_in_tensor_with_coverage_mask`). Tensor shape `(n_bins, 1)` or `(n_bins, 2)`.
- Sample metadata/provenance includes BLS ephemeris, counts, window/coverage, source FITS path/SHA, quarter header, discovery mode.

### 1.5 D-011 matching (post-discovery only)
- `matching/matcher.py`: compares BLS candidates to KOI rows **after discovery**. Never guides BLS, never a CNN feature, never confirmation. Requires KOI columns including `kepid,kepoi_name,koi_disposition,koi_pdisposition,koi_period,koi_time0bk,koi_duration`.
- Evidence: period relation (P/2P/P/2 aliases), period frac diff, epoch comparison gated by `epoch_unit_verified` and reference (`BKJD = BJD-2454833.0; KOI koi_time0bk`); epoch phase-wrapped on KOI physical period. Duration comparison. Heuristic score (unvalidated). Outcomes: matched/ambiguous/unmatched with reasons.
- Config (`config/matching.yaml`): enabled, epoch verified true for declared convention, tolerances marked unvalidated, aliases [1,2,0.5].

### 1.6 D-001 label mapping and D-014 eligibility
- D-001 (`data/label_mapping.py`): source `koi_pdisposition` only. `CANDIDATE -> 1 (candidate_like)`, `FALSE POSITIVE -> 0 (false_positive_like)`, `NOT DISPOSITIONED -> excluded`, unknown/missing fail closed. `koi_disposition` must not determine labels. Mandatory non-feature columns include disposition/score/ephemeris/IDs/labels.
- D-014 (`dataset/eligibility.py`): only `d011_outcome==matched` with complete evidence/no contradictions eligible; `period_relation == "2P"` (authoritative D-011 field) excluded from ordinary supervised training arrays only (`excluded_2p_alias_supervised_policy`) while preserving discovery/match/provenance records. Label from D-001 mapping of `koi_pdisposition`.

### 1.7 Dataset construction / storage / loader
- Builder (`dataset/builder.py`): enforces official-pilot identity validation when applicable; extracts candidates, evaluates eligibility, splits by KEPID-grouped stratified (`DS-003/DS-004`), excludes mixed-label KEPIDs, writes NPZ shards (`X,y,sample_ids,coverage_mask`), metadata CSVs, split manifest, label map, audit report, checksums. Distinguishes `scientific_label_eligible` vs `included_in_supervised_arrays` (D-014 / split exclusions). Forbidden feature audit confirms provenance-only metadata fields.
- Storage (`dataset/storage.py`): NPZ compressed shards; checksums manifest covers finalized artifacts (excludes transient workflow files). Strict checksum verification.
- Loader (`models/dataset_loader.py`): strict. Reads only supervised metadata rows included in supervised arrays; validates split manifest ok, contiguous shards, no KEPID leakage, ID/label alignment, finite X, labels {0,1}, representation/n_bins/channels. `X` is model input only; `y` target; no label/KEPID/KOI/matching metadata loaded as features.

### 1.8 Actual local pilot dataset artifact (verified)
- `data/processed/pilot/pilot_30_official_v2_d014_20261207T043413Z/audit_report.json` (read): 30 unique KEPIDs, 150 input candidate-items, 138 extraction ok, 12 excluded, 0 failed. Supervised included: 16 total (`train/val/test = 11/2/3`, positive=9 negative=7). Scientific-label-eligible 16. D-014 2P alias excluded from supervised arrays: 15 (preserved in records). Split status `ok` but counts are very small (targets eligible 15). Warnings empty; limitations explicitly note UNVALIDATED parameters, KOI dispositions not confirmed planets, D-011 tolerances unvalidated, phase-folding smearing risk, small-target-count unreliability.

### 1.9 Actual ASTROTRANSIT CNN input contract (existing local model)
- `models/cnn.py` + `config/model.yaml`: 1D CNN, single input `light_curve` shape `(n_bins, n_channels)`, `n_bins in {128,256,512}`, `n_channels in {1,2}` (1=flux_only, 2=flux_plus_coverage). Binary sigmoid output. No metadata features.

---

## 2) Actual AstroNet model input semantics (external CNN, verified where possible)

### 2.1 Verified in-workspace contract
- TFRecord schema (`external/astronet_tf2/src/astronet_tf2/data/tfrecord_loader.py`): features `global_view` float32 length 2001, `local_view` float32 length 201, `av_training_set` bytes/string. Parse returns 1D views and label.
- Model input: expands each to `(length,1)`; model takes named inputs `{"global_view": (2001,1), "local_view": (201,1)}` (`two_branch_cnn.py` / `config/model.yaml`). No auxiliary metadata/features.
- Label mapping (`config/label_mapping.yaml`): `av_training_set` only; `PC=1`, `AFP=0`, `NTP=0`; unknown/missing error.
- Training/eval loader behavior: supports train/val/test file patterns; test is sealed by default (`allow_test=False`). Batching/shuffle/reversal augmentation options exist; reversal is random with same decision for both views and is training-only in runner (`reverse_time_series_prob=0.5` train, 0.0 eval). Eval collects predictions in dataset order (no shuffle).
- Model architecture (`two_branch_cnn.py`): AstroNet-like local/global 1D CNN, 5 global conv blocks / 2 local conv blocks, block size 2, initial 16 filters, factor 2, kernel 5, same padding, pool sizes 5/7 stride 2, flatten+concat, 4 dense x 512 ReLU, dropout 0.0, sigmoid output. ~9.94M params (Phase 3/5 reports).

### 2.2 Semantics NOT fully verifiable from this workspace (unresolved)
- The **exact construction semantics** of the precomputed `global_view` and `local_view` inside TFRecords (what "global" and "local" represent in phase/time units, binning rule, centering definition, normalization/scaling, edge handling, masking/fill policy, any gap treatment) are **not implemented in this repo**. The loader only *reads* already-materialized vectors.
- `config/dataset.yaml` and training metadata describe representation as "global_local_views" and reference original source `exoplanet-ml/astronet/data/generate_input_records.py`, but that generator code is **not present** in the workspace.
- Therefore, the following are **unresolved assumptions** (must be confirmed against original AstroNet generator before implementation): exact global-view phase span (full period vs fixed-span), local-view span definition (duration multiples? fixed bins over which window?), per-view normalization formula, whether local view is transit-centered by TCE epoch, how missing data are represented in views, and whether any additional preprocessing (e.g., median filter/whitening) was applied.

---

## 3) Side-by-side representation comparison

| Aspect | ASTROTRANSIT current (verified) | External AstroNet CNN (verified) | Compatibility |
|---|---|---|---|
| Input structure | 1 tensor `(n_bins, n_channels)`, n_bins 128/256/512, channels 1-2 | 2 tensors `global_view (2001,1)`, `local_view (201,1)` | **Incompatible** |
| Feature source | BLS-derived phase-folded binned flux (+ optional coverage) from preprocessed light curve | Precomputed TFRecord global/local views | **Different source artifact** |
| Time/phase basis | Transit-centered phase in [-0.5,0.5) around BLS epoch; window = clamp(3*duration/period,0.05,0.25) phase | Not verifiable here (TFRecords precomputed). Likely phase-folded TCE views by original generator. | **Unresolved / likely different** |
| Centering | BLS epoch (`candidate.epoch_bkjd`, BLS transit_time) | Original TCE-based epoch in generated views (assumption; generator not in workspace) | **Potentially compatible only if BLS epoch is used equivalently** |
| Period used | BLS period_days | Original TCE period (assumption) | **Different parameter source; BLS is required for independent discovery** |
| Duration used | BLS duration_hours for window sizing only | Used by original generator for local view (assumption) | **Unresolved** |
| Normalization | Segment-wise median-divide-minus-one before folding; no per-view re-normalization | Not verifiable here; original AstroNet views typically normalized per view (assumption) | **Likely incompatible / unresolved** |
| Missing data | Empty bins NaN internally, tensor fill 0.0 with coverage mask/channel | No coverage channel; missing-data handling unknown | **Incompatible** |
| Interpolation | None across gaps/quarters; gaps preserved | Unknown in generator | **Unresolved** |
| Labels | D-001 `koi_pdisposition` (CANDIDATE=1, FALSE POSITIVE=0, NOT DISPOSITIONED excluded), post-discovery D-011 matched only, D-014 2P excluded from supervised arrays | `av_training_set`: PC=1, AFP/NTP=0 | **Related but not equivalent** (see §5) |
| Metadata features | Forbidden as model inputs (IDs/KOI/match/labels) | None accepted | **Compatible policy** |
| Split | KEPID-grouped stratified, mixed-label KEPIDs excluded | Official AstroNet split had train/val KEPID overlap (849, Phase 4 finding); Phase 5 used KEPID-grouped experimental split | **ASTROTRANSIT stricter for leakage** |
| Existing ASTROTRANSIT supervised set | 30 KEPIDs pilot, 16 supervised samples total (11/2/3) | External CNN trained on 14,163 official TFRecord rows | **Severely insufficient for retraining/fine-tuning claims** |

---

## 4) Recommended adapter design (proposed, not implemented)

### 4.1 Approaches evaluated

#### Approach A — BLS-derived global/local views from preprocessed light curve (RECOMMENDED)
**Inputs (only):** preprocessed combined valid observations (`combined_time_bkjd`, `combined_flux` detrended+normalized, optionally `combined_flux_err` not for model unless explicitly justified), BLS `period_days`, `epoch_bkjd`, `duration_hours`, candidate/target IDs, source SHA/provenance. No KOI ephemerides, no labels, no D-011/D-014 metadata.

**Method (proposed):** phase-fold on BLS ephemeris; produce two fixed views matching AstroNet contract: `global_view` 2001 bins over a documented full-period/global phase span; `local_view` 201 bins over a documented transit-centered local window derived from BLS duration. Use deterministic binning, explicit missing-mask handling, and explicit per-view normalization documented in versioned config.

**Pros:** uses independent BLS discovery outputs (meets D-002/D-003); preserves raw observation provenance; can produce required 2-view shape; deterministic and auditable.  
**Cons / blockers:** exact AstroNet view semantics are unresolved in workspace; BLS period/epoch/duration errors can smear/shift views; domain shift likely.

#### Approach B — Reshape/resample existing ASTROTRANSIT 256-bin window into 2001/201 (NOT RECOMMENDED / REJECT)
**Why reject:** existing sample is a single transit-centered window (half-width clamp 0.05–0.25 phase) with 256 bins and optional coverage channel; it is not a full global-period view plus local view. Upsampling 256->2001/201 would fabricate resolution and cannot recover information outside the already-clipped window. It would also inherit different normalization/fill semantics. This is not scientifically defensible as AstroNet-compatible input generation.

### 4.2 Recommendation
- **Recommend Approach A** as the only defensible direction for *compatibility experiments*.
- **Do not implement** until unresolved AstroNet view semantics are fixed by inspecting the original `generate_input_records.py` (or an authoritative equivalent specification) and recording a versioned adapter spec.
- Treat the adapter as a **new, versioned, provenance-carrying transformation** under ASTROTRANSIT control (e.g., future `src/astrotransit/adapter/` or equivalent), not as a silent reuse of existing CNN tensors.

### 4.3 Proposed adapter interface (design only)

**Input object (required fields):**
- `candidate_id: str`, `kepid: int`, `source_fits_sha256`/`source_fits_sha256s`
- `time_bkjd: np.ndarray[float64]` (BKJD), `flux: np.ndarray[float64]` (preprocessed detrended normalized; no interpolation), optional `flux_err`
- `period_days: float`, `epoch_bkjd: float`, `duration_hours: float` (all BLS-derived)
- optional provenance: `segment_id`, `quarter`, quality/cadence refs, preprocessing config hash, BLS config hash

**Hard validation (fail closed):** missing/invalid KEPID or IDs; non-finite/non-positive period/duration; non-finite epoch; arrays length mismatch; < min observations; insufficient finite points in global/local windows; duration >= period or physically impossible window; NaN/Inf outputs.

**Output (proposed):**
- `global_view: np.float32[2001,1]`
- `local_view: np.float32[201,1]`
- `metadata`: identity, BLS params, config hash, input/output checksums, bin counts, coverage/empty-bin stats per view, normalization params, status/reason
- No label, no KOI fields, no D-011/D-014 fields in model input.

**Normalization (must be decided explicitly):** per-view deterministic normalization (e.g., median/robust scale or original AstroNet-equivalent formula) applied after binning; record parameters. Do **not** silently reuse segment median-divide-minus-one as equivalent to AstroNet view normalization.

**Centering:** phase 0 at BLS `epoch_bkjd` for both views. Local window centered on transit; global centered/defined per confirmed AstroNet convention.

**Gap/coverage handling:** no interpolation. Aggregate observed points per bin (median/mean as specified). Empty bins must have an explicit documented fill (e.g., 0 after normalization) **and** be counted in quality metadata; candidate fails closed if coverage below threshold. (AstroNet model has no coverage channel.)

**Determinism/provenance:** pure function of inputs + versioned config; stable ordering; record `adapter_version`, config hash, input array hash, output tensor hash, candidate/source hashes.

**Invalid-candidate behavior:** return structured failure/exclusion record; preserve candidate in discovery records; never emit a fake tensor.

---

## 5) Label/domain mismatch analysis

### 5.1 What the external CNN learned (verified)
- Trained on AstroNet TFRecord views with `av_training_set` labels mapped to binary `PC=1` vs `AFP/NTP=0` (`external/astronet_tf2/config/label_mapping.yaml`, loader). Dataset provenance describes official AstroNet TFRecords (q1_q17_dr24_tce). It learned the provided view/label mapping, not ASTROTRANSIT labels.

### 5.2 What ASTROTRANSIT needs (verified)
- Supervised local dataset uses D-001 `koi_pdisposition` (`CANDIDATE` positive, `FALSE POSITIVE` negative), excludes `NOT DISPOSITIONED`/unknown, only post-discovery D-011 matched eligible candidates with complete evidence/no contradictions, and D-014 excludes matched 2P aliases from ordinary supervised arrays (provenance preserved). This is a conservative, BLS-candidate-to-KOI-label workflow, not the same as AstroNet's TFRecord generation/label population.

### 5.3 Equivalence assessment
- **Not equivalent (not proven).** Overlap exists conceptually (PC-like vs FP-like/NTP-like), but: different label sources/definitions/populations, different candidate generation (BLS-found candidates vs original TCE set), different preprocessing/view construction, different handling of ambiguous/2P/NTP cases, and ASTROTRANSIT excludes many cases by D-011/D-014. `koi_disposition` vs `koi_pdisposition` also differs (ASTROTRANSIT correctly uses `koi_pdisposition` per D-001).
- **Conclusion:** cannot claim label equivalence without explicit mapping evidence and domain evaluation.

### 5.4 Can the external CNN be used directly for inference on BLS candidates?
- **Technically possible only after a validated adapter exists** (shape/semantics still unresolved). 
- **Scientifically not acceptable as evidence of ASTROTRANSIT performance without domain evaluation.** It may be used only as a *compatibility/probe experiment* with clear caveats.
- It **must not** be described as validated on ASTROTRANSIT, and outputs must not drive scientific claims without KEPID-grouped ASTROTRANSIT evaluation.

### 5.5 Transfer learning / fine-tuning / fresh training
- **Fresh ASTROTRANSIT-specific training/fine-tuning is currently BLOCKED by data volume and unresolved adapter semantics.**
- Existing local supervised dataset (verified): 16 samples total, 15 eligible targets, 11/2/3 train/val/test split, 9 positive / 7 negative. This is far too small for reliable CNN training, fine-tuning, validation, or generalization claims.
- Any future training would require: fixed adapter, much larger labeled KEPID-diverse dataset, KEPID-grouped splits (no leakage), preserved D-001/D-011/D-014 policies, and separate evaluation protocol.

### 5.6 KEPID split requirement
- Already mandated by D-003/DS-003/DS-004 and implemented in builder/splitter/loader. Future evaluations must remain KEPID-grouped and report KEPID/TCE overlap explicitly.

---

## 6) Leakage and scientific-integrity risks

1. **KOI ephemeris leakage:** using KOI period/epoch/duration to center/fold would invalidate independent discovery. (Must use BLS params only.)
2. **Label leakage:** using D-011 match outcome / dispositions / `koi_score` as features. (Forbidden.)
3. **Target/Kepid leakage:** same KEPID across splits. (ASTROTRANSIT controls this; external original split had overlap.)
4. **Adapter semantic mismatch:** wrong global/local window or normalization creates silent domain shift.
5. **Fabricated data:** resampling 256 bins to 2001/201 or interpolating gaps as real observations.
6. **BLS error propagation:** wrong period/epoch smears fold; may bias toward easy candidates.
7. **Selection bias:** BLS candidate population differs from AstroNet TCE population.
8. **D-014 alias handling drift:** 2P aliases excluded from supervised arrays only; adapter/eval must not reintroduce them improperly.
9. **Small-sample overconfidence:** 16 supervised samples cannot support training claims.
10. **Test contamination:** official AstroNet test already used for Phase 6 evaluation; do not use it for tuning/selection.
11. **Metric misuse:** external benchmark metrics must not be reported as ASTROTRANSIT performance.

---

## 7) Proposed integration contract (design only)

### 7.1 Interface
- `build_astro_net_views(candidate, preprocessed_lightcurve, config) -> AdapterResult`
- `AdapterResult`: `status` (`ok|excluded|failed`), `reason`, `global_view`, `local_view`, `coverage_stats`, `provenance`.
- Batch wrapper preserves per-candidate results and never drops failures silently.

### 7.2 Required provenance fields per output
- `adapter_name/version`, `adapter_config_hash`
- `kepid`, `candidate_id`, `source_fits_sha256(s)`, preprocessing config hash/source
- `bls_period_days`, `bls_epoch_bkjd`, `bls_duration_hours`, BLS config hash, candidate signature
- input row counts/window counts, per-view bin occupancy/empty fractions
- normalization method/params, fill policy
- output tensor hashes/shapes/dtypes
- model checkpoint hash/name when inference is run

### 7.3 Fail-closed rules
- Reject/flag when: missing identity; invalid BLS params; insufficient finite data; insufficient in-window/in-transit coverage; non-finite tensors; shape mismatch; config mismatch; checksum mismatch.
- Preserve the candidate record with exclusion/failure reason; no CNN score emitted for failed adaptation.

### 7.4 Storage
- Write adapter outputs as versioned artifacts (NPZ/Parquet/JSON manifest) separate from existing pilot dataset. No overwrite of existing datasets.
- Include checksums and schema version.

---

## 8) Required additional data and experiments

### Minimum before any ASTROTRANSIT-specific training claim
- Fix adapter spec by confirming original AstroNet view-generation semantics (external source reference required).
- Build a much larger BLS-derived, KEPID-diverse candidate dataset with D-001/D-011/D-014 provenance. Current 16 supervised samples are insufficient.
- Target at least enough independent KEPIDs for stable KEPID-grouped train/val/test splits per class (order-of-magnitude larger than 30; exact threshold must be justified experimentally, not guessed).

### Required experiments (in order)
1. **Adapter-spec verification (document-only):** map AstroNet generator semantics to ASTROTRANSIT-observable inputs.
2. **Adapter dry-run (no training):** generate views for a small sample; verify shape/range/centering/coverage/determinism. No KOI ephemerides.
3. **External-CNN inference probe (optional, non-evidentiary):** run frozen checkpoints on adapted BLS candidates to check plumbing/domain shift only.
4. **Domain dataset build:** produce supervised ASTROTRANSIT BLS dataset with KEPID splits and D-001/D-011/D-014 controls.
5. **ASTROTRANSIT-specific training/evaluation:** only if dataset size adequate; KEPID-grouped, fixed protocol.
6. **Unseen-KEPID holdout / external test equivalent:** no AstroNet test reuse for tuning.

---

## 9) Implementation plan (dependency order, no implementation now)

1. **Spec lock:** extract/record AstroNet global/local view-generation semantics from authoritative AstroNet generator; write adapter spec doc + config schema.
2. **Adapter module (new, isolated):** implement Approach A with fail-closed validation, provenance, checksums; no existing code behavior changes.
3. **Adapter tests:** synthetic fixtures for centering, binning, missing data, invalid params, determinism, no-KOI-input guard.
4. **Small dry-run artifact:** generate adapter outputs for a tiny controlled BLS sample; manual/automated sanity report.
5. **Inference probe harness:** load frozen external checkpoint, run inference-only on adapted candidates, store scores + provenance separately.
6. **Dataset scaling:** expand ASTROTRANSIT processed/labeled candidate set (new acquisition/processing runs under approved workflow) before any training.
7. **Training decision gate:** only proceed to ASTROTRANSIT-specific training when dataset size/split adequacy criteria are met and documented.

---

## 10) PASS / FAIL / BLOCKED verdicts

| Integration objective | Verdict | Rationale (verified) |
|---|---|---|
| BLS discovers candidates independently from preprocessed light curves | **PASS (existing capability)** | BLS runs on preprocessed combined time/flux; no KOI ephemerides/labels used in discovery (`search/bls.py`). |
| Existing ASTROTRANSIT phase-folded tensor is directly compatible with external AstroNet CNN | **FAIL** | ASTROTRANSIT tensor is `(N,1/2)` (128/256/512) single window with coverage semantics; AstroNet requires two inputs `(2001,1)` and `(201,1)`, no coverage channel. |
| Approach B (resample 256-bin window to 2001/201) is scientifically acceptable | **FAIL** | Would fabricate resolution and cannot recover missing global/local view semantics; incompatible window/normalization/fill semantics. |
| Approach A (BLS-derived global/local views) is scientifically defensible in principle | **PASS (conditional)** | Defensible only if built from preprocessed observations + BLS ephemeris, with no KOI inputs, explicit normalization/gap handling, and verified AstroNet-equivalent semantics. |
| Approach A is implementation-ready now | **BLOCKED** | AstroNet view-generator semantics not fully verifiable in workspace (TFRecord generator absent); adapter spec unresolved. |
| Trained external CNN can be used directly for ASTROTRANSIT inference | **BLOCKED** | No validated adapter; domain/label mismatch unquantified; Phase 6 official test was external benchmark only. |
| External CNN benchmark (Phase 6) counts as ASTROTRANSIT performance | **FAIL** | Different dataset/domain/labels/candidate population; no ASTROTRANSIT BLS-adapted evaluation. |
| Label systems (AstroNet PC/AFP/NTP vs ASTROTRANSIT D-001 pdisposition workflow) are equivalent | **FAIL (unproven / not equivalent by evidence)** | Related but different source/semantics/population/filtering; no equivalence proof. |
| ASTROTRANSIT dataset is sufficient for CNN fine-tuning/retraining | **FAIL** | Verified pilot supervised set is 16 samples total (11/2/3), 15 eligible targets, 30 KEPIDs; too small/unreliable. |
| KEPID-leakage-safe splitting is supported | **PASS** | KEPID-grouped stratified split, mixed-label KEPID exclusion, loader/manifest checks present. |
| D-011/D-014/D-001 leakage controls are present in dataset path | **PASS** | D-001 pdisposition-only mapping; D-011 post-discovery only; D-014 2P alias excluded from supervised arrays only; forbidden features not used as CNN inputs. |
| Integration can proceed now | **BLOCKED** | Requires adapter spec + adapter implementation/validation + adequate ASTROTRANSIT-labeled dataset + KEPID-grouped evaluation. |

## Final recommendation (single next implementation step)

**Next step (one):** write and approve a versioned `AstroNet view-adapter specification` (document + config schema, no code) that pins down the exact global/local view construction semantics against the original AstroNet `generate_input_records.py` reference (phase span, binning, centering, per-view normalization, empty-bin handling), while explicitly enforcing BLS-only ephemerides and fail-closed provenance checks. Do not implement the adapter until this spec is reviewed.
