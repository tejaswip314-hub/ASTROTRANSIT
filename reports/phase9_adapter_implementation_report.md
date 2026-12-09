# Phase 9 — AstroNet View Adapter Implementation Report

Date: 2026-12-09  
Scope: isolated adapter implementation + isolated unit tests only. No pipeline wiring, no real-data pilot, no dataset generation/mutation, no model inference/training/evaluation, no external CNN/weight changes, no official test-data access, no Git operations.

## 1. Specification followed

Implementation follows (treated as approved spec):
- `docs/decisions/ASTRONET_VIEW_ADAPTER_SPEC_V1.md`
- `config/astronet_view_adapter.yaml` (proposed/not active; not loaded by production)
- `reports/phase8_adapter_spec_review.md`

Pinned original source reference (from spec): `google-research/exoplanet-ml` commit `134f3875e1b2b3df6165bdaaac24f9e7cea344a4` (`preprocess.py`, `binning.py`, `util.py`, `generate_input_records.py`).

## 2. Exact files created / modified

### Created
- `src/astrotransit/adapter/__init__.py`
- `src/astrotransit/adapter/models.py`
- `src/astrotransit/adapter/astronet_views.py`
- `tests/test_adapter/__init__.py`
- `tests/test_adapter/test_astronet_views.py`
- `reports/phase9_adapter_implementation_report.md` (this report)

### Modified
- None (no existing source/config/data/model/provenance files modified).

## 3. Adapter API and output contract

### Main entry point
`astrotransit.adapter.build_astronet_views(...)` (isolated; no pipeline hookup)

Required inputs (BLS-only / validated preprocessing):
- `combined_time_bkjd` (1D array)
- `combined_flux` (1D array)
- `period_days` (float, BLS-derived)
- `epoch_bkjd` (float, BLS-derived, BKJD)
- `duration_hours` (float, BLS-derived; converted internally)
- `candidate_id` (str)
- `kepid` (int)
- `provenance` (optional dict; identity/checksum refs recorded)
- `config` (optional `AdapterConfig`; defaults to pinned spec constants)

Duration conversion (explicit): `duration_days = duration_hours / 24.0`.

### Successful output (`AdapterResult`)
- `status="ok"`
- `global_view`: `np.float32`, shape `(2001, 1)`
- `local_view`: `np.float32`, shape `(201, 1)`
- `global_diagnostics` / `local_diagnostics`: per-view non-empty/empty bin counts, fractions, min/max bin count, input count, bin geometry, normalization scalars
- `provenance`: candidate/KEPID identity, BLS ephemeris, duration conversion, config hash, source reference commit SHA, input/folded/output SHA-256 hashes, sort policy

No labels, KOI fields, D-011 match/alias metadata, or D-014 eligibility metadata are accepted as model inputs or emitted as tensors.

### Failure output (`AdapterFailure`, fail-closed)
- `status="failed"`, `candidate_id`, `kepid` (when parseable), `error_code`, `reason`, `diagnostics`, `provenance`
- No tensors returned.

## 4. Implemented semantics (pinned)

- Phase fold: `mod(time + (period/2 - epoch), period) - period/2` (BKJD time, BLS epoch).
- Sort: stable ascending (`mergesort`) by folded time (deterministic implementation choice recorded in provenance).
- Global view: 2001 bins, `bin_width=period/2001`, range `[-period/2, period/2)`.
- Local view: 201 bins, `bin_width=0.16*duration_days`, range `[-min(period/2,4*duration_days), +min(period/2,4*duration_days))`.
- Binning: original sliding-bin semantics (`bin_spacing=(x_max-x_min-bin_width)/(num_bins-1)`, interval `[x_min+i*bin_spacing, x_min+i*bin_spacing+bin_width)`, right-exclusive), median aggregation; no histogram replacement, no interpolation, no resizing.
- Empty bins: fallback to median of complete input values array for that view.
- Normalization: `view -= median(view); view /= abs(min(centered_view))`; zero/non-finite denominator is hard failure.
- Outputs: float32, shapes `(2001,1)` and `(201,1)`, finite required.

## 5. Fail-closed behavior implemented

Returns `AdapterFailure` (no tensors) for:
- invalid/missing candidate identity or KEPID
- missing/non-finite/non-positive period, epoch, or duration
- `duration_days >= period_days`
- missing/mismatched/non-1D input arrays or <2 observations
- non-finite selected input time/flux values
- binning/precondition failures
- zero/non-finite normalization denominator
- non-finite output / shape / dtype mismatch
- unexpected internal error (caught and returned as structured failure)

UNVALIDATED coverage/min-observation numeric thresholds are **record-only** (config defaults `None`; no arbitrary acceptance cutoffs enforced unless explicitly configured).

## 6. Tests executed and exact results

Command (isolated):
```powershell
cd D:\ASTROTRANSIT
.\.venv\Scripts\python.exe -m pytest tests/test_adapter/test_astronet_views.py -q
```

Result:
- `21 passed in 0.57s`

Test coverage includes: phase fold/epoch centering; negative/positive phase boundaries; stable sorting + deterministic output; global/local shape+geometry; overlapping sliding bins; median aggregation; empty-bin fallback to full-input median; normalization formula; duration-hours-to-days conversion; invalid ephemerides (incl. duration>=period); non-finite observations; mismatched lengths; zero normalization denominator; output shape/dtype/finiteness; structured failure record identity/reason; provenance/config hash recording; forbidden KOI/matching/label fields cannot enter model tensors/API.

## 7. Ruff result

Command:
```powershell
cd D:\ASTROTRANSIT
.\.venv\Scripts\python.exe -m ruff check src/astrotransit/adapter tests/test_adapter/test_astronet_views.py
```

Result:
- `All checks passed!`

## 8. Implementation deviations / notes

- No scientific/semantic deviations from the approved spec were intended.
- Low-level helpers (`phase_fold_time`, `generate_view`, `global_view`, `local_view`) return 1D view arrays (matching original function shape) while the main adapter API returns model-ready 2D `(N,1)` tensors as required by the output contract.
- The adapter validates selected inputs as finite and fail-closed (including non-finite time/flux) per spec; it does not silently filter rows.
- Coverage/min-observation thresholds remain UNVALIDATED and are not enforced as numeric accept/reject cutoffs by default.
- The proposed YAML config was not activated or loaded by production code.

## 9. Scope restrictions confirmation

Confirmed:
- No BLS searches or preprocessing runs.
- No real-data adapter pilot.
- No dataset generation or mutation.
- No model inference, training, or evaluation.
- No external CNN or weight modifications.
- No official test-data access.
- No changes to existing BLS/preprocessing/matching/dataset extraction behavior.
- No activation of proposed YAML config in production.
- No Git operations.
- Pre-existing modified/untracked files preserved.

**Not claimed:** this does not claim the adapter is scientifically validated or that the external CNN works on ASTROTRANSIT candidates.