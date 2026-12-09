# CNN Training Foundations (Phase 1)

This document describes the implemented Phase 1 foundation for ASTROTRANSIT CNN training.
It does **not** claim scientific validation of the model or dataset parameters.

## Scope (implemented)

- Strict supervised dataset loader: `src/astrotransit/models/dataset_loader.py`
- Configurable 1D CNN builder (TensorFlow/Keras): `src/astrotransit/models/cnn.py`
- Synthetic unit tests: `tests/test_models/test_dataset_loader.py`, `tests/test_models/test_cnn_model.py`

Not implemented: training loop/script, evaluation script, model registry, backend model registration.

## Dataset tensor contract

Source artifacts (produced by `astrotransit.dataset.builder.build_dataset`):

- `shards/*.npz` (compressed NPZ): `X`, `y`, `sample_ids`, `coverage_mask`
- `supervised_samples_metadata.csv`
- `split_manifest.json`
- `audit_report.json` (config/provenance)

Tensor semantics:
- `X`: float32, shape `(N, n_bins, n_channels)` — **model input only**.
- `y`: int64, shape `(N,)` — supervised target (0/1).
- `sample_ids`: object/string IDs aligned with `X`/`y`.
- `coverage_mask`: float32, shape `(N, n_bins)` (stored for provenance/validation; not a model input unless included in `X`).

Supported shapes:
- `n_bins`: 128, 256, 512
- `n_channels`: 1 (`flux_only`) or 2 (`flux_plus_coverage`)

Channel meaning:
- `flux_only`: `[binned_flux]`
- `flux_plus_coverage`: `[binned_flux, coverage_value]`

Missing phase bins: raw binned flux is NaN in extraction, but tensor `X` stores 0.0 for empty bins and uses coverage mask/channel to preserve missingness explicitly (`empty_bin_fill_strategy=nan_in_raw_flux_zero_in_tensor_with_coverage_mask`). The loader rejects non-finite `X`.

## Feature allowlist

- Allowed model features: `X` tensor only.
- Allowed supervised target: `y` only.
- Forbidden as model features (must never be loaded into feature matrices): `label`, `kepid`, KOI fields (`koi_*`), matching fields, disposition fields, identifiers/provenance metadata.
- The loader returns only `X`, `y`, `sample_ids`, `coverage_mask` per split.

## Label encoding

- `0` = `false_positive_like`
- `1` = `candidate_like`
- Source policy: D-001 (`koi_pdisposition` mapping; fail closed). Loader validates binary 0/1 only.

## Supervised eligibility policy (D-014)

- Policy ID: `D-014` (approved 2026-12-06, conservative).
- Scope: **supervised training-array eligibility only**. It does **not** change BLS discovery, candidate extraction, D-011 matching decisions, or catalogue labels.
- Rule: a candidate that is D-011 matched and explicitly classified by the existing D-011 alias logic as a 2P alias (`MatchEvidence.period_relation == "2P"`) is excluded from ordinary supervised training arrays with reason `excluded_2p_alias_supervised_policy`.
- Preserved: the candidate remains in discovery/candidate records and sample metadata; original `koi_pdisposition`-derived label, D-011 match, and provenance are preserved; extraction status is unchanged. It is not relabeled as false positive.
- Not affected: P (fundamental) candidates are not excluded merely because a related 2P candidate exists for the same KEPID/KOI; unmatched/ambiguous/other ineligible candidates keep existing handling.
- Splits: KEPID-grouped splitting remains unchanged; policy is applied before supervised arrays/split manifests are finalized.
- Auditability: dataset audit reports/counts record D-014 exclusions/preserved matched records and the policy identifier/version.

## Split enforcement

Loader enforces:
- `split_manifest.json` exists and `status == "ok"`.
- Supervised metadata exists and contains required columns (`sample_id`, `split`, `included_in_supervised_arrays`, `label`, `kepid`).
- Only supervised rows with `included_in_supervised_arrays == true` are accepted.
- Splits must be exactly `train`/`val`/`test`; unknown/missing/inconsistent assignments are rejected.
- No duplicate sample IDs; no sample ID leakage across splits.
- No KEPID leakage across train/val/test metadata.
- NPZ sample IDs/counts/labels align row-for-row with supervised metadata; manifest counts align.
- Non-empty train/val/test splits required for a training-ready artifact.
- Invalid/non-finite tensors, wrong shapes/dtypes/channels, invalid labels, corrupted/incomplete NPZ shards, or inconsistent ranges fail with explicit errors.
- No silent record dropping/repair.

## Model input/output contract

Builder: `astrotransit.models.cnn.build_cnn_model(...)`

- Input: `(n_bins, n_channels)`, `n_bins in {128,256,512}`, `n_channels in {1,2}`.
- Output: `(batch, 1)` sigmoid probability (`transit_probability`).
- Loss: binary cross-entropy.
- Optimizer: Adam (configurable learning rate).
- Architecture starts from `config/model.yaml` (Conv1D blocks + global average pooling + dense head + dropout + sigmoid output). The builder is separate from training/evaluation.

## Configuration compatibility

- `config/dataset.yaml` remains the dataset default source (representation `flux_only`, `n_bins` 256, supported 128/256/512; scientific thresholds UNVALIDATED).
- `config/model.yaml` defines the CNN architecture starting point. It currently sets `input_channels: 1`; this is compatible with `flux_only` but not with `flux_plus_coverage`. The builder accepts `n_channels` explicitly from the selected dataset/loader contract and validates it (minimum safe correction; no config default changed).
- `config/training.yaml` is not consumed by Phase 1 code; future `scripts/train_cnn.py` should use it for optimizer/loss/batch/epochs/callbacks/class-weight/threshold settings.

## Future training script usage

`scripts/train_cnn.py` (next step, not implemented) should:
1. Load dataset config and supervised artifacts via `load_supervised_dataset(...)`.
2. Build model via `build_cnn_model(n_bins=..., n_channels=..., model_config="model", learning_rate=..., ...)`.
3. Use only `train/val/test` `X`/`y` arrays; never metadata features.
4. Apply class weights from training split only; use validation for early stopping/model selection.
5. Save model + metadata (dataset id/hash/checksums, config, metrics, threshold, unvalidated status). 
