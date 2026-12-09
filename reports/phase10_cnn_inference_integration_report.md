# Phase 10 — CNN Inference Integration Report

**Date:** 2026-12-09  
**Workspace:** `D:\ASTROTRANSIT`  
**Scope:** Isolated inference integration only. No training, no fine-tuning, no calibration, no threshold tuning, no official test-data access, no BLS/preprocessing runs, no real candidate dataset generation, no existing scientific discovery behavior changes.

## 1. Objective

Make the verified Phase 5 AstroNet TF2 checkpoint loadable and usable through a deterministic, fail-closed inference interface that accepts Phase 9 `AdapterResult` objects (global + local views).

This report does **not** claim ASTROTRANSIT-domain scientific validation.

## 2. Inspected Implementation / Provenance

Inspected (read/verified):
- `src/astrotransit/adapter/astronet_views.py` and `src/astrotransit/adapter/models.py` (Phase 9 adapter contract)
- `external/astronet_tf2/config/model.yaml` (architecture config)
- `external/astronet_tf2/artifacts/runs/phase5_kepid_grouped_v1/checkpoints/best_model.keras` (Phase 5 best checkpoint)
- `external/astronet_tf2/artifacts/runs/phase5_kepid_grouped_v1/artifact_hashes.json`
- `external/astronet_tf2/artifacts/test_evaluations/phase6_official_test/checkpoint_verifications.json`
- `src/astrotransit/models/` package structure and existing model modules
- `reports/phase7_bls_cnn_compatibility_audit.md`, `docs/decisions/ASTRONET_VIEW_ADAPTER_SPEC_V1.md`, `reports/phase9_adapter_implementation_report.md` (context)

No external AstroNet source or weights were modified.

## 3. Checkpoint Integrity and Compatibility

### 3.1 Exact checkpoint used (verified)

- Checkpoint: `external/astronet_tf2/artifacts/runs/phase5_kepid_grouped_v1/checkpoints/best_model.keras`
- Expected SHA-256 (user-provided / Phase 6 verified): `088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa`
- Local SHA-256 verification (this session, Python hashlib): `088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa` (**match**)
- Phase 5 artifact hash record (`artifact_hashes.json`): `checkpoints/best_model.keras` = `088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa` (**match**)
- Phase 6 verification record (`checkpoint_verifications.json`): `verified: true`, selection `best_val_loss_epoch_10_kepid_disjoint`, size `119427267` bytes (**match**)

No other checkpoint was loaded.

### 3.2 Architecture / runtime compatibility (observed)

- TensorFlow: `2.21.0`
- Keras: `3.12.0`
- Load method: `tf.keras.models.load_model(path, compile=False)` (no training/compile)
- Model inputs (observed): `[('global_view', (None, 2001, 1)), ('local_view', (None, 201, 1))]`
- Model output (observed): `[('output', (None, 1))]`
- Output semantics: raw sigmoid scalar output (per Phase 5 config `output.activation: sigmoid` and observed `[0,1]` inference output)
- Missing/unexpected weights: none observed during load (load succeeded); inference smoke test passed.

### 3.3 Manual smoke load check (this session, no training)

Loaded the verified checkpoint and ran a zero-input forward pass with explicit named inputs (`global_view`, `local_view`):

- Input shapes: global `(1,2001,1)` float32 zeros, local `(1,201,1)` float32 zeros
- Output: `[[0.027388526]]`, shape `(1,1)`, dtype float32
- Result: finite and in `[0,1]`

This confirms the checkpoint loads and runs inference in the local environment. It is **not** a scientific validation.

## 4. Inference Interface Implemented

New isolated module: `src/astrotransit/models/astronet_inference.py`

### 4.1 Public API / behavior

- `AstroNetInferenceService(checkpoint_path=DEFAULT_PHASE5_CHECKPOINT, expected_sha256=PHASE5_BEST_CHECKPOINT_SHA256)`
  - Verifies checkpoint exists and SHA-256 matches expected value before load (fail closed).
  - Loads model with `compile=False`.
  - Validates model contract (input names/shapes, output shape).
  - Stores checkpoint/model metadata.
- `AstroNetInferenceService.predict_adapter_result(result: AdapterResult) -> InferenceResult | InferenceFailure`
  - Accepts only successful Phase 9 `AdapterResult` (`status == "ok"`).
  - Validates both inputs: presence, ndarray type, exact shape (`(2001,1)` global, `(201,1)` local), dtype `float32`, finiteness.
  - Runs inference with explicit named input ordering: `{"global_view": ..., "local_view": ...}` and `training=False`.
  - Validates output shape `(1,1)`, finiteness, and range `[0,1]`.
  - Returns raw sigmoid output as `score` (`score_name="raw_sigmoid_output"`).
  - Preserves `candidate_id`, `kepid`, checkpoint path/hash, adapter config hash, and provenance.
  - Marks output as experimental/non-scientifically-validated (`experimental=True`, `scientifically_validated=False`, domain label).
- `predict_from_adapter_result(...)` convenience wrapper
  - Verifies/loads checkpoint via `AstroNetInferenceService` (fail closed) then runs prediction.

### 4.2 Fail-closed behavior

Returns structured `InferenceFailure` (or raises `AstroNetInferenceError` in low-level verification/loader helpers) for:
- Missing checkpoint
- Checkpoint SHA-256 mismatch
- TensorFlow/Keras unavailable / model load failure
- Model input/output contract mismatch (names/shapes/output shape)
- Invalid adapter result type/status
- Invalid input type/shape/dtype or non-finite inputs
- Non-finite output, wrong output shape, or output outside `[0,1]`
- Unexpected inference errors (caught and returned as structured failure)

No fabricated predictions. No checkpoint substitution.

### 4.3 Explicit non-capabilities / constraints preserved

- No training/fine-tuning/weight updates.
- No threshold tuning/calibration.
- No conversion to scientifically validated planet probability.
- No KOI labels / D-011 / D-014 / catalogue fields used as model inputs.
- No BLS/preprocessing runs.
- No real candidate dataset generation.
- No existing scientific discovery behavior changes.
- No external AstroNet source/weight changes.

## 5. Files Changed (Phase 10)

Created:
- `src/astrotransit/models/astronet_inference.py` (new isolated inference service/module)
- `tests/test_models/test_astronet_inference.py` (new isolated tests)
- `reports/phase10_cnn_inference_integration_report.md` (this report)

Not changed:
- No external AstroNet source/weights/checkpoints.
- No existing adapter logic.
- No preprocessing/BLS/matching/dataset extraction/pipeline behavior.
- No config activation.
- No Git operations.

## 6. Tests and Validation

### 6.1 New tests added

`tests/test_models/test_astronet_inference.py` covers:
- SHA-256/checkpoint hash verification (match + mismatch + missing)
- Model contract validation (wrong input name; wrong output shape)
- Adapter input validation failures (wrong shape, wrong dtype, non-finite)
- Non-`ok` adapter result rejection
- Real checkpoint hash mismatch fail-closed (uses real checkpoint path with wrong expected hash; no load)
- Real verified checkpoint smoke test (loads actual Phase 5 checkpoint): contract checks, successful inference on synthetic adapter-shaped zero inputs, output finiteness/range, provenance/candidate preservation, deterministic repeat output, and no weight updates / no optimizer attached (inference only)

No official test data used.

### 6.2 Commands run

From `D:\ASTROTRANSIT`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_models/test_astronet_inference.py -q
.\.venv\Scripts\python.exe -m ruff check src/astrotransit/models/astronet_inference.py tests/test_models/test_astronet_inference.py
```

### 6.3 Results

- Pytest: `8 passed in 29.29s`
- Ruff: `All checks passed!`

## 7. Smoke-Test Result (Real Checkpoint)

Automated smoke test (`test_real_checkpoint_load_smoke_inference_and_no_weight_updates`) passed using the actual verified Phase 5 checkpoint (`0889...64fa`) with:
- Verified hash and model contract (`global_view`/`local_view` inputs, scalar sigmoid output)
- Successful inference on synthetic `AdapterResult` zero-input views
- Finite output in `[0,1]`
- Candidate/provenance preservation (`candidate_id`, `kepid`, adapter config hash, checkpoint hash/path)
- Deterministic repeated inference (same score)
- No observed weight updates across repeated inference; model loaded with `compile=False` and no optimizer attached

Manual pre-test load check (same session) also produced finite zero-input output `0.027388526`.

## 8. Remaining Blockers / Risks (Not Resolved)

- **Domain shift remains unresolved:** external AstroNet checkpoint was trained on AstroNet TFRecord preprocessing; ASTROTRANSIT adapter reproduces pinned view-generation semantics but uses different upstream preprocessing (`combined_flux`/BLS-preprocessed LC). Outputs are experimental only.
- **No ASTROTRANSIT-domain scientific validation:** no labeled ASTROTRANSIT evaluation/calibration performed; raw sigmoid output must not be interpreted as validated planet probability.
- **No threshold/calibration approved:** any decision threshold would be unapproved.
- **Adapter numeric coverage/min-observation thresholds remain UNVALIDATED/record-only** per Phase 8/9 decisions.
- **ASTROTRANSIT supervised training/fine-tuning remains blocked** by tiny supervised dataset and unresolved domain-shift/validation policy constraints (per prior phases).
- **Integration not wired into production candidate pipeline:** this phase only provides an isolated inference interface.

## 9. Conclusion

Phase 10 delivers an isolated, fail-closed inference interface that verifies and loads the exact Phase 5 best AstroNet checkpoint (`088949d5...64fa`) and runs deterministic raw-sigmoid inference on Phase 9 `AdapterResult` inputs with explicit contract validation and provenance. The implementation is technically operational in the local TF 2.21.0/Keras 3.12.0 environment and passes isolated tests.

This is **not** ASTROTRANSIT-domain scientific validation and must not be used as scientific evidence without domain-shift-aware validation and approved calibration/threshold policy.
