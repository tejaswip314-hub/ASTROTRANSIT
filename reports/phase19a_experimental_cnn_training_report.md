# Phase 19A — Experimental CNN Training Run (Dual-Branch, Fresh Weights)

Status: **experimental engineering run only — not scientific domain validation.**

> Experimental training run only. This dataset is insufficient for reliable
> ASTROTRANSIT CNN domain validation, threshold selection, or scientific
> performance claims.

## 1. What was inspected first (existing implementation)

- `src/astrotransit/models/cnn.py` + `scripts/train_cnn.py`: single-branch
  256-bin CNN over NPZ shards. **Not usable here** — Phase 19A requires the
  approved AstroNet dual-branch architecture on Phase 9 adapter views, and
  resizing/reinterpreting 256-bin arrays was explicitly forbidden. This was
  the missing component.
- `src/astrotransit/adapter/astronet_views.py` (`build_astronet_views`,
  `AdapterConfig`): approved Phase 9 adapter; inputs are
  `combined_time_bkjd`, `combined_flux`, and BLS `period_days/epoch_bkjd/
  duration_hours` only. Adapter config hash (this run):
  `b7e9f61dd42e2bdea6bd4260d39c5ce1816ca3cefcd775cd0d69298f0bcff815`.
- `external/astronet_tf2/src/astronet_tf2/models/two_branch_cnn.py`
  (`build_two_branch_cnn`) + `external/astronet_tf2/config/model.yaml`:
  the approved AstroNet-inspired dual-branch architecture (Phase 5). Reused
  as a **builder only**; its checkpoint was never loaded.
- Phase 17/18 manifests, audit reports, supervised metadata, split
  manifests, and checksums (Section 2), and the combined-audit results.

Phase 18 adapter inputs were taken from the persisted per-KEPID target
results (`data/processed/phase18_batch1_20261209T101531Z_work/target_results/
kepid*.pkl`, original `BLSCandidate` + combined preprocessing; ephemerides
cross-checked equal to supervised metadata). Phase 17 has no persisted
pickles, so its combined light curves were recomputed in memory with the
approved preprocessing functions/configs from download-manifest-verified
FITS (per-file SHA-256 verified), and its BLS ephemerides were taken from
the audited discovery records (`bls_*` columns of the supervised metadata).
No KOI ephemeris was used anywhere; no data was downloaded; the BLS search
itself was not rerun.

## 2. Source artifacts and manifest hashes

Phase 17: `data/processed/pilot/pilot_30_official_v2_d014_20261207T043413Z/`
- selection `data/manifests/pilot_selection_30_2026-11-28.json` sha256 `f5cf4d27ad286e13d82e5b7b7e596459df9710740d891b7322779eb43ac65b7e`
- availability `data/manifests/pilot_mast_availability_30.json` sha256 `5c7555c4ac9c82b77e46e21397ba29c700806cb48b7a5f7cb644480bca3409b6`
- download `data/manifests/pilot_download_manifest_20261129T012221Z.json` sha256 `423dc90ccbbd0859507799519fc903b9a4b0c82075f2cb02ea8df0e8a559dadf`
- `supervised_samples_metadata.csv` sha256 `06d3312271a414508436bf9e640d03f85bf111cb277c59b582f22adbe6b7730d`
- `samples_metadata.csv` sha256 `2af838e0cedb8b91a40cab151b836c7594a6e6b5c356568b8956971c43a031f3`
- `split_manifest.json` sha256 `47b819ab1d7847f0dc206173c8f1c7771fb609e136cd88a2993df4bce187d2a0`
- `processing_manifest.json` sha256 `43e5cb298726a3a44328b8f6e788031b063f4449ad06abac88bbf001bdc61b43`
- checksums: 14/16 verify; `.run_lock.json` listed-but-absent and
  `pipeline_stdout.log` mismatch are the pre-existing audit-documented
  transient anomalies (all scientific files verify).

Phase 18: `data/processed/phase18_batch1_20261209T101531Z/`
- selection `data/manifests/phase18_batch1_20261209T101531Z_selection.json` sha256 `25c23225d6197c4351108bbd9f83ae34436caa416fc5e5eb9b70d76c9644c3d5`
- availability `data/manifests/phase18_batch1_20261209T101531Z_availability.json` sha256 `6e49849bc1fca0322d2220d63a3cf060411e2c95cff07ca286ab63081113cbf1`
- download `data/manifests/phase18_batch1_20261209T101531Z_download_manifest.json` sha256 `9f5cfa132ab8f4ebd580e9f72cd35c3b47375d8674ff4f7c8dd0ab264adc34b1`
- `supervised_samples_metadata.csv` sha256 `aa8ae43b4d885e40297e7956a4b550ad0209d669316081a3cef8877920d95401`
- `samples_metadata.csv` sha256 `9153151f3297fd9e1466cb30d0aa3fe3997c79c37e3744585cec6b26cf55a134`
- `split_manifest.json` sha256 `03454da72557b9f1c4e9f2861586b29994193b44ba24f0c6f33d3bd8c21a876a`
- `processing_manifest.json` sha256 `c4083ae6fd405c2e4e413d28842f43291be46ccbba0edeaccbce8895388ddd56`
- checksums: 11/11 verify.

All recorded hashes were recomputed and matched before training. Frozen
Phase 17/18 artifacts were not modified (Phase 18 aggregate SHA-256 over its
12 files is unchanged: `c8335aab…59c6`).

## 3. Population used (existing split assignments preserved)

| Population | Samples | KEPIDs | Pos | Neg |
|---|---|---|---|---|
| Phase 17 supervised | 16 | 15 | 9 s / 9 K | 7 s / 6 K |
| Phase 18 supervised | 19 | 16 | 16 s / 13 K | 3 s / 3 K |
| **Combined** | **35** | **31** | **25 s / 22 K** | **10 s / 9 K** |

| Split (combined) | Samples | KEPIDs | Pos | Neg |
|---|---|---|---|---|
| train | 24 | 21 | 17 s / 15 K | 7 s / 6 K |
| val | 3 | 3 | 2 / 2 K | 1 / 1 K |
| test | 8 | 7 | 6 s / 5 K | 2 / 2 K |

No reshuffling or re-splitting. D-001 labels, D-011 outcomes, and D-014
exclusions were re-guarded in code (any D-014/matched-2P row, duplicate,
multi-split KEPID, or mixed-label KEPID aborts the run). Zero KEPID overlap
between phases (combined-audit result, re-verified during loading).

## 4. Adapter results

Phase 9 `build_astronet_views` applied to all 35 supervised candidates:
**35 ok / 0 failed** (Phase 17: 16/0; Phase 18: 19/0). Output shapes
`global_view (2001, 1)`, `local_view (201, 1)`, float32, all finite
(re-validated after assembly). Per-candidate diagnostics (input counts,
empty-bin fractions, normalization denominators, output SHA-256s) are in
`adapter_diagnostics.json` in the run directory. Test-split views were
built for these diagnostics only and were never passed to the model.

## 5. Architecture and initialization

Approved AstroNet-inspired dual-branch CNN (external reference config):
global branch 2001×1 → 5 conv blocks (2× Conv1D k5 per block, filters
16→256 doubling, pool 5/2) → flatten 15104; local branch 201×1 → 2 conv
blocks (16→32 filters, pool 7/2) → flatten 1472; concat 16576 → 4× Dense
512 (ReLU) → Dense 1 → sigmoid. **Total params: 9,940,193** (all trainable).

**Fresh initialization confirmed:** the model was constructed by the
builder with seed 42 and never loaded from any checkpoint. Initial-weights
fingerprint (SHA-256 over all weight bytes, pre-training):
`e86add55cf498e485e85437e0af4050b5130951a76e8eb21dfc6324e8fd22546`.
The external Phase 5 checkpoint
(`external/astronet_tf2/artifacts/runs/phase5_kepid_grouped_v1/checkpoints/best_model.keras`,
sha256 `088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa`)
was hashed before and after the run — unchanged, and never loaded.

## 6. Training configuration and per-epoch losses

Explicit config (`scripts/phase19a_train.py`): seed 42; Adam lr 2e-4;
binary_crossentropy; batch size 8; max 30 epochs; balanced class weights
computed from the training split only (0: 1.7142857, 1: 0.7058824);
EarlyStopping monitor val_loss, patience 8, no weight restore (best
checkpoint saved separately, mirroring the Phase 5 pattern), labelled an
**engineering demonstration only**. Gradient updates used training samples
only. Stop: early stopping triggered after epoch 10 (best val_loss at
epoch 2). Losses (full history in `training_history.csv/.json`):

| Epoch | train loss | val loss |
|---|---|---|
| 1 | 0.6948 | 0.6958 |
| 2 | 0.6912 | 0.6934 |
| 3 | 0.6880 | 0.6941 |
| 4 | 0.6821 | 0.6947 |
| 5 | 0.6715 | 0.6935 |
| 6 | 0.6528 | 0.6944 |
| 7 | 0.6223 | 0.7056 |
| 8 | 0.5795 | 0.7444 |
| 9 | 0.5379 | 0.8270 |
| 10 | 0.5077 | 0.9314 |

Val loss stays at chance (~ln 2) while train loss slowly decreases — the
expected signature of a 9.9M-parameter model on 24 training samples. No
test inference was run and **no classification threshold was selected**.

## 7. Artifacts

Run directory: `data/models/phase19a_dualbranch_experimental_20261209T160956Z/`
(stdout log: `data/models/phase19a_dualbranch_experimental_20261209T160956Z_stdout.log`)

- `best_model.keras` — best-by-val_loss checkpoint (engineering demo only),
  SHA-256 `390077e6a9177009ab76577f31636032c57ae5498f7dc988a83702b665c1235e`
- `final_model.keras` — last-epoch model,
  SHA-256 `d768547b83446d5c1844c802b44e2bba25179dcfee8f2e972120ca14ad5ccbce`
- `training_history.csv`, `training_history.json`, `adapter_diagnostics.json`,
  `run_metadata.json` (full provenance: sources, hashes, counts, config,
  architecture, initialization fingerprint, runtime, warnings)

Implementation: `scripts/phase19a_train.py`; tests:
`tests/test_models/test_phase19a_training.py`.

## 8. Software versions

Python 3.11.9; Windows-10 (CPU device only); NumPy 2.4.6;
TensorFlow 2.21.0; Keras 3.12.0 (`TF_ENABLE_ONEDNN_OPTS=0` set for the run).

## 9. Tests

- New focused tests (`test_phase19a_training.py`): **7 passed** (counts,
  D-014 guard, matched-2P guard, KEPID-across-splits guard, adapter
  success shapes, adapter fail-closed, class weights).
- Existing suite `tests/test_models`: **42 passed**.
- Ruff on both changed files: **All checks passed**.

## 10. Warnings and limitations

- Experimental training run only. This dataset is insufficient for reliable
  ASTROTRANSIT CNN domain validation, threshold selection, or scientific
  performance claims.
- Validation = 3 samples / 3 KEPIDs (2 pos, 1 neg): val_loss cannot select
  a scientifically reliable checkpoint; the saved best checkpoint is an
  engineering demonstration that checkpointing works.
- Test split (8 samples / 7 KEPIDs) was not used for training, callbacks,
  class weights, checkpoint selection, threshold selection, or inference.
- Training accuracy/AUC values in the history are in-sample diagnostics on
  24 samples and carry no generalization meaning.
- Phase 17 inputs were reconstructed (preprocessing recomputed from
  verified FITS; BLS ephemerides from audited discovery records) rather
  than loaded from a persisted cache; Phase 18 inputs came from its own
  persisted target results. Both paths are recorded per-candidate in
  `adapter_diagnostics.json`.
- D-011 matching tolerances remain unvalidated (pre-existing recorded
  limitation); KOI labels are catalogue dispositions (D-001), not
  independently confirmed planets.
- No Git operations were performed; no external checkpoint or frozen
  Phase 17/18 artifact was modified.

