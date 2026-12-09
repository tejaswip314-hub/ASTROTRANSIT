# Dataset Checksum Scope Policy

## Purpose

Finalized datasets must remain independently verifiable after the producing
workflow has exited. `checksums.sha256` therefore covers scientific artifacts and
persistent provenance, but it must not cover transient or mutable workflow files.

The policy is implemented in:

- `src/astrotransit/dataset/storage.py`
  - `CHECKSUM_EXCLUDED_FILENAMES`
  - `CHECKSUM_EXCLUDED_DIRNAMES`
  - `CHECKSUM_EXCLUSION_RATIONALE`
  - `is_checksum_excluded()`
  - `select_checksum_files()`
- `src/astrotransit/dataset/builder.py`
  - checksum generation uses `select_checksum_files(out)`;
  - `audit_report.json` and `audit_report.md` record the exclusion policy and
    rationale.
- `src/astrotransit/dataset/storage.py::verify_checksums()`
  - unchanged and still strict: missing listed artifacts, malformed entries,
    self-entries, and digest mismatches are rejected.

## Covered artifacts

All regular files under the finalized dataset directory are covered except the
documented exclusions below. In particular, the following remain covered:

- `samples_metadata.csv`
- `supervised_samples_metadata.csv`
- `split_manifest.json`
- `label_map.json`
- `extraction_failures.jsonl`
- `audit_report.json`
- `audit_report.md`
- `processing_manifest.json`
- `launch_record.json` (persistent launch provenance, when present)
- `shards/*.npz`

`processing_manifest.json` is written before checksum finalization by
`build_dataset()` (`builder.py`), so it is stable when hashed. `launch_record.json`
is launcher-owned persistent provenance and must be written before
`build_dataset()`; if a future launcher writes it later, it must be moved outside
the dataset directory or added to the documented exclusion policy.

## Excluded artifacts and rationale

| Artifact | Reason |
|---|---|
| `.run_lock.json` | Single-run concurrency lock. It is created before `build_dataset()` and removed by `pilot_workflow._release_run_lock()` after `build_dataset()` returns. Hashing it guarantees a missing-artifact failure after a successful run. |
| `pipeline_stdout.log` | Shell-owned stdout capture. The workflow's final JSON summary is printed after `build_dataset()` returns, so the file continues to grow after `checksums.sha256` is written. Hashing it guarantees a digest mismatch. |
| `pipeline_stderr.log` | Shell-owned stderr capture; mutable for the same reason. |
| `progress.json` | Mutable progress telemetry, not scientific data or persistent provenance. |
| `preprocess_cache/` | Transient checkpoint cache used by the parallel workflow (default `out_dir/preprocess_cache`). It is not part of the finalized dataset contract. |

`checksums.sha256` also excludes itself. `verify_checksums()` rejects a manifest
that lists itself.

## Lifecycle

1. The launcher creates `launch_record.json`, `pipeline_stdout.log`, and
   `pipeline_stderr.log` before the Python workflow starts.
2. The workflow creates `.run_lock.json` in the dataset directory and holds it
   for the duration of the run.
3. Preprocessing/search/matching write `progress.json` and, for the parallel
   workflow, `preprocess_cache/`.
4. `build_dataset()` writes metadata, shards, audits, `processing_manifest.json`,
   and `checksums.sha256`.
5. `build_dataset()` returns; the workflow prints its final JSON summary to
   stdout (still captured by `pipeline_stdout.log`) and releases `.run_lock.json`.

The exclusion policy exists because steps 2 and 5 happen on opposite sides of
checksum finalization and cannot both be satisfied by hashing every file.

## Verification

```powershell
python -c "from astrotransit.dataset.storage import verify_checksums; print(verify_checksums(r'data/processed/pilot/<dataset>'))"
```

A finalized dataset produced by the current builder must verify immediately with
no manual cleanup.

## Legacy datasets and the completed D-014 dataset

The completed dataset:

`data/processed/pilot/pilot_30_official_v2_d014_20261207T043413Z`

was produced before this policy. Its original `checksums.sha256` lists
`.run_lock.json` (removed after the run) and `pipeline_stdout.log` (written after
the manifest), so strict verification reports:

- `MISSING  .run_lock.json`
- `MISMATCH pipeline_stdout.log`

All other listed entries verify. **Do not modify that dataset or its original
manifest.** To make it independently verifiable without altering provenance:

1. Keep the original `checksums.sha256` as historical evidence.
2. Produce a read-only **verification addendum** under
   `reports/experiments/` that records:
   - the exact original manifest path and its SHA-256;
   - the two expected transient failures above;
   - a recomputed digest for every persistent artifact (all entries except the
     documented transient names, and excluding `preprocess_cache/`).
3. Optionally publish a **sidecar** manifest outside the dataset directory
   (for example `reports/experiments/D014_checksums_final_<timestamp>.sha256`)
   covering only the persistent artifacts. Do not place it inside the dataset,
   because that would alter the original artifact set.
4. For future datasets, use the fixed builder; no sidecar is needed.
