"""Phase 18 batch-1 dataset expansion driver (30 KEPIDs, staged).

Reuses the approved pilot pipeline entry points unchanged:
deterministic catalogue selection -> MAST availability -> acquisition
plan -> authorized identity/checksum-validated acquisition ->
checkpointed per-quarter preprocessing -> D-008 combination ->
unified independent BLS -> D-011 post-discovery matching ->
D-001/D-014 eligibility via the standard dataset builder.

Batch 1 is exactly 30 targets (15 candidate_only + 15
false_positive_only) because the approved acquisition validator
requires exactly 30 selection targets. Processing parallelizes at
the target level only; every scientific algorithm/configuration is
the approved one used for the pilot D-014 build. KOI ephemerides are
never used during discovery and never enter CNN features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

PHASE = "phase18_batch1"
DEFAULT_SEED = 20261209


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"Expected JSON object: {path}")
    return data


def _write_new_json(path: Path, payload: dict[str, Any]) -> Path:
    from astrotransit.pilot.manifests import atomic_write_json

    if path.exists():
        raise SystemExit(f"Refusing to overwrite existing manifest: {path}")
    return atomic_write_json(path, payload)


def _existing_local_kepids(raw_dir: Path) -> list[int]:
    pat = re.compile(r"kplr(\d{9})-", re.IGNORECASE)
    found: set[int] = set()
    if raw_dir.is_dir():
        for p in raw_dir.iterdir():
            if p.is_file():
                m = pat.search(p.name)
                if m:
                    found.add(int(m.group(1)))
    return sorted(found)


def _wilson_interval(successes: int, total: int) -> dict[str, Any]:
    if total <= 0:
        return {"k": successes, "n": total, "rate": None, "ci95": [None, None]}
    z = 1.959964
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = (z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / denom
    return {
        "k": successes,
        "n": total,
        "rate": p,
        "ci95": [max(0.0, centre - half), min(1.0, centre + half)],
    }


def _needed_hosts(need: int, rate: float | None) -> int | None:
    if need <= 0:
        return 0
    if not rate or rate <= 0:
        return None
    return int(math.ceil(need / rate))


def _cmd_select(args: argparse.Namespace) -> int:
    from astrotransit.pilot.manifests import atomic_write_json
    from astrotransit.pilot.selection import build_target_catalog

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing manifest: {out}")
    snapshot = Path(args.koi_snapshot)
    if not snapshot.is_file():
        raise SystemExit(f"KOI snapshot not found: {snapshot}")
    pilot = _load_json(Path(args.pilot_selection))
    pilot_kepids = sorted(int(t["kepid"]) for t in pilot.get("targets", []))
    pilot_set = set(pilot_kepids)
    local_kepids = _existing_local_kepids(Path(args.raw_dir))
    local_set = set(local_kepids)

    df = pd.read_csv(snapshot, comment="#")
    catalog = build_target_catalog(df)
    group_counts_all = Counter(r.selection_group for r in catalog)

    quotas = {
        "candidate_only": int(args.n_candidate),
        "false_positive_only": int(args.n_fp),
    }
    pools_before: dict[str, list[Any]] = {}
    pools_after: dict[str, list[Any]] = {}
    exclusions: dict[str, Any] = {}
    for group in quotas:
        pool = [r for r in catalog if r.selection_group == group]
        pools_before[group] = pool
        excl_pilot = [r.kepid for r in pool if r.kepid in pilot_set]
        excl_local = [
            r.kepid for r in pool if r.kepid not in pilot_set and r.kepid in local_set
        ]
        after = [r for r in pool if r.kepid not in pilot_set and r.kepid not in local_set]
        pools_after[group] = after
        exclusions[group] = {
            "pool_catalog_count": len(pool),
            "excluded_pilot_kepids": sorted(excl_pilot),
            "excluded_local_fits_kepids": sorted(excl_local),
            "eligible_pool_count": len(after),
        }

    rrng = random.Random(int(args.seed))
    selected: list[Any] = []
    for group, quota in quotas.items():
        pool = list(pools_after[group])
        if len(pool) < quota:
            raise SystemExit(
                f"Insufficient eligible {group} targets: need {quota}, have {len(pool)}"
            )
        rrng.shuffle(pool)
        pool.sort(key=lambda r: (0 if r.has_multiple_kois else 1, rrng.random()))
        selected.extend(pool[:quota])

    selected_sorted = sorted(selected, key=lambda r: r.kepid)
    kepids = [int(r.kepid) for r in selected_sorted]
    if len(kepids) != len(set(kepids)):
        raise SystemExit("Duplicate KEPIDs in Phase 18 selection")
    if set(kepids) & pilot_set:
        raise SystemExit("Phase 18 selection overlaps pilot-30 KEPIDs")
    if set(kepids) & local_set:
        raise SystemExit("Phase 18 selection overlaps existing local FITS KEPIDs")

    targets = [asdict(r) for r in selected_sorted]
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "manifest_type": "phase18_batch1_selection",
        "phase": PHASE,
        "created_utc": _utc_now(),
        "selection": {
            "n_targets": len(targets),
            "seed": int(args.seed),
            "algorithm": "deterministic_group_stratified_quota_v1",
            "algorithm_description": (
                "Group KEPIDs by koi_pdisposition composition via the approved "
                "build_target_catalog; take fixed quotas per stratum (batch 1: "
                "15 candidate_only + 15 false_positive_only = 30 because the "
                "approved acquisition validator requires exactly 30 targets); "
                "exclude pilot-30 KEPIDs and KEPIDs with existing local FITS; "
                "within each stratum apply the pilot's deterministic seeded "
                "shuffle with multi-KOI prioritization. No BLS outcomes and no "
                "catalogue ephemerides are used for filtering or ranking."
            ),
            "koi_snapshot_path": str(snapshot),
            "koi_snapshot_sha256": _sha256_file(snapshot),
            "koi_snapshot_row_count": int(len(df)),
            "koi_snapshot_unique_kepids": int(df["kepid"].nunique()),
            "catalog_group_counts": dict(sorted(group_counts_all.items())),
            "quotas": quotas,
            "pilot_selection_path": str(args.pilot_selection),
            "pilot_selection_sha256": _sha256_file(Path(args.pilot_selection)),
            "pilot_excluded_kepids": pilot_kepids,
            "local_fits_scanned_kepids": local_kepids,
            "raw_dir_scanned": str(args.raw_dir),
            "pool_exclusions": exclusions,
        },
        "targets": targets,
        "summary": {
            "n_targets": len(targets),
            "selected_kepids": len(targets),
            "unique_kepids": len(set(kepids)),
            "group_counts": dict(Counter(r.selection_group for r in selected_sorted)),
            "targets_with_multiple_kois": sum(
                1 for r in selected_sorted if r.has_multiple_kois
            ),
        },
    }
    atomic_write_json(out, manifest)
    print(
        json.dumps(
            {
                "manifest": str(out),
                "manifest_sha256": _sha256_file(out),
                "selected_kepids": kepids,
                "group_counts": manifest["summary"]["group_counts"],
                "koi_snapshot_sha256": manifest["selection"]["koi_snapshot_sha256"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_availability(args: argparse.Namespace) -> int:
    if not args.authorize_mast_query:
        raise SystemExit(
            "MAST availability inspection blocked: pass --authorize-mast-query "
            "to explicitly authorize the metadata-only network query."
        )
    from astrotransit.data.mast_client import (
        inspect_kepler_long_cadence_availability_with_retry,
    )
    from astrotransit.pilot.manifests import write_availability_manifest

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing manifest: {out}")
    selection_path = Path(args.selection_manifest)
    selection = _load_json(selection_path)
    targets = selection.get("targets", [])
    results = []
    for idx, t in enumerate(targets, start=1):
        kepid = int(t["kepid"])
        res = inspect_kepler_long_cadence_availability_with_retry(
            kepid,
            radius_deg=float(args.radius_deg),
            max_attempts=int(args.max_attempts),
            backoff_base_seconds=float(args.backoff_base_seconds),
        )
        results.append(res)
        print(
            f"[availability] {idx}/{len(targets)} kepid={kepid} "
            f"status={res.get('query_status')} "
            f"products_found={res.get('products_found')} "
            f"identity_matching={res.get('n_identity_matching_products')} "
            f"quarters={res.get('quarters_available')}",
            flush=True,
        )
    payload = {
        "phase": PHASE,
        "selection_manifest": str(selection_path),
        "selection_manifest_sha256": _sha256_file(selection_path),
        "query_authorized": True,
        "results": results,
        "summary": {
            "targets": len(results),
            "ok": sum(1 for r in results if r.get("query_status") == "ok"),
            "errors": sum(1 for r in results if r.get("query_status") != "ok"),
            "products_found": sum(int(r.get("products_found") or 0) for r in results),
            "identity_matching_products": sum(
                int(r.get("n_identity_matching_products") or 0) for r in results
            ),
            "targets_with_identity_matching_products": sum(
                1 for r in results if int(r.get("n_identity_matching_products") or 0) > 0
            ),
        },
    }
    write_availability_manifest(out, payload)
    print(
        json.dumps(
            {"manifest": str(out), "manifest_sha256": _sha256_file(out),
             "summary": payload["summary"]},
            indent=2,
        )
    )
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from astrotransit.pilot.acquisition import build_acquisition_plan
    from astrotransit.pilot.manifests import atomic_write_json

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing manifest: {out}")
    plan = build_acquisition_plan(
        selection_manifest_path=Path(args.selection_manifest),
        availability_manifest_path=Path(args.availability_manifest),
        output_dir=out.parent,
    )
    atomic_write_json(out, plan)
    print(
        json.dumps(
            {
                "plan": str(out),
                "plan_sha256": _sha256_file(out),
                "summary": plan["summary"],
                "excluded_reason_counts": dict(
                    Counter(str(e.get("reason")) for e in plan.get("excluded_products", []))
                ),
            },
            indent=2,
        )
    )
    return 0


def _cmd_acquire(args: argparse.Namespace) -> int:
    if not args.authorize_download:
        raise SystemExit(
            "Acquisition blocked: pass --authorize-download to explicitly "
            "authorize MAST FITS downloads."
        )
    from astrotransit.pilot.acquisition import (
        execute_acquisition_plan,
        verify_download_manifest_integrity,
    )

    dm_path = Path(args.download_manifest)
    t0 = time.perf_counter()
    manifest = execute_acquisition_plan(
        plan_path=Path(args.plan),
        raw_dir=Path(args.raw_dir),
        download_manifest_path=dm_path,
        authorized=True,
        max_attempts=int(args.max_attempts),
        backoff_base_seconds=float(args.backoff_base_seconds),
        timeout=float(args.timeout),
    )
    integrity = verify_download_manifest_integrity(dm_path)
    products = manifest.get("products", [])
    verified = [r for r in products if r.get("status") == "verified"]
    print(
        json.dumps(
            {
                "download_manifest": str(dm_path),
                "download_manifest_sha256": integrity["actual_sha256"],
                "integrity_ok": integrity["ok"],
                "elapsed_s": time.perf_counter() - t0,
                "summary": manifest.get("summary"),
                "verified_bytes": sum(int(r.get("actual_size_bytes") or 0) for r in verified),
                "verified_unique_kepids": sorted(
                    {int(r["requested_kepid"]) for r in verified}
                ),
                "download_status_counts": dict(
                    Counter(str(r.get("download_status")) for r in products)
                ),
            },
            indent=2,
        )
    )
    return 0


def _process_target(payload: dict[str, Any]) -> dict[str, Any]:
    """Process one KEPID end to end (top-level for ProcessPool pickling).

    Replicates the sequential official D-008 logic in
    pilot_workflow._cmd_process_unified_d008 exactly, except that
    per-quarter preprocessing uses the approved checkpoint worker
    from pilot_workflow._parallel_preprocess_worker. Parallelism is
    across targets only; no algorithm or configuration changes.
    """
    t_start = time.perf_counter()
    kepid = int(payload["kepid"])
    try:
        from pilot_workflow import _parallel_preprocess_worker

        from astrotransit.matching import load_matching_config, match_bls_candidates
        from astrotransit.preprocessing.checkpoint import (
            artifact_id,
            artifact_paths,
            load_checkpoint,
        )
        from astrotransit.preprocessing.combined import combine_preprocessing_results
        from astrotransit.preprocessing.pipeline import load_preprocessing_config
        from astrotransit.search.bls import search_bls_from_preprocessing
        from astrotransit.search.config import load_search_config

        recs = sorted(
            payload["records"],
            key=lambda r: (int(r.get("quarter", -1)), str(r.get("productFilename", ""))),
        )
        work_dir = Path(str(payload["work_dir"]))
        cache_root = Path(str(payload["cache_root"]))
        prep_cfg = load_preprocessing_config(payload["preprocessing_config"])
        search_cfg = load_search_config(payload["search_config"])
        match_cfg = load_matching_config(payload["matching_config"])
        koi = Path(str(payload["koi_catalogue"]))

        prep_results = []
        identity_reports = []
        per_file_outcomes = []
        for rec in recs:
            res = _parallel_preprocess_worker(
                {
                    "record": rec,
                    "out_dir": str(work_dir),
                    "cache_root": str(cache_root),
                    "preprocessing_config": payload["preprocessing_config"],
                }
            )
            if not res.get("ok"):
                raise RuntimeError(
                    "preprocess_worker_failed: " + json.dumps(res, sort_keys=True)
                )
            expected_kepid = int(rec["requested_kepid"])
            expected_quarter = int(rec["quarter"])
            expected_sha = str(rec["sha256"])
            prep = load_checkpoint(
                cache_root,
                expected_kepid=expected_kepid,
                expected_quarter=expected_quarter,
                expected_source_sha256=expected_sha,
                config=prep_cfg,
            )
            if int(prep.kepid) != expected_kepid:
                raise RuntimeError(f"Checkpoint KEPID mismatch for {rec.get('local_path')}")
            if int(prep.quarter_header) != expected_quarter:
                raise RuntimeError(
                    f"Checkpoint quarter mismatch for {rec.get('local_path')}"
                )
            art_id = artifact_id(
                source_sha256=expected_sha,
                expected_kepid=expected_kepid,
                quarter=expected_quarter,
                config=prep_cfg,
            )
            art_dir = artifact_paths(cache_root, art_id)["dir"]
            prep_results.append(prep)
            ident = (prep.summary or {}).get("target_identity_validation", {})
            identity_reports.append(
                {
                    "fits": str(rec.get("local_path")),
                    "source_sha256": prep.source_sha256,
                    "expected_kepid": expected_kepid,
                    "observed_kepid": prep.kepid,
                    "quarter": prep.quarter_header,
                    "validated": bool(ident.get("validated", False)),
                    "status": ident.get("status", "not_validated"),
                    "download_manifest_record": {
                        "productFilename": rec.get("productFilename"),
                        "quarter": rec.get("quarter"),
                        "sha256": rec.get("sha256"),
                        "status": rec.get("status"),
                    },
                    "checkpoint_artifact_dir": str(art_dir),
                    "preprocess_status": res.get("status"),
                }
            )
            per_file_outcomes.append(
                {
                    "fits": str(rec.get("local_path")),
                    "kepid": prep.kepid,
                    "quarter": prep.quarter_header,
                    "status": "processed_unified_d008",
                    "checkpoint_artifact_dir": str(art_dir),
                    "preprocess_status": res.get("status"),
                    "timings_s": res.get("timings_s", {}),
                }
            )

        t = time.perf_counter()
        combined = combine_preprocessing_results(prep_results)
        combine_s = time.perf_counter() - t
        t = time.perf_counter()
        search_res = search_bls_from_preprocessing(combined, search_cfg)
        bls_s = time.perf_counter() - t
        t = time.perf_counter()
        match_report = match_bls_candidates(search_res.candidates, koi, match_cfg)
        match_s = time.perf_counter() - t
        match_by_id = {r.candidate_id: r for r in match_report.results}
        items = [
            {
                "candidate": cand,
                "preprocessed": combined,
                "match_result": match_by_id.get(cand.candidate_id),
            }
            for cand in search_res.candidates
        ]
        for o in per_file_outcomes:
            o["n_candidates_unified_kepid"] = len(search_res.candidates)
            o["kepid_combine_s"] = combine_s
            o["kepid_bls_s"] = bls_s
            o["kepid_match_s"] = match_s

        elapsed_s = time.perf_counter() - t_start
        result = {
            "kepid": kepid,
            "items": items,
            "identity_reports": identity_reports,
            "per_file_outcomes": per_file_outcomes,
            "timings_s": {
                "combine": combine_s,
                "bls": bls_s,
                "match": match_s,
                "total": elapsed_s,
            },
            "n_candidates": len(search_res.candidates),
            "n_files": len(recs),
        }
        result_path = Path(str(payload["result_path"]))
        result_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = result_path.with_name(f".{result_path.name}.tmp")
        with tmp_path.open("wb") as f:
            pickle.dump(result, f, protocol=4)
        tmp_path.replace(result_path)
        return {
            "kepid": kepid,
            "ok": True,
            "n_files": len(recs),
            "n_candidates": len(search_res.candidates),
            "combine_s": combine_s,
            "bls_s": bls_s,
            "match_s": match_s,
            "elapsed_s": elapsed_s,
            "input_sha256s": [
                [int(r["quarter"]), str(r["sha256"])] for r in recs
            ],
            "result_path": str(result_path),
        }
    except Exception as exc:  # failure is returned, never silently discarded
        return {
            "kepid": kepid,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "elapsed_s": time.perf_counter() - t_start,
        }


def _cmd_process(args: argparse.Namespace) -> int:
    from astrotransit.dataset import build_dataset, load_dataset_config
    from astrotransit.matching import load_matching_config
    from astrotransit.pilot.acquisition import (
        build_processing_manifest,
        verify_download_manifest_integrity,
    )
    from astrotransit.pilot.manifests import atomic_write_json
    from astrotransit.preprocessing.pipeline import load_preprocessing_config
    from astrotransit.search.config import load_search_config

    dm_path = Path(args.download_manifest)
    integrity = verify_download_manifest_integrity(
        dm_path, expected_sha256=args.download_manifest_sha256
    )
    if not integrity["ok"]:
        raise SystemExit(
            "Download manifest integrity check failed: "
            f"{integrity['errors']}; actual_sha256={integrity['actual_sha256']}"
        )
    dm = integrity["manifest"]
    ds_cfg = load_dataset_config(args.dataset_config)
    prep_cfg = load_preprocessing_config(args.preprocessing_config)
    search_cfg = load_search_config(args.search_config)
    match_cfg = load_matching_config(args.matching_config)
    koi = Path(args.koi_catalogue)
    if not koi.exists():
        raise SystemExit(f"KOI catalogue not found: {koi}")

    by_kepid: dict[int, list[dict[str, Any]]] = {}
    non_verified: list[dict[str, Any]] = []
    for rec in dm.get("products", []):
        if not isinstance(rec, dict):
            continue
        if rec.get("status") != "verified":
            non_verified.append(
                {
                    "requested_kepid": rec.get("requested_kepid"),
                    "quarter": rec.get("quarter"),
                    "productFilename": rec.get("productFilename"),
                    "status": rec.get("status"),
                    "download_status": rec.get("download_status"),
                    "local_path": rec.get("local_path"),
                    "sha256": rec.get("sha256"),
                    "failure_details": rec.get("failure_details"),
                }
            )
            continue
        by_kepid.setdefault(int(rec["requested_kepid"]), []).append(rec)
    if not by_kepid:
        raise SystemExit("No verified records found in download manifest.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "processing_manifest.json").exists():
        raise SystemExit(
            f"Refusing to start: processing_manifest.json already exists in {out_dir}"
        )
    work_dir = (
        Path(args.work_dir)
        if args.work_dir
        else out_dir.parent / f"{out_dir.name}_work"
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_root = work_dir / "preprocess_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    results_dir = work_dir / "target_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    lock_path = work_dir / ".run_lock.json"
    run_lock: dict[str, Any]
    if lock_path.exists():
        if not args.resume:
            raise SystemExit(
                f"Refusing to start: run lock exists in {work_dir}; "
                "pass --resume to continue this work directory."
            )
        run_lock = _load_json(lock_path)
        print(f"[phase18] resuming work dir {work_dir} (run_id={run_lock.get('run_id')})")
    else:
        run_lock = {
            "run_id": f"{int(time.time())}_{os.getpid()}",
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "command": "phase18_batch1.process",
            "workers": int(args.workers),
            "created_utc": _utc_now(),
            "out_dir": str(out_dir),
            "work_dir": str(work_dir),
            "argv": list(__import__("sys").argv),
        }
        with lock_path.open("x", encoding="utf-8") as f:
            json.dump(run_lock, f, indent=2)

    summaries_path = work_dir / "target_summaries.json"
    summaries: dict[str, Any] = {}
    if args.resume and summaries_path.exists():
        loaded = _load_json(summaries_path)
        summaries = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}

    max_workers = max(1, int(args.workers))
    payloads = []
    skipped = 0
    for kepid in sorted(by_kepid.keys()):
        recs = sorted(
            by_kepid[kepid],
            key=lambda r: (int(r.get("quarter", -1)), str(r.get("productFilename", ""))),
        )
        result_path = results_dir / f"kepid{kepid:09d}.pkl"
        want_sha = [[int(r["quarter"]), str(r["sha256"])] for r in recs]
        prev = summaries.get(str(kepid), {})
        if (
            args.resume
            and result_path.exists()
            and prev.get("ok") is True
            and prev.get("input_sha256s") == want_sha
        ):
            skipped += 1
            continue
        payloads.append(
            {
                "kepid": kepid,
                "records": recs,
                "koi_catalogue": str(koi),
                "preprocessing_config": args.preprocessing_config,
                "search_config": args.search_config,
                "matching_config": args.matching_config,
                "work_dir": str(work_dir),
                "cache_root": str(cache_root),
                "result_path": str(result_path),
            }
        )
    print(
        f"[phase18] targets={len(by_kepid)} workers={max_workers} "
        f"to_process={len(payloads)} skipped_resumed={skipped}",
        flush=True,
    )

    failures: list[dict[str, Any]] = []
    completed_now = 0
    if payloads:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            fut_to_kepid = {ex.submit(_process_target, p): int(p["kepid"]) for p in payloads}
            for fut in as_completed(fut_to_kepid):
                kepid = fut_to_kepid[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # worker transport failure
                    res = {
                        "kepid": kepid,
                        "ok": False,
                        "error": f"worker_exception: {type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                if res.get("ok"):
                    summaries[str(kepid)] = res
                    completed_now += 1
                    print(
                        f"[progress] target done {completed_now}/{len(payloads)} "
                        f"kepid={kepid} files={res.get('n_files')} "
                        f"candidates={res.get('n_candidates')} "
                        f"bls_s={float(res.get('bls_s') or 0):.1f} "
                        f"elapsed_s={float(res.get('elapsed_s') or 0):.1f}",
                        flush=True,
                    )
                else:
                    failures.append(res)
                    print(f"[progress] target FAILED kepid={kepid}: {res.get('error')}", flush=True)
                atomic_write_json(
                    work_dir / "progress.json",
                    {
                        "stage": "phase18_target_parallel",
                        "completed_targets": sum(
                            1 for v in summaries.values() if v.get("ok")
                        ),
                        "total_targets": len(by_kepid),
                        "failed_targets": [f.get("kepid") for f in failures],
                        "last_kepid": kepid,
                        "updated_utc": _utc_now(),
                    },
                )
                atomic_write_json(summaries_path, summaries)

    atomic_write_json(summaries_path, summaries)
    if failures:
        atomic_write_json(work_dir / "target_failures.json", {"failures": failures})
        raise SystemExit(
            "Target processing failures (dataset NOT built): "
            + json.dumps(failures, sort_keys=True)
        )

    items: list[dict[str, Any]] = []
    identity_reports: list[dict[str, Any]] = []
    per_file_outcomes: list[dict[str, Any]] = []
    for kepid in sorted(by_kepid.keys()):
        with (results_dir / f"kepid{kepid:09d}.pkl").open("rb") as f:
            tres = pickle.load(f)  # noqa: S301 - own work-dir artifacts only
        items.extend(tres["items"])
        identity_reports.extend(tres["identity_reports"])
        per_file_outcomes.extend(tres["per_file_outcomes"])

    selected_records: list[dict[str, Any]] = []
    for kepid in sorted(by_kepid.keys()):
        selected_records.extend(
            sorted(
                by_kepid[kepid],
                key=lambda r: (
                    int(r.get("quarter", -1)),
                    str(r.get("productFilename", "")),
                ),
            )
        )
    processing_manifest = build_processing_manifest(
        download_manifest_path=dm_path,
        download_manifest_sha256=integrity["actual_sha256"],
        selected_records=selected_records,
        processing_config={
            "dataset_config": ds_cfg.__dict__,
            "preprocessing_config": prep_cfg.__dict__,
            "search_config": search_cfg.__dict__,
            "matching_config": match_cfg.__dict__,
            "discovery_mode": "unified_d008",
            "phase18_batch1": {
                "parallelization": "target_level",
                "workers": max_workers,
                "checkpoint_dir": str(cache_root),
                "work_dir": str(work_dir),
            },
        },
        processing_software={
            "component": (
                "phase18_batch1.process (target-parallel replication of "
                "pilot_workflow.process-unified-d008 scientific logic)"
            )
        },
        per_file_outcomes=per_file_outcomes,
        output_paths=[
            {"path": str(out_dir), "kind": "dataset_out_dir"},
            {"path": str(work_dir), "kind": "phase18_work_dir"},
        ],
        excluded_or_failed=non_verified,
    )
    report = build_dataset(
        items,
        dataset_config=ds_cfg,
        out_dir=str(out_dir),
        dataset_id=args.dataset_id or out_dir.name,
        preprocessing_config=prep_cfg.__dict__,
        search_config=search_cfg.__dict__,
        matching_config=match_cfg.__dict__,
        official_pilot=True,
        input_identity_reports=identity_reports,
        processing_manifest=processing_manifest,
    )
    print(
        json.dumps(
            {
                "dataset_id": report.dataset_id,
                "out_dir": str(out_dir),
                "work_dir": str(work_dir),
                "processing_mode": "official_pilot",
                "official_pilot": True,
                "discovery_mode": "unified_d008",
                "workers": max_workers,
                "counts": report.counts,
                "split_status": report.splits.get("status"),
                "warnings": report.warnings,
                "n_failures": len(failures),
                "processing_manifest": str(out_dir / "processing_manifest.json"),
            },
            indent=2,
        )
    )
    try:
        existing = _load_json(lock_path)
        if existing.get("run_id") == run_lock.get("run_id"):
            lock_path.unlink()
    except Exception:
        pass
    return 0


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _cmd_summarize(args: argparse.Namespace) -> int:
    selection = _load_json(Path(args.selection_manifest))
    availability = _load_json(Path(args.availability_manifest))
    plan = _load_json(Path(args.plan))
    dm = _load_json(Path(args.download_manifest))
    group_by_kepid = {
        int(t["kepid"]): str(t.get("selection_group", "unknown"))
        for t in selection.get("targets", [])
    }
    selected_kepids = sorted(group_by_kepid)
    avail_by_kepid = {
        int(r["kepid"]): r
        for r in availability.get("results", [])
        if isinstance(r, dict) and "kepid" in r
    }
    avail_ok = [k for k in selected_kepids if avail_by_kepid.get(k, {}).get("query_status") == "ok"]
    plan_products = plan.get("planned_products", [])
    plan_excluded = plan.get("excluded_products", [])
    dm_products = [r for r in dm.get("products", []) if isinstance(r, dict)]
    verified = [r for r in dm_products if r.get("status") == "verified"]
    failed = [r for r in dm_products if r.get("status") == "failed"]
    dm_excluded = [r for r in dm_products if r.get("status") == "excluded"]
    verified_kepids = sorted({int(r["requested_kepid"]) for r in verified})
    verified_bytes = sum(int(r.get("actual_size_bytes") or 0) for r in verified)

    pilot_sel = _load_json(Path(args.pilot_selection))
    pilot_groups = pilot_sel.get("summary", {}).get("group_counts", {})
    pilot_sup = pd.read_csv(args.pilot_supervised_metadata)
    pilot_pos_kepids = sorted(
        {int(k) for k in pilot_sup.loc[pilot_sup["label"] == 1, "kepid"].tolist()}
    )
    pilot_neg_kepids = sorted(
        {int(k) for k in pilot_sup.loc[pilot_sup["label"] == 0, "kepid"].tolist()}
    )

    dataset_dir = Path(args.dataset_dir)
    samples_path = dataset_dir / "samples_metadata.csv"
    df = pd.read_csv(samples_path) if samples_path.exists() else pd.DataFrame()
    sup_path = dataset_dir / "supervised_samples_metadata.csv"
    sup = pd.read_csv(sup_path) if sup_path.exists() else pd.DataFrame()

    def _col(frame: pd.DataFrame, name: str) -> pd.Series:
        if name in frame.columns:
            return frame[name]
        return pd.Series([None] * len(frame))

    processed_kepids = sorted({int(k) for k in _col(df, "kepid").dropna().tolist()})
    cand_hosts = [k for k in processed_kepids if group_by_kepid.get(k) == "candidate_only"]
    fp_hosts = [
        k for k in processed_kepids if group_by_kepid.get(k) == "false_positive_only"
    ]

    def _true_mask(frame: pd.DataFrame, name: str) -> pd.Series:
        s = _col(frame, name)
        return s.astype(str).str.lower().isin(["true", "1", "1.0"]) | (s is True)

    sci = df[_true_mask(df, "scientific_label_eligible")] if len(df) else df
    sci_label = _col(sci, "scientific_label").fillna(-1).astype(float)
    sci_pos_samples = int((sci_label == 1).sum()) if len(sci) else 0
    sci_neg_samples = int((sci_label == 0).sum()) if len(sci) else 0
    sup_label = _col(sup, "label").fillna(-1).astype(float)
    sup_pos = sup[sup_label == 1] if len(sup) else sup
    sup_neg = sup[sup_label == 0] if len(sup) else sup
    batch_pos_kepids = (
        sorted({int(k) for k in _col(sup_pos, "kepid").tolist()}) if len(sup_pos) else []
    )
    # restrict distinct-class KEPIDs to the originating stratum for host rates
    batch_pos_host_kepids = [
        k for k in batch_pos_kepids if group_by_kepid.get(k) == "candidate_only"
    ]
    batch_neg_host_kepids = [
        int(k)
        for k in _col(sup_neg, "kepid").tolist()
        if group_by_kepid.get(int(k)) == "false_positive_only"
    ] if len(sup_neg) else []
    batch_neg_kepids = (
        sorted({int(k) for k in _col(sup_neg, "kepid").tolist()}) if len(sup_neg) else []
    )
    batch_pos_kepids = sorted(set(batch_pos_kepids) | set(batch_pos_host_kepids))

    outcome_counts = dict(_col(df, "d011_outcome").value_counts(dropna=False).astype(str))
    extraction_counts = dict(
        _col(df, "extraction_status").value_counts(dropna=False).astype(str)
    )
    d014_count = (
        int((_col(df, "label_reason") == "excluded_2p_alias_supervised_policy").sum())
        if len(df)
        else 0
    )

    work_dir = (
        Path(args.work_dir)
        if args.work_dir
        else dataset_dir.parent / f"{dataset_dir.name}_work"
    )
    summaries: dict[str, Any] = {}
    summaries_path = work_dir / "target_summaries.json"
    if summaries_path.exists():
        summaries = _load_json(summaries_path)
    compute = {
        "n_targets_with_summaries": len(summaries),
        "sum_bls_s": sum(float(v.get("bls_s") or 0) for v in summaries.values()),
        "sum_combine_s": sum(float(v.get("combine_s") or 0) for v in summaries.values()),
        "sum_match_s": sum(float(v.get("match_s") or 0) for v in summaries.values()),
        "sum_elapsed_target_s": sum(float(v.get("elapsed_s") or 0) for v in summaries.values()),
    }

    batch_pos_rate = _wilson_interval(len(batch_pos_host_kepids), len(cand_hosts))
    batch_neg_rate = _wilson_interval(len(batch_neg_host_kepids), len(fp_hosts))
    pooled_pos_kepids = sorted(set(pilot_pos_kepids) | set(batch_pos_kepids))
    pooled_neg_kepids = sorted(set(pilot_neg_kepids) | set(batch_neg_kepids))
    pooled_cand_hosts = int(pilot_groups.get("candidate_only", 0)) + len(cand_hosts)
    pooled_fp_hosts = int(pilot_groups.get("false_positive_only", 0)) + len(fp_hosts)
    pooled_pos_rate = _wilson_interval(len(pooled_pos_kepids), pooled_cand_hosts)
    pooled_neg_rate = _wilson_interval(len(pooled_neg_kepids), pooled_fp_hosts)
    need_pos = max(0, 150 - len(pooled_pos_kepids))
    need_neg = max(0, 150 - len(pooled_neg_kepids))

    def _projection(need: int, rate_obj: dict[str, Any]) -> dict[str, Any]:
        lo, hi = rate_obj["ci95"]
        return {
            "still_needed_distinct_kepids": need,
            "additional_hosts_point": _needed_hosts(need, rate_obj["rate"]),
            "additional_hosts_if_rate_at_ci_low": _needed_hosts(need, lo),
            "additional_hosts_if_rate_at_ci_high": _needed_hosts(need, hi),
        }

    summary: dict[str, Any] = {
        "phase": PHASE,
        "created_utc": _utc_now(),
        "selection": {
            "selected_targets": len(selected_kepids),
            "selected_kepids": selected_kepids,
            "group_counts": dict(Counter(group_by_kepid.values())),
            "manifest_sha256": _sha256_file(Path(args.selection_manifest)),
        },
        "availability": {
            "targets_ok": len(avail_ok),
            "targets_error_or_missing": [
                k for k in selected_kepids if k not in avail_ok
            ],
            "products_found": sum(
                int(avail_by_kepid.get(k, {}).get("products_found") or 0)
                for k in selected_kepids
            ),
            "identity_matching_products": sum(
                int(avail_by_kepid.get(k, {}).get("n_identity_matching_products") or 0)
                for k in selected_kepids
            ),
            "manifest_sha256": _sha256_file(Path(args.availability_manifest)),
        },
        "acquisition_plan": {
            "planned_products_identity_matched": len(plan_products),
            "excluded_products": len(plan_excluded),
            "excluded_reason_counts": dict(
                Counter(str(e.get("reason")) for e in plan_excluded)
            ),
            "targets_with_planned_products": int(
                plan.get("summary", {}).get("n_targets_with_planned_products", 0)
            ),
            "manifest_sha256": _sha256_file(Path(args.plan)),
        },
        "downloads": {
            "records": len(dm_products),
            "verified": len(verified),
            "failed": len(failed),
            "excluded_identity_or_other": len(dm_excluded),
            "download_status_counts": dict(
                Counter(str(r.get("download_status")) for r in dm_products)
            ),
            "verified_unique_kepids": verified_kepids,
            "verified_bytes": verified_bytes,
            "manifest_sha256": _sha256_file(Path(args.download_manifest)),
        },
        "processing": {
            "unique_kepids_processed": processed_kepids,
            "n_unique_kepids_processed": len(processed_kepids),
            "candidate_hosts_processed": cand_hosts,
            "fp_hosts_processed": fp_hosts,
            "files_verified": len(verified),
            "bls_candidates": int(len(df)),
            "candidates_per_kepid": (
                int(len(df)) / len(processed_kepids) if processed_kepids else None
            ),
            "extraction_status_counts": extraction_counts,
            "d011_outcome_counts": outcome_counts,
            "matched": int(outcome_counts.get("matched", 0)),
            "ambiguous": int(outcome_counts.get("ambiguous", 0)),
            "unmatched": int(outcome_counts.get("unmatched", 0)),
            "d014_2p_exclusions": d014_count,
            "compute": compute,
            "dataset_dir": str(dataset_dir),
            "work_dir": str(work_dir),
        },
        "eligible": {
            "scientific_eligible_samples": int(len(sci)),
            "scientific_positive_samples": sci_pos_samples,
            "scientific_negative_samples": sci_neg_samples,
            "included_supervised_samples": int(len(sup)),
            "included_positive_samples": int(len(sup_pos)),
            "included_negative_samples": int(len(sup_neg)),
            "included_positive_distinct_kepids": batch_pos_kepids,
            "included_negative_distinct_kepids": batch_neg_kepids,
            "positive_kepids_from_candidate_hosts": batch_pos_host_kepids,
            "negative_kepids_from_fp_hosts": batch_neg_host_kepids,
            "eligible_per_unique_kepid_included": (
                int(len(sup)) / len(processed_kepids) if processed_kepids else None
            ),
            "eligible_per_unique_kepid_scientific": (
                int(len(sci)) / len(processed_kepids) if processed_kepids else None
            ),
        },
        "yield_vs_phase17": {
            "batch1_candidate_host_positive_rate": batch_pos_rate,
            "batch1_fp_host_negative_rate": batch_neg_rate,
            "pooled": {
                "pilot_plus_batch1_positive_distinct_kepids": pooled_pos_kepids,
                "pilot_plus_batch1_negative_distinct_kepids": pooled_neg_kepids,
                "candidate_hosts_total": pooled_cand_hosts,
                "fp_hosts_total": pooled_fp_hosts,
                "candidate_positive_rate": pooled_pos_rate,
                "fp_negative_rate": pooled_neg_rate,
                "additional_for_150_positive_each": _projection(
                    need_pos, pooled_pos_rate
                ),
                "additional_for_150_negative_each": _projection(
                    need_neg, pooled_neg_rate
                ),
            },
            "phase17_point_estimate_additional_kepids_was": 570,
        },
        "storage": {
            "verified_fits_bytes": verified_bytes,
            "dataset_dir_bytes": _dir_bytes(dataset_dir),
            "work_dir_bytes": _dir_bytes(work_dir),
        },
    }
    if args.out:
        out = Path(args.out)
        if out.exists():
            raise SystemExit(f"Refusing to overwrite existing summary: {out}")
        from astrotransit.pilot.manifests import atomic_write_json

        atomic_write_json(out, summary)
        summary["yield_summary_path"] = str(out)
        summary["yield_summary_sha256"] = _sha256_file(out)
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("select", help="Deterministic Phase 18 batch-1 selection (offline)")
    s.add_argument("--koi-snapshot", required=True)
    s.add_argument("--pilot-selection", required=True)
    s.add_argument("--raw-dir", default="data/raw/kepler")
    s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.add_argument("--n-candidate", type=int, default=15)
    s.add_argument("--n-fp", type=int, default=15)
    s.add_argument("--out", required=True)
    s.set_defaults(func=_cmd_select)

    a = sub.add_parser("availability", help="Query MAST LLC availability (metadata only)")
    a.add_argument("--selection-manifest", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--authorize-mast-query", action="store_true")
    a.add_argument("--radius-deg", type=float, default=0.001)
    a.add_argument("--max-attempts", type=int, default=3)
    a.add_argument("--backoff-base-seconds", type=float, default=1.0)
    a.set_defaults(func=_cmd_availability)

    pl = sub.add_parser("plan", help="Build acquisition plan from selection+availability")
    pl.add_argument("--selection-manifest", required=True)
    pl.add_argument("--availability-manifest", required=True)
    pl.add_argument("--out", required=True)
    pl.set_defaults(func=_cmd_plan)

    acq = sub.add_parser("acquire", help="Execute authorized acquisition plan")
    acq.add_argument("--plan", required=True)
    acq.add_argument("--raw-dir", default="data/raw/kepler")
    acq.add_argument("--download-manifest", required=True)
    acq.add_argument("--authorize-download", action="store_true")
    acq.add_argument("--max-attempts", type=int, default=3)
    acq.add_argument("--backoff-base-seconds", type=float, default=1.0)
    acq.add_argument("--timeout", type=float, default=180.0)
    acq.set_defaults(func=_cmd_acquire)

    pr = sub.add_parser(
        "process",
        help="Target-parallel D-008 processing + dataset build (no network)",
    )
    pr.add_argument("--download-manifest", required=True)
    pr.add_argument("--download-manifest-sha256", default=None)
    pr.add_argument("--koi-catalogue", required=True)
    pr.add_argument("--out-dir", required=True)
    pr.add_argument("--work-dir", default=None)
    pr.add_argument("--dataset-id", default=None)
    pr.add_argument("--dataset-config", default="dataset")
    pr.add_argument("--preprocessing-config", default="preprocessing")
    pr.add_argument("--search-config", default="search")
    pr.add_argument("--matching-config", default="matching")
    pr.add_argument("--workers", type=int, default=6)
    pr.add_argument("--resume", action="store_true")
    pr.set_defaults(func=_cmd_process)

    sm = sub.add_parser("summarize", help="Yield summary vs Phase 17 (offline)")
    sm.add_argument("--selection-manifest", required=True)
    sm.add_argument("--availability-manifest", required=True)
    sm.add_argument("--plan", required=True)
    sm.add_argument("--download-manifest", required=True)
    sm.add_argument("--dataset-dir", required=True)
    sm.add_argument("--work-dir", default=None)
    sm.add_argument("--pilot-selection", required=True)
    sm.add_argument("--pilot-supervised-metadata", required=True)
    sm.add_argument("--out", default=None)
    sm.set_defaults(func=_cmd_summarize)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())







