"""Pilot 30-KEPID workflow CLI (offline-safe by default).

No downloads or network acquisition occur unless explicitly authorized by future flags.
This milestone does not execute downloads.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from astrotransit.pilot.selection import select_pilot_targets, write_selection_manifest_file


def _cmd_select(args: argparse.Namespace) -> int:
    manifest = select_pilot_targets(
        args.koi_snapshot,
        n_targets=args.n_targets,
        seed=args.seed,
    )
    out = Path(args.out)
    write_selection_manifest_file(manifest, out)
    print(
        json.dumps(
            {
                "manifest": str(out),
                "selected_kepids": manifest["summary"]["selected_kepids"],
                "unique_kepids": manifest["summary"]["unique_kepids"],
                "koi_snapshot_sha256": manifest["selection"]["koi_snapshot_sha256"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_inspect_availability(args: argparse.Namespace) -> int:
    if not args.authorize_mast_query:
        raise SystemExit(
            "MAST availability inspection blocked: pass --authorize-mast-query to explicitly "
            "authorize metadata-only network query. No query performed."
        )
    # Authorized metadata-only query path (not used in this milestone tests/runs).
    from astrotransit.data.mast_client import inspect_kepler_long_cadence_availability
    from astrotransit.pilot.manifests import write_availability_manifest

    targets = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))["targets"]
    results = []
    for t in targets:
        results.append(inspect_kepler_long_cadence_availability(int(t["kepid"])))
    payload = {
        "selection_manifest": str(args.selection_manifest),
        "query_authorized": True,
        "results": results,
        "summary": {
            "targets": len(results),
            "ok": sum(1 for r in results if r.get("query_status") == "ok"),
            "errors": sum(1 for r in results if r.get("query_status") != "ok"),
        },
    }
    out = Path(args.out)
    write_availability_manifest(out, payload)
    print(json.dumps({"manifest": str(out), "summary": payload["summary"]}, indent=2))
    return 0


def _cmd_validate_local(args: argparse.Namespace) -> int:
    from astrotransit.data.fits_reader import inspect_fits, validate_fits_target_identity

    fits = Path(args.fits)
    if not fits.exists():
        raise SystemExit(f"FITS file not found: {fits}")
    report = inspect_fits(fits)
    identity = None
    if args.expected_kepid is not None:
        identity = validate_fits_target_identity(fits, int(args.expected_kepid))
    payload = {
        "path": str(fits),
        "ok": True,
        "hdus": len(report.get("hdus", [])),
        "target_identity_mode": (
            "validated" if args.expected_kepid is not None else "inspection_only"
        ),
        "identity_validation": identity,
    }
    if args.expected_kepid is None:
        payload["note"] = (
            "Inspection-only: no expected KEPID supplied; FITS was not validated as belonging "
            "to a requested target."
        )
    print(json.dumps(payload, indent=2))
    return 0


def _resolve_expected_kepids_for_fits(
    fits_paths: list[Path], args: argparse.Namespace
) -> list[int | None]:
    expected = getattr(args, "expected_kepid", None)
    if expected is not None:
        values = [int(x) for x in expected]
        if len(values) == 1 and len(fits_paths) == 1:
            return values
        if len(values) != len(fits_paths):
            raise SystemExit(
                "--expected-kepid count must match --fits count when validating multiple files; "
                f"got {len(values)} expected_kepid values for {len(fits_paths)} FITS files."
            )
        return values

    manifest_path = getattr(args, "target_manifest", None)
    if manifest_path:
        data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        # Only accept explicit, unambiguous file->kepid mappings.
        mapping: dict[str, int] = {}
        for key in ("files", "file_kepid_map", "entries"):
            obj = data.get(key)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    mapping[str(Path(k))] = int(v)
                    mapping[Path(k).name] = int(v)
            elif isinstance(obj, list):
                for item in obj:
                    if not isinstance(item, dict):
                        continue
                    fp = item.get("fits_path") or item.get("path") or item.get("file")
                    kid = item.get("expected_kepid", item.get("kepid"))
                    if fp is not None and kid is not None:
                        mapping[str(Path(str(fp)))] = int(kid)
                        mapping[Path(str(fp)).name] = int(kid)
        if not mapping:
            raise SystemExit(
                "Target manifest does not contain an unambiguous file->KEPID mapping; "
                "refusing to infer expected KEPID. Provide --expected-kepid explicitly."
            )
        resolved: list[int | None] = []
        for fp in fits_paths:
            kid = mapping.get(str(fp)) or mapping.get(fp.name)
            if kid is None:
                raise SystemExit(
                    f"No unambiguous expected KEPID mapping for FITS file: {fp}. "
                    "Refusing to infer from filename or ambiguous manifest."
                )
            resolved.append(int(kid))
        return resolved

    return [None for _ in fits_paths]


def _load_verified_download_manifest(args: argparse.Namespace):
    from astrotransit.pilot.acquisition import verify_download_manifest_integrity

    dm_path = getattr(args, "download_manifest", None)
    if not dm_path:
        return None, None
    expected = getattr(args, "download_manifest_sha256", None)
    integrity = verify_download_manifest_integrity(Path(dm_path), expected_sha256=expected)
    if not integrity["ok"]:
        raise SystemExit(
            f"Download manifest integrity check failed: {integrity['errors']}; "
            f"actual_sha256={integrity['actual_sha256']}"
        )
    return Path(dm_path), integrity


def _cmd_process_local(args: argparse.Namespace) -> int:
    # Offline processing of already-existing local FITS files only.
    from astrotransit.dataset import build_dataset, load_dataset_config
    from astrotransit.matching import load_matching_config, match_bls_candidates
    from astrotransit.preprocessing.pipeline import (
        load_preprocessing_config,
        preprocess_lightcurve_file,
    )
    from astrotransit.search.bls import search_bls_from_preprocessing
    from astrotransit.search.config import load_search_config

    ds_cfg = load_dataset_config(args.dataset_config)
    prep_cfg = load_preprocessing_config(args.preprocessing_config)
    search_cfg = load_search_config(args.search_config)
    match_cfg = load_matching_config(args.matching_config)
    koi = Path(args.koi_catalogue)
    if not koi.exists():
        raise SystemExit(f"KOI catalogue not found: {koi}")

    official_pilot = not bool(getattr(args, "non_pilot_experimental", False))
    dm_path, dm_integrity = _load_verified_download_manifest(args)
    download_manifest = dm_integrity["manifest"] if dm_integrity else None

    if args.fits:
        fits_paths = [Path(f) for f in args.fits]
    elif download_manifest is not None:
        fits_paths = []
        for rec in download_manifest.get("products", []):
            if isinstance(rec, dict) and rec.get("status") == "verified" and rec.get("local_path"):
                fits_paths.append(Path(rec["local_path"]))
        if not fits_paths:
            raise SystemExit("No verified FITS inputs found in download manifest.")
    else:
        raise SystemExit("--fits is required when --download-manifest is not provided.")

    for fits_path in fits_paths:
        if not fits_path.exists():
            raise SystemExit(f"FITS file not found: {fits_path}")

    if official_pilot and download_manifest is None:
        raise SystemExit(
            "Official pilot processing requires --download-manifest and optional "
            "--download-manifest-sha256. Only verified acquisition records may enter official "
            "pilot processing."
        )

    expected_kepids = _resolve_expected_kepids_for_fits(fits_paths, args)
    if len(expected_kepids) != len(fits_paths):
        raise SystemExit("Expected KEPID mapping length mismatch.")

    verified_records_by_path: dict[str, dict] = {}
    if download_manifest is not None:
        for rec in download_manifest.get("products", []):
            if not isinstance(rec, dict):
                continue
            lp = rec.get("local_path")
            if lp:
                verified_records_by_path[str(Path(lp).resolve())] = rec
                verified_records_by_path[str(Path(lp))] = rec

    items = []
    identity_reports = []
    per_file_outcomes = []
    for fits_path, expected_kepid in zip(fits_paths, expected_kepids, strict=False):
        dm_rec = None
        if download_manifest is not None:
            dm_rec = verified_records_by_path.get(str(fits_path.resolve())) or verified_records_by_path.get(str(fits_path))  # noqa: E501
            if dm_rec is None:
                raise SystemExit(
                    f"Official pilot processing blocked: FITS not present in download manifest: {fits_path}"  # noqa: E501
                )
            if dm_rec.get("status") != "verified":
                raise SystemExit(
                    f"Official pilot processing blocked: download record not verified for {fits_path}: {dm_rec.get('status')}"  # noqa: E501
                )
            # checksum match
            actual_sha = __import__("astrotransit.data.fits_reader", fromlist=["sha256_file"]).sha256_file(fits_path)  # noqa: E501
            if actual_sha != dm_rec.get("sha256"):
                raise SystemExit(
                    f"Official pilot processing blocked: checksum mismatch for {fits_path}"
                )
            # expected/observed KEPID and quarter checks
            fv = dm_rec.get("fits_validation") or {}
            if fv.get("header_kepid") != int(dm_rec.get("requested_kepid")):
                raise SystemExit(f"Official pilot processing blocked: manifest/header KEPID mismatch for {fits_path}")  # noqa: E501
            if fv.get("header_quarter") != int(dm_rec.get("quarter")):
                raise SystemExit(f"Official pilot processing blocked: manifest/header quarter mismatch for {fits_path}")  # noqa: E501
            expected_kepid = int(dm_rec.get("requested_kepid"))

        if official_pilot and expected_kepid is None:
            raise SystemExit(
                "Official pilot processing requires an explicit expected KEPID for every FITS file "
                "or a verified download manifest record."
            )

        prep = preprocess_lightcurve_file(fits_path, prep_cfg, expected_kepid=expected_kepid)
        if download_manifest is not None and int(prep.kepid) != int(dm_rec.get("requested_kepid")):
            raise SystemExit(f"Official pilot processing blocked: preprocessed KEPID mismatch for {fits_path}")  # noqa: E501

        ident = (prep.summary or {}).get("target_identity_validation", {})
        identity_reports.append(
            {
                "fits": str(fits_path),
                "source_sha256": prep.source_sha256,
                "expected_kepid": expected_kepid,
                "observed_kepid": prep.kepid,
                "quarter": prep.quarter_header,
                "validated": bool(ident.get("validated", False)),
                "status": ident.get("status", "not_validated"),
                "download_manifest_record": {
                    "productFilename": dm_rec.get("productFilename") if dm_rec else None,
                    "quarter": dm_rec.get("quarter") if dm_rec else None,
                    "sha256": dm_rec.get("sha256") if dm_rec else None,
                    "status": dm_rec.get("status") if dm_rec else None,
                } if dm_rec else None,
            }
        )
        search_res = search_bls_from_preprocessing(prep, search_cfg)
        match_report = match_bls_candidates(search_res.candidates, koi, match_cfg)
        match_by_id = {r.candidate_id: r for r in match_report.results}
        for cand in search_res.candidates:
            items.append(
                {
                    "candidate": cand,
                    "preprocessed": prep,
                    "match_result": match_by_id.get(cand.candidate_id),
                }
            )
        outcome = {
            "fits": str(fits_path),
            "kepid": prep.kepid,
            "quarter": prep.quarter_header,
            "status": "processed",
            "n_candidates": len(search_res.candidates),
        }
        per_file_outcomes.append(outcome)
        # Persist progress for long runs; survives terminal disconnection.
        progress = {
            "completed": len(per_file_outcomes),
            "total": len(fits_paths),
            "last": outcome,
            "updated_utc": __import__("datetime").datetime.now(
                __import__("datetime").UTC
            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        try:
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            from astrotransit.pilot.manifests import atomic_write_json as _awj
            _awj(Path(args.out_dir) / "progress.json", progress)
        except Exception:
            pass
        print(
            f"[progress] {len(per_file_outcomes)}/{len(fits_paths)} "
            f"kepid={prep.kepid} quarter={prep.quarter_header}",
            flush=True,
        )

    mode = "official_pilot" if official_pilot else "non_pilot_experimental"

    # Build processing manifest before dataset finalization so checksums cover it.
    processing_manifest = None
    processing_manifest_path = None
    if download_manifest is not None:
        from astrotransit.pilot.acquisition import build_processing_manifest

        selected_records = []
        for fp in fits_paths:
            rec = verified_records_by_path.get(str(fp.resolve())) or verified_records_by_path.get(str(fp))  # noqa: E501
            if rec:
                selected_records.append(rec)
        processing_manifest = build_processing_manifest(
            download_manifest_path=dm_path,
            download_manifest_sha256=dm_integrity["actual_sha256"],
            selected_records=selected_records,
            processing_config={
                "dataset_config": ds_cfg.__dict__,
                "preprocessing_config": prep_cfg.__dict__,
                "search_config": search_cfg.__dict__,
                "matching_config": match_cfg.__dict__,
            },
            processing_software={"component": "astrotransit.pilot_workflow.process-local"},
            per_file_outcomes=per_file_outcomes,
            output_paths=[{"path": str(Path(args.out_dir)), "kind": "dataset_out_dir"}],
            excluded_or_failed=[],
        )
        processing_manifest_path = Path(args.out_dir) / "processing_manifest.json"

    report = build_dataset(
        items,
        dataset_config=ds_cfg,
        out_dir=args.out_dir,
        dataset_id=args.dataset_id,
        preprocessing_config=prep_cfg.__dict__,
        search_config=search_cfg.__dict__,
        matching_config=match_cfg.__dict__,
        official_pilot=official_pilot,
        input_identity_reports=identity_reports,
        processing_manifest=processing_manifest,
    )

    print(
        json.dumps(
            {
                "dataset_id": report.dataset_id,
                "out_dir": str(args.out_dir),
                "processing_mode": mode,
                "official_pilot": official_pilot,
                "counts": report.counts,
                "split_status": report.splits.get("status"),
                "warnings": report.warnings,
                "target_identity_mode": (
                    "validated"
                    if all(r.get("validated") for r in identity_reports)
                    else "unvalidated"
                ),
                "identity_reports": identity_reports,
                "download_manifest": str(dm_path) if dm_path else None,
                "download_manifest_sha256": dm_integrity["actual_sha256"] if dm_integrity else None,
                "processing_manifest": str(processing_manifest_path) if processing_manifest_path else None,  # noqa: E501
            },
            indent=2,
        )
    )
    return 0


def _release_run_lock(lock_path: Path, run_lock: dict[str, object]) -> None:
    """Release a run lock only if it belongs to this run.

    Called only after successful finalization. Never releases another run's lock.
    Preserves lock evidence on abnormal termination (not called on exceptions).
    """
    if not lock_path.exists():
        raise SystemExit(f"Run lock missing at successful completion: {lock_path}")
    try:
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"Refusing to release unreadable run lock {lock_path}: {exc}") from exc
    if existing.get("run_id") != run_lock.get("run_id"):
        raise SystemExit(
            f"Refusing to release run lock not owned by this run: {lock_path} "
            f"(expected run_id={run_lock.get('run_id')!r}, found={existing.get('run_id')!r})"
        )
    if existing.get("pid") != run_lock.get("pid"):
        raise SystemExit(
            f"Refusing to release run lock not owned by this PID: {lock_path} "
            f"(expected pid={run_lock.get('pid')!r}, found={existing.get('pid')!r})"
        )
    lock_path.unlink()


def _parallel_preprocess_worker(payload: dict[str, object]) -> dict[str, object]:
    """Process one FITS file and persist a verified checkpoint artifact.

    Returns small metadata only (no large arrays).
    """
    import time
    from pathlib import Path

    from astrotransit.data.fits_reader import sha256_file
    from astrotransit.pilot.manifests import atomic_write_json
    from astrotransit.preprocessing.checkpoint import (
        CheckpointError,
        artifact_id,
        artifact_paths,
        load_checkpoint,
        save_checkpoint,
    )
    from astrotransit.preprocessing.pipeline import (
        load_preprocessing_config,
        preprocess_lightcurve_file,
    )

    t0 = time.perf_counter()
    rec = payload["record"]  # type: ignore[index]
    out_dir = Path(str(payload["out_dir"]))
    cache_root = Path(str(payload["cache_root"]))
    prep_cfg = load_preprocessing_config(payload["preprocessing_config"])  # type: ignore[arg-type]
    fits_path = Path(str(rec["local_path"]))
    expected_kepid = int(rec["requested_kepid"])
    expected_quarter = int(rec["quarter"])
    expected_sha = str(rec["sha256"])

    timings: dict[str, float] = {}
    status = "recomputed"
    artifact_dir: str | None = None
    try:
        if not fits_path.exists():
            raise FileNotFoundError(f"Verified FITS missing: {fits_path}")
        t = time.perf_counter()
        actual_sha = sha256_file(fits_path)
        timings["checksum_s"] = time.perf_counter() - t
        if actual_sha != expected_sha:
            raise ValueError(f"Checksum mismatch for {fits_path}")
        fv = rec.get("fits_validation") or {}
        if int(fv.get("header_kepid")) != expected_kepid:
            raise ValueError(f"Manifest/header KEPID mismatch for {fits_path}")
        if int(fv.get("header_quarter")) != expected_quarter:
            raise ValueError(f"Manifest/header quarter mismatch for {fits_path}")

        art_id = artifact_id(
            source_sha256=expected_sha,
            expected_kepid=expected_kepid,
            quarter=expected_quarter,
            config=prep_cfg,
        )
        paths = artifact_paths(cache_root, art_id)
        artifact_dir = str(paths["dir"])

        # Cache hit only if valid artifact exists for full identity key.
        t = time.perf_counter()
        if paths["dir"].exists():
            try:
                cached = load_checkpoint(
                    cache_root,
                    expected_kepid=expected_kepid,
                    expected_quarter=expected_quarter,
                    expected_source_sha256=expected_sha,
                    config=prep_cfg,
                )
                timings["cache_load_s"] = time.perf_counter() - t
                if (
                    int(cached.kepid) != expected_kepid
                    or int(cached.quarter_header) != expected_quarter
                ):
                    raise CheckpointError("cached identity mismatch")
                status = "cache_hit"
            except Exception as exc:
                timings["cache_load_s"] = time.perf_counter() - t
                # Invalid/incomplete/incompatible cache is never silently accepted.
                raise CheckpointError(f"invalid_cache: {exc}") from exc
        else:
            timings["cache_load_s"] = time.perf_counter() - t
            status = "cache_miss"
            t = time.perf_counter()
            prep = preprocess_lightcurve_file(
                fits_path, prep_cfg, expected_kepid=expected_kepid
            )
            timings["preprocess_s"] = time.perf_counter() - t
            if int(prep.kepid) != expected_kepid:
                raise ValueError(f"Preprocessed KEPID mismatch for {fits_path}")
            if int(prep.quarter_header) != expected_quarter:
                raise ValueError(f"Preprocessed quarter mismatch for {fits_path}")
            t = time.perf_counter()
            artifact_dir = str(
                save_checkpoint(
                    prep,
                    cache_root=cache_root,
                    expected_kepid=expected_kepid,
                    expected_quarter=expected_quarter,
                    expected_source_sha256=expected_sha,
                )
            )
            timings["cache_write_s"] = time.perf_counter() - t
            status = "recomputed"

        # Persist per-file completion marker only after checkpoint is valid/present.
        marker = {
            "fits": str(fits_path),
            "source_sha256": expected_sha,
            "expected_kepid": expected_kepid,
            "quarter": expected_quarter,
            "status": status,
            "artifact_dir": artifact_dir,
            "timings_s": timings,
        }
        marker_dir = out_dir / "checkpoint_markers"
        marker_dir.mkdir(parents=True, exist_ok=True)
        marker_name = (
            f"kepid{expected_kepid:09d}_q{expected_quarter:02d}_{expected_sha[:12]}.json"
        )
        atomic_write_json(marker_dir / marker_name, marker)
        marker["ok"] = True
        marker["elapsed_s"] = time.perf_counter() - t0
        return marker
    except Exception as exc:
        return {
            "ok": False,
            "fits": str(rec.get("local_path")) if isinstance(rec, dict) else None,
            "source_sha256": rec.get("sha256") if isinstance(rec, dict) else None,
            "expected_kepid": rec.get("requested_kepid") if isinstance(rec, dict) else None,
            "quarter": rec.get("quarter") if isinstance(rec, dict) else None,
            "status": "invalid_cache" if "invalid_cache" in str(exc) else "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "timings_s": timings,
            "elapsed_s": time.perf_counter() - t0,
        }



def _cmd_process_unified_d008_parallel(args: argparse.Namespace) -> int:
    """Parallel, checkpointed D-008 unified processing (separate from sequential reference)."""
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from astrotransit.dataset import build_dataset, load_dataset_config
    from astrotransit.matching import load_matching_config, match_bls_candidates
    from astrotransit.pilot.acquisition import verify_download_manifest_integrity
    from astrotransit.pilot.manifests import atomic_write_json
    from astrotransit.preprocessing.checkpoint import artifact_id, artifact_paths, load_checkpoint
    from astrotransit.preprocessing.combined import combine_preprocessing_results
    from astrotransit.preprocessing.pipeline import load_preprocessing_config
    from astrotransit.search.bls import search_bls_from_preprocessing
    from astrotransit.search.config import load_search_config

    dm_path = Path(args.download_manifest)
    integrity = verify_download_manifest_integrity(
        dm_path, expected_sha256=getattr(args, "download_manifest_sha256", None)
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

    by_kepid: dict[int, list[dict]] = {}
    for rec in dm.get("products", []):
        if not isinstance(rec, dict) or rec.get("status") != "verified":
            continue
        kid = int(rec["requested_kepid"])
        by_kepid.setdefault(kid, []).append(rec)
    if not by_kepid:
        raise SystemExit("No verified records found in download manifest.")
    if getattr(args, "kepids", None):
        allow_kepids = {int(x) for x in args.kepids}
        by_kepid = {k: v for k, v in by_kepid.items() if k in allow_kepids}
        if not by_kepid:
            raise SystemExit("No verified records for requested --kepids.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".run_lock.json"
    if (out_dir / "processing_manifest.json").exists():
        raise SystemExit(
            f"Refusing to start: processing_manifest.json already exists in {out_dir}"
        )
    if lock_path.exists():
        try:
            existing_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(f"Refusing to start: unreadable run lock {lock_path}: {exc}") from exc
        other_pid = existing_lock.get("pid")
        pid_alive = False
        if isinstance(other_pid, int):
            try:
                os.kill(other_pid, 0)
                pid_alive = True
            except Exception:
                pid_alive = False
        if pid_alive:
            raise SystemExit(
                f"Refusing to start: active run lock owned by pid={other_pid} in {out_dir}"
            )
        raise SystemExit(
            f"Refusing to start: stale run lock exists in {out_dir} (pid={other_pid}). "
            "Quarantine/clean the output directory before relaunching."
        )
    run_lock = {
        "run_id": __import__("uuid").uuid4().hex,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "command": "process-unified-d008-parallel",
        "workers": int(args.workers),
        "created_utc": __import__("datetime")
        .datetime.now(__import__("datetime").UTC)
        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "out_dir": str(out_dir),
        "argv": list(__import__("sys").argv),
    }
    try:
        with lock_path.open("x", encoding="utf-8") as f:
            json.dump(run_lock, f, indent=2)
    except FileExistsError as exc:
        raise SystemExit(f"Refusing to start: run lock already exists: {lock_path}") from exc

    cache_root = (
        Path(args.checkpoint_dir)
        if getattr(args, "checkpoint_dir", None)
        else (out_dir / "preprocess_cache")
    )
    cache_root.mkdir(parents=True, exist_ok=True)

    # Build deterministic file list.
    file_recs: list[dict[str, object]] = []
    for kepid in sorted(by_kepid.keys()):
        for rec in sorted(
            by_kepid[kepid],
            key=lambda r: (int(r.get("quarter", -1)), str(r.get("productFilename", ""))),
        ):
            file_recs.append(rec)
    total_files = len(file_recs)

    worker_payloads = [
        {
            "record": rec,
            "out_dir": str(out_dir),
            "cache_root": str(cache_root),
            "preprocessing_config": args.preprocessing_config,
        }
        for rec in file_recs
    ]

    results_by_key: dict[tuple[int, int, str], dict[str, object]] = {}
    completed = 0
    failures: list[dict[str, object]] = []
    max_workers = max(1, int(args.workers))
    # Process-based workers for numerical stack isolation/CPU work.
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut_to_key = {}
        for payload in worker_payloads:
            rec = payload["record"]
            key = (int(rec["requested_kepid"]), int(rec["quarter"]), str(rec["sha256"]))
            fut_to_key[ex.submit(_parallel_preprocess_worker, payload)] = key
        for fut in as_completed(fut_to_key):
            key = fut_to_key[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {
                    "ok": False,
                    "expected_kepid": key[0],
                    "quarter": key[1],
                    "source_sha256": key[2],
                    "status": "failed",
                    "error": f"worker_exception: {type(exc).__name__}: {exc}",
                }
            if not res.get("ok"):
                failures.append(res)
                # fail fast but do not discard failure
                for f in fut_to_key:
                    f.cancel()
                raise SystemExit(f"Worker failure: {json.dumps(res, sort_keys=True)}")
            results_by_key[key] = res
            completed += 1
            atomic_write_json(
                out_dir / "progress.json",
                {
                    "stage": "preprocess_parallel",
                    "completed": completed,
                    "total": total_files,
                    "last": {
                        "kepid": res.get("expected_kepid"),
                        "quarter": res.get("quarter"),
                        "sha256": res.get("source_sha256"),
                        "status": res.get("status"),
                    },
                    "workers": max_workers,
                    "updated_utc": __import__("datetime")
                    .datetime.now(__import__("datetime").UTC)
                    .strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
            print(
                f"[progress] preprocess {completed}/{total_files} "
                f"kepid={res.get('expected_kepid')} quarter={res.get('quarter')} "
                f"status={res.get('status')}",
                flush=True,
            )

    # Deterministic per-KEPID unified discovery.
    items = []
    identity_reports = []
    per_file_outcomes = []
    for kepid in sorted(by_kepid.keys()):
        recs = sorted(
            by_kepid[kepid],
            key=lambda r: (int(r.get("quarter", -1)), str(r.get("productFilename", ""))),
        )
        prep_results = []
        for rec in recs:
            key = (int(rec["requested_kepid"]), int(rec["quarter"]), str(rec["sha256"]))
            res = results_by_key.get(key)
            if not res:
                raise SystemExit(f"Missing preprocessing result for {key}")
            art_id = artifact_id(
                source_sha256=rec["sha256"],
                expected_kepid=int(rec["requested_kepid"]),
                expected_quarter=int(rec["quarter"]),
                config=prep_cfg,
            )
            art_dir = artifact_paths(cache_root, art_id)["dir"]
            # Verify each artifact again before use.
            prep = load_checkpoint(
                cache_root,
                expected_kepid=int(rec["requested_kepid"]),
                expected_quarter=int(rec["quarter"]),
                expected_source_sha256=str(rec["sha256"]),
                config=prep_cfg,
            )
            if int(prep.kepid) != int(rec["requested_kepid"]):
                raise SystemExit(f"Checkpoint KEPID mismatch for {art_dir}")
            prep_results.append(prep)
            ident = (prep.summary or {}).get("target_identity_validation", {})
            identity_reports.append(
                {
                    "fits": str(rec.get("local_path")),
                    "source_sha256": prep.source_sha256,
                    "expected_kepid": int(rec["requested_kepid"]),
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
        for cand in search_res.candidates:
            items.append(
                {
                    "candidate": cand,
                    "preprocessed": combined,
                    "match_result": match_by_id.get(cand.candidate_id),
                }
            )
        for o in per_file_outcomes:
            if int(o["kepid"]) == int(kepid):
                o["n_candidates_unified_kepid"] = len(search_res.candidates)
                o["kepid_combine_s"] = combine_s
                o["kepid_bls_s"] = bls_s
                o["kepid_match_s"] = match_s
        atomic_write_json(
            out_dir / "progress.json",
            {
                "stage": "unified_search",
                "completed_kepids": len(
                    {
                        int(x["kepid"])
                        for x in per_file_outcomes
                        if x.get("n_candidates_unified_kepid") is not None
                    }
                ),
                "total_kepids": len(by_kepid),
                "last_kepid": kepid,
                "n_candidates_kepid": len(search_res.candidates),
                "timings_s": {"combine": combine_s, "bls": bls_s, "match": match_s},
                "updated_utc": __import__("datetime")
                .datetime.now(__import__("datetime").UTC)
                .strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        print(
            f"[progress] unified-search kepid={kepid} candidates={len(search_res.candidates)} "
            f"combine_s={combine_s:.3f} bls_s={bls_s:.3f} match_s={match_s:.3f}",
            flush=True,
        )

    from astrotransit.pilot.acquisition import build_processing_manifest

    selected_records = []
    for _kepid, recs in by_kepid.items():
        for rec in recs:
            selected_records.append(rec)
    processing_manifest = build_processing_manifest(
        download_manifest_path=dm_path,
        download_manifest_sha256=integrity["actual_sha256"],
        selected_records=selected_records,
        processing_config={
            "dataset_config": ds_cfg.__dict__,
            "preprocessing_config": prep_cfg.__dict__,
            "search_config": search_cfg.__dict__,
            "matching_config": match_cfg.__dict__,
            "discovery_mode": "unified_d008_parallel",
            "workers": max_workers,
            "checkpoint_dir": str(cache_root),
        },
        processing_software={
            "component": "astrotransit.pilot_workflow.process-unified-d008-parallel"
        },
        per_file_outcomes=per_file_outcomes,
        excluded_or_failed=failures,
    )

    report = build_dataset(
        items,
        dataset_config=ds_cfg,
        out_dir=args.out_dir,
        dataset_id=args.dataset_id,
        preprocessing_config=prep_cfg.__dict__,
        search_config=search_cfg.__dict__,
        matching_config=match_cfg.__dict__,
        official_pilot=True,
        input_identity_reports=identity_reports,
        processing_manifest=processing_manifest,
    )

    pm_path = out_dir / "processing_manifest.json"
    print(
        json.dumps(
            {
                "dataset_id": report.dataset_id,
                "out_dir": str(out_dir),
                "processing_mode": "official_pilot",
                "official_pilot": True,
                "discovery_mode": "unified_d008_parallel",
                "workers": max_workers,
                "counts": report.counts,
                "split_status": report.splits.get("status"),
                "warnings": report.warnings,
                "n_failures": len(failures),
                "processing_manifest": str(pm_path),
            },
            indent=2,
        )
    )
    _release_run_lock(lock_path, run_lock)
    return 0

def _cmd_process_unified_d008(args: argparse.Namespace) -> int:
    """Official D-008 unified multi-quarter BLS discovery from verified download manifest."""
    from astrotransit.dataset import build_dataset, load_dataset_config
    from astrotransit.matching import load_matching_config, match_bls_candidates
    from astrotransit.pilot.acquisition import verify_download_manifest_integrity
    from astrotransit.pilot.manifests import atomic_write_json
    from astrotransit.preprocessing.combined import combine_preprocessing_results
    from astrotransit.preprocessing.pipeline import (
        load_preprocessing_config,
        preprocess_lightcurve_file,
    )
    from astrotransit.search.bls import search_bls_from_preprocessing
    from astrotransit.search.config import load_search_config

    dm_path = Path(args.download_manifest)
    integrity = verify_download_manifest_integrity(dm_path, expected_sha256=getattr(args, "download_manifest_sha256", None))  # noqa: E501
    if not integrity["ok"]:
        raise SystemExit(f"Download manifest integrity check failed: {integrity['errors']}; actual_sha256={integrity['actual_sha256']}")  # noqa: E501
    dm = integrity["manifest"]

    ds_cfg = load_dataset_config(args.dataset_config)
    prep_cfg = load_preprocessing_config(args.preprocessing_config)
    search_cfg = load_search_config(args.search_config)
    match_cfg = load_matching_config(args.matching_config)
    koi = Path(args.koi_catalogue)
    if not koi.exists():
        raise SystemExit(f"KOI catalogue not found: {koi}")

    # group verified records by kepid
    by_kepid: dict[int, list[dict]] = {}
    for rec in dm.get("products", []):
        if not isinstance(rec, dict) or rec.get("status") != "verified":
            continue
        kid = int(rec["requested_kepid"])
        by_kepid.setdefault(kid, []).append(rec)
    if not by_kepid:
        raise SystemExit("No verified records found in download manifest.")

    # optional kepid filter
    allow_kepids = None
    if getattr(args, "kepids", None):
        allow_kepids = {int(x) for x in args.kepids}
        by_kepid = {k: v for k, v in by_kepid.items() if k in allow_kepids}
        if not by_kepid:
            raise SystemExit("No verified records for requested --kepids.")

    items = []
    identity_reports = []
    per_file_outcomes = []
    fits_processed = 0
    total_files = sum(len(v) for v in by_kepid.values())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Single-run safeguard: exclusive lock + output ownership validation.
    lock_path = out_dir / ".run_lock.json"
    if (out_dir / "processing_manifest.json").exists():
        raise SystemExit(f"Refusing to start: processing_manifest.json already exists in {out_dir}")
    if lock_path.exists():
        try:
            existing_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(f"Refusing to start: unreadable run lock {lock_path}: {exc}") from exc
        other_pid = existing_lock.get("pid")
        pid_alive = False
        if isinstance(other_pid, int):
            try:
                os.kill(other_pid, 0)
                pid_alive = True
            except Exception:
                pid_alive = False
        if pid_alive:
            raise SystemExit(
                f"Refusing to start: active run lock owned by pid={other_pid} in {out_dir}"
            )
        raise SystemExit(
            f"Refusing to start: stale run lock exists in {out_dir} (pid={other_pid}). "
            "Quarantine/clean the output directory before relaunching."
        )
    run_lock = {
        "run_id": __import__("uuid").uuid4().hex,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "command": "process-unified-d008",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "out_dir": str(out_dir),
        "argv": list(__import__("sys").argv),
    }
    try:
        with lock_path.open("x", encoding="utf-8") as f:
            json.dump(run_lock, f, indent=2)
    except FileExistsError as exc:
        raise SystemExit(f"Refusing to start: run lock already exists: {lock_path}") from exc

    for kepid in sorted(by_kepid.keys()):
        recs = sorted(by_kepid[kepid], key=lambda r: (int(r.get("quarter", -1)), str(r.get("productFilename", ""))))  # noqa: E501
        prep_results = []
        for rec in recs:
            fits_path = Path(rec["local_path"])
            if not fits_path.exists():
                raise SystemExit(f"Verified FITS missing: {fits_path}")
            actual_sha = __import__("astrotransit.data.fits_reader", fromlist=["sha256_file"]).sha256_file(fits_path)  # noqa: E501
            if actual_sha != rec.get("sha256"):
                raise SystemExit(f"Checksum mismatch for {fits_path}")
            fv = rec.get("fits_validation") or {}
            if fv.get("header_kepid") != int(rec.get("requested_kepid")):
                raise SystemExit(f"Manifest/header KEPID mismatch for {fits_path}")
            if fv.get("header_quarter") != int(rec.get("quarter")):
                raise SystemExit(f"Manifest/header quarter mismatch for {fits_path}")

            prep = preprocess_lightcurve_file(fits_path, prep_cfg, expected_kepid=int(rec["requested_kepid"]))  # noqa: E501
            if int(prep.kepid) != int(rec["requested_kepid"]):
                raise SystemExit(f"Preprocessed KEPID mismatch for {fits_path}")
            prep_results.append(prep)
            ident = (prep.summary or {}).get("target_identity_validation", {})
            identity_reports.append({
                "fits": str(fits_path),
                "source_sha256": prep.source_sha256,
                "expected_kepid": int(rec["requested_kepid"]),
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
            })
            fits_processed += 1
            per_file_outcomes.append({
                "fits": str(fits_path),
                "kepid": prep.kepid,
                "quarter": prep.quarter_header,
                "status": "preprocessed",
                "n_candidates": None,
            })
            try:
                atomic_write_json(out_dir / "progress.json", {
                    "stage": "preprocess",
                    "completed": fits_processed,
                    "total": total_files,
                    "last": {"fits": str(fits_path), "kepid": prep.kepid, "quarter": prep.quarter_header},  # noqa: E501
                    "updated_utc": __import__("datetime").datetime.now(__import__("datetime").UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: E501
                })
            except Exception:
                pass
            print(f"[progress] preprocess {fits_processed}/{total_files} kepid={prep.kepid} quarter={prep.quarter_header}", flush=True)  # noqa: E501

        combined = combine_preprocessing_results(prep_results)
        search_res = search_bls_from_preprocessing(combined, search_cfg)
        match_report = match_bls_candidates(search_res.candidates, koi, match_cfg)
        match_by_id = {r.candidate_id: r for r in match_report.results}
        for cand in search_res.candidates:
            items.append({
                "candidate": cand,
                "preprocessed": combined,
                "match_result": match_by_id.get(cand.candidate_id),
            })
        # update outcomes for this kepid
        for o in per_file_outcomes:
            if int(o["kepid"]) == int(kepid) and o["status"] == "preprocessed":
                o["status"] = "processed_unified_d008"
                o["n_candidates_unified_kepid"] = len(search_res.candidates)
        try:
            atomic_write_json(out_dir / "progress.json", {
                "stage": "unified_search",
                "completed_kepids": len({int(x["kepid"]) for x in per_file_outcomes if x.get("status") == "processed_unified_d008"}),  # noqa: E501
                "total_kepids": len(by_kepid),
                "last_kepid": kepid,
                "n_candidates_kepid": len(search_res.candidates),
                "updated_utc": __import__("datetime").datetime.now(__import__("datetime").UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: E501
            })
        except Exception:
            pass
        print(f"[progress] unified-search kepid={kepid} candidates={len(search_res.candidates)}", flush=True)  # noqa: E501

    # processing manifest
    from astrotransit.pilot.acquisition import build_processing_manifest
    selected_records = []
    for _kepid, recs in by_kepid.items():
        for rec in recs:
            selected_records.append(rec)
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
        },
        processing_software={"component": "astrotransit.pilot_workflow.process-unified-d008"},
        per_file_outcomes=per_file_outcomes,
        output_paths=[{"path": str(out_dir), "kind": "dataset_out_dir"}],
        excluded_or_failed=[],
    )

    report = build_dataset(
        items,
        dataset_config=ds_cfg,
        out_dir=args.out_dir,
        dataset_id=args.dataset_id,
        preprocessing_config=prep_cfg.__dict__,
        search_config=search_cfg.__dict__,
        matching_config=match_cfg.__dict__,
        official_pilot=True,
        input_identity_reports=identity_reports,
        processing_manifest=processing_manifest,
    )

    pm_path = out_dir / "processing_manifest.json"
    print(json.dumps({
        "dataset_id": report.dataset_id,
        "out_dir": str(out_dir),
        "processing_mode": "official_pilot_unified_d008",
        "official_pilot": True,
        "counts": report.counts,
        "split_status": report.splits.get("status"),
        "warnings": report.warnings,
        "download_manifest": str(dm_path),
        "download_manifest_sha256": integrity["actual_sha256"],
        "processing_manifest": str(pm_path),
    }, indent=2))
    _release_run_lock(lock_path, run_lock)
    return 0


def _cmd_retry_mast_availability(args: argparse.Namespace) -> int:
    if not args.authorize_mast_query:
        raise SystemExit(
            "MAST retry query blocked: pass --authorize-mast-query to explicitly authorize "
            "metadata-only network query. No query performed."
        )
    from astrotransit.data.mast_client import retry_kepid_in_availability_manifest

    manifest = retry_kepid_in_availability_manifest(
        args.manifest,
        int(args.kepid),
        max_attempts=args.max_attempts,
        backoff_base_seconds=args.backoff_base_seconds,
        authorized=True,
    )
    updated = next(r for r in manifest["results"] if int(r["kepid"]) == int(args.kepid))
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "kepid": int(args.kepid),
                "query_status": updated.get("query_status"),
                "retry": updated.get("retry"),
            },
            indent=2,
        )
    )
    return 0


def _cmd_audit_mast_availability(args: argparse.Namespace) -> int:
    from astrotransit.pilot.availability_audit import (
        audit_availability_manifest,
        write_audit_reports,
    )

    report = audit_availability_manifest(args.manifest)
    paths = write_audit_reports(report, args.out_dir, args.base_name)
    print(
        json.dumps(
            {
                "json_report": paths["json"],
                "markdown_report": paths["markdown"],
                "summary": report["summary"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_readiness_report(args: argparse.Namespace) -> int:
    from astrotransit.pilot.diagnostics import build_readiness_report

    out = Path(args.out)
    report = build_readiness_report(
        selection_manifest=Path(args.selection_manifest) if args.selection_manifest else None,
        availability_manifest=(
            Path(args.availability_manifest) if args.availability_manifest else None
        ),
        download_manifest=Path(args.download_manifest) if args.download_manifest else None,
        processing_manifest=Path(args.processing_manifest) if args.processing_manifest else None,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(out), "summary": report.get("summary", {})}, indent=2))
    return 0



def _cmd_build_acquisition_plan(args: argparse.Namespace) -> int:
    from astrotransit.pilot.acquisition import build_acquisition_plan
    from astrotransit.pilot.manifests import atomic_write_json

    out = Path(args.out)
    plan = build_acquisition_plan(
        selection_manifest_path=Path(args.selection_manifest),
        availability_manifest_path=Path(args.availability_manifest),
        output_dir=out.parent,
    )
    out = Path(args.out)
    atomic_write_json(out, plan)
    print(json.dumps({"plan": str(out), "summary": plan["summary"]}, indent=2))
    return 0


def _cmd_run_acquisition(args: argparse.Namespace) -> int:
    from astrotransit.pilot.acquisition import execute_acquisition_plan

    if not args.authorize_download:
        raise SystemExit(
            "Acquisition blocked: pass --authorize-download to explicitly authorize MAST FITS downloads."  # noqa: E501
        )
    manifest = execute_acquisition_plan(
        plan_path=Path(args.plan),
        raw_dir=Path(args.raw_dir),
        download_manifest_path=Path(args.download_manifest),
        authorized=True,
        max_attempts=args.max_attempts,
        backoff_base_seconds=args.backoff_base_seconds,
        timeout=args.timeout,
    )
    print(json.dumps({"download_manifest": str(args.download_manifest), "summary": manifest["summary"]}, indent=2))  # noqa: E501
    return 0


def _cmd_acquire_pilot_30(args: argparse.Namespace) -> int:
    """Official reproducible 30-KEPID pilot acquisition workflow."""
    from astrotransit.data.mast_client import inspect_kepler_long_cadence_availability
    from astrotransit.pilot.acquisition import build_acquisition_plan, execute_acquisition_plan
    from astrotransit.pilot.availability_audit import (
        audit_availability_manifest,
        write_audit_reports,
    )
    from astrotransit.pilot.manifests import atomic_write_json, write_availability_manifest

    ts = __import__("datetime").datetime.now(__import__("datetime").UTC).strftime("%Y%m%dT%H%M%SZ")
    selection_path = Path(args.selection_manifest)
    if not selection_path.exists():
        raise SystemExit(f"Selection manifest not found: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    sel_kepids = [int(t["kepid"]) for t in selection.get("targets", [])]
    if len(sel_kepids) != 30:
        raise SystemExit(f"Expected 30 approved targets, got {len(sel_kepids)}")

    # Refresh availability if requested/authorized
    availability_path = Path(args.availability_manifest)
    if args.refresh_availability:
        if not args.authorize_mast_query:
            raise SystemExit("Refreshing availability requires --authorize-mast-query")
        results = [inspect_kepler_long_cadence_availability(k) for k in sel_kepids]
        avail_payload = {
            "selection_manifest": str(selection_path),
            "query_authorized": True,
            "refreshed_utc": ts,
            "results": results,
            "summary": {
                "targets": len(results),
                "ok": sum(1 for r in results if r.get("query_status") == "ok"),
                "errors": sum(1 for r in results if r.get("query_status") != "ok"),
            },
        }
        write_availability_manifest(availability_path, avail_payload)
    if not availability_path.exists():
        raise SystemExit(f"Availability manifest not found: {availability_path}")

    # Audit
    audit_report = audit_availability_manifest(availability_path)
    audit_paths = write_audit_reports(audit_report, Path(args.report_dir), f"{ts}_mast_availability_audit")  # noqa: E501

    # Plan
    plan = build_acquisition_plan(
        selection_manifest_path=selection_path,
        availability_manifest_path=availability_path,
    )
    plan_path = Path(args.plan_out) if args.plan_out else Path(args.output_dir) / f"pilot_acquisition_plan_{ts}.json"  # noqa: E501
    atomic_write_json(plan_path, plan)

    if not args.authorize_download:
        print(json.dumps({
            "status": "planned_only",
            "plan": str(plan_path),
            "audit_json": audit_paths["json"],
            "audit_md": audit_paths["markdown"],
            "summary": plan["summary"],
            "note": "Downloads not authorized; pass --authorize-download to execute.",
        }, indent=2))
        return 0

    dm_path = Path(args.download_manifest_out) if args.download_manifest_out else Path(args.output_dir) / f"pilot_download_manifest_{ts}.json"  # noqa: E501
    dm = execute_acquisition_plan(
        plan_path=plan_path,
        raw_dir=Path(args.raw_dir),
        download_manifest_path=dm_path,
        authorized=True,
        max_attempts=args.max_attempts,
        backoff_base_seconds=args.backoff_base_seconds,
        timeout=args.timeout,
    )
    print(json.dumps({
        "status": "acquired",
        "plan": str(plan_path),
        "download_manifest": str(dm_path),
        "audit_json": audit_paths["json"],
        "audit_md": audit_paths["markdown"],
        "plan_summary": plan["summary"],
        "download_summary": dm["summary"],
    }, indent=2))
    return 0

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("select-targets", help="Select 30 pilot KEPIDs deterministically (offline)")
    s.add_argument("--koi-snapshot", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n-targets", type=int, default=30)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=_cmd_select)

    a = sub.add_parser(
        "inspect-mast-availability", help="MAST metadata query (requires explicit auth)"
    )
    a.add_argument("--selection-manifest", required=True)
    a.add_argument("--out", required=True)
    a.add_argument(
        "--authorize-mast-query",
        action="store_true",
        help="Explicitly authorize metadata-only MAST query",
    )
    a.set_defaults(func=_cmd_inspect_availability)

    v = sub.add_parser(
        "validate-local-fits", help="Validate local FITS readability/headers (offline)"
    )
    v.add_argument("--fits", required=True)
    v.add_argument(
        "--expected-kepid",
        type=int,
        default=None,
        help="Optional trusted target KEPID; when provided, header identity is validated.",
    )
    v.set_defaults(func=_cmd_validate_local)

    pl = sub.add_parser("process-local", help="Process already-existing local FITS files (offline)")
    pl.add_argument(
        "--fits",
        nargs="+",
        action="extend",
        required=False,
        default=None,
        help="FITS paths; if omitted with --download-manifest, verified manifest inputs are used.",
    )
    pl.add_argument("--koi-catalogue", required=True)
    pl.add_argument("--out-dir", required=True)
    pl.add_argument("--dataset-config", default="dataset")
    pl.add_argument("--preprocessing-config", default="preprocessing")
    pl.add_argument("--search-config", default="search")
    pl.add_argument("--matching-config", default="matching")
    pl.add_argument("--dataset-id", default=None)
    pl.add_argument(
        "--expected-kepid",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Trusted expected KEPID(s). Provide one value per --fits in order; "
            "when supplied, FITS header identity is validated before processing."
        ),
    )
    pl.add_argument(
        "--target-manifest",
        default=None,
        help=(
            "Optional trusted manifest with explicit file->KEPID mapping. "
            "Ambiguous mappings are rejected; filename is not used as identity."
        ),
    )
    pl.add_argument(
        "--non-pilot-experimental",
        action="store_true",
        help=(
            "Allow non-official experimental processing without full pilot identity enforcement. "
            "Cannot write to official pilot output directories. Not for official 30-KEPID pilot."
        ),
    )
    pl.add_argument(
        "--download-manifest",
        default=None,
        help="Verified pilot download manifest (required for official pilot processing).",
    )
    pl.add_argument(
        "--download-manifest-sha256",
        default=None,
        help="Expected SHA-256 of --download-manifest for integrity verification.",
    )
    pl.set_defaults(func=_cmd_process_local)

    rr = sub.add_parser(
        "retry-mast-availability",
        help="Retry a single KEPID MAST availability query (requires explicit auth)",
    )
    rr.add_argument("--manifest", required=True)
    rr.add_argument("--kepid", type=int, required=True)
    rr.add_argument("--max-attempts", type=int, default=3)
    rr.add_argument("--backoff-base-seconds", type=float, default=1.0)
    rr.add_argument(
        "--authorize-mast-query",
        action="store_true",
        help="Explicitly authorize metadata-only MAST query",
    )
    rr.set_defaults(func=_cmd_retry_mast_availability)

    am = sub.add_parser(
        "audit-mast-availability",
        help="Audit MAST availability manifest (offline)",
    )
    am.add_argument("--manifest", required=True)
    am.add_argument("--out-dir", default="reports/experiments")
    am.add_argument("--base-name", default="2026-11-28_mast_availability_audit")
    am.set_defaults(func=_cmd_audit_mast_availability)

    r = sub.add_parser(
        "readiness-report", help="Generate pilot readiness report from manifests (offline)"
    )
    r.add_argument("--selection-manifest", default=None)
    r.add_argument("--availability-manifest", default=None)
    r.add_argument("--download-manifest", default=None)
    r.add_argument("--processing-manifest", default=None)
    r.add_argument("--out", required=True)
    r.set_defaults(func=_cmd_readiness_report)

    bap = sub.add_parser("build-acquisition-plan", help="Build deterministic acquisition plan (offline)")  # noqa: E501
    bap.add_argument("--selection-manifest", required=True)
    bap.add_argument("--availability-manifest", required=True)
    bap.add_argument("--out", required=True)
    bap.set_defaults(func=_cmd_build_acquisition_plan)

    ra = sub.add_parser("run-acquisition", help="Execute acquisition plan (requires --authorize-download)")  # noqa: E501
    ra.add_argument("--plan", required=True)
    ra.add_argument("--raw-dir", default="data/raw/kepler")
    ra.add_argument("--download-manifest", required=True)
    ra.add_argument("--max-attempts", type=int, default=3)
    ra.add_argument("--backoff-base-seconds", type=float, default=1.0)
    ra.add_argument("--timeout", type=float, default=180.0)
    ra.add_argument("--authorize-download", action="store_true")
    ra.set_defaults(func=_cmd_run_acquisition)

    ap = sub.add_parser("acquire-pilot-30", help="Official 30-KEPID acquisition workflow")
    ap.add_argument("--selection-manifest", default="data/manifests/pilot_selection_30_2026-11-28.json")  # noqa: E501
    ap.add_argument("--availability-manifest", default="data/manifests/pilot_mast_availability_30.json")  # noqa: E501
    ap.add_argument("--output-dir", default="data/manifests")
    ap.add_argument("--report-dir", default="reports/experiments")
    ap.add_argument("--raw-dir", default="data/raw/kepler")
    ap.add_argument("--plan-out", default=None)
    ap.add_argument("--download-manifest-out", default=None)
    ap.add_argument("--refresh-availability", action="store_true")
    ap.add_argument("--authorize-mast-query", action="store_true")
    ap.add_argument("--authorize-download", action="store_true")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--backoff-base-seconds", type=float, default=1.0)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.set_defaults(func=_cmd_acquire_pilot_30)

    ud = sub.add_parser("process-unified-d008", help="Official D-008 unified multi-quarter processing from verified download manifest")  # noqa: E501
    ud.add_argument("--download-manifest", required=True)
    ud.add_argument("--download-manifest-sha256", default=None)
    ud.add_argument("--koi-catalogue", required=True)
    ud.add_argument("--out-dir", required=True)
    ud.add_argument("--dataset-id", default=None)
    ud.add_argument("--dataset-config", default="dataset")
    ud.add_argument("--preprocessing-config", default="preprocessing")
    ud.add_argument("--search-config", default="search")
    ud.add_argument("--matching-config", default="matching")
    ud.add_argument("--kepids", nargs="*", default=None, help="Optional subset of KEPIDs to process")  # noqa: E501
    ud.set_defaults(func=_cmd_process_unified_d008)

    udp = sub.add_parser("process-unified-d008-parallel", help="Parallel checkpointed D-008 unified processing from verified download manifest (no MAST)")  # noqa: E501
    udp.add_argument("--download-manifest", required=True)
    udp.add_argument("--download-manifest-sha256", default=None)
    udp.add_argument("--koi-catalogue", required=True)
    udp.add_argument("--out-dir", required=True)
    udp.add_argument("--dataset-id", default=None)
    udp.add_argument("--dataset-config", default="dataset")
    udp.add_argument("--preprocessing-config", default="preprocessing")
    udp.add_argument("--search-config", default="search")
    udp.add_argument("--matching-config", default="matching")
    udp.add_argument("--kepids", nargs="*", type=int, default=None, help="Optional subset of KEPIDs to process")  # noqa: E501
    udp.add_argument("--workers", type=int, default=2, help="Process workers (default: 2)")
    udp.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Checkpoint/cache root (default: <out-dir>/preprocess_cache)",
    )
    udp.set_defaults(func=_cmd_process_unified_d008_parallel)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
