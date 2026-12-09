"""Automatic NASA MAST target retrieval service (Phase 13).

Implements target search, availability inspection, product retrieval and
automatic target analysis. Retrieval reuses the existing MAST client
(identity validation, checksum verification, FITS identity validation) and the
existing Phase 11 analysis orchestration (run_fits_analysis per retrieved
file). No separate scientific pipeline is introduced.

Safety rules enforced here:
- A requested KEPID is never trusted from search results; product identity is
  revalidated from productFilename/dataURI and from FITS header KEPLERID.
- Mismatched, conflicting, missing or unparseable product identities are
  recorded and never selected for download.
- Duplicate products (same sha256) are skipped, not re-downloaded.
- Retrieval is user-initiated (automatic analysis endpoint) and limited by
  explicit configuration; it is not a bulk-download path.
"""

from __future__ import annotations

import hashlib
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from ..core.config import settings
from ..core.public_demo import require_execution_enabled
from . import analysis as _analysis_service

# Curated examples: real KEPIDs verified in project manifests
# (data/manifests/pilot_selection_30_2026-11-28.json).
CURATED_TARGETS: list[int] = [10748393, 11074178, 12058931, 12643589]

_KEPID_RE = re.compile(r"^kic\s+(\d+)$", re.IGNORECASE)
_INT_RE = re.compile(r"^(\d+)$")

# Bounded concurrency for MAST downloads (default 1; see settings).
_RETRIEVAL_SEMAPHORE = threading.BoundedSemaphore(
    max(1, int(settings.mast_max_concurrent_jobs))
)


class TargetInputError(ValueError):
    """Invalid user input."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "invalid_input",
        context: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.context = context or {}


class TargetAvailabilityError(RuntimeError):
    """MAST availability query failed or target has no products."""


class TargetRetrievalDisabled(RuntimeError):
    """Public MAST retrieval is disabled in configuration."""


class TargetLimitError(RuntimeError):
    """Requested product count exceeds configured limit."""


def _parse_kepid_query(query: str) -> int | None:
    s = (query or "").strip()
    m = _KEPID_RE.match(s)
    if m:
        return int(m.group(1))
    m = _INT_RE.match(s)
    if m:
        return int(m.group(1))
    return None


def _require_public_retrieval_enabled() -> None:
    # Phase 23B: public demo mode fails closed before any MAST query,
    # download, analysis, or job creation, regardless of the MAST toggle.
    require_execution_enabled("mast_retrieval")
    if not settings.mast_public_retrieval_enabled:
        raise TargetRetrievalDisabled(
            "Public MAST retrieval is disabled by configuration. "
            "Enable mast_public_retrieval_enabled to run target analysis."
        )


_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\s\\/:*?\"<>|]+\\)*[^\s\\/:*?\"<>|]*")
_UNIX_PATH_RE = re.compile(r"(?:/[^\s\"'<>]+)+")


def _safe_error(exc: BaseException) -> str:
    """Return an error string with local filesystem paths removed.

    Frontend responses must never expose local paths, so any absolute
    Windows/Unix-looking path substring is replaced with ``<path>``.
    """
    msg = str(exc)
    msg = _WIN_PATH_RE.sub("<path>", msg)
    msg = _UNIX_PATH_RE.sub("<path>", msg)
    return msg[:500]


def _resolve_manifest_path(file_rec_path: str) -> Path:
    """Resolve a manifest file path (may be project-relative) to a Path."""
    p = Path(file_rec_path)
    if p.is_absolute():
        return p
    return Path(settings.project_root) / p


def _availability_from_mast(kepid: int) -> dict[str, Any]:
    """Query MAST availability (no download) and map to a response dict.

    Raises TargetAvailabilityError if the query fails.
    """
    from astrotransit.data.mast_client import (
        inspect_kepler_long_cadence_availability_with_retry,
    )

    try:
        info = inspect_kepler_long_cadence_availability_with_retry(
            kepid, max_attempts=3
        )
    except Exception as exc:
        raise TargetAvailabilityError(f"MAST availability query failed: {exc}") from exc

    if info.get("query_status") != "ok":
        raise TargetAvailabilityError(
            info.get("error") or "MAST availability query failed"
        )

    products: list[dict[str, Any]] = []
    quarters: set[int] = set()
    identity_issues: list[dict[str, Any]] = []
    n_match = 0
    for row in info.get("products", []):
        prod = {
            "obs_id": row.get("obs_id"),
            "product_filename": row.get("productFilename"),
            "quarter": row.get("quarter"),
            "description": row.get("description"),
            "size_bytes": row.get("size"),
            "identity_status": row.get("identity_status"),
            "product_kepid": row.get("product_kepid"),
        }
        products.append(prod)
        if row.get("identity_status") == "match":
            n_match += 1
            q = row.get("quarter")
            if q is not None:
                quarters.add(int(q))
        else:
            identity_issues.append(
                {
                    "product_filename": prod["product_filename"],
                    "data_uri": row.get("dataURI"),
                    "identity_status": prod["identity_status"],
                    "product_kepid": prod["product_kepid"],
                }
            )
    return {
        "kepid": int(kepid),
        "query_status": "ok",
        "products_found": len(products),
        "identity_matching_products": n_match,
        "quarters_available": sorted(quarters),
        "products": products,
        "identity_issues": identity_issues,
        "notes": [],
    }


def get_target_availability(kepid: int) -> dict[str, Any]:
    """Return MAST availability information for a KEPID (no download)."""
    if not isinstance(kepid, int) or kepid <= 0:
        raise TargetInputError(
            f"kepid must be a positive integer, got {kepid!r}",
            error_type="invalid_kepid",
        )
    _require_public_retrieval_enabled()
    return _availability_from_mast(kepid)


def _curated_example(kepid: int) -> dict[str, Any]:
    return {
        "kepid": int(kepid),
        "label": f"KEPID {kepid}",
        "verified_target": True,
        "notes": ["Curated example (verified in project manifests)"],
    }


def search_targets(query: str) -> dict[str, Any]:
    """Search targets by KEPID/KIC identifier.

    Text search is not supported; only KEPID/KIC identifiers are accepted.
    Curated examples are always returned.
    """
    # Phase 23B: in public demo mode target search is disabled outright
    # (it would otherwise trigger an outbound MAST availability query).
    require_execution_enabled("target_search")
    q = (query or "").strip()
    kepid = _parse_kepid_query(q)
    curated = [_curated_example(t) for t in CURATED_TARGETS]
    if kepid is None:
        return {"query": q, "results": [], "curated_examples": curated}
    if not isinstance(kepid, int) or kepid <= 0:
        raise TargetInputError(
            f"Invalid KEPID in query: {q!r}", error_type="invalid_kepid"
        )
    if not settings.mast_public_retrieval_enabled:
        return {
            "query": q,
            "results": [
                {
                    "kepid": kepid,
                    "label": f"KEPID {kepid}",
                    "verified_target": False,
                    "notes": ["Public MAST retrieval is disabled by configuration"],
                }
            ],
            "curated_examples": curated,
        }
    try:
        avail = _availability_from_mast(kepid)
    except TargetAvailabilityError as exc:
        return {
            "query": q,
            "results": [
                {
                    "kepid": kepid,
                    "label": f"KEPID {kepid}",
                    "verified_target": False,
                    "notes": [f"Target lookup failed: {exc}"],
                }
            ],
            "curated_examples": curated,
        }
    if avail["quarters_available"]:
        return {
            "query": q,
            "results": [
                {
                    "kepid": kepid,
                    "label": f"KEPID {kepid}",
                    "verified_target": True,
                    "notes": [f"{len(avail['quarters_available'])} quarters available"],
                }
            ],
            "curated_examples": curated,
        }
    return {
        "query": q,
        "results": [
            {
                "kepid": kepid,
                "label": f"KEPID {kepid}",
                "verified_target": False,
                "notes": ["No Kepler long-cadence observations found"],
            }
        ],
        "curated_examples": curated,
    }


def _notify(stage_callback: Any, stage: str, detail: dict[str, Any]) -> None:
    """Invoke an optional stage callback; failures never affect retrieval."""
    if stage_callback is None:
        return
    try:
        stage_callback(stage, detail)
    except Exception:  # noqa: BLE001 - observer must not break retrieval
        pass


def _retrieve_internal(
    kepid: int,
    quarters: list[int] | None,
    stage_callback: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int], dict[str, Any]]:
    require_execution_enabled("mast_retrieval")
    # Bounded concurrency: downloads are serialized per configured limit.
    with _RETRIEVAL_SEMAPHORE:
        return _retrieve_internal_impl(kepid, quarters, stage_callback=stage_callback)


def _classify_failure(message: str) -> str:
    low = message.lower()
    if "checksum" in low:
        return "checksum_failed"
    if "keplerid" in low or "identity" in low or "mismatch" in low:
        return "fits_identity_rejected"
    return "download_failed"


def _retrieve_internal_impl(
    kepid: int,
    quarters: list[int] | None,
    stage_callback: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int], dict[str, Any]]:
    """Retrieve and validate FITS files for a KEPID.

    Returns (file_records, failures, selected_quarters, avail_stats).
    file_records entries carry an internal "path" key (stripped before
    returning responses). avail_stats carries discovery counts from the
    availability query (products discovered / identity-rejected).
    """
    _require_public_retrieval_enabled()
    avail = _availability_from_mast(kepid)
    avail_stats = {
        "products_discovered": int(avail.get("products_found", 0)),
        "products_rejected_identity": len(avail.get("identity_issues", []) or []),
    }
    avail_quarters = list(avail["quarters_available"])
    if quarters is None:
        selected = sorted(avail_quarters)
    else:
        selected = []
        for q in quarters:
            if not isinstance(q, int) or q <= 0:
                raise TargetInputError(
                    f"quarters must be positive integers, got {q!r}", error_type="invalid_quarter"
                )
            if q not in avail_quarters:
                raise TargetInputError(
                    f"Quarter {q} is not available for KEPID {kepid}; available: {avail_quarters}",
                    error_type="invalid_quarter",
                )
            selected.append(int(q))
    selected = sorted(set(selected))
    if not selected:
        return [], [], [], avail_stats

    if len(selected) > int(settings.mast_max_products_per_target):
        raise TargetLimitError(
            f"Requested {len(selected)} products exceeds configured limit "
            f"{settings.mast_max_products_per_target}"
        )

    from astrotransit.data.mast_client import fetch_kepler_lightcurve

    files: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    seen_sha: set[str] = set()

    for q_index, quarter in enumerate(selected):
        _notify(
            stage_callback,
            "retrieving",
            {
                "quarter": int(quarter),
                "quarter_index": q_index + 1,
                "quarter_count": len(selected),
            },
        )
        try:
            manifest = fetch_kepler_lightcurve(
                kepid, int(quarter), authorized=True
            )
        except Exception as exc:
            msg = _safe_error(exc)
            failures.append(
                {
                    "quarter": int(quarter),
                    "status": "failed",
                    "failure_kind": _classify_failure(msg),
                    "error": msg,
                }
            )
            continue

        try:
            file_rec = manifest["file"]
            path = _resolve_manifest_path(str(file_rec["path"]))
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != file_rec["sha256"]:
                raise RuntimeError(
                    f"checksum mismatch for {file_rec['filename']}: "
                    f"expected {file_rec['sha256']}, got {digest}"
                )
            obs_id = (manifest.get("source") or {}).get("obs_id")
            if digest in seen_sha:
                # duplicate product (same sha256): skip, do not re-run analysis
                files.append(
                    {
                        "quarter": int(quarter),
                        "filename": file_rec["filename"],
                        "obs_id": obs_id,
                        "sha256": digest,
                        "size_bytes": int(file_rec["size_bytes"]),
                        "status": "skipped_duplicate",
                        "path": str(path),
                    }
                )
                continue
            seen_sha.add(digest)
            files.append(
                {
                    "quarter": int(quarter),
                    "filename": file_rec["filename"],
                    "obs_id": obs_id,
                    "sha256": digest,
                    "size_bytes": int(file_rec["size_bytes"]),
                    "status": "downloaded",
                    "path": str(path),
                }
            )
        except Exception as exc:
            msg = _safe_error(exc)
            failures.append(
                {
                    "quarter": int(quarter),
                    "status": "failed",
                    "failure_kind": _classify_failure(msg),
                    "error": msg,
                }
            )

    return files, failures, sorted(selected), avail_stats


def retrieve_target_files(
    kepid: int, quarters: list[int] | None = None
) -> dict[str, Any]:
    """Retrieve validated FITS files for a KEPID.

    Returns a TargetRetrievalResponse-shaped dict without filesystem paths.
    """
    require_execution_enabled("mast_retrieval")
    files, failures, selected, avail_stats = _retrieve_internal(kepid, quarters)
    file_records = []
    for f in files:
        file_records.append(
            {
                "quarter": f["quarter"],
                "filename": f["filename"],
                "obs_id": f["obs_id"],
                "sha256": f["sha256"],
                "size_bytes": f["size_bytes"],
                "status": f["status"],
                "error": None,
            }
        )
    if not selected:
        status = "unavailable"
    elif failures:
        status = "partial" if file_records else "failed"
    elif not file_records:
        status = "failed"
    else:
        status = "ok"
    return {
        "kepid": int(kepid),
        "status": status,
        "selected_quarters": selected,
        "files": file_records,
        "failures": failures,
        "notes": [],
        "products_discovered": avail_stats.get("products_discovered"),
        "products_selected": len(selected),
        "products_downloaded": sum(1 for f in files if f["status"] == "downloaded"),
        "products_rejected_identity": avail_stats.get("products_rejected_identity"),
        "products_failed": len(failures),
        "quarters_represented": [],
        "quarters_not_represented": [],
        "coverage_status": status if status in ("unavailable", "failed") else None,
        "unified_bls_status": "not_run",
        "n_combined_observations": None,
    }


def run_target_analysis(
    *,
    kepid: int,
    quarters: list[int] | None = None,
    stage_callback: Any = None,
) -> dict[str, Any]:
    """Automatic target analysis (Phase 14 unified D-008).

    Retrieves eligible public products, then runs ONE unified analysis:
    per-file identity validation + independent preprocessing, combination of
    valid observations, one BLS search, and extraction/adapter/inference
    once per unified candidate (``run_multi_fits_analysis``).

    Partial-coverage policy: if at least one valid quarter remains after
    partial retrieval/processing failures, the unified analysis proceeds on
    the remaining valid observations and the response explicitly reports
    ``coverage_status="partial"`` with per-quarter reasons. Inference is
    never run per source file.
    """
    require_execution_enabled("target_analysis")
    files, failures, selected, avail_stats = _retrieve_internal(
        kepid, quarters, stage_callback=stage_callback
    )

    file_records: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []
    for f in files:
        rec = {
            "quarter": f["quarter"],
            "filename": f["filename"],
            "obs_id": f["obs_id"],
            "sha256": f["sha256"],
            "size_bytes": f["size_bytes"],
            "status": f["status"],
            "error": None,
        }
        file_records.append(rec)
        if f["status"] != "downloaded":
            continue
        try:
            content = Path(f["path"]).read_bytes()
        except OSError as exc:
            rec["status"] = "failed"
            rec["error"] = _safe_error(exc)
            failures.append(
                {
                    "quarter": f["quarter"],
                    "status": "failed",
                    "failure_kind": "download_failed",
                    "stage": "read_retrieved_file",
                    "error": rec["error"],
                }
            )
            continue
        payloads.append(
            {"filename": f["filename"], "content": content, "quarter": f["quarter"]}
        )

    analysis: dict[str, Any] | None = None
    quarters_represented: list[int] = []
    n_combined: int | None = None
    if payloads:
        try:
            result = _analysis_service.run_multi_fits_analysis(
                files=payloads, kepid=int(kepid), stage_callback=stage_callback
            )
        except Exception as exc:
            failures.append(
                {
                    "quarter": None,
                    "status": "failed",
                    "failure_kind": "processing_failed",
                    "stage": "unified_analysis",
                    "error": _safe_error(exc),
                }
            )
            result = None
        if result is not None:
            analysis = result
            prov = result.get("provenance") or {}
            coverage = prov.get("unified_coverage") or {}
            quarters_represented = [int(q) for q in coverage.get("quarters_represented", [])]
            n_combined = coverage.get("n_combined_observations")
            # Merge per-file processing outcomes into retrieval reporting.
            by_filename = {r["filename"]: r for r in file_records}
            for outcome in prov.get("unified_file_outcomes", []) or []:
                if outcome.get("status") != "failed":
                    continue
                rec = by_filename.get(outcome.get("filename"))
                if rec is not None and rec["status"] != "failed":
                    rec["status"] = "failed"
                    rec["error"] = outcome.get("error")
                failures.append(
                    {
                        "quarter": outcome.get("quarter"),
                        "status": "failed",
                        "failure_kind": _classify_failure(str(outcome.get("error") or "")),
                        "stage": outcome.get("stage"),
                        "error": outcome.get("error"),
                        "filename": outcome.get("filename"),
                    }
                )

    # Quarter coverage accounting (never claim complete coverage silently).
    failure_by_quarter: dict[int, dict[str, Any]] = {}
    for fal in failures:
        q = fal.get("quarter")
        if isinstance(q, int):
            failure_by_quarter.setdefault(q, fal)
    quarters_not_represented: list[dict[str, Any]] = []
    for q in selected:
        if q not in quarters_represented:
            fal = failure_by_quarter.get(q)
            if fal is not None:
                reason = (
                    f"{fal.get('failure_kind') or 'failed'}"
                    f" ({fal.get('stage') or 'retrieval'}): {fal.get('error') or 'see failures'}"
                )
            else:
                reason = "not represented in combined observations"
            quarters_not_represented.append({"quarter": int(q), "reason": reason})

    if not selected:
        coverage_status = "unavailable"
    elif analysis is not None and analysis.get("status") == "completed":
        coverage_status = (
            "complete"
            if not quarters_not_represented and not failures
            else "partial"
        )
    elif quarters_represented:
        coverage_status = "partial"
    else:
        coverage_status = "failed"

    if analysis is None:
        unified_bls_status = "not_run"
    else:
        unified_bls_status = str(analysis.get("discovery_status") or "failed")

    if not selected:
        retrieval_status = "unavailable"
    elif coverage_status == "complete":
        retrieval_status = "ok"
    elif analysis is not None and analysis.get("status") == "completed":
        retrieval_status = "partial" if coverage_status == "partial" else "ok"
    elif quarters_represented:
        retrieval_status = "partial"
    else:
        retrieval_status = "failed"

    products_downloaded = sum(1 for r in file_records if r["status"] == "downloaded")
    retrieval = {
        "kepid": int(kepid),
        "status": retrieval_status,
        "selected_quarters": selected,
        "files": file_records,
        "failures": failures,
        "notes": (
            []
            if coverage_status == "complete"
            else [
                "Partial coverage: unified analysis reflects only the quarters "
                "listed in quarters_represented."
            ]
            if coverage_status == "partial"
            else []
        ),
        "products_discovered": avail_stats.get("products_discovered"),
        "products_selected": len(selected),
        "products_downloaded": products_downloaded,
        "products_rejected_identity": avail_stats.get("products_rejected_identity"),
        "products_failed": len(failures),
        "quarters_represented": quarters_represented,
        "quarters_not_represented": quarters_not_represented,
        "coverage_status": coverage_status,
        "unified_bls_status": unified_bls_status,
        "n_combined_observations": n_combined,
    }
    completed = analysis is not None and analysis.get("status") == "completed"
    return {
        "analysis_id": str(uuid.uuid4()),
        "kepid": int(kepid),
        "status": "completed" if completed else "failed",
        "message": (
            "Automatic unified D-008 target analysis completed across combined "
            "multi-quarter observations (one BLS search). CNN scores are experimental "
            "raw sigmoid outputs only and are not scientifically validated."
            if completed
            else "Automatic target analysis failed; see retrieval failures and "
            "quarter coverage for reasons. No candidates were fabricated."
        ),
        "retrieval": retrieval,
        "files": file_records,
        "analysis": analysis,
        "analyses": [analysis] if completed else [],
    }


# ---------------------------------------------------------------------------
# Asynchronous target-analysis jobs (Phase 16).
#
# Process-local, in-memory jobs (same persistence limitation as the Phase 11
# analysis store). A job runs the existing synchronous ``run_target_analysis``
# on a daemon thread; stage/detail are updated only at substantiated
# checkpoints via the stage callback. Abandoning a browser poll does not
# cancel server-side work: the job runs to completion/failure and its result
# remains retrievable by job_id while the process lives.
# ---------------------------------------------------------------------------

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _job_public(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "kepid": job["kepid"],
        "status": job["status"],
        "stage": job["stage"],
        "detail": dict(job.get("detail") or {}),
        "error": job.get("error"),
        "result": job.get("result"),
    }


def _update_job(job_id: str, **changes: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(changes)


def _run_target_analysis_job(job_id: str, kepid: int, quarters: list[int] | None) -> None:
    def _callback(stage: str, detail: dict[str, Any]) -> None:
        _update_job(job_id, status="running", stage=stage, detail=dict(detail or {}))

    try:
        result = run_target_analysis(
            kepid=int(kepid), quarters=quarters, stage_callback=_callback
        )
    except TargetInputError as exc:
        _update_job(
            job_id, status="failed", stage="failed", error=_safe_error(exc), result=None
        )
        return
    except Exception as exc:  # noqa: BLE001 - job failure must be recorded, not raised
        _update_job(
            job_id, status="failed", stage="failed", error=_safe_error(exc), result=None
        )
        return

    coverage = ((result.get("retrieval") or {}).get("coverage_status"))
    if result.get("status") == "completed":
        status = "partially_completed" if coverage == "partial" else "completed"
        _update_job(job_id, status=status, stage="completed", detail={}, result=result)
    else:
        _update_job(
            job_id,
            status="failed",
            stage="failed",
            error=str(result.get("message") or "Target analysis failed"),
            result=result,
        )


def start_target_analysis_job(
    *, kepid: int, quarters: list[int] | None = None
) -> dict[str, Any]:
    """Create and start an asynchronous target-analysis job."""
    # Phase 23B: fail closed before any job record/thread is created.
    require_execution_enabled("target_analysis_job_creation")
    _require_public_retrieval_enabled()
    if not isinstance(kepid, int) or isinstance(kepid, bool) or kepid <= 0:
        raise TargetInputError(
            f"kepid must be a positive integer, got {kepid!r}", error_type="invalid_kepid"
        )
    if quarters is not None:
        cleaned: list[int] = []
        for q in quarters:
            if not isinstance(q, int) or isinstance(q, bool) or q <= 0:
                raise TargetInputError(
                    f"quarters must be positive integers, got {q!r}",
                    error_type="invalid_quarter",
                )
            cleaned.append(int(q))
        quarters = sorted(set(cleaned)) or None

    job = {
        "job_id": str(uuid.uuid4()),
        "kepid": int(kepid),
        "status": "queued",
        "stage": "queued",
        "detail": {},
        "error": None,
        "result": None,
    }
    with _JOBS_LOCK:
        # Bounded concurrency + bounded storage (Phase 22): reject new work
        # when too many jobs are active, and evict oldest terminal jobs so
        # the in-memory store cannot grow without bound in a long-running
        # process. Rejected starts surface as HTTP 429 in the route layer.
        active = sum(1 for j in _JOBS.values() if j["status"] in {"queued", "running"})
        if active >= max(1, int(settings.max_active_target_jobs)):
            raise TargetLimitError(
                "Too many active target-analysis jobs; retry when one completes."
            )
        stored_cap = max(1, int(settings.max_stored_target_jobs))
        while len(_JOBS) >= stored_cap:
            oldest_terminal = next(
                (jid for jid, j in _JOBS.items() if j["status"] not in {"queued", "running"}),
                None,
            )
            if oldest_terminal is None:
                break
            del _JOBS[oldest_terminal]
        _JOBS[job["job_id"]] = job
    job_id = job["job_id"]
    thread = threading.Thread(
        target=_run_target_analysis_job,
        args=(job_id, int(kepid), quarters),
        daemon=True,
        name=f"target-analysis-{job_id[:8]}",
    )
    thread.start()
    return _job_public(job)


def get_target_analysis_job(job_id: str) -> dict[str, Any] | None:
    """Return the public job view, or None if unknown."""
    require_execution_enabled("target_analysis_job_retrieval")
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        return _job_public(job)
