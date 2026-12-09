"""Official 30-KEPID pilot acquisition workflow.

Implements deterministic acquisition planning, authorized download, FITS verification,
and immutable provenance manifests. No MAST queries or downloads occur unless explicitly
authorized by the caller.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import requests
from astropy.io import fits

from astrotransit.data.fits_reader import sha256_file
from astrotransit.data.mast_client import (
    MAST_DOWNLOAD_URL,
    is_transient_mast_error,
    require_download_authorization,
)
from astrotransit.pilot.manifests import atomic_write_json, utc_now_iso
from astrotransit.pilot.product_identity import validate_product_identity

ACQUISITION_PLAN_SCHEMA_VERSION = "1.0"
DOWNLOAD_MANIFEST_SCHEMA_VERSION = "1.0"
PROCESSING_MANIFEST_SCHEMA_VERSION = "1.0"
APPROVED_ACQUISITION_POLICY = {
    "name": "all_available_identity_matching_kepler_llc_science_quarters",
    "target_set": "approved_30_kepid_pilot_selection",
    "collection": "Kepler",
    "productType": "SCIENCE",
    "productSubGroupDescription": "LLC",
    "cadence": "long",
    "identity_validation": "independent_filename_and_dataURI_kplr_kepid",
    "quarter_selection": "all_available_matching_quarters",
    "duplicate_target_quarter_rule": (
        "deterministic: prefer highest parsed product version/release from filename; "
        "then lexicographically smallest obs_id; then lexicographically smallest productFilename; "
        "then lexicographically smallest dataURI"
    ),
    "excluded_product_types": ["short_cadence", "target_pixel", "ffi", "engineering", "unrelated"],
}
REQUIRED_LC_COLUMNS = {"TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR"}


class AcquisitionError(RuntimeError):
    pass


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_text(raw)


def file_sha256(path: Path) -> str:
    return sha256_file(path)


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AcquisitionError(f"Expected JSON object: {path}")
    return data


def _version_key(product: dict[str, Any]) -> tuple[int, str, str, str]:
    fname = str(product.get("productFilename") or "")
    # Kepler LLC filenames often include kplr<kepid>-<release>_llc.fits; release is numeric.
    import re

    m = re.search(r"kplr\d{9}-(\d+)_", fname, re.IGNORECASE)
    rel = int(m.group(1)) if m else -1
    return (
        rel,
        str(product.get("obs_id") or ""),
        fname,
        str(product.get("dataURI") or ""),
    )


def validate_selection_manifest(path: Path) -> dict[str, Any]:
    m = _load_json(path)
    targets = m.get("targets")
    if not isinstance(targets, list) or len(targets) != 30:
        raise AcquisitionError("Selection manifest must contain exactly 30 targets")
    kepids = []
    for t in targets:
        if not isinstance(t, dict) or "kepid" not in t:
            raise AcquisitionError("Selection target missing kepid")
        kepids.append(int(t["kepid"]))
    if len(set(kepids)) != 30:
        raise AcquisitionError("Selection manifest KEPIDs must be unique")
    if m.get("summary", {}).get("n_targets") not in (30, None) and m.get("summary", {}).get("selected_kepids") != 30:  # noqa: E501
        pass
    return m


def validate_availability_manifest(path: Path) -> dict[str, Any]:
    m = _load_json(path)
    results = m.get("results")
    if not isinstance(results, list):
        raise AcquisitionError("Availability manifest missing results list")
    return m


def build_acquisition_plan(
    *,
    selection_manifest_path: Path,
    availability_manifest_path: Path,
    output_dir: Path,
    created_utc: str | None = None,
) -> dict[str, Any]:
    selection = validate_selection_manifest(selection_manifest_path)
    availability = validate_availability_manifest(availability_manifest_path)
    created = created_utc or utc_now_iso()

    sel_kepids = [int(t["kepid"]) for t in selection["targets"]]
    avail_by_kepid = {
        int(r["kepid"]): r for r in availability.get("results", []) if isinstance(r, dict) and "kepid" in r  # noqa: E501
    }

    products_planned: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    per_target: list[dict[str, Any]] = []

    for kepid in sel_kepids:
        entry = avail_by_kepid.get(kepid)
        target_record: dict[str, Any] = {
            "kepid": kepid,
            "query_status": entry.get("query_status") if entry else "missing",
            "planned_products": [],
            "excluded_products": [],
            "notes": [],
        }
        if entry is None:
            target_record["notes"].append("missing_availability_entry")
            per_target.append(target_record)
            continue
        if entry.get("query_status") != "ok":
            target_record["notes"].append(f"availability_not_ok:{entry.get('query_status')}")
            per_target.append(target_record)
            continue

        products = entry.get("products", [])
        if not isinstance(products, list):
            target_record["notes"].append("malformed_products")
            per_target.append(target_record)
            continue

        # revalidate identity for every product independently
        candidates_by_quarter: dict[int, list[dict[str, Any]]] = {}
        for idx, prod in enumerate(products):
            if not isinstance(prod, dict):
                excluded.append({"kepid": kepid, "index": idx, "reason": "malformed_product"})
                target_record["excluded_products"].append({"index": idx, "reason": "malformed_product"})  # noqa: E501
                continue
            ident = validate_product_identity(kepid, prod)
            base = {
                "requested_kepid": kepid,
                "index": idx,
                "productFilename": prod.get("productFilename"),
                "dataURI": prod.get("dataURI"),
                "obs_id": prod.get("obs_id"),
                "productType": prod.get("productType"),
                "productSubGroupDescription": prod.get("productSubGroupDescription"),
                "quarter": prod.get("quarter"),
                "size": prod.get("size"),
                "identity": ident,
            }
            if ident["status"] != "match":
                reason = f"identity_{ident['status']}"
                base["reason"] = reason
                excluded.append(base)
                target_record["excluded_products"].append(base)
                continue

            if str(prod.get("productType", "")).upper() != "SCIENCE":
                base["reason"] = "not_science_product"
                excluded.append(base)
                target_record["excluded_products"].append(base)
                continue
            if str(prod.get("productSubGroupDescription", "")).upper() != "LLC":
                base["reason"] = "not_llc_product"
                excluded.append(base)
                target_record["excluded_products"].append(base)
                continue
            q = prod.get("quarter")
            try:
                qint = int(q)
            except Exception:
                base["reason"] = "missing_or_invalid_quarter"
                excluded.append(base)
                target_record["excluded_products"].append(base)
                continue
            base["quarter"] = qint
            candidates_by_quarter.setdefault(qint, []).append(base)

        for _quarter, cands in sorted(candidates_by_quarter.items()):
            # Deterministic: highest parsed release; ties by smallest obs_id/filename/dataURI.
            def _rank(c: dict[str, Any]) -> tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]:  # noqa: E501
                rel, obs, fname, uri = _version_key(c)

                def inv(s: str) -> tuple[int, ...]:
                    return tuple(-b for b in s.encode("utf-8", "ignore"))

                return (rel, inv(obs), inv(fname), inv(uri))

            selected = max(cands, key=_rank)
            selected["selection_reason"] = "selected_identity_matching_llc_science"
            selected["duplicate_target_quarter_count"] = len(cands)
            if len(cands) > 1:
                for c in cands:
                    if c is selected:
                        continue
                    dup = dict(c)
                    dup["reason"] = "duplicate_target_quarter_not_selected"
                    dup["selected_productFilename"] = selected.get("productFilename")
                    excluded.append(dup)
                    target_record["excluded_products"].append(dup)
            products_planned.append(selected)
            target_record["planned_products"].append(selected)

        per_target.append(target_record)

    plan = {
        "schema_version": ACQUISITION_PLAN_SCHEMA_VERSION,
        "manifest_type": "pilot_acquisition_plan",
        "created_utc": created,
        "selection_manifest_path": str(selection_manifest_path).replace("\\", "/"),
        "selection_manifest_sha256": file_sha256(selection_manifest_path),
        "availability_manifest_path": str(availability_manifest_path).replace("\\", "/"),
        "availability_manifest_sha256": file_sha256(availability_manifest_path),
        "acquisition_policy": APPROVED_ACQUISITION_POLICY,
        "policy_sha256": sha256_json_obj(APPROVED_ACQUISITION_POLICY),
        "targets": per_target,
        "planned_products": products_planned,
        "excluded_products": excluded,
        "summary": {
            "n_targets": len(sel_kepids),
            "n_planned_products": len(products_planned),
            "n_excluded_products": len(excluded),
            "n_targets_with_planned_products": sum(1 for t in per_target if t["planned_products"]),
        },
    }
    return plan


def _safe_rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def _is_under(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


def _planned_product_key(prod: dict[str, Any]) -> str:
    return "|".join(
        [
            str(prod.get("requested_kepid")),
            str(prod.get("quarter")),
            str(prod.get("dataURI")),
            str(prod.get("productFilename")),
        ]
    )


def _parse_quarter_from_fits(hdul: fits.HDUList) -> int | None:
    for hdu in hdul:
        if "QUARTER" in hdu.header:
            try:
                return int(hdu.header["QUARTER"])
            except Exception:
                pass
    return None


def _parse_kepid_from_fits(hdul: fits.HDUList) -> int | None:
    for hdu in hdul:
        if "KEPLERID" in hdu.header:
            try:
                return int(hdu.header["KEPLERID"])
            except Exception:
                pass
    return None


def verify_fits_for_product(path: Path, *, requested_kepid: int, expected_quarter: int) -> dict[str, Any]:  # noqa: E501
    result: dict[str, Any] = {
        "path": str(path).replace("\\", "/"),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
        "sha256": None,
        "fits_opens": False,
        "header_kepid": None,
        "header_quarter": None,
        "has_required_columns": False,
        "has_time_metadata": False,
        "required_columns": sorted(REQUIRED_LC_COLUMNS),
        "checks": {},
        "errors": [],
    }
    if not path.exists():
        result["errors"].append("missing_file")
        result["checks"] = {"all_ok": False}
        return result
    try:
        result["sha256"] = file_sha256(path)
    except Exception as exc:
        result["errors"].append(f"sha256_failed:{exc}")
    try:
        with fits.open(path, mode="readonly", memmap=False) as hdul:
            result["fits_opens"] = True
            result["header_kepid"] = _parse_kepid_from_fits(hdul)
            result["header_quarter"] = _parse_quarter_from_fits(hdul)
            lc = None
            for hdu in hdul:
                cols = getattr(hdu, "columns", None)
                if cols is None:
                    continue
                names = {c.name.upper() for c in cols}
                if REQUIRED_LC_COLUMNS.issubset(names):
                    lc = hdu
                    break
            result["has_required_columns"] = lc is not None
            if lc is not None:
                hdr = lc.header
                result["has_time_metadata"] = any(k in hdr for k in ["TIMEDEL", "BJDREFI", "BJDREFF"])  # noqa: E501
                if not result["has_time_metadata"]:
                    ph = hdul[0].header
                    result["has_time_metadata"] = any(k in ph for k in ["TIMEDEL", "BJDREFI", "BJDREFF"])  # noqa: E501
    except Exception as exc:
        result["errors"].append(f"fits_open_failed:{exc}")

    checks = {
        "file_exists": path.exists(),
        "fits_opens": result["fits_opens"],
        "header_kepid_matches": result["header_kepid"] == int(requested_kepid),
        "header_quarter_matches": result["header_quarter"] == int(expected_quarter),
        "has_required_columns": result["has_required_columns"],
        "has_time_metadata": result["has_time_metadata"],
    }
    checks["all_ok"] = all(bool(v) for v in checks.values())
    result["checks"] = checks
    return result


def _download_with_retries(
    *,
    url: str,
    params: dict[str, Any],
    dest_tmp: Path,
    timeout: float,
    max_attempts: int,
    backoff_base_seconds: float,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        rec: dict[str, Any] = {"attempt": attempt, "started_utc": utc_now_iso()}
        try:
            with requests.get(url, params=params, timeout=timeout, stream=True) as resp:
                rec["http_status"] = resp.status_code
                if resp.status_code != 200:
                    body = resp.text[:300].replace("\n", " ")
                    raise RuntimeError(f"HTTP {resp.status_code}: {body}")
                with dest_tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            rec["status"] = "ok"
            rec["ended_utc"] = utc_now_iso()
            attempts.append(rec)
            return {"ok": True, "attempts": attempts}
        except Exception as exc:
            last_exc = exc
            rec["status"] = "error"
            rec["error"] = str(exc)
            rec["error_type"] = type(exc).__name__
            rec["transient"] = is_transient_mast_error(exc)
            rec["ended_utc"] = utc_now_iso()
            attempts.append(rec)
            try:
                if dest_tmp.exists():
                    dest_tmp.unlink()
            except Exception:
                pass
            if attempt < max_attempts and rec["transient"]:
                sleep_fn(backoff_base_seconds * (2 ** (attempt - 1)))
                continue
            break
    return {
        "ok": False,
        "attempts": attempts,
        "error": str(last_exc) if last_exc else "unknown",
        "error_type": type(last_exc).__name__ if last_exc else "unknown",
    }


def execute_acquisition_plan(
    *,
    plan_path: Path,
    raw_dir: Path,
    download_manifest_path: Path,
    authorized: bool = False,
    max_attempts: int = 3,
    backoff_base_seconds: float = 1.0,
    timeout: float = 180.0,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    require_download_authorization(authorized, action="Official pilot MAST FITS acquisition")
    plan = _load_json(plan_path)
    if plan.get("manifest_type") != "pilot_acquisition_plan":
        raise AcquisitionError("plan_path is not a pilot_acquisition_plan manifest")
    planned = plan.get("planned_products", [])
    if not isinstance(planned, list):
        raise AcquisitionError("acquisition plan missing planned_products")

    raw_dir.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] | None = None
    if download_manifest_path.exists():
        existing = _load_json(download_manifest_path)
        if existing.get("manifest_type") != "pilot_download_manifest":
            raise AcquisitionError("Existing download manifest has wrong manifest_type")

    records_by_key: dict[str, dict[str, Any]] = {}
    if existing:
        for rec in existing.get("products", []):
            if isinstance(rec, dict):
                records_by_key[_planned_product_key(rec)] = rec

    for prod in planned:
        if not isinstance(prod, dict):
            continue
        key = _planned_product_key(prod)
        prev = records_by_key.get(key)
        if prev and prev.get("status") in {"verified", "excluded"}:
            continue

        kepid = int(prod["requested_kepid"])
        quarter = int(prod["quarter"])
        data_uri = str(prod.get("dataURI"))
        fname = str(prod.get("productFilename") or Path(data_uri).name)
        ident = validate_product_identity(kepid, {"productFilename": fname, "dataURI": data_uri})
        rec: dict[str, Any] = {
            "requested_kepid": kepid,
            "quarter": quarter,
            "productFilename": fname,
            "dataURI": data_uri,
            "obs_id": prod.get("obs_id"),
            "productType": prod.get("productType"),
            "productSubGroupDescription": prod.get("productSubGroupDescription"),
            "expected_size": prod.get("size"),
            "identity_evidence": ident,
            "identity_status": ident["status"],
            "status": "planned",
            "download_status": "not_started",
            "local_path": None,
            "actual_size_bytes": None,
            "sha256": None,
            "fits_validation": None,
            "retry_history": prev.get("retry_history", []) if prev else [],
            "failure_details": None,
            "verification_timestamp_utc": None,
            "source": {
                "mast_download_url": MAST_DOWNLOAD_URL,
                "retrieved_utc": None,
            },
        }

        if ident["status"] != "match":
            rec["status"] = "excluded"
            rec["download_status"] = "blocked_identity"
            rec["failure_details"] = {"reason": f"identity_{ident['status']}", "identity": ident}
            records_by_key[key] = rec
            _write_download_manifest_atomic(download_manifest_path, plan_path, plan, records_by_key)
            continue

        final_path = raw_dir / fname
        if final_path.exists():
            ver = verify_fits_for_product(final_path, requested_kepid=kepid, expected_quarter=quarter)  # noqa: E501
            size_ok = True
            expected_size = prod.get("size")
            if expected_size is not None:
                try:
                    es = int(expected_size)
                    if es > 0:
                        size_ok = int(ver.get("size_bytes")) == es
                except Exception:
                    size_ok = False
            if ver["checks"].get("all_ok") and size_ok:
                rec["status"] = "verified"
                rec["download_status"] = "reused_existing_verified"
                rec["local_path"] = str(final_path).replace("\\", "/")
                rec["actual_size_bytes"] = ver.get("size_bytes")
                rec["sha256"] = ver.get("sha256")
                rec["fits_validation"] = ver
                rec["verification_timestamp_utc"] = utc_now_iso()
                records_by_key[key] = rec
                _write_download_manifest_atomic(download_manifest_path, plan_path, plan, records_by_key)  # noqa: E501
                continue
            rec["status"] = "failed"
            rec["download_status"] = "existing_file_failed_verification"
            rec["local_path"] = str(final_path).replace("\\", "/")
            rec["actual_size_bytes"] = ver.get("size_bytes")
            rec["sha256"] = ver.get("sha256")
            rec["fits_validation"] = ver
            rec["failure_details"] = {
                "reason": "existing_file_present_but_not_verified",
                "size_matches_expected": size_ok,
            }
            rec["verification_timestamp_utc"] = utc_now_iso()
            records_by_key[key] = rec
            _write_download_manifest_atomic(download_manifest_path, plan_path, plan, records_by_key)
            continue

        fd, tmp_name = tempfile.mkstemp(prefix=f".{fname}.", suffix=".part", dir=str(raw_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            dl = _download_with_retries(
                url=MAST_DOWNLOAD_URL,
                params={"uri": data_uri},
                dest_tmp=tmp_path,
                timeout=timeout,
                max_attempts=max_attempts,
                backoff_base_seconds=backoff_base_seconds,
                sleep_fn=sleep_fn,
            )
            rec["retry_history"].extend(dl.get("attempts", []))
            rec["source"]["retrieved_utc"] = utc_now_iso()
            if not dl.get("ok"):
                rec["status"] = "failed"
                rec["download_status"] = "download_failed"
                rec["failure_details"] = {"reason": "download_failed", "error": dl.get("error"), "error_type": dl.get("error_type")}  # noqa: E501
                records_by_key[key] = rec
                _write_download_manifest_atomic(download_manifest_path, plan_path, plan, records_by_key)  # noqa: E501
                continue

            actual_size = tmp_path.stat().st_size
            rec["actual_size_bytes"] = actual_size
            rec["sha256"] = file_sha256(tmp_path)
            size_ok = True
            expected_size = prod.get("size")
            if expected_size is not None:
                try:
                    es = int(expected_size)
                    if es > 0:
                        size_ok = int(actual_size) == es
                except Exception:
                    size_ok = False
            ver = verify_fits_for_product(tmp_path, requested_kepid=kepid, expected_quarter=quarter)
            rec["fits_validation"] = ver
            rec["verification_timestamp_utc"] = utc_now_iso()
            if (not size_ok) or (not ver["checks"].get("all_ok")):
                rec["status"] = "failed"
                rec["download_status"] = "verification_failed"
                rec["failure_details"] = {
                    "reason": "verification_failed",
                    "size_matches_expected": size_ok,
                    "checks": ver.get("checks"),
                    "errors": ver.get("errors"),
                }
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                records_by_key[key] = rec
                _write_download_manifest_atomic(download_manifest_path, plan_path, plan, records_by_key)  # noqa: E501
                continue

            if final_path.exists():
                rec["status"] = "failed"
                rec["download_status"] = "final_path_collision"
                rec["failure_details"] = {"reason": "final_path_exists_during_move"}
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                records_by_key[key] = rec
                _write_download_manifest_atomic(download_manifest_path, plan_path, plan, records_by_key)  # noqa: E501
                continue

            os.replace(tmp_path, final_path)
            rec["status"] = "verified"
            rec["download_status"] = "downloaded_and_verified"
            rec["local_path"] = str(final_path).replace("\\", "/")
            records_by_key[key] = rec
            _write_download_manifest_atomic(download_manifest_path, plan_path, plan, records_by_key)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass

    return _write_download_manifest_atomic(download_manifest_path, plan_path, plan, records_by_key)


def _write_download_manifest_atomic(
    download_manifest_path: Path,
    plan_path: Path,
    plan: dict[str, Any],
    records_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    records = list(records_by_key.values())
    records.sort(key=lambda r: (int(r.get("requested_kepid", -1)), int(r.get("quarter", -1)), str(r.get("productFilename", ""))))  # noqa: E501
    summary = {
        "n_products": len(records),
        "n_verified": sum(1 for r in records if r.get("status") == "verified"),
        "n_failed": sum(1 for r in records if r.get("status") == "failed"),
        "n_excluded": sum(1 for r in records if r.get("status") == "excluded"),
        "n_planned": sum(1 for r in records if r.get("status") == "planned"),
        "n_downloaded": sum(1 for r in records if r.get("download_status") in {"downloaded_and_verified", "reused_existing_verified"}),  # noqa: E501
    }
    existing_created = None
    if download_manifest_path.exists():
        try:
            existing_created = _load_json(download_manifest_path).get("created_utc")
        except Exception:
            existing_created = None
    manifest = {
        "schema_version": DOWNLOAD_MANIFEST_SCHEMA_VERSION,
        "manifest_type": "pilot_download_manifest",
        "created_utc": existing_created or utc_now_iso(),
        "updated_utc": utc_now_iso(),
        "acquisition_plan_path": str(plan_path).replace("\\", "/"),
        "acquisition_plan_sha256": file_sha256(plan_path) if Path(plan_path).exists() else None,
        "selection_manifest_path": plan.get("selection_manifest_path"),
        "selection_manifest_sha256": plan.get("selection_manifest_sha256"),
        "availability_manifest_path": plan.get("availability_manifest_path"),
        "availability_manifest_sha256": plan.get("availability_manifest_sha256"),
        "acquisition_policy": plan.get("acquisition_policy"),
        "products": records,
        "summary": summary,
    }
    atomic_write_json(download_manifest_path, manifest)
    return manifest


def verify_download_manifest_integrity(manifest_path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:  # noqa: E501
    actual = file_sha256(manifest_path)
    ok = True
    errors = []
    if expected_sha256 and actual != expected_sha256:
        ok = False
        errors.append("sha256_mismatch")
    m = _load_json(manifest_path)
    if m.get("manifest_type") != "pilot_download_manifest":
        ok = False
        errors.append("wrong_manifest_type")
    return {"ok": ok, "actual_sha256": actual, "expected_sha256": expected_sha256, "errors": errors, "manifest": m}  # noqa: E501


def get_verified_download_records(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    recs = manifest.get("products", [])
    if not isinstance(recs, list):
        return []
    return [r for r in recs if isinstance(r, dict) and r.get("status") == "verified"]


def build_processing_manifest(
    *,
    download_manifest_path: Path,
    download_manifest_sha256: str | None,
    selected_records: list[dict[str, Any]],
    processing_config: dict[str, Any],
    processing_software: dict[str, Any],
    per_file_outcomes: list[dict[str, Any]],
    output_paths: list[dict[str, Any]],
    excluded_or_failed: list[dict[str, Any]],
    created_utc: str | None = None,
) -> dict[str, Any]:
    integrity = verify_download_manifest_integrity(download_manifest_path, expected_sha256=download_manifest_sha256)  # noqa: E501
    if not integrity["ok"]:
        raise AcquisitionError(f"Download manifest integrity check failed: {integrity['errors']}")
    dm = integrity["manifest"]
    return {
        "schema_version": PROCESSING_MANIFEST_SCHEMA_VERSION,
        "manifest_type": "pilot_processing_manifest",
        "created_utc": created_utc or utc_now_iso(),
        "download_manifest_path": str(download_manifest_path).replace("\\", "/"),
        "download_manifest_sha256": integrity["actual_sha256"],
        "selection_manifest_path": dm.get("selection_manifest_path"),
        "selection_manifest_sha256": dm.get("selection_manifest_sha256"),
        "availability_manifest_path": dm.get("availability_manifest_path"),
        "availability_manifest_sha256": dm.get("availability_manifest_sha256"),
        "processing_config": processing_config,
        "processing_config_sha256": sha256_json_obj(processing_config),
        "processing_software": processing_software,
        "inputs": [
            {
                "requested_kepid": r.get("requested_kepid"),
                "quarter": r.get("quarter"),
                "local_path": r.get("local_path"),
                "sha256": r.get("sha256"),
                "productFilename": r.get("productFilename"),
                "dataURI": r.get("dataURI"),
                "obs_id": r.get("obs_id"),
                "fits_validation": r.get("fits_validation"),
                "download_status": r.get("download_status"),
                "verification_timestamp_utc": r.get("verification_timestamp_utc"),
            }
            for r in selected_records
        ],
        "per_file_outcomes": per_file_outcomes,
        "output_paths": output_paths,
        "excluded_or_failed_inputs": excluded_or_failed,
        "summary": {
            "n_inputs": len(selected_records),
            "n_outcomes": len(per_file_outcomes),
            "n_outputs": len(output_paths),
            "n_excluded_or_failed": len(excluded_or_failed),
        },
    }
