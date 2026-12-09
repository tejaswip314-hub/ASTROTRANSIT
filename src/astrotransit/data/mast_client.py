"""MAST Kepler long-cadence product discovery and download (Day 1, task D1-04).

Uses the official MAST download API. The FITS file is written byte-for-byte and
a provenance manifest records the product identity, query, checksum and time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from astropy.table import Row, Table

from astrotransit.data.fits_reader import inspect_fits
from astrotransit.paths import data_dir, manifests_dir, project_root

MAST_DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"
KEPLER_LONG_CADENCE_SUBGROUP = "LLC"
FITS_MAGIC = b"SIMPLE"
MANIFEST_VERSION = "1.0"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_to_project(path: Path) -> str:
    try:
        relative = path.resolve().relative_to(project_root())
    except ValueError:
        relative = path
    return str(relative).replace("\\", "/")


def _iso_utc(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def query_kepler_long_cadence(kepid: int, radius_deg: float = 0.001) -> Table:
    """Return MAST long-cadence light-curve products for a KEPID."""
    from astroquery.mast import Observations

    observations = Observations.query_object(f"KIC {kepid}", radius=f"{radius_deg} deg")
    kepler = observations[observations["obs_collection"] == "Kepler"]
    if len(kepler) == 0:
        raise LookupError(f"MAST returned no Kepler observations for KIC {kepid}")
    products = Observations.get_product_list(kepler)
    lightcurves = Observations.filter_products(
        products,
        productType="SCIENCE",
        productSubGroupDescription=KEPLER_LONG_CADENCE_SUBGROUP,
    )
    if len(lightcurves) == 0:
        raise LookupError(f"no long-cadence light curves for KIC {kepid}")
    return lightcurves


def select_quarter(products: Table, quarter: int, *, requested_kepid: int) -> Row:
    """Select the single identity-validated product for quarter ``Q<quarter>``.

    Identity is revalidated from productFilename/dataURI against requested_kepid.
    Mismatched/conflicting/missing/unparseable identities are excluded and cannot
    be selected.
    """
    from astrotransit.pilot.product_identity import validate_product_identity

    requested = int(requested_kepid)
    candidates = []
    identity_rejections = []
    for row in products:
        if not str(row["description"]).strip().endswith(f"Q{quarter}"):
            continue
        prod = {
            "productFilename": str(row.get("productFilename", "")),
            "dataURI": str(row.get("dataURI", "")),
        }
        ident = validate_product_identity(requested, prod)
        if ident["status"] == "match":
            candidates.append(row)
        else:
            identity_rejections.append(
                {
                    "status": ident["status"],
                    "productFilename": prod.get("productFilename"),
                    "dataURI": prod.get("dataURI"),
                    "product_kepid": ident.get("product_kepid"),
                }
            )

    if not candidates:
        available = sorted(str(row["description"]) for row in products)
        if identity_rejections:
            raise LookupError(
                f"quarter {quarter} has no identity-matching product for KIC {requested}; "
                f"identity_rejections={identity_rejections}; available={available}"
            )
        raise LookupError(f"quarter {quarter} not available; have: {available}")
    if len(candidates) > 1:
        raise LookupError(
            f"multiple identity-matching products match quarter {quarter} for KIC {requested}"
        )
    return candidates[0]


class DownloadAuthorizationError(PermissionError):
    """Raised when a download is attempted without explicit authorization."""


def require_download_authorization(authorized: bool, *, action: str = "MAST download") -> None:
    if not authorized:
        raise DownloadAuthorizationError(
            f"{action} blocked: explicit authorization required. "
            "No network acquisition was performed."
        )


def _looks_like_kepler_product(*values: Any) -> bool:
    from astrotransit.pilot.product_identity import parse_kepid_from_text

    return any(parse_kepid_from_text(v) is not None for v in values)


def download_product(
    data_uri: str,
    destination: str | Path,
    *,
    session: requests.Session | None = None,
    timeout: float = 180.0,
    force: bool = False,
    authorized: bool = False,
    requested_kepid: int | None = None,
    product_filename: str | None = None,
) -> dict[str, Any]:
    """Download one MAST product, preserving the bytes exactly.

    Safety: downloads are disabled by default and require explicit authorization.
    At the download boundary, Kepler product identity is revalidated against
    requested_kepid; manifest annotations are not trusted.
    """
    require_download_authorization(authorized, action=f"Download {data_uri}")
    if requested_kepid is not None:
        from astrotransit.pilot.product_identity import require_product_identity_match

        require_product_identity_match(
            int(requested_kepid),
            {"dataURI": data_uri, "productFilename": product_filename or ""},
            source="download boundary",
        )
    elif _looks_like_kepler_product(data_uri, product_filename, destination):
        raise ValueError(
            "Kepler product download blocked: requested_kepid is required for identity "
            "validation at the download boundary."
        )
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)

    http = session or requests.Session()
    response = http.get(
        MAST_DOWNLOAD_URL,
        params={"uri": data_uri},
        timeout=timeout,
        headers={"User-Agent": "astrotransit/0.1 (research project)"},
    )
    if response.status_code != 200:
        body = response.text[:300].replace("\n", " ")
        raise RuntimeError(f"MAST download failed with HTTP {response.status_code}: {body}")

    content = response.content
    if not content.startswith(FITS_MAGIC):
        raise RuntimeError("MAST response is not a FITS file")

    digest = sha256_bytes(content)
    if target.exists() and not force:
        if sha256_file(target) == digest:
            return {
                "path": target,
                "sha256": digest,
                "size_bytes": len(content),
                "already_present": True,
            }
        raise FileExistsError(f"{target} exists with different content; use force=True")

    target.write_bytes(content)
    written = sha256_file(target)
    if written != digest:
        raise RuntimeError("checksum changed while writing the FITS file")

    return {
        "path": target,
        "sha256": digest,
        "size_bytes": len(content),
        "already_present": False,
    }


def fetch_kepler_lightcurve(
    kepid: int,
    quarter: int,
    *,
    raw_dir: str | Path | None = None,
    manifest_dir: str | Path | None = None,
    timeout: float = 180.0,
    retrieved_at: datetime | None = None,
    force: bool = False,
    authorized: bool = False,
) -> dict[str, Any]:
    """Download one Kepler long-cadence quarter and write its provenance.

    Safety: downloads are disabled by default and require explicit authorization.
    """
    require_download_authorization(
        authorized, action=f"Download Kepler LLC KIC {kepid} Q{quarter}"
    )
    raw_root = Path(raw_dir) if raw_dir else data_dir("raw", "kepler")
    manifest_root = Path(manifest_dir) if manifest_dir else manifests_dir()
    raw_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)

    moment = retrieved_at or datetime.now(UTC)
    if moment.tzinfo is None:
        raise ValueError("retrieved_at must be timezone-aware")

    products = query_kepler_long_cadence(kepid)
    row = select_quarter(products, quarter, requested_kepid=kepid)
    filename = str(row["productFilename"])
    data_uri = str(row["dataURI"])

    destination = raw_root / filename
    download = download_product(
        data_uri,
        destination,
        timeout=timeout,
        force=force,
        authorized=True,
        requested_kepid=kepid,
        product_filename=filename,
    )

    inspection = inspect_fits(destination)
    headers: dict[str, Any] = {}
    for hdu in inspection["hdus"]:
        headers.update(hdu["header"])

    expected_size = int(row["size"])
    checks = {
        "sha256_verified_after_write": sha256_file(destination) == download["sha256"],
        "size_matches_mast": download["size_bytes"] == expected_size,
        "fits_opens": True,
        "header_kepid_matches": headers.get("KEPLERID") == kepid,
        "header_quarter_matches": headers.get("QUARTER") == quarter,
    }
    if not checks["header_kepid_matches"]:
        raise RuntimeError(
            f"Downloaded FITS KEPLERID header mismatch for requested KIC {kepid}: "
            f"got {headers.get('KEPLERID')!r}"
        )

    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "created_utc": _iso_utc(datetime.now(UTC)),
        "source": {
            "archive": "NASA MAST",
            "interface": "MAST Download API",
            "download_url": MAST_DOWNLOAD_URL,
            "data_uri": data_uri,
            "obs_id": str(row["obs_id"]),
            "obs_collection": str(row["obs_collection"]),
            "description": str(row["description"]),
            "product_filename": filename,
        },
        "query": {
            "service": "astroquery.mast.Observations.query_object",
            "target": f"KIC {kepid}",
            "radius_deg": 0.001,
            "filters": {
                "obs_collection": "Kepler",
                "productType": "SCIENCE",
                "productSubGroupDescription": KEPLER_LONG_CADENCE_SUBGROUP,
            },
        },
        "target": {"kepid": kepid, "kic": f"KIC {kepid}"},
        "product": {
            "quarter": quarter,
            "cadence": "long",
            "product_subgroup": KEPLER_LONG_CADENCE_SUBGROUP,
            "mast_size_bytes": expected_size,
        },
        "file": {
            "path": _relative_to_project(destination),
            "filename": filename,
            "size_bytes": download["size_bytes"],
            "sha256": download["sha256"],
            "already_present": download["already_present"],
        },
        "retrieved_utc": _iso_utc(moment),
        "checks": checks,
        "header_subset": headers,
        "software": {
            "python": platform.python_version(),
            "requests": requests.__version__,
        },
    }

    manifest_path = manifest_root / f"kepler_fits_kplr{kepid:09d}_q{quarter}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = _relative_to_project(manifest_path)
    return manifest


def is_transient_mast_error(exc: Exception) -> bool:
    """Return True for transient network/connection errors that warrant retry."""
    transient_names = {
        "RemoteDisconnected",
        "ConnectionError",
        "ConnectTimeout",
        "ReadTimeout",
        "Timeout",
        "ChunkedEncodingError",
        "ProtocolError",
        "ServiceUnavailable",
        "TemporaryFailure",
    }
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__
        mod = type(cur).__module__ or ""
        if name in transient_names:
            return True
        if "requests.exceptions" in mod and name in transient_names | {"RequestException"}:
            # RequestException is broad; only treat known transient subclasses as transient.
            if name != "RequestException":
                return True
        if "urllib3.exceptions" in mod and name in transient_names:
            return True
        if "http.client" in mod and name == "RemoteDisconnected":
            return True
        if isinstance(cur, (TimeoutError, ConnectionError)):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def inspect_kepler_long_cadence_availability(
    kepid: int, *, radius_deg: float = 0.001
) -> dict[str, Any]:
    """Query MAST for Kepler LLC product availability without downloading."""
    try:
        products = query_kepler_long_cadence(kepid, radius_deg=radius_deg)
    except Exception as exc:
        return {
            "kepid": kepid,
            "query_status": "error",
            "error": str(exc),
            "error_type": type(exc).__name__,
            "transient": is_transient_mast_error(exc),
            "products_found": 0,
            "products": [],
            "quarters_available": [],
        }

    from astrotransit.pilot.product_identity import validate_product_identity

    rows = []
    quarters = []
    identity_issues = []
    for row in products:
        desc = str(row.get("description", ""))
        q = None
        if desc.strip().upper().endswith(tuple(f"Q{i}" for i in range(0, 18))):
            try:
                q = int(desc.strip().split("Q")[-1])
            except Exception:
                q = None
        prod = {
            "obs_id": str(row.get("obs_id", "")),
            "productFilename": str(row.get("productFilename", "")),
            "dataURI": str(row.get("dataURI", "")),
            "description": desc,
            "size": int(row.get("size", 0)) if row.get("size", None) is not None else None,
            "productType": str(row.get("productType", "")),
            "productSubGroupDescription": str(row.get("productSubGroupDescription", "")),
            "quarter": q,
        }
        ident = validate_product_identity(kepid, prod)
        prod["identity_status"] = ident["status"]
        prod["product_kepid"] = ident["product_kepid"]
        rows.append(prod)
        if ident["status"] == "match":
            if q is not None:
                quarters.append(q)
        else:
            identity_issues.append(
                {
                    "productFilename": prod["productFilename"],
                    "dataURI": prod["dataURI"],
                    "identity_status": ident["status"],
                    "product_kepid": ident["product_kepid"],
                    "filename_kepid": ident["filename_kepid"],
                    "uri_kepid": ident["uri_kepid"],
                }
            )
    matching_rows = [r for r in rows if r.get("identity_status") == "match"]
    return {
        "kepid": kepid,
        "query_status": "ok",
        "products_found": len(rows),
        "products": rows,
        "quarters_available": sorted(set(quarters)),
        "identity_issues": identity_issues,
        "n_identity_matching_products": len(matching_rows),
    }


def inspect_kepler_long_cadence_availability_with_retry(
    kepid: int,
    *,
    radius_deg: float = 0.001,
    max_attempts: int = 3,
    backoff_base_seconds: float = 1.0,
    sleep_fn=None,
) -> dict[str, Any]:
    """Availability query with bounded retries for transient network errors.

    max_attempts is total attempts (initial + retries), bounded to >=1.
    """
    import time as _time

    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    sleep = sleep_fn or _time.sleep
    attempts: list[dict[str, Any]] = []
    original_error = None

    for attempt in range(1, max_attempts + 1):
        result = inspect_kepler_long_cadence_availability(kepid, radius_deg=radius_deg)
        attempt_record = {
            "attempt": attempt,
            "query_status": result.get("query_status"),
            "error": result.get("error"),
            "error_type": result.get("error_type"),
            "transient": result.get("transient"),
        }
        attempts.append(attempt_record)
        if result.get("query_status") == "ok":
            result["retry"] = {
                "max_attempts": max_attempts,
                "attempts_used": attempt,
                "original_error": original_error,
                "attempts": attempts,
            }
            return result

        if original_error is None:
            original_error = result.get("error")
        is_transient = bool(result.get("transient"))
        if not is_transient:
            result["retry"] = {
                "max_attempts": max_attempts,
                "attempts_used": attempt,
                "original_error": original_error,
                "attempts": attempts,
                "stopped_reason": "non_transient_error",
            }
            return result
        if attempt < max_attempts:
            sleep(backoff_base_seconds * (2 ** (attempt - 1)))

    # all attempts failed with transient errors
    result["retry"] = {
        "max_attempts": max_attempts,
        "attempts_used": len(attempts),
        "original_error": original_error,
        "attempts": attempts,
        "stopped_reason": "max_attempts_exhausted",
    }
    return result


def retry_kepid_in_availability_manifest(
    manifest_path: str | Path,
    kepid: int,
    *,
    radius_deg: float = 0.001,
    max_attempts: int = 3,
    backoff_base_seconds: float = 1.0,
    sleep_fn=None,
    authorized: bool = False,
) -> dict[str, Any]:
    """Retry availability for a single KEPID and atomically update manifest.

    Only the targeted KEPID entry is updated; all other entries are preserved.
    """
    require_download_authorization(
        authorized, action=f"MAST metadata retry query for KIC {kepid}"
    )
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    results = manifest.get("results", [])
    idx = None
    for i, r in enumerate(results):
        if int(r.get("kepid")) == int(kepid):
            idx = i
            break
    if idx is None:
        raise KeyError(f"KEPID {kepid} not found in manifest: {path}")

    updated = inspect_kepler_long_cadence_availability_with_retry(
        kepid,
        radius_deg=radius_deg,
        max_attempts=max_attempts,
        backoff_base_seconds=backoff_base_seconds,
        sleep_fn=sleep_fn,
    )
    old = results[idx]
    # Preserve original error details if present
    if old.get("error") and not updated.get("original_error_preserved"):
        updated.setdefault("retry", {})
        updated["retry"]["previous_error"] = old.get("error")
    results[idx] = updated
    manifest["results"] = results
    manifest["updated_utc"] = _iso_utc(datetime.now(UTC))
    manifest.setdefault("retry_history", []).append(
        {
            "kepid": int(kepid),
            "updated_utc": manifest["updated_utc"],
            "max_attempts": max_attempts,
            "status": updated.get("query_status"),
        }
    )

    # atomic write
    tmp = path.with_name(f".{path.name}.{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kepid", type=int, required=True)
    parser.add_argument("--quarter", type=int, required=True)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--authorize-download",
        action="store_true",
        help="Explicitly authorize network download. Disabled by default.",
    )
    args = parser.parse_args(argv)

    manifest = fetch_kepler_lightcurve(
        args.kepid,
        args.quarter,
        raw_dir=args.raw_dir,
        manifest_dir=args.manifest_dir,
        timeout=args.timeout,
        force=args.force,
        authorized=args.authorize_download,
    )
    summary = {
        "file": manifest["file"],
        "manifest": manifest["manifest_path"],
        "checks": manifest["checks"],
        "quarter": manifest["product"]["quarter"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
