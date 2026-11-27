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


def select_quarter(products: Table, quarter: int) -> Row:
    """Select the single product whose description ends with ``Q<quarter>``."""
    matches = [
        row
        for row in products
        if str(row["description"]).strip().endswith(f"Q{quarter}")
    ]
    if not matches:
        available = sorted(str(row["description"]) for row in products)
        raise LookupError(f"quarter {quarter} not available; have: {available}")
    if len(matches) > 1:
        raise LookupError(f"multiple products match quarter {quarter}")
    return matches[0]


def download_product(
    data_uri: str,
    destination: str | Path,
    *,
    session: requests.Session | None = None,
    timeout: float = 180.0,
    force: bool = False,
) -> dict[str, Any]:
    """Download one MAST product, preserving the bytes exactly."""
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
) -> dict[str, Any]:
    """Download one Kepler long-cadence quarter and write its provenance."""
    raw_root = Path(raw_dir) if raw_dir else data_dir("raw", "kepler")
    manifest_root = Path(manifest_dir) if manifest_dir else manifests_dir()
    raw_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)

    moment = retrieved_at or datetime.now(UTC)
    if moment.tzinfo is None:
        raise ValueError("retrieved_at must be timezone-aware")

    products = query_kepler_long_cadence(kepid)
    row = select_quarter(products, quarter)
    filename = str(row["productFilename"])
    data_uri = str(row["dataURI"])

    destination = raw_root / filename
    download = download_product(data_uri, destination, timeout=timeout, force=force)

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kepid", type=int, required=True)
    parser.add_argument("--quarter", type=int, required=True)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    manifest = fetch_kepler_lightcurve(
        args.kepid,
        args.quarter,
        raw_dir=args.raw_dir,
        manifest_dir=args.manifest_dir,
        timeout=args.timeout,
        force=args.force,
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
