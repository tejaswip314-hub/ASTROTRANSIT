"""Read-only inspection of Kepler FITS light-curve files (Day 1, task D1-04).

The original file is opened in read-only mode and never modified. This module
reports structure, columns, units and selected header keywords; it does not
perform quality filtering, normalisation or segmentation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyError

LIGHTCURVE_COLUMNS = (
    "TIME",
    "PDCSAP_FLUX",
    "PDCSAP_FLUX_ERR",
    "SAP_FLUX",
    "SAP_FLUX_ERR",
)

# DR25 long-cadence products carry SAP_QUALITY; some product versions carry QUALITY.
QUALITY_COLUMNS = ("QUALITY", "SAP_QUALITY")

HEADER_KEYS = (
    "ORIGIN",
    "CREATOR",
    "DATE",
    "FILENAME",
    "PROCVER",
    "DATA_REL",
    "OBJECT",
    "KEPLERID",
    "QUARTER",
    "MISSION",
    "OBSMODE",
    "CAMPAIGN",
    "MODULE",
    "OUTPUT",
    "CHANNEL",
    "SEASON",
    "TIMEDEL",
    "TIMEREF",
    "TASSIGN",
    "BJDREFI",
    "BJDREFF",
    "EXPOSURE",
    "LIVETIME",
    "READTIME",
    "FRAMETIME",
    "DEADC",
    "RA_OBJ",
    "DEC_OBJ",
    "EQUINOX",
    "RADESYS",
)


class FitsReadError(RuntimeError):
    """Raised when a file cannot be opened as FITS."""


class FitsTargetIdentityError(ValueError):
    """Raised when FITS target identity is missing, conflicting, or mismatched."""

    def __init__(self, message: str, *, status: str, detail: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.detail = detail or {}


@dataclass(frozen=True)
class LightCurveData:
    """Raw light-curve arrays loaded from a Kepler FITS file (read-only)."""

    path: Path
    kepid: int | None
    quarter: int | None
    time_bkjd: np.ndarray
    pdcsap_flux: np.ndarray
    pdcsap_flux_err: np.ndarray
    sap_flux: np.ndarray
    sap_flux_err: np.ndarray
    quality: np.ndarray
    quality_column: str
    cadenceno: np.ndarray | None
    header: dict[str, Any]
    n_rows: int


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _coerce_header_kepid(value: Any) -> tuple[int | None, bool]:
    """Return (kepid, malformed). Malformed means a value was present but invalid."""
    if value is None:
        return None, False
    if isinstance(value, (bool,)):
        return None, True
    if isinstance(value, (int, np.integer)):
        kepid = int(value)
        return (kepid, False) if kepid > 0 else (None, True)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None, True
        if float(value).is_integer():
            kepid = int(value)
            return (kepid, False) if kepid > 0 else (None, True)
        return None, True
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None, False
        try:
            # allow "12345678" or "12345678.0"
            if any(c in s for c in ".eE"):
                f = float(s)
                if not np.isfinite(f) or not f.is_integer():
                    return None, True
                kepid = int(f)
            else:
                kepid = int(s)
        except Exception:
            return None, True
        return (kepid, False) if kepid > 0 else (None, True)
    return None, True


def _collect_fits_kepid_evidence(path: str | Path) -> dict[str, Any]:
    """Collect KEPID evidence from FITS headers without trusting filename."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    try:
        with fits.open(resolved, mode="readonly", memmap=False) as hdul:
            primary_kepid, primary_malformed = _coerce_header_kepid(hdul[0].header.get("KEPLERID"))
            table_kepids: list[int] = []
            table_malformed = False
            table_sources: list[dict[str, Any]] = []
            for idx, hdu in enumerate(hdul):
                columns = getattr(hdu, "columns", None)
                if columns is None:
                    continue
                if "KEPLERID" not in hdu.header:
                    continue
                val = hdu.header.get("KEPLERID")
                kid, malformed = _coerce_header_kepid(val)
                table_sources.append(
                    {
                        "hdu_index": idx,
                        "hdu_name": hdu.name,
                        "raw": _json_safe(val),
                        "kepid": kid,
                        "malformed": malformed,
                    }
                )
                if malformed:
                    table_malformed = True
                elif kid is not None:
                    table_kepids.append(kid)
    except (OSError, ValueError, VerifyError) as exc:
        raise FitsReadError(f"cannot read FITS file {resolved}: {exc}") from exc

    distinct_table = sorted(set(table_kepids))
    evidence = {
        "path": str(resolved),
        "primary_kepid": primary_kepid,
        "primary_malformed": primary_malformed,
        "table_kepids": distinct_table,
        "table_malformed": table_malformed,
        "table_sources": table_sources,
    }
    # Determine canonical header KEPID and conflicts.
    candidates = []
    if primary_kepid is not None:
        candidates.append(primary_kepid)
    candidates.extend(distinct_table)
    distinct = sorted(set(candidates))
    evidence["distinct_kepids"] = distinct
    evidence["conflicting"] = len(distinct) > 1
    evidence["malformed"] = bool(primary_malformed or table_malformed)
    return evidence


def validate_fits_target_identity(
    path: str | Path,
    expected_kepid: int,
    *,
    require_kepid: bool = True,
) -> dict[str, Any]:
    """Validate FITS header KEPID against an expected target KEPID.

    Fails closed for missing/malformed/conflicting/mismatched identity evidence.
    Filename is never used as identity evidence.
    """
    expected = int(expected_kepid)
    if expected <= 0:
        raise FitsTargetIdentityError(
            f"Invalid expected_kepid {expected_kepid!r}; must be positive integer",
            status="invalid_expected_kepid",
            detail={"expected_kepid": expected_kepid},
        )
    evidence = _collect_fits_kepid_evidence(path)
    distinct = evidence["distinct_kepids"]
    detail = {"expected_kepid": expected, **evidence}

    if evidence["malformed"]:
        raise FitsTargetIdentityError(
            f"FITS target identity malformed for {path}: KEPLERID header is malformed",
            status="malformed_kepid_header",
            detail=detail,
        )
    if evidence["conflicting"]:
        raise FitsTargetIdentityError(
            f"FITS target identity conflicting for {path}: header KEPIDs {distinct} disagree",
            status="conflicting_kepid_header",
            detail=detail,
        )
    if not distinct:
        if require_kepid:
            raise FitsTargetIdentityError(
                f"FITS target identity missing for {path}: no KEPLERID header found",
                status="missing_kepid_header",
                detail=detail,
            )
        detail["status"] = "missing_kepid_header"
        return detail
    actual = distinct[0]
    if actual != expected:
        raise FitsTargetIdentityError(
            f"FITS target identity mismatch for {path}: expected KEPID {expected}, got {actual}",
            status="mismatch",
            detail=detail,
        )
    detail["status"] = "match"
    detail["actual_kepid"] = actual
    return detail


def inspect_fits(path: str | Path) -> dict[str, Any]:
    """Return a JSON-serialisable description of a FITS file.

    Args:
        path: Path to a FITS file.

    Raises:
        FileNotFoundError: if the path does not exist.
        FitsReadError: if the file cannot be parsed as FITS.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)

    try:
        with fits.open(resolved, mode="readonly", memmap=False) as hdul:
            hdus: list[dict[str, Any]] = []
            for index, hdu in enumerate(hdul):
                entry: dict[str, Any] = {
                    "index": index,
                    "name": hdu.name,
                    "version": hdu.ver,
                    "class": type(hdu).__name__,
                }
                entry["header"] = {
                    key: _json_safe(hdu.header[key])
                    for key in HEADER_KEYS
                    if key in hdu.header
                }
                columns = getattr(hdu, "columns", None)
                if columns is not None:
                    entry["columns"] = [
                        {
                            "name": column.name,
                            "format": column.format,
                            "unit": _json_safe(column.unit),
                            "dim": _json_safe(column.dim),
                        }
                        for column in columns
                    ]
                    entry["n_rows"] = int(hdu.header.get("NAXIS2", 0))
                hdus.append(entry)
    except (OSError, ValueError, VerifyError) as exc:
        raise FitsReadError(f"cannot read FITS file {resolved}: {exc}") from exc

    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
        "hdus": hdus,
    }


def find_table_with_columns(
    inspection: dict[str, Any],
    required: Iterable[str] = LIGHTCURVE_COLUMNS,
) -> dict[str, Any] | None:
    """Return the first table HDU containing all ``required`` columns."""
    needed = set(required)
    for hdu in inspection.get("hdus", []):
        names = {column["name"] for column in hdu.get("columns", [])}
        if needed.issubset(names):
            return hdu
    return None


def read_lightcurve(path: str | Path, *, expected_kepid: int | None = None) -> LightCurveData:
    """Load a Kepler light curve as arrays without modifying the source file.

    Reads the first table HDU containing required light-curve columns. Supports
    both ``QUALITY`` and ``SAP_QUALITY`` (DR25 long cadence uses ``SAP_QUALITY``).

    If expected_kepid is provided, target identity is validated against FITS
    header KEPLERID evidence before the light curve is returned.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    if expected_kepid is not None:
        validate_fits_target_identity(resolved, int(expected_kepid))

    try:
        with fits.open(resolved, mode="readonly", memmap=False) as hdul:
            table_hdu = None
            for hdu in hdul:
                columns = getattr(hdu, "columns", None)
                if columns is None:
                    continue
                names = {c.name for c in columns}
                if set(LIGHTCURVE_COLUMNS).issubset(names) and names.intersection(QUALITY_COLUMNS):
                    table_hdu = hdu
                    break
            if table_hdu is None:
                raise FitsReadError(f"no light-curve table with required columns in {resolved}")

            names = {c.name for c in table_hdu.columns}
            quality_col = "SAP_QUALITY" if "SAP_QUALITY" in names else "QUALITY"
            data = table_hdu.data
            header = {
                key: _json_safe(table_hdu.header[key])
                for key in HEADER_KEYS
                if key in table_hdu.header
            }
            # also capture primary header KEPLERID/QUARTER if missing in table header
            primary = hdul[0].header
            for key in ("KEPLERID", "QUARTER", "OBJECT", "MISSION"):
                if key not in header and key in primary:
                    header[key] = _json_safe(primary[key])

            cadenceno = np.asarray(data["CADENCENO"]) if "CADENCENO" in names else None
            return LightCurveData(
                path=resolved,
                kepid=int(header["KEPLERID"]) if header.get("KEPLERID") is not None else None,
                quarter=int(header["QUARTER"]) if header.get("QUARTER") is not None else None,
                time_bkjd=np.asarray(data["TIME"], dtype=np.float64),
                pdcsap_flux=np.asarray(data["PDCSAP_FLUX"], dtype=np.float64),
                pdcsap_flux_err=np.asarray(data["PDCSAP_FLUX_ERR"], dtype=np.float64),
                sap_flux=np.asarray(data["SAP_FLUX"], dtype=np.float64),
                sap_flux_err=np.asarray(data["SAP_FLUX_ERR"], dtype=np.float64),
                quality=np.asarray(data[quality_col], dtype=np.int64),
                quality_column=quality_col,
                cadenceno=cadenceno,
                header=header,
                n_rows=int(table_hdu.header.get("NAXIS2", 0)),
            )
    except FitsReadError:
        raise
    except (OSError, ValueError, VerifyError, KeyError) as exc:
        raise FitsReadError(f"cannot read light curve from {resolved}: {exc}") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits_path", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    inspection = inspect_fits(args.fits_path)
    table = find_table_with_columns(inspection)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(inspection, indent=2) + "\n", encoding="utf-8")

    summary = {
        "path": inspection["path"],
        "size_bytes": inspection["size_bytes"],
        "sha256": inspection["sha256"],
        "hdus": [
            {"index": hdu["index"], "name": hdu["name"], "class": hdu["class"]}
            for hdu in inspection["hdus"]
        ],
        "lightcurve_table_found": table is not None,
        "columns": [column["name"] for column in table.get("columns", [])] if table else [],
        "n_rows": table.get("n_rows") if table else None,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
