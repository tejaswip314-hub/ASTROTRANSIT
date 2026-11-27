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
from pathlib import Path
from typing import Any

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
