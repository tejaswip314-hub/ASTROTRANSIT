"""Tests for the read-only FITS inspection module."""

from __future__ import annotations

from pathlib import Path

import pytest

from astrotransit.data.fits_reader import (
    FitsReadError,
    find_table_with_columns,
    inspect_fits,
    sha256_file,
)


def test_rejects_non_fits_file(tmp_path: Path) -> None:
    fake = tmp_path / "not_really.fits"
    fake.write_text("this is not a FITS file", encoding="utf-8")
    with pytest.raises(FitsReadError):
        inspect_fits(fake)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        inspect_fits(tmp_path / "missing.fits")


@pytest.mark.integration
def test_real_kepler_lightcurve(kepler_fits_files: list[Path]) -> None:
    inspection = inspect_fits(kepler_fits_files[0])
    table = find_table_with_columns(inspection)
    assert table is not None, "no HDU contains the expected light-curve columns"

    columns = {column["name"]: column for column in table["columns"]}
    for name in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "SAP_FLUX", "SAP_FLUX_ERR"):
        assert name in columns, name
    assert any(name in columns for name in ("QUALITY", "SAP_QUALITY")), "no quality column"

    assert table["n_rows"] > 0
    assert columns["TIME"]["unit"] is not None
    assert columns["PDCSAP_FLUX"]["unit"] is not None

    headers: dict[str, object] = {}
    for hdu in inspection["hdus"]:
        headers.update(hdu["header"])
    assert "TIMEDEL" in headers
    assert float(headers["TIMEDEL"]) > 0
    assert "BJDREFI" in headers


@pytest.mark.integration
def test_fits_checksum_matches_manifest(
    latest_fits_manifest: Path, project_root: Path, load_json
) -> None:
    manifest = load_json(latest_fits_manifest)
    fits_path = project_root / manifest["file"]["path"]
    assert fits_path.is_file(), fits_path
    assert sha256_file(fits_path) == manifest["file"]["sha256"]
