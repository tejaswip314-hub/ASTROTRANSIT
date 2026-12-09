from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrotransit.dataset.builder import OfficialPilotIdentityError, build_dataset
from astrotransit.preprocessing.models import PreprocessingConfig, PreprocessingResult


def _make_minimal_kepler_fits(path: Path, *, kepid: int, quarter: int = 1, n: int = 80) -> Path:
    cols = [
        fits.Column(name="TIME", format="D", array=np.linspace(100.0, 110.0, n)),
        fits.Column(name="PDCSAP_FLUX", format="D", array=np.full(n, 1000.0)),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=np.full(n, 1.0)),
        fits.Column(name="SAP_FLUX", format="D", array=np.full(n, 1000.0)),
        fits.Column(name="SAP_FLUX_ERR", format="D", array=np.full(n, 1.0)),
        fits.Column(name="SAP_QUALITY", format="J", array=np.zeros(n, dtype=np.int32)),
        fits.Column(name="CADENCENO", format="J", array=np.arange(n, dtype=np.int32)),
    ]
    table = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    table.header["QUARTER"] = quarter
    table.header["KEPLERID"] = kepid
    primary = fits.PrimaryHDU()
    primary.header["KEPLERID"] = kepid
    fits.HDUList([primary, table]).writeto(path, overwrite=True)
    return path


def _dummy_prep(
    *, path: Path, kepid: int, validated: bool, expected_kepid: int | None
) -> PreprocessingResult:
    n = 10
    ident = {
        "mode": "target_validated" if validated else "inspection_only",
        "validated": validated,
        "expected_kepid": expected_kepid,
        "observed_kepid": kepid,
        "status": "match" if validated else "not_validated",
    }
    return PreprocessingResult(
        source_path=path,
        source_sha256="abc",
        kepid=kepid,
        quarter_header=1,
        config=PreprocessingConfig(),
        time_bkjd=np.arange(n, dtype=float),
        raw_flux=np.ones(n),
        raw_flux_err=np.ones(n) * 0.1,
        quality=np.zeros(n, dtype=np.int64),
        quality_column="SAP_QUALITY",
        cadenceno=np.arange(n),
        quarter=np.ones(n, dtype=np.int32),
        segment_id=np.zeros(n, dtype=np.int32),
        is_valid=np.ones(n, dtype=bool),
        exclusion_reason=np.array([""] * n, dtype=object),
        normalized_flux=np.zeros(n),
        detrended_flux=np.zeros(n),
        combined_time_bkjd=np.arange(n, dtype=float),
        combined_flux=np.zeros(n),
        combined_flux_err=np.ones(n) * 0.1,
        combined_segment_id=np.zeros(n, dtype=np.int32),
        combined_quality=np.zeros(n, dtype=np.int64),
        combined_quarter=np.ones(n, dtype=np.int32),
        combined_cadenceno=np.arange(n),
        segments=[],
        summary={"target_identity_validation": ident},
    )


def test_build_dataset_official_pilot_requires_valid_identity(tmp_path: Path) -> None:
    prep = _dummy_prep(path=tmp_path / "x.fits", kepid=123, validated=False, expected_kepid=None)
    item = {"candidate": object(), "preprocessed": prep, "match_result": None}
    with pytest.raises(OfficialPilotIdentityError, match="verified matching observed KEPID"):
        build_dataset([item], out_dir=tmp_path / "out", official_pilot=True)


def test_build_dataset_rejects_non_official_write_to_pilot_output(
    tmp_path: Path, project_root: Path
) -> None:
    prep = _dummy_prep(path=tmp_path / "x.fits", kepid=123, validated=False, expected_kepid=None)
    item = {"candidate": object(), "preprocessed": prep, "match_result": None}
    pilot_out = project_root / "data" / "processed" / "pilot" / "_test_blocked"
    with pytest.raises(OfficialPilotIdentityError, match="official pilot output directory"):
        build_dataset([item], out_dir=pilot_out, official_pilot=False)


def test_build_cnn_dataset_cli_requires_expected_kepid_for_official_pilot(
    tmp_path: Path, project_root: Path
) -> None:
    fits = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    koi = project_root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "build_cnn_dataset.py"),
        "--dataset-config",
        "dataset",
        "--fits",
        str(fits),
        "--koi-catalogue",
        str(koi),
        "--out-dir",
        str(tmp_path / "out"),
        "--official-pilot",
    ]
    import subprocess

    res = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    assert res.returncode != 0
    assert "requires --expected-kepid" in (res.stdout + res.stderr)


def test_process_local_official_pilot_requires_download_manifest(
    tmp_path: Path, project_root: Path
) -> None:
    fits = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    koi = project_root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "pilot_workflow.py"),
        "process-local",
        "--fits",
        str(fits),
        "--koi-catalogue",
        str(koi),
        "--out-dir",
        str(tmp_path / "out"),
    ]
    import subprocess

    res = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    assert res.returncode != 0
    out = res.stdout + res.stderr
    assert "requires --download-manifest" in out


def test_process_local_official_pilot_rejects_unverified_download_record(
    tmp_path: Path, project_root: Path
) -> None:
    from astrotransit.pilot.manifests import atomic_write_json

    fits = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    koi = project_root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"
    dm_path = tmp_path / "dm.json"
    dm = {
        "schema_version": "1.0",
        "manifest_type": "pilot_download_manifest",
        "created_utc": "2026-11-29T00:00:00Z",
        "products": [
            {
                "requested_kepid": 12345678,
                "quarter": 1,
                "local_path": str(fits),
                "sha256": "bad",
                "status": "failed",
                "fits_validation": {"header_kepid": 12345678, "header_quarter": 1},
            }
        ],
    }
    atomic_write_json(dm_path, dm)
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "pilot_workflow.py"),
        "process-local",
        "--fits",
        str(fits),
        "--koi-catalogue",
        str(koi),
        "--out-dir",
        str(tmp_path / "out"),
        "--download-manifest",
        str(dm_path),
    ]
    import subprocess

    res = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    assert res.returncode != 0
    out = res.stdout + res.stderr
    assert "not verified" in out.lower() or "checksum mismatch" in out.lower() or "blocked" in out.lower()  # noqa: E501


def test_process_local_official_pilot_rejects_missing_download_manifest_record(
    tmp_path: Path, project_root: Path
) -> None:
    from astrotransit.pilot.manifests import atomic_write_json

    fits = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    koi = project_root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"
    dm_path = tmp_path / "dm.json"
    atomic_write_json(dm_path, {
        "schema_version": "1.0",
        "manifest_type": "pilot_download_manifest",
        "created_utc": "2026-11-29T00:00:00Z",
        "products": [],
    })
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "pilot_workflow.py"),
        "process-local",
        "--fits",
        str(fits),
        "--koi-catalogue",
        str(koi),
        "--out-dir",
        str(tmp_path / "out"),
        "--download-manifest",
        str(dm_path),
    ]
    import subprocess

    res = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    assert res.returncode != 0
    out = res.stdout + res.stderr
    assert "not present in download manifest" in out.lower() or "blocked" in out.lower()
