from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrotransit.data.fits_reader import (
    FitsTargetIdentityError,
    read_lightcurve,
    validate_fits_target_identity,
)
from astrotransit.preprocessing.models import PreprocessingConfig
from astrotransit.preprocessing.pipeline import preprocess_lightcurve_file


def _make_minimal_kepler_fits(
    path: Path,
    *,
    kepid: int | None = 12345678,
    quarter: int = 5,
    primary_kepid: int | None | str = "SAME_AS_TABLE",
    table_kepid: int | None | str = "SAME_AS_TABLE",
    n: int = 80,
) -> Path:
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

    pk = kepid if primary_kepid == "SAME_AS_TABLE" else primary_kepid
    tk = kepid if table_kepid == "SAME_AS_TABLE" else table_kepid
    if pk is not None:
        table.header["KEPLERID"] = pk  # not typical, but used for conflict tests
    primary = fits.PrimaryHDU()
    if pk is not None:
        primary.header["KEPLERID"] = pk
    # allow table-specific override
    if table_kepid != "SAME_AS_TABLE":
        if tk is None:
            if "KEPLERID" in table.header:
                del table.header["KEPLERID"]
        else:
            table.header["KEPLERID"] = tk
    if primary_kepid != "SAME_AS_TABLE":
        if pk is None:
            if "KEPLERID" in primary.header:
                del primary.header["KEPLERID"]
        else:
            primary.header["KEPLERID"] = pk

    hdul = fits.HDUList([primary, table])
    hdul.writeto(path, overwrite=True)
    return path


def _cfg() -> PreprocessingConfig:
    return PreprocessingConfig(
        quality_policy="zero",
        segment_gap_days=0.75,
        min_segment_samples=32,
        detrend_window_cadences=41,
        detrend_min_window_cadences=11,
    )


def test_validate_matching_kepid(tmp_path: Path) -> None:
    p = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    detail = validate_fits_target_identity(p, 12345678)
    assert detail["status"] == "match"
    assert detail["actual_kepid"] == 12345678


def test_read_lightcurve_accepts_matching_expected_kepid(tmp_path: Path) -> None:
    p = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    lc = read_lightcurve(p, expected_kepid=12345678)
    assert lc.kepid == 12345678


def test_reject_mismatched_kepid(tmp_path: Path) -> None:
    p = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    with pytest.raises(FitsTargetIdentityError, match="mismatch") as exc:
        validate_fits_target_identity(p, 87654321)
    assert exc.value.status == "mismatch"
    with pytest.raises(FitsTargetIdentityError):
        read_lightcurve(p, expected_kepid=87654321)


def test_reject_missing_kepid_header(tmp_path: Path) -> None:
    p = _make_minimal_kepler_fits(
        tmp_path / "k.fits", kepid=None, primary_kepid=None, table_kepid=None
    )
    with pytest.raises(FitsTargetIdentityError, match="missing") as exc:
        validate_fits_target_identity(p, 12345678)
    assert exc.value.status == "missing_kepid_header"


def test_reject_malformed_kepid_header(tmp_path: Path) -> None:
    p = _make_minimal_kepler_fits(
        tmp_path / "k.fits", kepid=None, primary_kepid="not-an-int", table_kepid=None
    )
    with pytest.raises(FitsTargetIdentityError, match="malformed") as exc:
        validate_fits_target_identity(p, 12345678)
    assert exc.value.status == "malformed_kepid_header"


def test_reject_conflicting_header_kepids(tmp_path: Path) -> None:
    p = _make_minimal_kepler_fits(
        tmp_path / "k.fits", kepid=None, primary_kepid=12345678, table_kepid=87654321
    )
    with pytest.raises(FitsTargetIdentityError, match="conflicting") as exc:
        validate_fits_target_identity(p, 12345678)
    assert exc.value.status == "conflicting_kepid_header"


def test_generic_read_without_expected_kepid_preserved(tmp_path: Path) -> None:
    p = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    lc = read_lightcurve(p)
    assert lc.kepid == 12345678


def test_preprocess_rejects_mismatch_before_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _make_minimal_kepler_fits(tmp_path / "k.fits", kepid=12345678)
    called = {"n": 0}
    from astrotransit.preprocessing import pipeline

    real = pipeline.preprocess_lightcurve

    def spy(*args, **kwargs):
        called["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "preprocess_lightcurve", spy)
    with pytest.raises(FitsTargetIdentityError):
        preprocess_lightcurve_file(p, _cfg(), expected_kepid=87654321)
    assert called["n"] == 0


def test_multi_file_multi_quarter_preserves_identity(tmp_path: Path) -> None:
    p1 = _make_minimal_kepler_fits(tmp_path / "k1.fits", kepid=11111111, quarter=1)
    p2 = _make_minimal_kepler_fits(tmp_path / "k2.fits", kepid=22222222, quarter=2)
    r1 = preprocess_lightcurve_file(p1, _cfg(), expected_kepid=11111111)
    r2 = preprocess_lightcurve_file(p2, _cfg(), expected_kepid=22222222)
    assert r1.kepid == 11111111
    assert r1.quarter_header == 1
    assert r2.kepid == 22222222
    assert r2.quarter_header == 2

    # Cross-file mismatch must be rejected
    with pytest.raises(FitsTargetIdentityError):
        preprocess_lightcurve_file(p1, _cfg(), expected_kepid=22222222)


def test_process_local_expected_kepid_count_mismatch_rejected(
    tmp_path: Path, project_root: Path
) -> None:
    import sys

    sys.path.insert(0, str(project_root / "scripts"))
    try:
        import pilot_workflow

        args = type(
            "A",
            (),
            {"expected_kepid": [1, 2], "target_manifest": None},
        )()
        with pytest.raises(SystemExit, match="count must match"):
            pilot_workflow._resolve_expected_kepids_for_fits(
                [tmp_path / "a.fits", tmp_path / "b.fits", tmp_path / "c.fits"], args
            )
    finally:
        if str(project_root / "scripts") in sys.path:
            sys.path.remove(str(project_root / "scripts"))


def test_process_local_target_manifest_requires_unambiguous_mapping(
    tmp_path: Path, project_root: Path
) -> None:
    import json
    import sys

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"targets": [{"kepid": 1}]}), encoding="utf-8")
    sys.path.insert(0, str(project_root / "scripts"))
    try:
        import pilot_workflow

        args = type("A", (), {"expected_kepid": None, "target_manifest": str(manifest)})()
        with pytest.raises(SystemExit, match="unambiguous file->KEPID mapping"):
            pilot_workflow._resolve_expected_kepids_for_fits([tmp_path / "a.fits"], args)
    finally:
        if str(project_root / "scripts") in sys.path:
            sys.path.remove(str(project_root / "scripts"))
