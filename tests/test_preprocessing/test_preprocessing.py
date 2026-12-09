"""Tests for preprocessing pipeline (D-007/D-008)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from astrotransit.data.fits_reader import LightCurveData, sha256_file
from astrotransit.preprocessing.models import PreprocessingConfig
from astrotransit.preprocessing.pipeline import (
    load_preprocessing_config,
    preprocess_lightcurve,
    preprocess_lightcurve_file,
    save_preprocessing_result,
)


def make_lc(
    *,
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None = None,
    quality: np.ndarray | None = None,
    quarter: int = 2,
    kepid: int = 12345678,
    quality_column: str = "SAP_QUALITY",
    cadenceno: np.ndarray | None = None,
    path: Path | None = None,
) -> LightCurveData:
    n = len(time)
    if flux_err is None:
        flux_err = np.full(n, 1.0, dtype=np.float64)
    if quality is None:
        quality = np.zeros(n, dtype=np.int64)
    if cadenceno is None:
        cadenceno = np.arange(n, dtype=np.int32)
    p = path or Path("synthetic.fits")
    return LightCurveData(
        path=p,
        kepid=kepid,
        quarter=quarter,
        time_bkjd=np.asarray(time, dtype=np.float64),
        pdcsap_flux=np.asarray(flux, dtype=np.float64),
        pdcsap_flux_err=np.asarray(flux_err, dtype=np.float64),
        sap_flux=np.asarray(flux, dtype=np.float64),
        sap_flux_err=np.asarray(flux_err, dtype=np.float64),
        quality=np.asarray(quality, dtype=np.int64),
        quality_column=quality_column,
        cadenceno=np.asarray(cadenceno),
        header={"KEPLERID": kepid, "QUARTER": quarter},
        n_rows=n,
    )


def base_config(**kwargs) -> PreprocessingConfig:
    defaults = dict(
        quality_policy="zero",
        quality_ignore_bits=(),
        segment_gap_days=0.75,
        min_segment_samples=32,
        normalization_method="median_divide_minus_one",
        detrend_method="rolling_median",
        detrend_window_cadences=41,  # smaller for synthetic tests
        detrend_min_window_cadences=11,
    )
    defaults.update(kwargs)
    return PreprocessingConfig(**defaults)


def test_missing_and_non_finite_flux_values(tmp_path: Path) -> None:
    time = np.linspace(0, 10, 200)
    flux = np.full(200, 1000.0)
    flux[10] = np.nan
    flux[20] = np.inf
    flux[30] = -np.inf
    lc = make_lc(time=time, flux=flux, path=tmp_path / "s.fits")
    # write a dummy file for sha256
    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    result = preprocess_lightcurve(lc.path, lc, base_config())

    assert len(result.time_bkjd) == 200
    assert not result.is_valid[10]
    assert not result.is_valid[20]
    assert not result.is_valid[30]
    assert result.exclusion_reason[10] == "non_finite_flux"
    assert result.exclusion_reason[20] == "non_finite_flux"
    assert result.exclusion_reason[30] == "non_finite_flux"
    assert result.summary["rejection_reasons"]["non_finite_flux"] >= 3


@pytest.mark.parametrize("quality_column", ["SAP_QUALITY", "QUALITY"])
def test_quality_and_sap_quality_handling(tmp_path: Path, quality_column: str) -> None:
    time = np.linspace(0, 10, 200)
    flux = np.full(200, 1000.0)
    quality = np.zeros(200, dtype=np.int64)
    quality[5] = 16
    quality[6] = 64
    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    lc = make_lc(
        time=time,
        flux=flux,
        quality=quality,
        quality_column=quality_column,
        path=tmp_path / "s.fits",
    )
    result = preprocess_lightcurve(lc.path, lc, base_config(quality_policy="zero"))

    assert result.quality_column == quality_column
    assert not result.is_valid[5]
    assert not result.is_valid[6]
    assert result.exclusion_reason[5] == "quality_flag"
    assert result.summary["quality_report"]["policy"] == "zero"
    assert result.summary["quality_report"]["n_reject"] == 2


def test_segment_boundaries_and_large_gaps(tmp_path: Path) -> None:
    t1 = np.linspace(0, 5, 100)
    t2 = np.linspace(7, 12, 100)  # 2-day gap
    time = np.concatenate([t1, t2])
    flux = np.full(200, 1000.0)
    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    lc = make_lc(time=time, flux=flux, path=tmp_path / "s.fits")
    result = preprocess_lightcurve(lc.path, lc, base_config(segment_gap_days=0.75))

    assert len(result.segments) == 2
    assert set(result.combined_segment_id.tolist()) == {0, 1}
    # boundary: no cross-segment in segment ids
    assert result.segment_id[99] == 0
    assert result.segment_id[100] == 1
    # gap preserved: no observations between 5 and 7 in combined
    combined = result.combined_time_bkjd
    assert np.all((combined <= 5.1) | (combined >= 6.9))
    assert result.summary["combined_span_days"] > 11.5


def test_normalization(tmp_path: Path) -> None:
    time = np.linspace(0, 10, 200)
    flux = np.full(200, 2000.0)
    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    lc = make_lc(time=time, flux=flux, path=tmp_path / "s.fits")
    result = preprocess_lightcurve(lc.path, lc, base_config())

    valid = result.is_valid
    np.testing.assert_allclose(result.normalized_flux[valid], 0.0, atol=1e-10)
    # combined detrended should also be ~0
    np.testing.assert_allclose(result.combined_flux, 0.0, atol=1e-10)


def test_trend_removal(tmp_path: Path) -> None:
    time = np.linspace(0, 20, 400)
    trend = 0.01 * (time - 10)  # low-frequency slope in normalized space equivalent
    flux = 1000.0 * (1.0 + trend)
    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    lc = make_lc(time=time, flux=flux, path=tmp_path / "s.fits")
    result = preprocess_lightcurve(
        lc.path, lc, base_config(detrend_window_cadences=81, detrend_min_window_cadences=21)
    )

    valid = result.is_valid
    # detrended should remove most of the slope
    x = result.detrended_flux[valid]
    # linear fit residual slope should be near zero
    t = time[valid]
    coeff = np.polyfit(t - t.mean(), x, 1)[0]
    assert abs(coeff) < 0.001, f"residual slope too large: {coeff}"


def test_timestamp_preservation(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    time = np.sort(rng.uniform(0, 30, 300))
    flux = 1000.0 + rng.normal(0, 1, 300)
    flux[::50] = np.nan
    quality = np.zeros(300, dtype=np.int64)
    quality[::40] = 16
    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    lc = make_lc(time=time, flux=flux, quality=quality, path=tmp_path / "s.fits")
    result = preprocess_lightcurve(lc.path, lc, base_config())

    # original timestamps preserved exactly
    np.testing.assert_array_equal(result.time_bkjd, time)
    # combined timestamps are subset of original, in original time order
    assert np.all(np.diff(result.combined_time_bkjd) > 0)
    original_set = set(np.round(time[np.isfinite(time)], 12))
    for t in np.round(result.combined_time_bkjd, 12):
        assert t in original_set


def test_no_cross_segment_smoothing(tmp_path: Path) -> None:
    t1 = np.linspace(0, 5, 120)
    t2 = np.linspace(7, 12, 120)  # gap
    time = np.concatenate([t1, t2])
    flux = np.concatenate([np.full(120, 1000.0), np.full(120, 2000.0)])  # different levels
    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    lc = make_lc(time=time, flux=flux, path=tmp_path / "s.fits")
    result = preprocess_lightcurve(
        lc.path, lc, base_config(segment_gap_days=0.75, detrend_window_cadences=41)
    )

    assert len(result.segments) == 2
    # Each segment normalized independently: both should be ~0 despite different raw levels
    for sid in [0, 1]:
        seg_mask = (result.combined_segment_id == sid)
        np.testing.assert_allclose(result.combined_flux[seg_mask], 0.0, atol=1e-6)
    # ensure no values exist in the gap
    assert not np.any((result.combined_time_bkjd > 5.1) & (result.combined_time_bkjd < 6.9))


def test_transit_preservation_synthetic_injection(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 600
    time = np.linspace(0, 30, n)
    # baseline flux with low-frequency trend
    baseline = 1000.0 * (1.0 + 0.002 * np.sin(2 * np.pi * time / 20.0))
    noise = rng.normal(0, 0.2, n)
    flux = baseline + noise

    # Inject synthetic transit-like dips (short duration)
    depth = 0.005  # 0.5%
    duration_days = 0.2  # ~4.8 hours, ~10 cadences
    transit_centers = [8.0, 18.0]
    injected = flux.copy()
    for tc in transit_centers:
        in_transit = np.abs(time - tc) < (duration_days / 2)
        injected[in_transit] *= (1.0 - depth)

    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    lc = make_lc(time=time, flux=injected, path=tmp_path / "s.fits")
    result = preprocess_lightcurve(
        lc.path,
        lc,
        base_config(detrend_window_cadences=121, detrend_min_window_cadences=31),
    )

    # Measure residual dip depth in detrended/normalized space.
    out = result.detrended_flux.copy()
    valid = result.is_valid & np.isfinite(out)
    for tc in transit_centers:
        in_transit = valid & (np.abs(time - tc) < (duration_days / 2))
        oot = valid & (np.abs(time - tc) > duration_days) & (np.abs(time - tc) < 1.5)
        assert in_transit.sum() >= 3
        assert oot.sum() >= 10
        dip = np.median(out[oot]) - np.median(out[in_transit])
        # Expect substantial fraction of injected depth preserved.
        assert dip > depth * 0.5, f"transit at {tc} attenuated: dip={dip}, expected~{depth}"

    # No catalogue ephemeris used - just a sanity check on config/metadata
    assert "koi_period" not in json.dumps(result.to_metadata()).lower()


def test_reproducibility(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    time = np.linspace(0, 10, 200)
    flux = 1000.0 + rng.normal(0, 1, 200)
    (tmp_path / "s.fits").write_bytes(b"SIMPLE")
    lc = make_lc(time=time, flux=flux, path=tmp_path / "s.fits")
    cfg = base_config()
    r1 = preprocess_lightcurve(lc.path, lc, cfg)
    r2 = preprocess_lightcurve(lc.path, lc, cfg)

    np.testing.assert_array_equal(r1.is_valid, r2.is_valid)
    np.testing.assert_allclose(r1.combined_flux, r2.combined_flux, equal_nan=True)
    np.testing.assert_array_equal(r1.combined_time_bkjd, r2.combined_time_bkjd)
    np.testing.assert_array_equal(r1.segment_id, r2.segment_id)


def test_config_loading(project_root: Path) -> None:
    cfg = load_preprocessing_config("preprocessing")
    assert cfg.quality_policy in {"zero", "ignore_bits"}
    assert cfg.detrend_window_cadences >= 3
    assert cfg.max_interpolation_gap_days == 0.0


@pytest.mark.integration
def test_real_verified_fits_preprocessing(kepler_fits_files: list[Path], tmp_path: Path) -> None:
    # Use the known verified fixture file; acquisition may add more FITS files.
    preferred = [p for p in kepler_fits_files if p.name == "kplr010797460-2009259160929_llc.fits"]
    fits_path = preferred[0] if preferred else kepler_fits_files[0]
    result = preprocess_lightcurve_file(fits_path, base_config(detrend_window_cadences=121))

    assert result.source_sha256 == sha256_file(fits_path)
    if fits_path.name == "kplr010797460-2009259160929_llc.fits":
        assert len(result.time_bkjd) == 4354
    assert result.summary["n_retained"] > 0
    assert result.summary["n_retained"] < len(result.time_bkjd)
    assert len(result.combined_time_bkjd) == result.summary["n_retained"]
    # timestamps preserved as subset
    assert np.all(np.isfinite(result.combined_time_bkjd))
    assert np.all(np.diff(result.combined_time_bkjd) >= 0)
    # no NaNs in combined flux
    assert np.all(np.isfinite(result.combined_flux))
    # flux_err must be scaled to normalized/detrended units (regression for SNR audit)
    med_err = float(np.nanmedian(result.combined_flux_err))
    assert np.isfinite(med_err) and 0 < med_err < 0.01
    assert med_err < 10 * float(np.std(result.combined_flux))
    # provenance
    paths = save_preprocessing_result(result, tmp_path)
    assert paths["npz"].exists()
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert meta["source_sha256"] == result.source_sha256
    assert "rejection_reasons" in meta["summary"]
