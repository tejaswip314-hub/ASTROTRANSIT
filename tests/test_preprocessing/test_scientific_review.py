"""Focused scientific review regression tests for preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from astrotransit.data.fits_reader import LightCurveData
from astrotransit.preprocessing.models import PreprocessingConfig
from astrotransit.preprocessing.pipeline import (
    preprocess_lightcurve,
    save_preprocessing_result,
)
from astrotransit.preprocessing.quality import quality_mask
from astrotransit.preprocessing.segmentation import identify_segments


def make_lc(
    time,
    flux,
    quality=None,
    quarter=1,
    kepid=1,
    quality_column="SAP_QUALITY",
    path_name="s.fits",
):
    n = len(time)
    if quality is None:
        quality = np.zeros(n, dtype=np.int64)
    p = Path(path_name)
    return LightCurveData(
        path=p,
        kepid=kepid,
        quarter=quarter if isinstance(quarter, int) else None,
        time_bkjd=np.asarray(time, dtype=np.float64),
        pdcsap_flux=np.asarray(flux, dtype=np.float64),
        pdcsap_flux_err=np.full(n, 1.0, dtype=np.float64),
        sap_flux=np.asarray(flux, dtype=np.float64),
        sap_flux_err=np.full(n, 1.0, dtype=np.float64),
        quality=np.asarray(quality, dtype=np.int64),
        quality_column=quality_column,
        cadenceno=np.arange(n),
        header={"KEPLERID": kepid, "QUARTER": quarter if isinstance(quarter, int) else None},
        n_rows=n,
    )


def base_cfg(**kw):
    d = dict(
        quality_policy="zero",
        quality_ignore_bits=(),
        segment_gap_days=0.75,
        min_segment_samples=32,
        normalization_method="median_divide_minus_one",
        detrend_method="rolling_median",
        detrend_window_cadences=41,
        detrend_min_window_cadences=11,
    )
    d.update(kw)
    return PreprocessingConfig(**d)


# Review 1: Quarter and segment boundaries

def test_quarter_boundary_respected_even_when_gap_small(tmp_path):
    t1 = np.linspace(0, 5, 100)
    t2 = np.linspace(5.1, 10.1, 100)  # 0.1 day gap < 0.75
    time = np.concatenate([t1, t2])
    flux = np.concatenate([np.full(100, 1000.0), np.full(100, 2000.0)])
    q = np.array([1] * 100 + [2] * 100, dtype=np.int32)

    seg = identify_segments(time, base_cfg(segment_gap_days=0.75), quarter=q)
    assert len(set(seg.tolist())) == 2
    assert np.all(seg[:100] == 0)
    assert np.all(seg[100:] == 1)

    (tmp_path / "s.fits").write_bytes(b"S")
    lc = make_lc(time, flux, quarter=1, path_name=str(tmp_path / "s.fits"))
    # provide per-cadence quarter array through pipeline-supported attribute
    lc = LightCurveData(**{**lc.__dict__, "quarter": q})
    result = preprocess_lightcurve(lc.path, lc, base_cfg(segment_gap_days=0.75))

    assert len(result.segments) == 2
    assert result.segments[0].quarter == 1
    assert result.segments[1].quarter == 2
    # no normalization/detrending crosses quarter boundary
    s0 = result.combined_flux[result.combined_segment_id == result.segments[0].segment_id]
    s1 = result.combined_flux[result.combined_segment_id == result.segments[1].segment_id]
    np.testing.assert_allclose(s0, 0.0, atol=1e-6)
    np.testing.assert_allclose(s1, 0.0, atol=1e-6)
    # combined retains quarter and segment identifiers
    assert set(np.unique(result.combined_quarter).tolist()) == {1, 2}
    assert set(np.unique(result.combined_segment_id).tolist()) == {0, 1}


# Review 2: Detrending edge handling

def test_detrend_edge_handling_does_not_create_large_artifact(tmp_path):
    rng = np.random.default_rng(7)
    time = np.linspace(0, 10, 200)
    flux = 1000.0 + 0.01 * (time - 5) + rng.normal(0, 0.2, 200)
    (tmp_path / "s.fits").write_bytes(b"S")
    lc = make_lc(time, flux, path_name=str(tmp_path / "s.fits"))
    result = preprocess_lightcurve(
        lc.path, lc, base_cfg(detrend_window_cadences=41, detrend_min_window_cadences=11)
    )
    x = result.combined_flux
    # edges should not explode relative to interior
    edge = np.concatenate([x[:10], x[-10:]])
    interior = x[20:-20]
    assert np.isfinite(edge).all()
    assert np.nanmax(np.abs(edge)) < 5 * np.nanstd(interior) + 1e-6


def test_detrend_edge_preserves_transit_like_dip(tmp_path):
    rng = np.random.default_rng(3)
    time = np.linspace(0, 10, 200)
    flux = 1000.0 + rng.normal(0, 0.2, 200)
    # transit near beginning
    mask = np.abs(time - 0.7) < 0.1
    flux[mask] *= 0.995
    (tmp_path / "s.fits").write_bytes(b"S")
    lc = make_lc(time, flux, path_name=str(tmp_path / "s.fits"))
    result = preprocess_lightcurve(
        lc.path, lc, base_cfg(detrend_window_cadences=41, detrend_min_window_cadences=11)
    )
    in_t = np.abs(result.combined_time_bkjd - 0.7) < 0.1
    oot = (np.abs(result.combined_time_bkjd - 0.7) > 0.2) & (
        np.abs(result.combined_time_bkjd - 0.7) < 1.0
    )
    dip = np.median(result.combined_flux[oot]) - np.median(result.combined_flux[in_t])
    assert dip > 0.002  # at least 40% of 0.005 depth preserved in this case


# Review 3: Quality filtering

def test_quality_ignore_bits_policy():
    quality = np.array([0, 16, 32, 48, 64], dtype=np.int64)
    cfg = base_cfg(quality_policy="ignore_bits", quality_ignore_bits=(16,))
    keep, report = quality_mask(quality, cfg)
    # bit 16 ignored: values 0,16,48(32+16) allowed? 48 has bit 32 set -> rejected
    assert keep.tolist() == [True, True, False, False, False]
    assert report["n_keep"] == 2


def test_quality_missing_column_handled_explicitly(tmp_path):
    # read_lightcurve already errors if quality column missing; verify behavior
    import astropy.io.fits as fits

    from astrotransit.data.fits_reader import FitsReadError, read_lightcurve

    path = tmp_path / "noq.fits"
    cols = [
        fits.Column(name="TIME", format="D", array=np.linspace(0, 1, 10)),
        fits.Column(name="PDCSAP_FLUX", format="E", array=np.ones(10, dtype=np.float32)),
        fits.Column(name="PDCSAP_FLUX_ERR", format="E", array=np.ones(10, dtype=np.float32)),
        fits.Column(name="SAP_FLUX", format="E", array=np.ones(10, dtype=np.float32)),
        fits.Column(name="SAP_FLUX_ERR", format="E", array=np.ones(10, dtype=np.float32)),
    ]
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")])
    hdul.writeto(path, overwrite=True)
    try:
        read_lightcurve(path)
        raise AssertionError("should have raised")
    except FitsReadError as e:
        msg = str(e).lower()
        assert "required columns" in msg or "quality" in msg or "no light-curve" in msg


# Review 5: Reproducibility and provenance

def test_provenance_and_exclusion_reconciliation(tmp_path):
    rng = np.random.default_rng(0)
    time = np.linspace(0, 10, 200)
    flux = 1000.0 + rng.normal(0, 1, 200)
    flux[5] = np.nan
    quality = np.zeros(200, dtype=np.int64)
    quality[10] = 16
    (tmp_path / "s.fits").write_bytes(b"S")
    lc = make_lc(time, flux, quality=quality, path_name=str(tmp_path / "s.fits"))
    cfg = base_cfg()
    r1 = preprocess_lightcurve(lc.path, lc, cfg)
    r2 = preprocess_lightcurve(lc.path, lc, cfg)

    assert r1.source_sha256 == r2.source_sha256
    assert r1.config == r2.config
    np.testing.assert_array_equal(r1.combined_flux, r2.combined_flux)

    n = len(r1.time_bkjd)
    n_ret = int(r1.is_valid.sum())
    n_rej = int((~r1.is_valid).sum())
    assert n == n_ret + n_rej
    assert r1.summary["n_input"] == n
    assert r1.summary["n_retained"] == n_ret
    assert r1.summary["n_rejected"] == n_rej
    # reason counts reconcile
    reason_total = sum(r1.summary["rejection_reasons"].values())
    assert reason_total == n_rej

    out = save_preprocessing_result(r1, tmp_path / "out")
    import json

    meta = json.loads(out["metadata"].read_text(encoding="utf-8"))
    assert meta["source_sha256"] == r1.source_sha256
    assert meta["n_input"] == n
    assert meta["n_retained"] == n_ret
    assert meta["n_rejected"] == n_rej
    npz = np.load(out["npz"], allow_pickle=False)
    assert "combined_quarter" in npz
    assert "combined_segment_id" in npz
    assert len(npz["combined_quarter"]) == n_ret
def test_detrend_edge_preserves_transit_like_dip_at_end(tmp_path):
    rng = np.random.default_rng(4)
    time = np.linspace(0, 10, 200)
    flux = 1000.0 + rng.normal(0, 0.2, 200)
    mask = np.abs(time - 9.3) < 0.1
    flux[mask] *= 0.995
    (tmp_path / "s.fits").write_bytes(b"S")
    lc = make_lc(time, flux, path_name=str(tmp_path / "s.fits"))
    result = preprocess_lightcurve(
        lc.path, lc, base_cfg(detrend_window_cadences=41, detrend_min_window_cadences=11)
    )
    in_t = np.abs(result.combined_time_bkjd - 9.3) < 0.1
    oot = (np.abs(result.combined_time_bkjd - 9.3) > 0.2) & (
        np.abs(result.combined_time_bkjd - 9.3) < 1.0
    )
    dip = np.median(result.combined_flux[oot]) - np.median(result.combined_flux[in_t])
    assert dip > 0.002
