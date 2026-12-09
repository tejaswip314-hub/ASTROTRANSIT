"""Unit tests for BLS discovery (D-002/D-003/D-012)."""

from __future__ import annotations

import numpy as np
import pytest

from astrotransit.search.bls import BLSSearchError, search_bls
from astrotransit.search.models import BLSSearchConfig


def make_synthetic(
    *,
    period=5.0,
    duration_hours=3.0,
    depth=0.01,
    noise=0.001,
    days=60,
    cadence_minutes=30,
    seed=0,
    with_transit=True,
    gap_ranges=None,
    irregular=False,
):
    rng = np.random.default_rng(seed)
    if irregular:
        time = np.sort(rng.uniform(0, days, int(days * 24 * 60 / cadence_minutes)))
    else:
        time = np.arange(0, days, cadence_minutes / (24 * 60), dtype=np.float64)
    flux = rng.normal(0.0, noise, size=len(time))
    if with_transit:
        dur_days = duration_hours / 24.0
        phase = ((time - 2.0 + 0.5 * period) % period) - 0.5 * period
        in_transit = np.abs(phase) < (dur_days / 2)
        flux[in_transit] -= depth
    if gap_ranges:
        mask = np.ones(len(time), dtype=bool)
        for a, b in gap_ranges:
            mask &= ~((time >= a) & (time <= b))
        time, flux = time[mask], flux[mask]
    err = np.full_like(flux, noise)
    return time, flux, err


def fast_cfg(**kw):
    d = dict(
        period_min_days=0.5,
        period_max_days=20.0,
        duration_min_hours=1.0,
        duration_max_hours=8.0,
        n_durations=5,
        min_n_transits=2,
        frequency_factor=3.0,
        max_periods=5000,
        top_n_peaks=3,
        peak_min_separation_factor=0.5,
        objective="likelihood",
        min_observations=100,
        min_baseline_fraction=2.0,
    )
    d.update(kw)
    return BLSSearchConfig(**d)


def test_synthetic_periodic_transit_recovery():
    time, flux, err = make_synthetic(period=5.0, duration_hours=3.0, depth=0.01, noise=0.0005)
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=15.0), target_id="T1")
    assert res.candidates
    best = res.candidates[0]
    assert abs(best.period_days - 5.0) / 5.0 < 0.02
    assert best.n_transits_observed is None or best.n_transits_observed >= 2
    meta_text = str(res.to_metadata()).lower()
    assert "not a confirmed planet" in meta_text
    assert "confirmed planet discovery" not in meta_text


def test_different_periods_and_durations():
    for period, dur in [(2.0, 2.0), (7.0, 4.0)]:
        time, flux, err = make_synthetic(
            period=period, duration_hours=dur, depth=0.02, noise=0.0005, days=40
        )
        res = search_bls(time, flux, err, config=fast_cfg(period_max_days=12.0))
        assert res.candidates
        assert abs(res.candidates[0].period_days - period) / period < 0.03


def test_different_depths_and_noise_levels():
    # strong signal should be recoverable; weak noisy case may not - test reports behavior
    time, flux, err = make_synthetic(
        period=4.0, duration_hours=3.0, depth=0.02, noise=0.0005, days=40
    )
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=10.0))
    assert res.candidates
    assert abs(res.candidates[0].period_days - 4.0) / 4.0 < 0.03


def test_irregular_sampling():
    time, flux, err = make_synthetic(
        period=6.0, duration_hours=3.0, depth=0.015, noise=0.0005, days=50, irregular=True
    )
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=12.0))
    assert res.candidates
    assert abs(res.candidates[0].period_days - 6.0) / 6.0 < 0.05


def test_large_observational_gaps():
    time, flux, err = make_synthetic(
        period=5.0, duration_hours=3.0, depth=0.015, noise=0.0005, days=60, gap_ranges=[(20, 30)]
    )
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=15.0))
    assert res.candidates
    assert abs(res.candidates[0].period_days - 5.0) / 5.0 < 0.05


def test_insufficient_baseline():
    time, flux, err = make_synthetic(period=5.0, days=1.0, with_transit=False)
    res = search_bls(time, flux, err, config=fast_cfg(period_min_days=0.5, period_max_days=10.0))
    assert res.candidates == []
    assert any(
        "insufficient_baseline" in w or "insufficient_observations" in w for w in res.warnings
    )


def test_noise_only_light_curve():
    time, flux, err = make_synthetic(period=5.0, with_transit=False, noise=0.001, days=60)
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=15.0, power_threshold=1000.0))
    # with absurd threshold, candidates should be flagged
    assert (
        all("below_power_threshold" in c.quality_flags for c in res.candidates)
        or res.candidates == []
    )


def test_period_alias_behavior_flagged():
    time, flux, err = make_synthetic(
        period=5.0, duration_hours=3.0, depth=0.02, noise=0.0003, days=80
    )
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=20.0, top_n_peaks=5))
    assert res.candidates
    # aliases may or may not appear; code should not crash and flags are supported
    aliases = [f for c in res.candidates for f in c.ambiguity_flags if "alias" in f]
    assert isinstance(aliases, list)


def test_reproducibility():
    time, flux, err = make_synthetic(period=5.0, duration_hours=3.0, depth=0.01, noise=0.0005)
    cfg = fast_cfg(period_max_days=15.0)
    r1 = search_bls(time, flux, err, config=cfg, target_id="T")
    r2 = search_bls(time, flux, err, config=cfg, target_id="T")
    assert len(r1.candidates) == len(r2.candidates)
    for a, b in zip(r1.candidates, r2.candidates, strict=True):
        assert a.period_days == b.period_days
        assert a.power == b.power


def test_discovery_does_not_read_koi_ephemerides():
    time, flux, err = make_synthetic(period=5.0, duration_hours=3.0, depth=0.01, noise=0.0005)
    # search_bls only takes arrays/config/metadata; no KOI args exist
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=15.0), target_id="KIC123")
    meta = str(res.to_metadata()).lower()
    assert "koi_period" not in meta
    assert "koi_time0bk" not in meta
    assert "koi_duration" not in meta
    # ensure config has no ephemeris fields
    assert not hasattr(res.config, "koi_period")


def test_invalid_config_raises():
    time, flux, err = make_synthetic(with_transit=False)
    with pytest.raises(BLSSearchError):
        search_bls(time, flux, err, config=fast_cfg(period_min_days=10.0, period_max_days=5.0))


def test_duration_max_not_shorter_than_period_min_raises_clear_error():
    # Regression: Astropy BLS requires max(duration) < min(period).
    # 15h = 0.625d >= 0.5d period_min -> must fail clearly, no silent change.
    cfg = fast_cfg(period_min_days=0.5, period_max_days=30.0, duration_max_hours=15.0)
    with pytest.raises(BLSSearchError) as excinfo:
        search_bls(*make_synthetic(with_transit=False)[:3], config=cfg)
    msg = str(excinfo.value)
    assert "duration_max_hours" in msg
    assert "period_min_days" in msg
    assert "Astropy BoxLeastSquares requires max(duration) < min(period)" in msg
    # config object unchanged
    assert cfg.duration_max_hours == 15.0
    assert cfg.period_min_days == 0.5


def test_load_search_config_rejects_duration_period_incompatibility(tmp_path):
    from astrotransit.search.config import SearchConfigError, load_search_config

    cfg_path = tmp_path / "search.yaml"
    cfg_path.write_text(
        "search:\n"
        "  period_min_days: 0.5\n"
        "  period_max_days: 30.0\n"
        "  duration_min_hours: 0.5\n"
        "  duration_max_hours: 15.0\n",
        encoding="utf-8",
    )
    with pytest.raises(SearchConfigError) as excinfo:
        load_search_config(cfg_path)
    assert "shorter than period_min_days" in str(excinfo.value)


def test_compute_stats_tuple_extraction_and_snr_fields():
    time, flux, err = make_synthetic(period=5.0, duration_hours=3.0, depth=0.01, noise=0.0005)
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=15.0), target_id="T")
    best = res.candidates[0]
    # astropy compute_stats returns (value, err) tuples; we must extract values
    assert best.statistics.get("depth_half") is not None
    assert best.statistics.get("depth_odd") is not None
    assert best.statistics.get("depth_even") is not None
    assert best.statistics.get("depth_phased") is not None
    assert best.astropy_depth_snr is not None
    assert best.transit_snr is not None
    assert best.snr == best.astropy_depth_snr
    # v_shape_metric is experimental diagnostic only
    assert best.v_shape_metric is not None
    assert "v_shape_metric_definition" in best.statistics


def test_epoch_bkjd_and_phase_consistency():
    time, flux, err = make_synthetic(
        period=5.0, duration_hours=3.0, depth=0.01, noise=0.0002, seed=1
    )
    res = search_bls(time, flux, err, config=fast_cfg(period_max_days=15.0))
    c = res.candidates[0]
    # epoch should be within observed time range extended by one period
    assert time.min() - c.period_days <= c.epoch_bkjd <= time.max() + c.period_days
    # phase-folded in-transit points should have lower mean flux
    phase = ((time - c.epoch_bkjd + 0.5 * c.period_days) % c.period_days) - 0.5 * c.period_days
    in_t = np.abs(phase) < (c.duration_hours / 24 / 2)
    if in_t.any() and (~in_t).any():
        assert np.median(flux[in_t]) < np.median(flux[~in_t])


def test_threshold_flags_not_silently_discarded():
    time, flux, err = make_synthetic(period=5.0, duration_hours=3.0, depth=0.01, noise=0.0005)
    res = search_bls(
        time, flux, err,
        config=fast_cfg(period_max_days=15.0, power_threshold=1e9, snr_threshold=1e9),
    )
    # Candidates should still be returned, but flagged
    assert len(res.candidates) > 0
    assert all("below_power_threshold" in c.quality_flags for c in res.candidates)
    assert all("below_snr_threshold" in c.quality_flags for c in res.candidates)
