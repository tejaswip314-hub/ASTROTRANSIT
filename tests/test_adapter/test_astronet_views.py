from __future__ import annotations

import numpy as np
import pytest

from astrotransit.adapter.astronet_views import (
    ADAPTER_SPEC_VERSION,
    SOURCE_REFERENCE_COMMIT_SHA,
    AdapterConfig,
    build_astronet_views,
    generate_view,
    global_view,
    local_view,
    phase_fold_and_sort_light_curve,
    phase_fold_time,
)
from astrotransit.adapter.models import AdapterFailure, AdapterResult


def _make_synthetic(period_days: float = 10.0, duration_hours: float = 5.0, n: int = 2000):
    # Deterministic synthetic light curve with a simple dip centered at epoch.
    epoch = 100.0
    time = np.linspace(epoch - 30.0, epoch + 30.0, n, dtype=np.float64)
    phase = ((time - epoch + 0.5 * period_days) % period_days) / period_days - 0.5
    flux = np.ones(n, dtype=np.float64)
    duration_days = duration_hours / 24.0
    in_transit = np.abs(phase * period_days) <= (duration_days / 2.0)
    flux[in_transit] -= 0.01
    return time, flux, period_days, epoch, duration_hours


def test_phase_fold_maps_epoch_to_zero():
    time = np.array([100.0, 105.0, 95.0])
    folded = phase_fold_time(time, period=10.0, t0=100.0)
    assert np.isclose(folded[0], 0.0)
    # 105 with period 10 around t0=100: mod(105 + (5-100), 10)-5 = mod(10,10)-5 = -5
    assert np.isclose(folded[1], -5.0)
    # 95 => mod(95 + (5-100),10)-5 = mod(0,10)-5 = -5? wait: 95-100 = -5 -> fold to -5
    assert np.isclose(folded[2], -5.0)


def test_phase_fold_negative_and_positive_phase_boundaries():
    period = 10.0
    t0 = 50.0
    time = np.array([t0 - 5.0, t0 - 2.5, t0, t0 + 2.5, t0 + 4.999999])
    folded = phase_fold_time(time, period=period, t0=t0)
    assert np.isclose(folded[0], -5.0)
    assert np.isclose(folded[1], -2.5)
    assert np.isclose(folded[2], 0.0)
    assert np.isclose(folded[3], 2.5)
    assert folded[4] < 5.0
    assert np.all(folded >= -period / 2)
    assert np.all(folded < period / 2)


def test_stable_sort_preserves_tied_order():
    # identical folded times should keep original order when stable
    period = 10.0
    t0 = 0.0
    time = np.array([0.0, 10.0, -10.0, 1.0])
    values = np.array([10.0, 20.0, 30.0, 40.0])
    folded, sorted_values, sorted_idx = phase_fold_and_sort_light_curve(
        time, values, period, t0, stable=True
    )
    assert np.allclose(folded[:3], 0.0)
    assert list(sorted_values[:3]) == [10.0, 20.0, 30.0]
    assert list(sorted_idx[:3]) == [0, 1, 2]


def test_global_view_shape_and_geometry():
    time, flux, period, epoch, _ = _make_synthetic()
    folded, folded_flux, _ = phase_fold_and_sort_light_curve(time, flux, period, epoch)
    gv, counts, diag = global_view(folded, folded_flux, period)
    assert gv.shape == (2001,)
    assert gv.dtype == np.float32
    assert counts.shape == (2001,)
    assert diag.num_bins == 2001
    assert np.isclose(diag.bin_width, period / 2001.0)
    assert np.isclose(diag.t_min, -period / 2.0)
    assert np.isclose(diag.t_max, period / 2.0)


def test_local_view_shape_and_geometry():
    time, flux, period, epoch, duration_hours = _make_synthetic()
    duration_days = duration_hours / 24.0
    folded, folded_flux, _ = phase_fold_and_sort_light_curve(time, flux, period, epoch)
    lv, counts, diag = local_view(folded, folded_flux, period, duration_days)
    assert lv.shape == (201,)
    assert lv.dtype == np.float32
    assert counts.shape == (201,)
    assert diag.num_bins == 201
    assert np.isclose(diag.bin_width, 0.16 * duration_days)
    assert np.isclose(diag.t_min, max(-period / 2.0, -4 * duration_days))
    assert np.isclose(diag.t_max, min(period / 2.0, 4 * duration_days))


def test_overlapping_sliding_bins_count_same_point_multiple_times():
    # Construct a case where bin_width > bin_spacing so bins overlap.
    x = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    view, counts, _ = generate_view(
        x,
        y,
        num_bins=3,
        bin_width=1.2,
        t_min=0.0,
        t_max=2.0,
        normalize=False,
        view_name="test",
    )
    # bin_spacing = (2.0 - 0.0 - 1.2)/(3-1)=0.4
    # bins: [0,1.2), [0.4,1.6), [0.8,2.0)  (right-exclusive)
    # x=1.0 falls in all three bins; x=2.0 is excluded from last bin by < bin_max
    assert counts.tolist() == [3, 3, 2]
    assert np.allclose(view, [2.0, 3.0, 3.5])


def test_median_aggregation_used():
    x = np.array([0.0, 0.1, 0.2, 1.0, 1.1, 1.2])
    y = np.array([1.0, 100.0, 2.0, 10.0, 10.0, 10.0])
    view, counts, _ = generate_view(
        x,
        y,
        num_bins=2,
        bin_width=0.5,
        t_min=0.0,
        t_max=1.3,
        normalize=False,
        view_name="test",
    )
    # bins: [0.0,0.5), [0.8,1.3)  -> medians 2.0 and 10.0
    assert counts.tolist() == [3, 3]
    assert np.allclose(view, [2.0, 10.0])


def test_empty_bin_fallback_uses_global_median_of_input_values():
    x = np.array([0.0, 0.1, 0.9, 1.0])
    y = np.array([10.0, 20.0, 30.0, 40.0])  # median 25
    view, counts, diag = generate_view(
        x,
        y,
        num_bins=3,
        bin_width=0.2,
        t_min=0.0,
        t_max=1.0,
        normalize=False,
        view_name="test",
    )
    # bin_spacing=(1.0-0.2)/2=0.4 -> bins [0,0.2), [0.4,0.6), [0.8,1.0) (right-exclusive)
    # x=1.0 is not < 1.0, so last bin contains only 0.9
    assert counts.tolist() == [2, 0, 1]
    assert np.isclose(view[1], 25.0)
    assert np.isclose(diag.median_input_values, 25.0)


def test_view_normalization_formula():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    view, _, diag = generate_view(
        x,
        y,
        num_bins=4,
        bin_width=0.5,
        t_min=0.0,
        t_max=3.1,
        normalize=True,
        view_name="test",
    )
    # one point per bin: raw [1,2,3,4], median 2.5 => centered [-1.5,-0.5,0.5,1.5]
    # abs(min(centered))=1.5 => normalized [-1,-1/3,1/3,1]
    assert np.allclose(view, np.array([-1.0, -1 / 3, 1 / 3, 1.0], dtype=np.float32))
    assert np.isclose(diag.median_view_before_center, 2.5)
    assert np.isclose(diag.min_view_after_center, -1.5)
    assert np.isclose(diag.normalization_denominator, 1.5)


def test_duration_hours_to_days_conversion():
    time, flux, period, epoch, duration_hours = _make_synthetic(duration_hours=12.0)
    result = build_astronet_views(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=1234567,
    )
    assert isinstance(result, AdapterResult)
    assert np.isclose(result.provenance["duration_hours"], 12.0)
    assert np.isclose(result.provenance["duration_days"], 0.5)
    expected_width = 0.16 * 0.5
    assert np.isclose(result.local_diagnostics.bin_width, expected_width)


def test_invalid_ephemerides_fail_closed():
    time, flux, period, epoch, duration_hours = _make_synthetic()
    bad = dict(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=123,
    )

    r = build_astronet_views(**{**bad, "period_days": 0.0})
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "invalid_period"

    r = build_astronet_views(**{**bad, "duration_hours": -1.0})
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "invalid_duration"

    r = build_astronet_views(**{**bad, "epoch_bkjd": np.nan})
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "invalid_epoch"

    r = build_astronet_views(**{**bad, "duration_hours": 240.1, "period_days": 10.0})
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "invalid_duration"  # duration_days >= period


def test_nonfinite_observations_fail_closed():
    time, flux, period, epoch, duration_hours = _make_synthetic()
    flux2 = flux.copy()
    flux2[10] = np.nan
    r = build_astronet_views(
        combined_time_bkjd=time,
        combined_flux=flux2,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=123,
    )
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "nonfinite_input"
    assert r.diagnostics["n_nonfinite_flux"] == 1


def test_mismatched_array_lengths_fail_closed():
    time, flux, period, epoch, duration_hours = _make_synthetic()
    r = build_astronet_views(
        combined_time_bkjd=time[:-1],
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=123,
    )
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "length_mismatch"


def test_zero_normalization_denominator_fail_closed():
    # Constant flux -> constant view -> centered min abs is zero.
    time = np.linspace(0.0, 10.0, 100)
    flux = np.ones(100)
    r = build_astronet_views(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=2.0,
        epoch_bkjd=0.0,
        duration_hours=2.0,
        candidate_id="cand1",
        kepid=123,
    )
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "invalid_normalization_denominator"
    assert r.candidate_id == "cand1"
    assert r.kepid == 123


def test_output_shape_dtype_and_finiteness():
    time, flux, period, epoch, duration_hours = _make_synthetic()
    r = build_astronet_views(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=123,
    )
    assert isinstance(r, AdapterResult)
    assert r.global_view.shape == (2001, 1)
    assert r.local_view.shape == (201, 1)
    assert r.global_view.dtype == np.float32
    assert r.local_view.dtype == np.float32
    assert np.all(np.isfinite(r.global_view))
    assert np.all(np.isfinite(r.local_view))


def test_structured_failure_record_preserves_identity():
    r = build_astronet_views(
        combined_time_bkjd=np.array([1.0, 2.0]),
        combined_flux=np.array([1.0, 2.0]),
        period_days=-1.0,
        epoch_bkjd=0.0,
        duration_hours=1.0,
        candidate_id="kepid-99-cand-1",
        kepid=99,
        provenance={"source_fits_sha256": "abc"},
    )
    assert isinstance(r, AdapterFailure)
    assert r.status == "failed"
    assert r.candidate_id == "kepid-99-cand-1"
    assert r.kepid == 99
    assert r.error_code == "invalid_period"
    assert "source_fits_sha256" in r.provenance
    assert r.provenance["adapter_spec_version"] == ADAPTER_SPEC_VERSION


def test_provenance_and_config_hash_recorded():
    time, flux, period, epoch, duration_hours = _make_synthetic()
    cfg = AdapterConfig()
    r = build_astronet_views(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=123,
        provenance={"source_fits_sha256": "deadbeef", "preprocessing_config_hash": "cfg1"},
        config=cfg,
    )
    assert isinstance(r, AdapterResult)
    assert r.provenance["source_fits_sha256"] == "deadbeef"
    assert r.provenance["preprocessing_config_hash"] == "cfg1"
    assert r.provenance["config_hash"] == cfg.config_hash()
    assert r.provenance["adapter_spec_version"] == ADAPTER_SPEC_VERSION
    assert r.provenance["source_reference_commit_sha"] == SOURCE_REFERENCE_COMMIT_SHA
    assert r.provenance["output_global_sha256"]
    assert r.provenance["output_local_sha256"]
    assert r.provenance["sort_policy"] == "stable_mergesort"


def test_deterministic_output_for_same_input():
    time, flux, period, epoch, duration_hours = _make_synthetic()
    kwargs = dict(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=123,
    )
    r1 = build_astronet_views(**kwargs)
    r2 = build_astronet_views(**kwargs)
    assert isinstance(r1, AdapterResult)
    assert isinstance(r2, AdapterResult)
    assert np.array_equal(r1.global_view, r2.global_view)
    assert np.array_equal(r1.local_view, r2.local_view)
    assert r1.provenance["output_global_sha256"] == r2.provenance["output_global_sha256"]
    assert r1.provenance["output_local_sha256"] == r2.provenance["output_local_sha256"]


def test_forbidden_fields_cannot_enter_model_tensors_or_required_contract():
    # The adapter API accepts only allowed fields and returns only two view tensors.
    time, flux, period, epoch, duration_hours = _make_synthetic()
    forbidden = {
        "koi_period": 10.0,
        "koi_time0bk": 100.0,
        "koi_duration": 5.0,
        "koi_disposition": "CONFIRMED",
        "koi_pdisposition": "CANDIDATE",
        "av_training_set": "PC",
        "d011_match_outcome": "matched",
        "d014_eligibility": "excluded_2p_alias_supervised_policy",
    }
    # Passing forbidden fields as unexpected kwargs must fail (TypeError) rather than being used.
    with pytest.raises(TypeError):
        build_astronet_views(
            combined_time_bkjd=time,
            combined_flux=flux,
            period_days=period,
            epoch_bkjd=epoch,
            duration_hours=duration_hours,
            candidate_id="cand1",
            kepid=123,
            **forbidden,  # type: ignore[arg-type]
        )

    r = build_astronet_views(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=123,
        provenance={"source_fits_sha256": "abc"},
    )
    assert isinstance(r, AdapterResult)
    # Only the two tensor inputs are exposed as model-input arrays.
    assert isinstance(r.global_view, np.ndarray)
    assert isinstance(r.local_view, np.ndarray)
    meta = r.to_metadata()
    assert "global_view_shape" in meta
    assert "local_view_shape" in meta
    assert "global_diagnostics" in meta
    assert "local_diagnostics" in meta
    # No forbidden KOI/matching/label fields in provenance or metadata.
    serialized = str(meta).lower()
    for key in forbidden:
        assert key not in meta["provenance"]
        assert key not in serialized


def test_insufficient_observations_fail_closed():
    r = build_astronet_views(
        combined_time_bkjd=np.array([1.0]),
        combined_flux=np.array([1.0]),
        period_days=2.0,
        epoch_bkjd=0.0,
        duration_hours=2.0,
        candidate_id="cand1",
        kepid=123,
    )
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "insufficient_observations"


def test_invalid_identity_fail_closed():
    time, flux, period, epoch, duration_hours = _make_synthetic()
    r = build_astronet_views(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="",
        kepid=123,
    )
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "invalid_identity"

    r = build_astronet_views(
        combined_time_bkjd=time,
        combined_flux=flux,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        candidate_id="cand1",
        kepid=None,
    )
    assert isinstance(r, AdapterFailure)
    assert r.error_code == "invalid_identity"
