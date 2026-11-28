"""Scientific validation experiment for preprocessing transit preservation.

This is NOT a unit test and NOT a claim of scientific optimality. It measures
synthetic transit preservation under controlled injections.
"""

from __future__ import annotations

import json

import numpy as np

from astrotransit.data.fits_reader import LightCurveData
from astrotransit.paths import reports_dir
from astrotransit.preprocessing.models import PreprocessingConfig
from astrotransit.preprocessing.pipeline import preprocess_lightcurve


def run_case(
    *, depth, duration_days, noise_std, period_days, n_days=60, seed=0, near_boundary=False
):
    rng = np.random.default_rng(seed)
    n = int(n_days * 48)  # 30-min cadence
    time = np.linspace(0, n_days, n)
    baseline = 1000.0 * (1.0 + 0.002 * np.sin(2 * np.pi * time / 25.0))
    flux = baseline + rng.normal(0, noise_std, n)

    centers = [15.0, 30.0, 45.0]
    if near_boundary:
        # place one transit near a segment boundary (we force a gap)
        t1 = np.linspace(0, 20, 960)
        t2 = np.linspace(21, 60, 1872)
        time = np.concatenate([t1, t2])
        n = len(time)
        baseline = 1000.0 * (1.0 + 0.002 * np.sin(2 * np.pi * time / 25.0))
        flux = baseline + rng.normal(0, noise_std, n)
        centers = [19.6, 35.0]  # 19.6 near boundary at 20

    injected = flux.copy()
    for tc in centers:
        mask = np.abs(time - tc) < (duration_days / 2)
        injected[mask] *= (1.0 - depth)

    tmp = reports_dir("experiments", "_sci_val.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(b"SIMPLE")
    lc = LightCurveData(
        path=tmp,
        kepid=0,
        quarter=1,
        time_bkjd=time,
        pdcsap_flux=injected,
        pdcsap_flux_err=np.full(n, noise_std),
        sap_flux=injected,
        sap_flux_err=np.full(n, noise_std),
        quality=np.zeros(n, dtype=np.int64),
        quality_column="SAP_QUALITY",
        cadenceno=np.arange(n),
        header={},
        n_rows=n,
    )
    cfg = PreprocessingConfig(
        quality_policy="zero",
        quality_ignore_bits=(),
        segment_gap_days=0.75,
        min_segment_samples=32,
        normalization_method="median_divide_minus_one",
        detrend_method="rolling_median",
        detrend_window_cadences=121,
        detrend_min_window_cadences=31,
        detrend_edge_mode="nearest",
        max_interpolation_gap_days=0.0,
        random_seed=42,
    )
    result = preprocess_lightcurve(tmp, lc, cfg)
    tmp.unlink(missing_ok=True)

    measurements = []
    for tc in centers:
        in_t = np.abs(result.combined_time_bkjd - tc) < (duration_days / 2)
        oot = (np.abs(result.combined_time_bkjd - tc) > duration_days) & (
            np.abs(result.combined_time_bkjd - tc) < 2.0
        )
        if in_t.sum() < 2 or oot.sum() < 5:
            measurements.append({"center": tc, "status": "insufficient_points"})
            continue
        dip = float(np.median(result.combined_flux[oot]) - np.median(result.combined_flux[in_t]))
        measurements.append(
            {
                "center": tc,
                "status": "ok",
                "measured_dip": dip,
                "injected_depth": depth,
                "preservation_fraction": dip / depth if depth else None,
            }
        )
    return {
        "depth": depth,
        "duration_days": duration_days,
        "noise_std": noise_std,
        "near_boundary": near_boundary,
        "n_segments": len(result.segments),
        "measurements": measurements,
    }


def main():
    cases = []
    for depth in [0.001, 0.003, 0.005, 0.01]:
        for duration in [0.1, 0.2, 0.3]:
            for noise in [0.1, 0.5, 1.0]:
                cases.append(
                    run_case(
                        depth=depth,
                        duration_days=duration,
                        noise_std=noise,
                        period_days=15,
                        seed=42,
                    )
                )
    # boundary cases
    for depth in [0.003, 0.005, 0.01]:
        for noise in [0.1, 0.5]:
            cases.append(
                run_case(
                    depth=depth,
                    duration_days=0.2,
                    noise_std=noise,
                    period_days=15,
                    seed=7,
                    near_boundary=True,
                )
            )

    ok = [m for c in cases for m in c["measurements"] if m["status"] == "ok"]
    fracs = [m["preservation_fraction"] for m in ok]
    summary = {
        "n_cases": len(cases),
        "n_measurements_ok": len(ok),
        "preservation_fraction_min": min(fracs) if fracs else None,
        "preservation_fraction_median": float(np.median(fracs)) if fracs else None,
        "preservation_fraction_max": max(fracs) if fracs else None,
        "cases_with_preservation_ge_0_5": sum(1 for f in fracs if f >= 0.5),
        "cases_with_preservation_lt_0_5": sum(1 for f in fracs if f < 0.5),
    }
    report = {
        "type": "scientific_validation_experiment",
        "not_unit_test": True,
        "not_scientifically_optimal_claim": True,
        "config": {
            "detrend_window_cadences": 121,
            "segment_gap_days": 0.75,
            "quality_policy": "zero",
        },
        "summary": summary,
        "cases": cases,
    }
    out = reports_dir("experiments", "day3_scientific_validation_preprocessing.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(out), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
