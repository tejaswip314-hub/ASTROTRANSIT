"""Scientific validation experiment for BLS discovery (separate from unit tests).

Not a claim of scientific optimality or general detection performance.
No KOI ephemerides are used.
"""

from __future__ import annotations

import json

import numpy as np

from astrotransit.paths import project_root, reports_dir
from astrotransit.preprocessing.models import PreprocessingConfig
from astrotransit.preprocessing.pipeline import preprocess_lightcurve_file
from astrotransit.search.bls import search_bls, search_bls_from_preprocessing
from astrotransit.search.diagnostics import save_bls_diagnostics
from astrotransit.search.models import BLSSearchConfig


def synth(
    period=5.0, duration_hours=3.0, depth=0.01, noise=0.0008,
    days=80, seed=0, gaps=None, irregular=False,
):
    rng = np.random.default_rng(seed)
    if irregular:
        time = np.sort(rng.uniform(0, days, int(days * 48)))
    else:
        time = np.arange(0, days, 0.5 / 24.0)
    flux = rng.normal(0, noise, len(time))
    dur = duration_hours / 24.0
    phase = ((time - 3.0 + 0.5 * period) % period) - 0.5 * period
    flux[np.abs(phase) < dur / 2] -= depth
    if gaps:
        mask = np.ones(len(time), dtype=bool)
        for a, b in gaps:
            mask &= ~((time >= a) & (time <= b))
        time, flux = time[mask], flux[mask]
    return time, flux, np.full_like(flux, noise)


def cfg(**kw):
    d = dict(
        period_min_days=0.5,
        period_max_days=30.0,
        duration_min_hours=1.0,
        duration_max_hours=10.0,
        n_durations=7,
        min_n_transits=2,
        frequency_factor=4.0,
        max_periods=10000,
        top_n_peaks=3,
        power_threshold=None,
        snr_threshold=None,
        objective="likelihood",
        min_observations=100,
        min_baseline_fraction=2.0,
    )
    d.update(kw)
    return BLSSearchConfig(**d)


def run_case(name, *, config=None, **kwargs):
    expect_period = kwargs.pop("expect_period", None)
    expect_any_of = kwargs.pop("expect_any_of", None)
    time, flux, err = synth(**kwargs)
    res = search_bls(time, flux, err, config=config or cfg(), target_id=name)
    best = res.candidates[0] if res.candidates else None
    recovered = None
    rel_err = None
    if expect_period is not None:
        recovered = False
        if best:
            rel_err = abs(best.period_days - expect_period) / expect_period
            recovered = rel_err < 0.05
    elif expect_any_of:
        recovered = any(
            min(abs(c.period_days - p) / p for p in expect_any_of) < 0.05
            for c in res.candidates
        )
        if best:
            rel_err = min(abs(best.period_days - p) / p for p in expect_any_of)
    return {
        "case": name,
        "expect_period": expect_period,
        "expect_any_of": expect_any_of,
        "recovered": recovered,
        "relative_error": rel_err,
        "n_candidates": len(res.candidates),
        "best": best.to_dict() if best else None,
        "top_candidates": [c.to_dict() for c in res.candidates[:3]],
        "warnings": res.warnings,
    }


def main():
    cases = []
    for period in [2.0, 5.0, 10.0]:
        cases.append(
            run_case(
                f"period_{period}", period=period, duration_hours=3.0,
                depth=0.01, noise=0.0005, days=60, expect_period=period,
            )
        )
    for dur in [1.5, 4.0, 8.0]:
        cases.append(
            run_case(
                f"dur_{dur}", period=6.0, duration_hours=dur,
                depth=0.01, noise=0.0005, days=60, expect_period=6.0,
            )
        )
    for depth, noise in [(0.02, 0.0005), (0.005, 0.001), (0.003, 0.0015)]:
        cases.append(
            run_case(
                f"depth_{depth}_noise_{noise}", period=5.0, duration_hours=3.0,
                depth=depth, noise=noise, days=80, expect_period=5.0,
            )
        )
    for days in [30, 90]:
        cases.append(
            run_case(
                f"baseline_{days}d", period=5.0, duration_hours=3.0,
                depth=0.01, noise=0.0005, days=days, expect_period=5.0,
            )
        )
    cases.append(
        run_case(
            "irregular", period=7.0, duration_hours=3.0, depth=0.01,
            noise=0.0005, days=70, irregular=True, expect_period=7.0,
        )
    )
    cases.append(
        run_case(
            "sparse_irregular", period=6.0, duration_hours=3.0, depth=0.015,
            noise=0.0008, days=60, irregular=True, seed=2, expect_period=6.0,
            config=cfg(period_max_days=20.0),
        )
    )
    cases.append(
        run_case(
            "large_gap", period=5.0, duration_hours=3.0, depth=0.01,
            noise=0.0005, days=80, gaps=[(25, 40)], expect_period=5.0,
        )
    )

    # two-signal case (multi-signal extraction not implemented; report honestly)
    t2 = np.arange(0, 80, 0.5 / 24.0)
    rng = np.random.default_rng(3)
    y2 = rng.normal(0, 0.0005, len(t2))
    for p, d_h, dep, ph in [(5.0, 3.0, 0.01, 3.0), (11.0, 4.0, 0.008, 5.0)]:
        phase = ((t2 - ph + 0.5 * p) % p) - 0.5 * p
        y2[np.abs(phase) < (d_h / 24 / 2)] -= dep
    res2 = search_bls(t2, y2, np.full_like(y2, 0.0005), config=cfg(top_n_peaks=5), target_id="two")
    recovered_any = any(
        min(abs(c.period_days - 5.0) / 5.0, abs(c.period_days - 11.0) / 11.0) < 0.05
        for c in res2.candidates
    )
    cases.append({
        "case": "two_signals",
        "expect_any_of": [5.0, 11.0],
        "recovered": recovered_any,
        "n_candidates": len(res2.candidates),
        "top_candidates": [c.to_dict() for c in res2.candidates[:3]],
        "warnings": res2.warnings,
        "note": "Single-pass BLS only; iterative multi-signal extraction not implemented.",
    })

    # alias/harmonic behavior
    t3, y3, e3 = synth(period=4.0, duration_hours=3.0, depth=0.015, noise=0.0004, days=80)
    res3 = search_bls(
        t3, y3, e3, config=cfg(period_max_days=20.0, top_n_peaks=5), target_id="alias"
    )
    alias_flags = [f for c in res3.candidates for f in c.ambiguity_flags if "alias" in f]
    cases.append({
        "case": "alias_harmonic_check",
        "expect_period": 4.0,
        "recovered": any(abs(c.period_days - 4.0) / 4.0 < 0.05 for c in res3.candidates),
        "n_candidates": len(res3.candidates),
        "top_candidates": [c.to_dict() for c in res3.candidates[:3]],
        "alias_flags": alias_flags,
        "warnings": res3.warnings,
    })

    # noise only
    time, flux, err = synth(period=5.0, duration_hours=3.0, depth=0.0, noise=0.001, days=80)
    flux = np.random.default_rng(1).normal(0, 0.001, len(time))
    res = search_bls(time, flux, np.full_like(flux, 0.001), config=cfg(), target_id="noise")
    best_noise = res.candidates[0].to_dict() if res.candidates else None
    cases.append(
        {
            "case": "noise_only",
            "recovered": None,
            "n_candidates": len(res.candidates),
            "best": best_noise,
            "top_candidates": [c.to_dict() for c in res.candidates[:3]],
            "warnings": res.warnings,
            "note": (
                "No injected transit; any peak is noise/systematic candidate, "
                "not a detection claim."
            ),
        }
    )

    # real FITS diagnostic
    fits_path = project_root() / "data/raw/kepler/kplr010797460-2009259160929_llc.fits"
    prep = preprocess_lightcurve_file(fits_path, PreprocessingConfig(detrend_window_cadences=121))
    real_res = search_bls_from_preprocessing(
        prep,
        cfg(
            period_max_days=min(30.0, prep.summary["combined_span_days"] / 2.0),
            top_n_peaks=5,
        ),
    )
    diag_dir = reports_dir("figures")
    real_paths = save_bls_diagnostics(
        real_res, prep.combined_time_bkjd, prep.combined_flux, diag_dir, prefix="day4_bls_real"
    )

    summary = {
        "n_cases": len(cases),
        "recovered": sum(1 for c in cases if c.get("recovered") is True),
        "not_recovered": sum(1 for c in cases if c.get("recovered") is False),
        "other": sum(1 for c in cases if c.get("recovered") is None),
    }
    report = {
        "type": "scientific_validation_experiment",
        "not_unit_test": True,
        "not_scientific_optimality_claim": True,
        "no_koi_ephemerides_used": True,
        "config": cfg().__dict__,
        "summary": summary,
        "cases": cases,
        "real_fits_diagnostic": {
            "path": str(fits_path),
            "sha256": prep.source_sha256,
            "n_observations": real_res.n_observations,
            "usable_baseline_days": real_res.usable_baseline_days,
            "n_candidates": len(real_res.candidates),
            "top_candidate": real_res.candidates[0].to_dict() if real_res.candidates else None,
            "diagnostics": real_paths,
            "limitations": real_res.limitations,
            "warnings": real_res.warnings,
        },
    }
    out = reports_dir("experiments", "day4_bls_validation_report.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(out),
                "summary": summary,
                "real_top": report["real_fits_diagnostic"]["top_candidate"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
