"""Generate Day 3 preprocessing diagnostics and provenance artifacts.

Uses only the verified real FITS file and synthetic injected transits for
transit-preservation assessment. No catalogue ephemerides are used.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from astrotransit.data.fits_reader import sha256_file
from astrotransit.paths import project_root, reports_dir
from astrotransit.preprocessing.models import PreprocessingConfig
from astrotransit.preprocessing.pipeline import (
    preprocess_lightcurve_file,
    save_preprocessing_result,
)


def make_config() -> PreprocessingConfig:
    return PreprocessingConfig(
        flux_column="PDCSAP_FLUX",
        flux_err_column="PDCSAP_FLUX_ERR",
        quality_column_preference=("SAP_QUALITY", "QUALITY"),
        quality_policy="zero",
        quality_ignore_bits=(),
        segment_gap_days=0.75,
        min_segment_samples=32,
        normalization_method="median_divide_minus_one",
        detrend_method="rolling_median",
        detrend_window_cadences=121,
        detrend_min_window_cadences=31,
        detrend_edge_mode="reflect",
        max_interpolation_gap_days=0.0,
        random_seed=42,
    )


def plot_real_raw_vs_processed(result, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=False)
    t = result.time_bkjd
    raw = result.raw_flux
    valid = result.is_valid

    axes[0].scatter(t, raw, s=1, c="0.7", label="raw PDCSAP_FLUX")
    axes[0].scatter(t[valid], raw[valid], s=1, c="tab:blue", label="retained")
    axes[0].scatter(
        t[~valid & np.isfinite(raw)],
        raw[~valid & np.isfinite(raw)],
        s=2, c="tab:red", label="excluded (finite flux)",
    )
    axes[0].set_ylabel("PDCSAP_FLUX (e-/s)")
    axes[0].set_title(f"Raw light curve — KIC {result.kepid} Q{result.quarter_header}")
    axes[0].legend(loc="upper right", markerscale=4)

    axes[1].scatter(
        t[valid], result.normalized_flux[valid],
        s=1, c="tab:orange", label="normalized (segment-wise)",
    )
    axes[1].set_ylabel("Normalized flux")
    axes[1].legend(loc="upper right", markerscale=4)

    axes[2].scatter(
        result.combined_time_bkjd, result.combined_flux,
        s=1, c="tab:green", label="detrended/combined",
    )
    axes[2].set_ylabel("Detrended flux")
    axes[2].set_xlabel("Time (BKJD)")
    axes[2].legend(loc="upper right", markerscale=4)

    for ax in axes:
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_synthetic_transit_preservation(out_path: Path) -> dict:
    from astrotransit.data.fits_reader import LightCurveData
    from astrotransit.preprocessing.pipeline import preprocess_lightcurve

    rng = np.random.default_rng(42)
    n = 800
    time = np.linspace(0, 40, n)
    baseline = 1000.0 * (1.0 + 0.003 * np.sin(2 * np.pi * time / 25.0))
    flux = baseline + rng.normal(0, 0.25, n)
    depth = 0.005
    duration_days = 0.2
    centers = [10.0, 20.0, 30.0]
    injected = flux.copy()
    for tc in centers:
        mask = np.abs(time - tc) < (duration_days / 2)
        injected[mask] *= (1.0 - depth)

    lc = LightCurveData(
        path=Path("synthetic_injection.fits"),
        kepid=0,
        quarter=1,
        time_bkjd=time,
        pdcsap_flux=injected,
        pdcsap_flux_err=np.full(n, 0.25),
        sap_flux=injected,
        sap_flux_err=np.full(n, 0.25),
        quality=np.zeros(n, dtype=np.int64),
        quality_column="SAP_QUALITY",
        cadenceno=np.arange(n),
        header={},
        n_rows=n,
    )
    Path("synthetic_injection.fits").write_bytes(b"SIMPLE") if False else None
    # use temp-like path; sha256 requires file
    tmp = reports_dir("experiments", "_synthetic_injection.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(b"SIMPLE")
    lc = LightCurveData(**{**lc.__dict__, "path": tmp})

    cfg = make_config()
    cfg = PreprocessingConfig(
        **{**cfg.__dict__, "detrend_window_cadences": 121, "detrend_min_window_cadences": 31}
    )
    result = preprocess_lightcurve(tmp, lc, cfg)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(time, injected, ".", ms=2, color="0.7", label="raw injected")
    for tc in centers:
        axes[0].axvspan(tc - duration_days / 2, tc + duration_days / 2, color="red", alpha=0.1)
    axes[0].set_ylabel("Flux (e-/s)")
    axes[0].set_title("Synthetic transit injection: raw")
    axes[0].legend(loc="upper right")

    axes[1].plot(
        result.combined_time_bkjd, result.combined_flux,
        ".", ms=2, color="tab:green", label="preprocessed",
    )
    depths = []
    for tc in centers:
        axes[1].axvspan(tc - duration_days / 2, tc + duration_days / 2, color="red", alpha=0.1)
        in_transit = np.abs(result.combined_time_bkjd - tc) < (duration_days / 2)
        oot = (np.abs(result.combined_time_bkjd - tc) > duration_days) & (
            np.abs(result.combined_time_bkjd - tc) < 1.5
        )
        dip = float(
            np.median(result.combined_flux[oot]) - np.median(result.combined_flux[in_transit])
        )
        depths.append(
            {
                "center_bkjd": tc,
                "measured_dip": dip,
                "injected_depth": depth,
                "preservation_fraction": dip / depth,
            }
        )
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_ylabel("Detrended flux")
    axes[1].set_xlabel("Time (BKJD)")
    axes[1].set_title("Synthetic transit injection: preprocessed (transit preservation assessable)")
    axes[1].legend(loc="upper right")
    for ax in axes:
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    try:
        tmp.unlink()
    except OSError:
        pass
    return {
        "injected_depth": depth,
        "duration_days": duration_days,
        "centers": centers,
        "measured": depths,
    }


def main() -> None:
    root = project_root()
    fits_path = root / "data/raw/kepler/kplr010797460-2009259160929_llc.fits"
    cfg = make_config()
    result = preprocess_lightcurve_file(fits_path, cfg)

    fig_dir = reports_dir("figures")
    exp_dir = reports_dir("experiments")
    fig_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    real_plot = fig_dir / "day3_preprocessing_real_raw_vs_processed.png"
    inj_plot = fig_dir / "day3_preprocessing_synthetic_transit_preservation.png"
    plot_real_raw_vs_processed(result, real_plot)
    injection = plot_synthetic_transit_preservation(inj_plot)

    # Save processed artifact and metadata
    out = save_preprocessing_result(result, root / "data/processed/preprocessing")
    report = {
        "task": "Day 3 preprocessing implementation",
        "date_utc": "2026-11-28",
        "input_file": str(fits_path),
        "input_sha256": sha256_file(fits_path),
        "config": cfg.__dict__,
        "summary": result.summary,
        "segments": [s.__dict__ for s in result.segments],
        "artifacts": {
            "processed_npz": str(out["npz"]),
            "processed_metadata": str(out["metadata"]),
            "real_plot": str(real_plot),
            "synthetic_transit_preservation_plot": str(inj_plot),
        },
        "synthetic_injection_assessment": injection,
        "notes": [
            "No KOI catalogue ephemerides used in preprocessing.",
            "Configuration not claimed scientifically optimal.",
            "Synthetic injection assessment is a diagnostic check, not a full validation study.",
        ],
    }
    report_path = exp_dir / "day3_preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "report": str(report_path),
                "real_plot": str(real_plot),
                "injection_plot": str(inj_plot),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
