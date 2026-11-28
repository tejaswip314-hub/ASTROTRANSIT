"""Diagnostic plots for BLS search results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from astrotransit.search.models import BLSSearchResult


def _box_model(
    time: np.ndarray, period: float, duration_days: float, t0: float, depth: float
) -> np.ndarray:
    if period <= 0:
        return np.zeros_like(time)
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase) < (duration_days / 2)
    model = np.zeros_like(time, dtype=np.float64)
    model[in_transit] = -abs(depth)
    return model


def save_bls_diagnostics(
    result: BLSSearchResult,
    time_bkjd: np.ndarray,
    flux: np.ndarray,
    out_dir: str | Path,
    prefix: str = "bls",
) -> dict[str, str]:
    """Save periodogram, preprocessed light curve, and folded strongest-candidate plot."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # 1) Preprocessed light curve
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.scatter(time_bkjd, flux, s=1, c="0.5", label="preprocessed flux")
    ax.set_xlabel("Time (BKJD)")
    ax.set_ylabel("Detrended flux")
    ax.set_title(f"BLS discovery input — target {result.target_id}")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper right", markerscale=4)
    p = out / f"{prefix}_preprocessed.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths["preprocessed"] = str(p)

    # 2) Periodogram
    if result.periodogram is not None:
        fig, ax = plt.subplots(figsize=(14, 4))
        per = result.periodogram["period"]
        powr = result.periodogram["power"]
        ax.plot(per, powr, lw=0.5, color="tab:blue")
        for c in result.candidates[:3]:
            ax.axvline(c.period_days, color="tab:red", alpha=0.4, lw=1)
        ax.set_xlabel("Period (days)")
        ax.set_ylabel("BLS power")
        ax.set_title("BLS periodogram")
        ax.grid(True, alpha=0.2)
        p = out / f"{prefix}_periodogram.png"
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths["periodogram"] = str(p)

    # 3) Folded strongest candidate
    if result.candidates:
        c = result.candidates[0]
        period = c.period_days
        t0 = c.epoch_bkjd
        dur = c.duration_hours / 24.0
        phase = ((time_bkjd - t0 + 0.5 * period) % period) / period
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.scatter(phase, flux, s=2, c="0.6", alpha=0.5, label="folded data")
        # overlay model in phase space
        phase_model = np.linspace(0, 1, 2000)
        time_model = t0 + (phase_model - 0.5) * period
        model = _box_model(time_model, period, dur, t0, c.depth if np.isfinite(c.depth) else 0.0)
        ax.plot(phase_model, model, color="tab:red", lw=1.5, label="box model")
        ax.set_xlabel("Phase")
        ax.set_ylabel("Detrended flux")
        ax.set_title(
            f"Folded strongest candidate — P={period:.5f}d, "
            f"dur={c.duration_hours:.2f}h, power={c.power:.4f}"
        )
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper right", markerscale=3)
        p = out / f"{prefix}_folded_strongest.png"
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths["folded_strongest"] = str(p)

    return paths
