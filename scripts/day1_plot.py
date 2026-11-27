"""Day 1 Task 1: Real light-curve plot from downloaded Kepler FITS."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits
import numpy as np

# ---------------------------------------------------------------------------
# Parameters (edit only if you want a different file/column)
# ---------------------------------------------------------------------------
FITS_PATH = Path("data/raw/kepler/kplr010797460-2009259160929_llc.fits")
OUT_FIGURE = Path("reports/figures/day1_lightcurve.png")
META_PATH = Path("reports/experiments/day1_lightcurve_metadata.json")

# ---------------------------------------------------------------------------
# Read FITS
# ---------------------------------------------------------------------------
with Path(FITS_PATH).open("rb") as _:
    pass  # just to ensure path exists

with fits.open(str(FITS_PATH), mode="readonly") as hdul:
    data = hdul[1].data
    header = hdul[1].header

    time = np.asarray(data["TIME"], dtype=float)
    pdcsap = np.asarray(data["PDCSAP_FLUX"], dtype=float)

    has_quality = "SAP_QUALITY" in data.names
    quality = np.asarray(data["SAP_QUALITY"], dtype=np.int64) if has_quality else None

    finite = np.isfinite(pdcsap)
    nonfinite = ~finite

    # ---------------------------------------------------------------------------
    # Plot
    # ---------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(time[finite], pdcsap[finite], "b.", markersize=1, label="finite PDCSAP_FLUX")
    ax.plot(time[nonfinite], pdcsap[nonfinite], "r.", markersize=1, label="non-finite PDCSAP_FLUX")

    ax.set_xlabel("BKJD (days)")
    ax.set_ylabel("PDCSAP_FLUX (electrons/second)")
    ax.set_title(
        "KIC 10797460 Quarter 2 Long Cadence (DR25)\n"
        "source: kplr010797460-2009259160929_llc.fits"
    )
    ax.legend(loc="upper right", fontsize=8)

    # annotate stats
    lines = [
        f"rows: {len(time):d}",
        f"finite: {int(finite.sum()):d}",
        f"non-finite: {int(nonfinite.sum()):d}",
        f"median cadence: {np.nanmedian(np.diff(time)):.5f} d",
        f"TIMEDEL header: {header['TIMEDEL']} d",
    ]
    txt = "\n".join(lines)
    ax.text(
        0.02,
        0.98,
        txt,
        transform=ax.transAxes,
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    plt.tight_layout()
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGURE, dpi=150)
    print("saved:", OUT_FIGURE)

    # ---------------------------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------------------------
    MANIFEST_PATH = Path("data/manifests/kepler_fits_kplr010797460_q2.manifest.json")
    with Path(MANIFEST_PATH).open(encoding="utf-8") as f:
        manifest = json.load(f)

    sha = "2227adc194c18877c6d8ecdeaad94751095f48d43bd92fbe06c59983eeae7d2e"

    meta = {
        "input_file": str(FITS_PATH),
        "column": "PDCSAP_FLUX",
        "unit": "electrons/second",
        "x_column": "TIME",
        "x_unit": "BKJD (days)",
        "row_count": int(len(time)),
        "finite_count": int(finite.sum()),
        "nonfinite_count": int(nonfinite.sum()),
        "sha256": sha,
        "plotting_method": (
            "raw scatter — no filtering, normalisation, or detrending; "
            "all observations plotted as-is; finite in blue, non-finite in red"
        ),
        "produced_utc": datetime.now(timezone.utc).isoformat(),
    }

    Path("reports/experiments").mkdir(parents=True, exist_ok=True)
    with Path(META_PATH).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("metadata saved to", META_PATH)

    plt.close(fig)