"""Post-discovery KOI matching validation report (D-011).

Runs BLS discovery first, then performs independent post-discovery matching.
Matching is not planet confirmation and is not used as a CNN feature.
"""

from __future__ import annotations

import json

from astrotransit.data.koi_catalogue import sha256_file
from astrotransit.matching import load_matching_config, match_bls_candidates
from astrotransit.paths import project_root, reports_dir
from astrotransit.preprocessing.models import PreprocessingConfig
from astrotransit.preprocessing.pipeline import preprocess_lightcurve_file
from astrotransit.search.bls import search_bls_from_preprocessing
from astrotransit.search.models import BLSSearchConfig


def main() -> None:
    root = project_root()
    fits_path = root / "data/raw/kepler/kplr010797460-2009259160929_llc.fits"
    koi_path = root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"

    prep = preprocess_lightcurve_file(
        fits_path, PreprocessingConfig(detrend_window_cadences=121)
    )
    search_cfg = BLSSearchConfig(
        period_min_days=0.5,
        period_max_days=min(30.0, prep.summary["combined_span_days"] / 2.0),
        duration_min_hours=1.0,
        duration_max_hours=10.0,
        n_durations=7,
        min_n_transits=2,
        frequency_factor=4.0,
        max_periods=10000,
        top_n_peaks=5,
        objective="likelihood",
    )
    search_res = search_bls_from_preprocessing(prep, search_cfg)

    match_cfg = load_matching_config("matching")
    report = match_bls_candidates(search_res.candidates, koi_path, match_cfg)

    out = {
        "type": "post_discovery_matching_validation",
        "not_planet_confirmation": True,
        "not_cnn_feature": True,
        "discovery_ran_first": True,
        "koi_time0bk_verification": {
            "verified_as_bkjd": True,
            "evidence": (
                "NASA Exoplanet Archive KOI column docs: koi_time0bk is "
                "'Transit Epoch (BJD - 2,454,833.0)'; Kepler TIME is BKJD "
                "(BJD-2454833.0, TDB, barycentric) per Kepler Archive Manual/DATA_DICTIONARY."
            ),
            "url": "https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html",
        },
        "inputs": {
            "fits_path": str(fits_path),
            "fits_sha256": sha256_file(fits_path),
            "koi_path": str(koi_path),
            "koi_sha256": sha256_file(koi_path),
            "search_config": search_cfg.__dict__,
            "n_bls_candidates": len(search_res.candidates),
        },
        "summary": {
            "n_candidates": report.n_candidates,
            "matched": report.n_matched,
            "ambiguous": report.n_ambiguous,
            "unmatched": report.n_unmatched,
        },
        "configuration_and_provenance": {
            "matching_config": report.config.__dict__,
            "catalogue_provenance": report.catalogue_provenance,
            "search_source_sha256": search_res.source_sha256,
        },
        "matching_evidence": [r.to_dict() for r in report.results],
        "limitations": report.limitations
        + [
            "This report is a controlled post-discovery comparison, not a detection claim.",
            "Tolerances are configurable and marked unvalidated unless explicitly reviewed.",
        ],
        "warnings": report.warnings,
    }

    path = reports_dir("experiments", "day5_matching_validation_report.json")
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(path), "summary": out["summary"]}, indent=2))


if __name__ == "__main__":
    main()